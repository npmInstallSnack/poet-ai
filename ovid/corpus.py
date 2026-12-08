"""Turn the raw downloads (Perseus TEI-XML, dictionaries, ...) into clean text.

Everything returns plain Python data (lists of strings / small dataclasses).  `prepare.py`
decides how to mix it and writes it to disk.
"""
from __future__ import annotations

import html
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from .paths import EXTRA, RAW

WORKS = {
    "phi001": "Amores",
    "phi002": "Heroides",
    "phi003": "Medicamina Faciei Femineae",
    "phi004": "Ars Amatoria",
    "phi005": "Remedia Amoris",
    "phi006": "Metamorphoses",
    "phi007": "Fasti",
    "phi008": "Tristia",
    "phi009": "Epistulae ex Ponto",
    "phi010": "Ibis",
}

# elements whose content is editorial apparatus, not Ovid / not the text itself
_SKIP = {"note", "bibl", "pb", "milestone", "teiHeader", "app", "rdg", "sic"}
_WS = re.compile(r"[ \t\r\f\v]+")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def text_of(el: ET.Element, skip: set[str] = _SKIP) -> str:
    """Text content of `el`, leaving out footnotes and other apparatus."""
    parts: list[str] = []

    def rec(e: ET.Element) -> None:
        if e.text:
            parts.append(e.text)
        for c in e:
            if _local(c.tag) not in skip:
                rec(c)
            if c.tail:
                parts.append(c.tail)

    rec(el)
    s = "".join(parts).replace(" ", " ")
    s = _WS.sub(" ", s)
    s = re.sub(r"\s*\n\s*", " ", s)
    return s.strip()


# --------------------------------------------------------------------------------------------
# Ovid
# --------------------------------------------------------------------------------------------
@dataclass
class Unit:
    """One citable passage: a poem, a Metamorphoses episode ("card"), or a stretch of a book."""
    work: str
    book: str = ""
    poem: str = ""
    card: int = 1             # first Latin line number covered (Perseus marks episodes this way)
    lines: list[str] = field(default_factory=list)
    nums: list[str] = field(default_factory=list)   # original line numbers (when known)
    title: str = ""

    @property
    def group(self) -> tuple:
        return (self.book, self.poem)

    @property
    def label(self) -> str:
        k = ".".join(x for x in self.group if x)
        return f"{self.work} {k}".strip()

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _int(x: str, default: int = 1) -> int:
    m = re.match(r"\d+", x or "")
    return int(m.group()) if m else default


def parse_ovid_file(path: Path, work: str) -> list[Unit]:
    root = ET.parse(path).getroot()
    body = next((e for e in root.iter() if _local(e.tag) == "body"), root)
    units: dict[tuple, Unit] = {}
    order: list[tuple] = []

    def get(book: str, poem: str, card: str) -> Unit:
        key = (book, poem, card)
        if key not in units:
            units[key] = Unit(work, book, poem, _int(card))
            order.append(key)
        return units[key]

    # <milestone unit="card"> sits between <l>s in the Latin Metamorphoses, so the current card
    # has to persist between siblings -> iterate statefully.
    def walk(node: ET.Element, book: str, poem: str, card: str) -> None:
        for ch in node:
            tag = _local(ch.tag)
            if tag == "div":
                sub, n = ch.get("subtype", ""), ch.get("n", "")
                b, p, c = book, poem, card
                if sub == "book":
                    b, p, c = n, "", "1"
                elif sub == "poem":
                    p, c = n, "1"
                elif sub == "card":
                    c = n
                walk(ch, b, p, c)
            elif tag == "milestone" and ch.get("unit") == "card":
                card = ch.get("n", card)
            elif tag == "head":
                t = text_of(ch)
                if t:
                    get(book, poem, card).title = t
            elif tag in ("l", "p"):
                t = text_of(ch)
                if t:
                    u = get(book, poem, card)
                    u.lines.append(t)
                    u.nums.append(ch.get("n", "") if tag == "l" else "")

    walk(body, "", "", "1")
    return [units[k] for k in order if units[k].lines]


def load_ovid() -> dict[str, dict[str, list[Unit]]]:
    """{ work name: { "lat": [...], "eng": [...], "eng_b": [...] } }  (English may be missing)."""
    out: dict[str, dict[str, list[Unit]]] = {}
    for f in sorted((RAW / "ovid").glob("phi*.xml")):
        m = re.match(r"(phi\d+)\.perseus-(lat|eng)(\d)\.xml", f.name)
        if not m:
            continue
        phi, lang, _ = m.groups()
        slot = out.setdefault(WORKS[phi], {})
        name = lang if lang == "lat" else ("eng" if "eng" not in slot else "eng_b")
        slot[name] = parse_ovid_file(f, WORKS[phi])
    return out


def chunk_units(units: list[Unit], max_lines: int = 24) -> list[tuple[str, list[str]]]:
    """Split long units (whole books) into readable chunks.  -> [(label, lines)]"""
    out: list[tuple[str, list[str]]] = []
    for u in units:
        title = f" - {u.title}" if u.title and len(u.title) < 60 else ""
        if len(u.lines) <= max_lines * 1.5:
            out.append((u.label + title, list(u.lines)))
            continue
        for i in range(0, len(u.lines), max_lines):
            part = u.lines[i:i + max_lines]
            if len(part) < 6 and out:           # don't leave a stub
                out[-1][1].extend(part)
                continue
            a = u.nums[i] or str(i + 1)
            j = min(i + max_lines, len(u.lines)) - 1
            b = u.nums[j] or str(j + 1)
            out.append((f"{u.label}, lines {a}-{b}", part))
    return out


def aligned_pairs(lat: list[Unit], eng: list[Unit], max_lat: int = 900, max_eng: int = 1300):
    """Latin/English passages covering the same lines.

    Perseus's English "cards" start at Latin line numbers, so those starts are used as cut points
    to slice the Latin.  Yields (label, latin, english)."""
    lat_by: dict[tuple, list[tuple[int, str]]] = {}
    for u in lat:
        for n, t in zip(u.nums, u.lines):
            lat_by.setdefault(u.group, []).append((_int(n, 0), t))
    eng_by: dict[tuple, list[Unit]] = {}
    for u in eng:
        eng_by.setdefault(u.group, []).append(u)
    for g, units in eng_by.items():
        units = sorted(units, key=lambda u: u.card)
        llines = lat_by.get(g)
        if not llines or llines[0][0] == 0:
            continue
        for i, u in enumerate(units):
            lo = u.card
            hi = units[i + 1].card if i + 1 < len(units) else 10**9
            lt = "\n".join(t for n, t in llines if lo <= n < hi)
            et = "\n".join(u.lines)
            if 40 <= len(lt) <= max_lat and 40 <= len(et) <= max_eng and 0.5 <= len(et) / len(lt) <= 2.6:
                lab = u.label + (f", from line {lo}" if lo > 1 else "")
                yield lab, lt, et


# --------------------------------------------------------------------------------------------
# Dictionaries & references
# --------------------------------------------------------------------------------------------
_POS = {"N": "noun", "V": "verb", "ADJ": "adjective", "ADV": "adverb", "PREP": "preposition", "CONJ": "conjunction",
        "PRON": "pronoun", "INTERJ": "interjection", "NUM": "numeral", "PACK": "pronoun", "TACKON": "enclitic",
        "PREFIX": "prefix", "SUFFIX": "suffix"}
_FLAGS = re.compile(r"\s([A-Z]) ([A-Z]) ([A-Z]) ([A-Z]) ([A-Z])\s+(.*)$")
_GENDER = {"M": "masc.", "F": "fem.", "N": "neut.", "C": "common gender"}


def _lemma(pos: str, f: list[str], stems: list[str]) -> str | None:
    """Rebuild a dictionary headword from Whitaker's stems (regular patterns only; else None)."""
    s1 = stems[0] if stems else ""
    if not s1 or s1 == "zzz":
        return None
    try:
        if pos in ("PREP", "CONJ", "INTERJ", "ADV"):
            return s1
        if pos == "V" and len(f) >= 3 and "DEP" not in f and "SEMIDEP" not in f:
            conj, var = f[1], f[2]
            if conj == "1" and var == "1":
                return s1 + "o"
            if conj == "2" and var == "1":
                return s1 + "eo"
            if conj == "3" and var == "1":
                return s1 + "o"
            if conj == "3" and var == "4":
                return s1 + "io"
            if conj == "4" and var == "1":
                return s1 + "io"
        if pos == "N" and len(f) >= 4:
            decl, var, g = f[1], f[2], f[3]
            if decl == "1" and var == "1":
                return s1 + "a"
            if decl == "2" and var == "1":
                return s1 + ("um" if g == "N" else "us")
            if decl == "2" and var == "2":
                return s1 + "um"
            if decl == "2" and var in ("3", "4"):
                return s1
            if decl == "3" and var in ("1", "2", "3", "4"):
                return s1
            if decl == "4" and var == "1":
                return s1 + ("u" if g == "N" else "us")
            if decl == "5" and var == "1":
                return s1 + "es"
        if pos == "ADJ" and len(f) >= 3 and f[1] == "1" and f[2] == "1":
            return f"{s1}us, -a, -um"
    except IndexError:
        return None
    return None


def load_whitaker() -> list[dict]:
    """Whitaker's WORDS DICTLINE -> [{lemma, stems, pos, meaning, freq}]  (lemma may be None)."""
    p = RAW / "dict" / "whitaker_DICTLINE.GEN"
    out = []
    for raw in p.read_text(encoding="latin-1").splitlines():
        if len(raw) < 110:
            continue
        stems = [raw[i:i + 19].strip() for i in range(0, 76, 19)]
        stems = [s for s in stems if s and s != "zzz"]
        rest = raw[76:]
        m = _FLAGS.search(rest)
        if not m or not stems:
            continue
        meaning = re.sub(r"\s+", " ", m.group(6)).strip().rstrip(";").strip()
        f = rest[: m.start()].split()
        if not f or len(meaning) < 2:
            continue
        pos_code = f[0]
        pos = _POS.get(pos_code, pos_code.lower())
        if pos_code == "N" and len(f) >= 4 and f[3] in _GENDER:
            pos = f"noun, {_GENDER[f[3]]}"
        out.append({
            "lemma": _lemma(pos_code, f, stems),
            "stems": " / ".join(dict.fromkeys(stems)),
            "pos": pos,
            "meaning": meaning[:240],
            "freq": m.group(4),          # A (very common) ... F (rare), also X/Y/Z odd
        })
    return out


def load_webster(max_def_chars: int = 420) -> list[tuple[str, str]]:
    d = json.loads((RAW / "dict" / "webster1913.json").read_text(encoding="utf8"))
    out = []
    for word, definition in d.items():
        definition = re.sub(r"\s+", " ", definition).strip()
        if definition.lower().startswith("see ") or len(definition) < 25:
            continue
        out.append((word, definition[:max_def_chars]))
    return out


def _xml_entries(path: Path):
    for _, el in ET.iterparse(path, events=("end",)):
        if _local(el.tag) == "div" and el.get("subtype") == "entry":
            yield el
            el.clear()


_GREEK = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]+")
_PAREN = re.compile(r"\(([^()]{0,240})\)")
_FILLER = re.compile(r"\b(comp|see|also|and|or|ib|ibid|i\.e|e\.g|vol|p|pp|fr|fragm|ap|apud|s\.v|c|cf)\b\.?|[A-Z][A-Z.]+|\d+", re.I)


def clean_citations(t: str) -> str:
    """Remove the husks that stripped Greek words / bibliographic references leave behind."""
    t = _GREEK.sub("", t)
    for _ in range(3):
        def drop(m):
            inner = m.group(1)
            # a parenthesis that is only punctuation, numbers, ALL-CAPS cross-references and
            # abbreviations carries no readable content once the citations are gone
            if not re.search(r"[a-z]{3,}", _FILLER.sub("", inner)):
                return ""
            return m.group(0)
        t = _PAREN.sub(drop, t)
    t = re.sub(r"\s+([,.;:])", r"\1", t)
    t = re.sub(r"([,;:])\s*([,;:.])", r"\2", t)
    t = re.sub(r"\s+", " ", t).strip(" ,;")
    return re.sub(r"^[\s.,;]*(?:\d+\.\s*)?", "", t)       # leading ". 1." enumerators


def load_smith() -> list[tuple[str, str]]:
    """Smith's Dictionary of Greek & Roman Biography and Mythology -> [(headword, text)]."""
    out = []
    for el in _xml_entries(RAW / "ref" / "smith_biography_mythology.xml"):
        head = next((c for c in el if _local(c.tag) == "head"), None)
        if head is None:
            continue
        h = clean_citations(text_of(head, skip=_SKIP | {"foreign"}))
        h = re.sub(r"'", "", h).strip(" ,.")
        paras = [text_of(c, skip=_SKIP | {"foreign"}) for c in el if _local(c.tag) == "p"]
        body = clean_citations(" ".join(p for p in paras if p))
        if h and len(body) > 60:
            out.append((h, body))
    return out


def load_grammar() -> list[str]:
    """Allen & Greenough Latin grammar -> list of paragraphs."""
    paras = []
    root = ET.parse(RAW / "ref" / "allen_greenough_grammar.xml").getroot()
    for el in root.iter():
        if _local(el.tag) == "p":
            t = text_of(el, skip=_SKIP)
            if len(t) > 80:
                paras.append(t)
    return paras


# --------------------------------------------------------------------------------------------
# General English & chat data
# --------------------------------------------------------------------------------------------
def load_gutenberg_bg() -> dict[str, str]:
    out = {}
    p = RAW / "english" / "nltk_gutenberg.zip"
    with zipfile.ZipFile(p) as z:
        for info in z.infolist():
            if info.filename.endswith(".txt"):
                name = Path(info.filename).stem
                out[name] = z.read(info).decode("utf8", errors="ignore")
    return out


def load_alpaca() -> list[dict]:
    return json.loads((RAW / "chat" / "alpaca_data.json").read_text(encoding="utf8"))


_PG_START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.S)
_PG_END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG.*", re.S)


def load_extra_texts() -> list[tuple[str, str]]:
    """Any extra English translations: data/raw/gutenberg/*.txt (from `download --gutenberg`) and
    anything you drop into data/extra_texts/*.txt  ->  [(name, text)]"""
    out = []
    for folder in (RAW / "gutenberg", EXTRA):
        if not folder.exists():
            continue
        for f in sorted(folder.glob("*.txt")):
            t = f.read_text(encoding="utf8", errors="ignore")
            m = _PG_START.search(t)
            if m:
                t = t[m.end():]
            t = _PG_END.sub("", t)
            if len(t) > 2000:
                out.append((f.stem, t.strip()))
    return out


def clean_prose(t: str) -> str:
    t = html.unescape(t).replace("\r\n", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()
