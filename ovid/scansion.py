"""Scansion of Latin verse: dactylic hexameter and the elegiac couplet (hexameter + pentameter).

Latin vowel length is mostly not written, so this does what a student does: it works out every syllable it *can* be
sure of (diphthongs, vowels before two consonants, ...), then finds the metre pattern that fits those and is the most
natural for the rest.  Where nothing forces the answer it says so (`sure: False`) instead of pretending.

    scan_line("Arma gravi numero violentaque bella parabam", "hexameter")
"""
from __future__ import annotations

import itertools
import re
import unicodedata

VOWELS = set("aeiouy")
MUTE = set("bcdgptk")
LIQ = set("lr")
DIPH = ("ae", "au", "oe")
_AP = {"est": "e", "es": "e"}                         # "bona est" -> "bonast"


def _clean(word: str) -> str:
    w = word.lower().replace("æ", "ae").replace("œ", "oe")
    w = "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z]", "", w)


def _letters(w: str) -> list[str]:
    """Letters as units: ch ph th qu are single consonants; consonantal i and u become 'j' and 'v'."""
    n = len(w)
    out: list[str] = []
    i = 0
    while i < n:
        c = w[i]
        nxt = w[i + 1] if i + 1 < n else ""
        prev = out[-1] if out else ""
        if c in "cpt" and nxt == "h":
            out.append(c + "h"); i += 2; continue
        if c == "q" and nxt == "u":
            out.append("qu"); i += 2; continue
        if c == "i" and nxt in VOWELS and (not out or prev in VOWELS or prev == "j"):
            out.append("j"); i += 1; continue
        if c == "u" and nxt in VOWELS and (not out or (prev in VOWELS and prev not in ("j", "v")) or (prev == "n" and w[i - 1:i + 1] == "nu" and i >= 2 and w[i - 2] == "g")):
            out.append("v"); i += 1; continue
        if c == "u" and prev == "g" and nxt in VOWELS and i >= 2 and w[i - 2] == "n":
            out.append("v"); i += 1; continue
        if c == "u" and prev == "s" and nxt in VOWELS and len(out) == 1 and w.startswith(("suad", "suav", "sues", "suev", "suas")):
            out.append("v"); i += 1; continue
        out.append(c); i += 1
    return out


def syllabify(word: str) -> list[dict]:
    """-> [{"t": text, "v": nucleus, "onset": [...], "coda": [...], "diph": bool, "hiatus": bool}] with letters preserved."""
    raw = word
    w = _clean(raw)
    if not w:
        return []
    L = _letters(w)
    isv = lambda x: x in VOWELS and x not in ("j", "v")
    # nuclei
    nuclei: list[tuple[int, int]] = []             # (start, end exclusive) in L
    i = 0
    while i < len(L):
        if isv(L[i]):
            if i + 1 < len(L) and isv(L[i + 1]) and (L[i] + L[i + 1] in DIPH or (L[i] + L[i + 1] == "eu" and w in ("heu", "ceu", "seu", "neu", "heus", "eheu")) or (L[i] + L[i + 1] == "ui" and w in ("cui", "huic", "hui")) or (L[i] + L[i + 1] == "ei" and w in ("ei", "hei", "dein", "deinde"))):
                if L[i - 1:i] == ["qu"] and L[i:i + 2] == ["u", "i"]:
                    pass
                nuclei.append((i, i + 2)); i += 2; continue
            nuclei.append((i, i + 1)); i += 1; continue
        i += 1
    if not nuclei:
        return [{"t": raw, "v": "", "diph": False, "hiatus": False, "coda": [], "onset": [], "pos_long": False, "mute_liq": False}]
    # split consonants between nuclei
    cuts = [0]
    for a, b in zip(nuclei, nuclei[1:]):
        cons = L[a[1]:b[0]]
        if len(cons) <= 1:
            cut = a[1] if len(cons) == 0 else a[1]
        elif len(cons) >= 2 and cons[-2] in MUTE | {"ch", "ph", "th", "cj"} and cons[-1] in LIQ and cons[-2] not in ("ch", "ph", "th") or (len(cons) >= 2 and cons[-2] in ("ch", "ph", "th", "c", "p", "t", "b", "d", "g") and cons[-1] in LIQ):
            cut = b[0] - 2
        elif "s" == cons[0] and len(cons) >= 2 and cons[1] in ("p", "t", "c", "qu") and len(cons) == 2 and False:
            cut = a[1]
        else:
            cut = b[0] - 1 if len(cons) >= 1 else a[1]
            if cons and cons[-1] in ("x", "z"):
                cut = b[0]
        if len(cons) == 1:
            cut = a[1]                             # V-C-V: the consonant starts the next syllable
        cuts.append(cut)
    cuts.append(len(L))
    # map letters back to the display text: walk the original characters in step with L
    text = _display_chunks(raw, L, cuts)
    sylls = []
    for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
        seg = L[a:b]
        nuc = nuclei[k]
        coda = L[nuc[1]:b]
        onset = L[a:nuc[0]]
        mute_liq = len(coda) >= 2 and False
        sylls.append({"t": text[k], "v": "".join(L[nuc[0]:nuc[1]]), "diph": nuc[1] - nuc[0] == 2, "onset": onset, "coda": coda,
                      "hiatus": k + 1 < len(nuclei) and nuclei[k][1] == nuclei[k + 1][0], "pos_long": False, "mute_liq": False})
    # position: coda of 2+ consonants (x/z count double); mute+liquid across the break is "common"
    for k, s in enumerate(sylls):
        coda = s["coda"]
        nxt_onset = sylls[k + 1]["onset"] if k + 1 < len(sylls) else []
        extra = [c for c in coda if c not in ("h",)]
        weight = sum(2 if c in ("x", "z") else 1 for c in extra)
        if weight >= 2:
            s["pos_long"] = True
        elif weight == 0 and len(nxt_onset) >= 2 and nxt_onset[0] in MUTE | {"ch", "ph", "th"} and nxt_onset[1] in LIQ and k + 1 < len(sylls):
            s["mute_liq"] = True                   # "patris": long or short
    return sylls


def _display_chunks(raw: str, L: list[str], cuts: list[int]) -> list[str]:
    """Split the original spelling at the same letter boundaries (letters may be consumed 2 at a time)."""
    chars = [c for c in raw.replace("æ", "ae").replace("Æ", "Ae").replace("œ", "oe").replace("Œ", "Oe")]
    # keep only letters, but keep macron/accents for display
    units: list[str] = []
    ci = 0
    base = lambda c: "".join(x for x in unicodedata.normalize("NFD", c.lower()) if unicodedata.category(x) != "Mn")
    for u in L:
        need = len(u)
        got = ""
        while len(got.replace("", "")) < need and ci < len(chars):
            ch = chars[ci]; ci += 1
            if not base(ch).isalpha():
                got += ch; continue
            got += ch
            need -= 0
            if len(re.sub(r"[^a-z]", "", base(got))) >= len(u):
                break
        units.append(got)
    rest = "".join(chars[ci:])
    if units:
        units[-1] += rest
    out = []
    for a, b in zip(cuts, cuts[1:]):
        out.append("".join(units[a:b]))
    return out


# ---- priors for syllables the spelling cannot decide
_FINAL_SHORT = ("us", "um", "is", "am", "em", "im", "um", "ut", "it", "et", "at", "ent", "unt", "ant", "ur", "or", "ar", "er", "ne", "que", "ve", "ra", "ta", "da", "ma", "na", "la")
_FINAL_LONG = ("as", "os", "es", "ae", "oe", "au", "ei", "ui", "ii", "i", "u", "o", "e")


def _prior(word: str, is_last: bool, syl: dict) -> str | None:
    """'S' or 'L' guess for a syllable not fixed by spelling; None when truly open."""
    if syl["hiatus"]:
        return "S"                                 # deus, meus, pius: a vowel before a vowel is usually short
    if not is_last:
        return None
    w = _clean(word)
    v = syl["v"]
    for suf in ("ibus", "ubus"):
        if w.endswith(suf):
            return "S"
    if w.endswith(("us", "um", "is", "am", "em", "im", "it", "et", "at", "ent", "unt", "ant", "ur", "or", "ar", "er", "que", "ne", "ve", "ra", "ta")) and not syl["coda"][:0]:
        return "S"
    if w.endswith(("as", "os", "es", "i", "u")):
        return "L"
    if w.endswith(("a", "e", "o")):
        return None
    return None


def _boundary_long(prev_word_end: dict, next_first_onset: list[str]) -> bool:
    return False


def _is_vowel_start(w: str) -> bool:
    c = _clean(w)
    if not c:
        return False
    if c[0] in VOWELS:
        # consonantal i/u at the start of a word ("iam", "uenit") are consonants
        return not _letters(c)[0] in ("j", "v")
    return c[0] == "h" and len(c) > 1 and c[1] in VOWELS and _letters(c[1:])[0] not in ("j", "v")


def prepare(line: str) -> list[dict]:
    """Words -> syllables, with elision and the 'est' contraction applied.  Each syllable carries the constraints."""
    toks = re.findall(r"[^\W\d_]+", line, flags=re.U)
    words = [{"raw": t, "syl": syllabify(t)} for t in toks]
    words = [w for w in words if w["syl"]]
    for k, w in enumerate(words):
        for s in w["syl"]:
            s["elided"] = False
            s["word"] = k
        w["first_onset"] = w["syl"][0]["onset"]
    # elision: final vowel or vowel+m before a word that starts with a vowel or h
    for k in range(len(words) - 1):
        w, nx = words[k], words[k + 1]
        last = w["syl"][-1]
        wc = _clean(w["raw"])
        if wc in ("o", "heu", "ah", "eheu", "oh") or not last["v"]:
            continue
        ends_vowel = not last["coda"] and not last["diph"] or (not last["coda"] and last["diph"])
        ends_vm = last["coda"] == ["m"]
        if (ends_vowel or ends_vm) and _is_vowel_start(nx["raw"]):
            last["elided"] = True
    # prodelision: "est"/"es" after a vowel or -m loses its e
    for k in range(1, len(words)):
        wc = _clean(words[k]["raw"])
        if wc in ("est", "es") and len(words[k]["syl"]) == 1 and not words[k]["syl"][0]["diph"]:
            prev_last = words[k - 1]["syl"][-1]
            pc = _clean(words[k - 1]["raw"])
            if (not prev_last["coda"] or prev_last["coda"] == ["m"]) and not prev_last["elided"]:
                words[k]["syl"][0]["elided"] = True
    flat = []
    for k, w in enumerate(words):
        for j, s in enumerate(w["syl"]):
            s["last_in_word"] = j == len(w["syl"]) - 1
            s["raw_word"] = w["raw"]
            flat.append(s)
    # constraints: sure = 'L' fixed by spelling; else a prior
    live = [s for s in flat if not s["elided"]]
    for idx, s in enumerate(live):
        sure = None
        if s["diph"]:
            sure = "L"
        elif s["pos_long"]:
            sure = "L"
        elif s["last_in_word"] and idx + 1 < len(live):
            nxt = live[idx + 1]
            nxt_on = [c for c in nxt["onset"] if c != "h"]
            weight = sum(2 if c in ("x", "z") else 1 for c in nxt_on) if nxt["last_in_word"] is not None else 0
            c_here = [c for c in s["coda"] if c != "h"]
            if nxt["word"] != s["word"]:
                total = len(c_here) + (sum(2 if c in ("x", "z") else 1 for c in nxt_on))
                if total >= 2 and not (not c_here and len(nxt_on) == 2 and nxt_on[0] in MUTE | {"ch", "ph", "th"} and nxt_on[1] in LIQ):
                    sure = "L"
        s["sure"] = sure
        if not sure:
            s["prior"] = _prior(s["raw_word"], s["last_in_word"], s)
        else:
            s["prior"] = None
        # a long-by-position syllable whose elided neighbour disappears keeps its value; fine
    return flat


# ---- metre patterns
def _hex_patterns() -> list[tuple[str, list[int]]]:
    out = []
    for first4 in itertools.product("DS", repeat=4):
        for f5 in "DS":
            for f6 in ("LL", "LS"):
                feet = list(first4) + [f5]
                out.append(("".join(feet) + "|" + f6, feet))
    return out


def _expand_hex(feet: str, f6: str) -> tuple[list[str], list[int]]:
    seq, bounds = [], []
    for f in feet:
        seq += ["L", "S", "S"] if f == "D" else ["L", "L"]
        bounds.append(len(seq))
    seq += ["L", "L" if f6 == "LL" else "A"]
    return seq, bounds


def _expand_pent(feet2: str, last: str = "A") -> tuple[list[str], list[int]]:
    seq, bounds = [], []
    for f in feet2:
        seq += ["L", "S", "S"] if f == "D" else ["L", "L"]
        bounds.append(len(seq))
    seq += ["L"]
    bounds.append(len(seq))                                    # the long half-foot: 2nd half starts here (diaeresis)
    seq += ["L", "S", "S", "L", "S", "S", "A"]
    bounds += [len(seq) - 4, len(seq)]
    return seq, bounds


HEX = [(f, *_expand_hex(f, l)) for f in ("".join(p) for p in itertools.product("DS", repeat=5)) for l in ("LL", "LS")]
PENT = [(f, *_expand_pent(f)) for f in ("".join(p) for p in itertools.product("DS", repeat=2))]


def _cost(syls: list[dict], seq: list[str]) -> float:
    if len(syls) != len(seq):
        return 1e9
    c = 0.0
    for s, want in zip(syls, seq):
        if want == "A":
            continue
        if s["sure"] == "L" and want == "S":
            c += 100
        elif s["sure"] is None and s["prior"] == "S" and want == "L":
            c += 2.5
        elif s["sure"] is None and s["prior"] == "L" and want == "S":
            c += 2.5
        elif s["sure"] is None and s.get("mute_liq") and want == "L":
            c += 0.4
        elif s["sure"] is None and want == "L":
            c += 0.15                                      # open syllables are more often short than long
    return c


def _word_break_after(syls: list[dict], i: int) -> bool:
    return syls[i]["last_in_word"]


def _fit(syls: list[dict], meter: str) -> dict | None:
    n = len(syls)
    best = None
    if meter == "hexameter":
        for feet, seq, bounds in HEX:
            if len(seq) != n:
                continue
            cost = _cost(syls, seq)
            f3 = bounds[1]                                  # first syllable of foot 3
            cae = None
            if f3 < n and syls[f3]["last_in_word"]:
                cae = f3                                    # penthemimeral: a word ends after the first long of foot 3
            elif seq[f3:f3 + 3] == ["L", "S", "S"] and f3 + 1 < n and syls[f3 + 1]["last_in_word"]:
                cae = f3 + 1                                # trochaic: after the first short
            elif bounds[2] < n and syls[bounds[2]]["last_in_word"]:
                cae = bounds[2]                             # hephthemimeral: after the first long of foot 4
            cost += 0 if cae is not None else 1.2
            if feet[4] == "S":
                cost += 4                                   # a spondee in the fifth foot is rare
            cost += 0.05 * feet[:4].count("S")
            if best is None or cost < best["cost"]:
                best = {"cost": cost, "seq": seq, "bounds": bounds, "feet": feet, "caesura": cae}
        return best
    for feet, seq, bounds in PENT:
        if len(seq) != n:
            continue
        cost = _cost(syls, seq)
        mid = bounds[2]                                      # after the long half-foot there must be a word end
        if mid - 1 < n and not syls[mid - 1]["last_in_word"]:
            cost += 6
        cost += 0.05 * feet.count("S")
        if best is None or cost < best["cost"]:
            best = {"cost": cost, "seq": seq, "bounds": bounds, "feet": feet, "caesura": mid}
    return best


def scan_line(line: str, meter: str = "auto") -> dict:
    """-> {"meter", "ok", "syllables": [{"t","q","elided","word_end"}], "feet": [[start,end],...], "caesura": idx|None,
    "pattern": str, "sure": bool, "note": str}"""
    flat = prepare(line)
    live = [s for s in flat if not s["elided"]]
    res = {"meter": None, "ok": False, "syllables": [], "feet": [], "caesura": None, "pattern": "", "note": "", "line": line.strip()}
    if not live:
        res["note"] = "No Latin words found."
        return res
    tries = ["hexameter", "pentameter"] if meter == "auto" else [meter]
    fits = [(m, _fit(live, m)) for m in tries]
    fits = [(m, f) for m, f in fits if f]
    out_syls = []
    if not fits:
        res["note"] = f"{len(live)} syllables: that does not fit " + ("a hexameter (12 to 17) or pentameter (12 to 14)." if meter == "auto" else f"a {meter}.")
        res["meter"] = meter if meter != "auto" else None
        for s in flat:
            out_syls.append({"t": s["t"], "q": "L" if s.get("sure") == "L" else "?", "elided": s["elided"], "word_end": s["last_in_word"]})
        res["syllables"] = out_syls
        return res
    m, f = min(fits, key=lambda t: t[1]["cost"])
    k = 0
    for s in flat:
        if s["elided"]:
            out_syls.append({"t": s["t"], "q": "", "elided": True, "word_end": s["last_in_word"]})
            continue
        want = f["seq"][k]
        q = "L" if want == "L" else "S" if want == "S" else ("L" if s.get("sure") == "L" else "x")
        out_syls.append({"t": s["t"], "q": q, "elided": False, "word_end": s["last_in_word"], "forced": s.get("sure") == "L"})
        k += 1
    # feet boundaries over the full (with elided) list
    idx_map = [i for i, s in enumerate(out_syls) if not s["elided"]]
    feet, prev = [], 0
    for b in f["bounds"]:
        if b <= prev:
            continue
        feet.append([idx_map[prev], idx_map[min(b, len(idx_map)) - 1] + 1])
        prev = b
    if prev < len(idx_map):
        feet.append([idx_map[prev], len(out_syls)])
    sym = {"L": "–", "S": "∪", "x": "×", "?": "?"}
    pat = " ".join("".join(sym[out_syls[i]["q"]] for i in range(a, b) if not out_syls[i]["elided"]) for a, b in feet)
    res.update(meter=m, ok=f["cost"] < 100, syllables=out_syls, feet=feet, pattern=pat,
               caesura=idx_map[f["caesura"]] if f.get("caesura") is not None and f["caesura"] < len(idx_map) else None,
               cost=round(f["cost"], 2), note="" if f["cost"] < 100 else "A syllable that has to be long was forced short: check the line for a typo or an unusual word.")
    res["sure"] = f["cost"] < 1.0
    return res


def scan_text(text: str, meter: str = "auto", start_odd: bool = True) -> list[dict]:
    """Scan several lines. meter: auto | hexameter | pentameter | elegiac (alternating, first line a hexameter)."""
    lines = [l for l in re.split(r"\n+", text.strip()) if re.search(r"[A-Za-z]", l)]
    out = []
    for i, l in enumerate(lines):
        if meter == "elegiac":
            mm = "hexameter" if (i % 2 == 0) == start_odd else "pentameter"
        else:
            mm = meter
        out.append(scan_line(l, mm))
    return out
