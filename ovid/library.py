"""The library: things Ovid can look up while he talks, without retraining.

A library is a pile of short *entries*.  Each has a title, a text and (for poems) a citation:

  poem_lat / poem_eng / poem_pair   passages of Ovid's own Latin and the English translations, with citations
  myth                              Smith's Dictionary of Mythology, for names that occur in Ovid
  stat                              numbers computed from the corpus itself (lines per work, share written in exile ...)
  note / fact / opinion / essay     YOUR writing: data/library/*.txt  (see data/library/README.md)

When you ask Ovid something, the question is searched against the library (BM25, pure Python).  If an entry matches
well, its text is placed in front of the question as a *note* (<|myth|> note <|user|> question <|ovid|>) and the chat
model, which was fine-tuned to copy from notes, answers from it.  Adding or editing library files needs NO training.

    python -m ovid library build          # (re)build data/processed/library.jsonl from the corpus + your files
    python -m ovid library search "storm at sea"
    python -m ovid library stats
    python -m ovid library eval --preset medium    # does the library help?  (held-out entries, library on vs off)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

from . import corpus as C
from .paths import DATA, PROCESSED

LIBRARY_DIR = DATA / "library"
INDEX_FILE = PROCESSED / "library.jsonl"
HOLDOUT_FILE = PROCESSED / "library_holdout.json"

BUILTIN_KINDS = ("poem_lat", "poem_eng", "poem_pair", "myth", "stat")      # made by the program; every other kind is yours


def clean_kind(k: str | None) -> str:
    """Any kind you like in a note file (meta, helper, latin, geo, history ...): lowercase letters, digits, - and _."""
    k = re.sub(r"[^a-z0-9_-]+", "-", (k or "").strip().lower()).strip("-_")[:24]
    return k if k and k not in BUILTIN_KINDS else "note"


def pretty_name(stem: str) -> str:
    """childhood -> Childhood, my_notes -> My Notes."""
    return re.sub(r"[_\-]+", " ", stem).strip().title() or "Notes"


AUTOBIOGRAPHY = re.compile(r"^\s*(?:tristia|epistulae ex ponto|ex ponto)\b", re.I)     # the poems where Ovid speaks about himself
_LIFE = re.compile(r"\b(?:father|fathers|mother|brother|wife|wives|daughter|family|parents?|childhood|boyhood|youth|born|birth|"
                   r"school|schooling|education|career|marriage|married|divorce|exile|exiled|banish\w*|relegat\w*|friends?|"
                   r"patron|health|death|died|life|lifetime|disapprov\w*|regrets?|memoir|personal|upbringing|early years)\b", re.I)
_YOU = re.compile(r"\b(?:you|your|yours|yourself|ovid's|my)\b", re.I)
_STORY_WORK = re.compile(r"\b(?:metamorphoses|amores|ars amatoria|art of love|fasti|heroides|remedia|medicamina|daphne|narcissus|"
                         r"pyramus|orpheus|echo|arachne)\b", re.I)


def personal(query: str) -> bool:
    """Is this a question about Ovid's own life (his father, his exile ...) rather than about a story or a subject?  Then a
    passage from a story poem is not evidence: Daphne's father is not Ovid's father."""
    return bool(_YOU.search(query) and _LIFE.search(query) and not _STORY_WORK.search(query))


_WANTS_TEXT = re.compile(r"\b(?:quot\w+|passages?|lines?|verses?|stanzas?|excerpts?|recite|read (?:me|us|out|it|that)|show me|translat\w*|"
                         r"in (?:latin|english)|latin|couplets?|text of|\d+\.\d+|book\s+\d+|what does (?:it|that|this) say|what is that)\b", re.I)


def about_work(query: str, lib: "Library | None" = None) -> bool:
    """A question about a WORK as a whole ("Was your Amores successful?", "what came after the Amores?"), not a request for its
    words.  Hundreds of passages are titled "Amores 1.2" and would bury the notes that actually answer it, so for these
    questions poem passages are not retrieved at all (ask for a quote or a passage and they come back)."""
    if "nopoemsmarker" in query:                              # set by ask.retrieval_query for a follow-up about a work
        return True
    if _WANTS_TEXT.search(query) or personal(query) or len(query.split()) > 10:
        return False
    if lib is not None:                                       # naming a figure of a story ("... the story of Daphne") is a story question
        if lib._myth_titles is None:
            lib._myth_titles = {e.title.lower() for e in lib.entries if e.kind == "myth" and e.title}
        if any(w in lib._myth_titles for w in re.findall(r"[a-z]+", query.lower()) if len(w) > 3):
            return False
    return any(re.search(pat, query, re.I) for pat, _ in WORK_ALIASES)


def off_topic(e: "Entry", question: str) -> bool:
    """For a question about Ovid's own life, a dictionary entry about some other figure (Sappho, Assaracus ...) is noise unless
    the question names it."""
    return e.kind == "myth" and personal(question) and (e.title or "").lower() not in question.lower()


def story_poem(e: "Entry") -> bool:
    """A passage from a poem whose speakers are characters (Metamorphoses, Amores, Ars Amatoria ...), not Ovid about himself."""
    return e.kind.startswith("poem") and not AUTOBIOGRAPHY.match(e.cite or e.title or "")


# Ways people name the works, appended (never replacing) to a question so the real title is searched too.
WORK_ALIASES = [
    (r"\btrist(?:ia|ea|ya|a|ica)\b|\bsorrows\b|\bsad things\b|\bsong of sorrow\b", "Tristia"),
    (r"\bex\s+ponto\b|\bletters? from (?:the )?(?:black sea|pontus|tomis)\b|\bepistles? from (?:the )?pontus\b|\bpontic\b|\bepistulae\b", "Epistulae ex Ponto"),
    (r"\bmetamorph\w*|\bthe transformations\b|\bthe changes\b", "Metamorphoses"),
    (r"\bars\s+amat\w*|\bart of love\b|\bart of loving\b|\blove(?:r'?s)? handbook\b", "Ars Amatoria"),
    (r"\bamores\b|\bthe loves\b|\bcorinna\b", "Amores"),
    (r"\bheroides\b|\bheroines\b|\bheroic epistles\b|\blove letters of\b", "Heroides"),
    (r"\bfasti\b|\broman (?:calendar|festivals)\b|\bfestival calendar\b", "Fasti"),
    (r"\bremedia\b|\bremedies for love\b|\bcure for love\b|\bcures? for love\b", "Remedia Amoris"),
    (r"\bmedicamina\b|\bcosmetics\b|\bface cream\b", "Medicamina Faciei Femineae"),
    (r"\bibis\b", "Ibis"),
]
_WORK_NAMES = "Metamorphoses|Amores|Heroides|Fasti|Tristia|Epistulae ex Ponto|Ex Ponto|Ars Amatoria|Remedia Amoris|Ibis|Medicamina Faciei Femineae"
_CITE = re.compile(rf"\b({_WORK_NAMES})\s*(?:,|book|bk\.?|liber|\b)?\s*(\d+)(?:\s*[.:,]\s*(\d+))?", re.I)
_CITE_BOOK_OF = re.compile(rf"\bbook\s+(\d+)\s+of\s+(?:the\s+)?({_WORK_NAMES})\b", re.I)


# Words people use for the same thing as the library's words (a note called "Relegatio, not exilium" answers "why were you banished").
SYNONYMS = [
    (r"\bbanish\w*|\bexpel\w*|\bdriven out\b|\bsent away\b|\bkicked out\b|\bcast out\b|\bdeport\w*", "exile relegated relegatio"),
    (r"\bdied\b|\bdeath\b|\bdie\b|\bburied\b", "died death"),
    (r"\bwhy (?:did|were|was) (?:you|augustus|the emperor)", "reason cause crime poem mistake"),
    (r"\bmake after\b|\bmade after\b|\bafter it\b|\bcame after\b|\bcomes after\b|\bwrite after\b|\bwrote after\b|\bnext\b|\bfollow(?:ed|ing)? (?:it|that|up)\b|\bafter the\b", "followed"),
]


def add_work_names(query: str) -> str:
    """'what does Trista say about Tomis' -> '... Tristia': the real title is searched as well as what was typed."""
    for pat, extra_words in SYNONYMS:
        if re.search(pat, query, re.I):
            query = f"{query} {extra_words}"
    extra = []
    for pat, name in WORK_ALIASES:
        if re.search(pat, query, re.I) and name.lower() not in query.lower():
            extra.append(name)
    return f"{query} {' '.join(extra)}" if extra else query


_EN = []


def english():
    """pyspellchecker's English dictionary, or None when it is not installed (loaded once)."""
    if not _EN:
        try:
            from spellchecker import SpellChecker
            _EN.append(SpellChecker())
        except Exception:
            _EN.append(None)
    return _EN[0]


# Where Ovid talks about his own life, by topic.  Used only for questions about his life: these are POINTERS to passages that are
# already in the library (found by title, like a citation), not library content; a library without them just ignores the hint.
LIFE_SEEDS = [
    (r"\b(?:father|mother|brother|family|parents?|childhood|boyhood|youth|born|birth|sulmo|school\w*|education|career|upbringing|"
     r"marriages?|married|wives|divorce\w*|biograph\w*|autobiograph\w*|life story|your life|yourself|disapprov\w*|rhetoric|public life|"
     r"poetry|poems?|verse|homer)\b", ["Tristia 4.10"]),
    (r"\b(?:exile\w*|banish\w*|relegat\w*|augustus|emperor|crime|mistake|error|carmen|punish\w*|why were you|leav\w+ rome|last night|farewell|departure)\b",
     ["Tristia 2", "Tristia 1.3"]),
    (r"\b(?:tomis|black sea|cold|winter|barbarian\w*|getae|scythian\w*|danube|pontus|lonel\w+|homesick\w*|longing|friends?|letters?)\b",
     ["Tristia 3.10", "Tristia 5.7", "Tristia 5.10"]),
    (r"\b(?:wife|husband|marriage|death|die|died|epitaph|tomb|grave)\b", ["Tristia 3.3", "Tristia 1.6", "Tristia 4.3"]),
]


_KINREL = re.compile(r"^(?:father|mother|brother|sister|wife|husband|son|daughter|parent|famil|marri|wive|spous)")


def life_seeds(query: str) -> list[str]:
    out: list[str] = []
    for pat, cites in LIFE_SEEDS:
        if re.search(pat, query, re.I):
            out += [c for c in cites if c not in out]
    return out


def alias_words(query: str) -> set[str]:
    """The words of a question that a work-name alias already explains ('Trista' -> Tristia): no need to guess them again."""
    out = set()
    for pat, _ in WORK_ALIASES:
        out |= {m.group().lower() for m in re.finditer(pat, query, re.I)}
    return {w for x in out for w in re.findall(r"[a-z]+", x)}


def citations(query: str) -> list[tuple[str, str, str]]:
    """[(work, book, poem)] named in a question: 'Tristia 4.10', 'Metamorphoses 15', 'book 8 of the Metamorphoses'."""
    q = add_work_names(query)
    out = []
    for m in _CITE.finditer(q):
        w = m.group(1).title().replace("Ex Ponto", "Epistulae ex Ponto").replace("Epistulae Ex Ponto", "Epistulae ex Ponto")
        out.append((w, m.group(2), m.group(3) or ""))
    for m in _CITE_BOOK_OF.finditer(q):
        out.append((m.group(2).title(), m.group(1), ""))
    return list(dict.fromkeys(out))


def _dist1(a: str, b: str) -> bool:
    """One insertion, deletion, substitution or swap apart?"""
    if a == b:
        return False
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    if abs(len(a) - len(b)) != 1:
        return False
    sh, lo = (a, b) if len(a) < len(b) else (b, a)
    return any(lo[:i] + lo[i + 1:] == sh for i in range(len(lo)))


@dataclass
class Entry:
    id: str
    kind: str
    title: str                      # shown as the first line of the note; searched with extra weight
    text: str = ""                  # English (or the note's text); for poem_lat the Latin
    cite: str = ""                  # "Tristia 1.1, lines 1-4"
    source: str = ""
    lat: str = ""                   # poems: Latin ...
    eng: str = ""                   # ... and/or English
    tags: list[str] = field(default_factory=list)
    q: list[str] = field(default_factory=list)       # optional example questions you expect (used for training/eval)
    gloss: str = ""                 # English glosses of the Latin words (retrieval only, never shown)
    group: str = ""                 # for your notes: the file they came from, as shown in the library ("Childhood")

    @property
    def body(self) -> str:
        if self.kind == "poem_pair":
            return f"Latin:\n{self.lat}\nEnglish:\n{self.eng}"
        if self.kind == "poem_lat":
            return self.lat
        if self.kind == "poem_eng":
            return self.eng
        return self.text

    @property
    def head(self) -> str:
        return self.cite or self.title

    def note(self) -> str:
        """Exactly the text that goes in front of the question (and into training, so the format must not drift)."""
        return f"{self.head}\n{self.body}"

    def provenance(self) -> str:
        """One line saying what kind of thing this note is and who is speaking in it (used by deep think, which reads the
        notes with the plain base model, so the extra line costs nothing and needs no retraining)."""
        if self.kind.startswith("poem"):
            if AUTOBIOGRAPHY.match(self.cite or self.title or ""):
                return "A poem in which Ovid speaks about his own life; the 'I' is Ovid."
            return ("A passage from a poem that tells a story. Everything said in it is said by a character in that story, "
                    "never by Ovid or his real family, and it is not evidence about Ovid's own life.")
        if self.kind == "myth":
            return "A reference-dictionary entry about a figure of myth."
        if self.kind == "stat":
            return "A count taken from the texts."
        return "A note written by the person who keeps this library."

    def labeled(self) -> str:
        return f"{self.head}\n[What this is: {self.provenance()}]\n{self.body}"


# ------------------------------------------------------------------------------------------
# text -> terms
# ------------------------------------------------------------------------------------------
_WORD = re.compile(r"[a-zà-ÿ]+(?:'[a-z]+)?")
_STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being am do does did
doing have has had having it its this that these those he she they them his her their we us our you your i me my mine
what which who whom whose when where why how not no yes so than then there here out up down over under again further
too very can could would should will shall may might must just also into onto about against between through during
before after above below own same such only more most other some any each both few all one two""".split())
# words that describe the *request*, not the topic
_ASK = set("""tell show quote recite give lines line passage passages poem poems verse verses write wrote written say said
says mention mentions mentioned talk speak spoke find find me please ovid think thought know knew opinion view
describe explain describing story stories lyric favorite favourite example examples text work works""".split())


def stem(w: str) -> str:
    """A tiny stemmer: exile / exiled / exiles / exiling all become 'exil'."""
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 6 and w.endswith("ful"):
        w = w[:-3]                                # successful -> success
    if len(w) > 6 and w.endswith("ion"):
        w = w[:-3]
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def latinize(w: str) -> str:
    return w.replace("j", "i").replace("v", "u")


def terms(text: str, query: bool = False) -> list[str]:
    out = []
    for w in _WORD.findall(text.lower().replace("’", "'")):
        w = w.split("'")[0] if w.endswith(("'s", "'d")) else w
        if len(w) < 2 or w in _STOP or (query and w in _ASK):
            continue
        out.append(stem(w))
    return out


# ------------------------------------------------------------------------------------------
# BM25 over a few weighted fields
# ------------------------------------------------------------------------------------------
@dataclass
class Hit:
    entry: Entry
    score: float
    coverage: float             # share of the query's informative weight that this entry matches
    matched: list[str]
    specific: float             # idf of the best matching term (high = a rare, telling word)
    title_hits: int = 0         # how many query terms appear in the entry's title / tags
    work_ok: bool = False       # a note titled with the very work the question is about

    def ok(self, min_cov: float = 0.5, min_specific: float = 4.0, min_score: float = 4.0) -> bool:
        """Is this hit good enough to show the model?  Poems need two different telling words to match (one shared
        word in four lines is usually chance); titled entries (notes, stats, myths) also count a title match."""
        if self.work_ok and self.score >= min_score:
            return True
        if self.score < min_score or self.coverage < min_cov:
            return False
        if self.entry.kind.startswith("poem"):
            return len({latinize(t) for t in self.matched}) >= 2 and self.coverage >= 0.6 and self.specific >= min_specific
        return self.specific >= min_specific or self.title_hits >= 1


FIELD_W = {"title": 2.0, "text": 1.0, "gloss": 0.45}


class Library:
    def __init__(self, entries: list[Entry]):
        self.entries = entries
        self.by_id = {e.id: e for e in entries}
        self._persona = None
        self._myth_titles = None
        self.k1, self.b = 1.4, 0.75
        self.post: dict[str, dict[str, dict[int, int]]] = {f: defaultdict(dict) for f in FIELD_W}
        self.len: dict[str, list[int]] = {f: [] for f in FIELD_W}
        for i, e in enumerate(entries):
            fields = {
                "title": terms(f"{e.title} {e.cite} {' '.join(e.tags)}"),
                "text": terms(e.body + ("" if e.kind.startswith("poem") else " " + " ".join(e.q))) + [latinize(t) for t in terms(e.body) if latinize(t) != t],
                "gloss": terms(e.gloss),
            }
            for f, toks in fields.items():
                self.len[f].append(len(toks))
                for t, n in Counter(toks).items():
                    self.post[f][t][i] = n
        self.N = len(entries)
        self.avg = {f: (sum(v) / max(1, len(v))) or 1.0 for f, v in self.len.items()}
        self.df: dict[str, int] = {}
        for f in self.post:
            for t, d in self.post[f].items():
                self.df[t] = max(self.df.get(t, 0), len(d))

    def _deletes(self) -> dict[str, list[str]]:
        """A typo index: every term (4+ letters) filed under itself and under each way of deleting one letter."""
        if getattr(self, "_del", None) is None:
            d: dict[str, list[str]] = defaultdict(list)
            for t in self.df:
                if len(t) >= 4:
                    for v in {t} | {t[:i] + t[i + 1:] for i in range(len(t))}:
                        d[v].append(t)
            self._del = d
        return self._del

    def fuzzy(self, t: str) -> str | None:
        """For a (stemmed) term the library has never seen: the library term one typo away, if there is a clear one."""
        if len(t) < 4 or t in self.df:
            return None
        idx = self._deletes()
        cands = {c for v in {t} | {t[:i] + t[i + 1:] for i in range(len(t))} for c in idx.get(v, ())}
        ok = [c for c in cands if _dist1(t, c)]
        if not ok:
            return None
        return max(ok, key=lambda c: (c[0] == t[0], len(c) == len(t), self.df.get(c, 0)))      # a typo is most likely a common word

    def correct_query(self, query: str) -> tuple[str, list[tuple[str, str]]]:
        """(query with the real work names added and typos in names/terms fixed, [(typed, fixed), ...]) for showing the user."""
        q = add_work_names(query)
        fixes = []
        explained = alias_words(query)
        for w in dict.fromkeys(re.findall(r"[A-Za-z]{5,}", q)):
            t = stem(w.lower())
            if t in self.df or t in _STOP or w.lower() in _ASK or w.lower() in explained:
                continue
            en = english()
            if en is not None and w.lower() in en:                 # a real English word the library just does not use
                continue
            f = self.fuzzy(t)
            if f:
                fixes.append((w, f))
                q += f" {f}"
        return q, fixes

    def by_cite(self, query: str, k: int = 3, exclude: set[str] | None = None, context: str = "") -> list[Hit]:
        """Poem passages for a named citation ('Tristia 4.10', 'Metamorphoses 15'), best first.  A named poem is looked up
        directly: a number is not a word the text search can match."""
        out: list[Hit] = []
        for work, book, poem in citations(query):
            pat = re.compile(rf"^{re.escape(work)}\s+{book}\.{poem}(?!\d)" if poem else rf"^{re.escape(work)}\s+{book}(?!\d)", re.I)
            found = [e for e in self.entries if e.kind.startswith("poem") and pat.match(e.title or "") and not (exclude and e.id in exclude)]
            want = {t for t in terms(f"{query} {context}", query=True) if t in self.df} - {stem(w) for w in work.lower().split()}
            span = re.search(r"lines?\s+(\d+)\s*[-\u2013]\s*(\d+)", query, re.I)             # "Tristia 3.3, lines 37-40": those very lines
            if span:
                lo, hi = int(span.group(1)), int(span.group(2))
                exact = [e for e in found if (m2 := re.search(r"lines?\s+(\d+)\s*[-\u2013]\s*(\d+)", e.cite or "")) and int(m2.group(1)) <= hi and int(m2.group(2)) >= lo]
                found = exact or found
            def rank(ie):
                i, e = ie
                have = set(terms(e.body)) | set(terms(e.gloss))
                return (-sum(self.idf(t) * (4.0 if _KINREL.search(t) else 1.0) for t in want if t in have), e.kind != "poem_pair", e.kind != "poem_eng", i)
            found = [e for _, e in sorted(((i, e) for i, e in enumerate(found)), key=rank)]       # the passages that fit the question first
            for e in found[:max(1, k)]:
                out.append(Hit(e, 50.0, 1.0, [work.lower(), book], 5.0, 1))
        seen, uniq = set(), []
        for h in out:
            if h.entry.id not in seen:
                seen.add(h.entry.id)
                uniq.append(h)
        return uniq[:max(1, k)] if uniq else []

    def read(self, query: str, k: int = 2, exclude: set[str] | None = None, about_him: bool = False, context: str = "") -> list[Hit]:
        """What the library has for one look-up the model asked for mid-thought: named citations first, then the best text
        matches that really match (one per title).  Looser than the first look, because the model asked for this."""
        have = set(exclude or ())
        out = self.by_cite(query, k=k, exclude=have, context=context)
        have |= {h.entry.id for h in out}
        seen = {(h.entry.head or "").lower() for h in out}
        for h in self.search(query, k=10, exclude=have):
            key = (h.entry.head or h.entry.id).lower()
            if key in seen or not (h.ok() or (h.coverage >= 0.5 and h.score >= 3.0 and (h.title_hits or h.specific >= 3.0))):
                continue
            if about_him and story_poem(h.entry):                  # the question is about his own life: a story is no evidence
                continue
            seen.add(key)
            out.append(h)
            if len(out) >= k:
                break
        return out[:k]

    def vocabulary(self) -> set[str]:
        """Every word (lowercase, unstemmed) the library contains: names, Latin, rare terms.  Used by the profreader and for
        fixing typos in a question."""
        if getattr(self, "_vocab", None) is None:
            v: set[str] = set()
            for e in self.entries:
                v.update(re.findall(r"[a-zà-ÿ]+(?:'[a-z]+)?", f"{e.title} {e.cite} {e.body}".lower()))
            self._vocab = v
        return self._vocab

    def idf(self, t: str) -> float:
        n = self.df.get(t, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 3, exclude: set[str] | None = None) -> list[Hit]:
        cite_hits = self.by_cite(query, k=k, exclude=exclude)
        no_poems = about_work(query, self)                              # asked about the work, not for its words
        query, _ = self.correct_query(query)                      # real work names added; typos in names fixed
        qt = [t for t in dict.fromkeys(terms(query, query=True))]
        qt += [latinize(t) for t in qt if latinize(t) != t]
        qt = [t for t in dict.fromkeys(qt) if t in self.df]
        if not qt:
            return cite_hits[:k]
        scores: dict[int, float] = defaultdict(float)
        matched: dict[int, set[str]] = defaultdict(set)
        for t in qt:
            idf = self.idf(t)
            for f, w in FIELD_W.items():
                for i, n in self.post[f].get(t, {}).items():
                    dl = self.len[f][i]
                    tf = n * (self.k1 + 1) / (n + self.k1 * (1 - self.b + self.b * dl / self.avg[f]))
                    scores[i] += w * idf * tf
                    matched[i].add(t)
        total = sum(self.idf(t) for t in qt) or 1.0
        ranked = sorted(scores, key=scores.get, reverse=True)
        out = []
        about_him = personal(query)
        for i in ranked:
            if exclude and self.entries[i].id in exclude:
                continue
            if about_him and story_poem(self.entries[i]):          # "your father" must not find Daphne's father
                continue
            if no_poems and self.entries[i].kind.startswith("poem"):
                continue
            m = sorted(matched[i], key=lambda t: -self.idf(t))
            th = sum(1 for t in m if i in self.post["title"].get(t, {}))
            h = Hit(self.entries[i], scores[i], sum(self.idf(t) for t in m) / total, m, self.idf(m[0]), th)
            if no_poems and th and self.entries[i].kind in ("fact", "opinion", "note", "doc") and any(re.search(pat, self.entries[i].title or "", re.I) for pat, _ in WORK_ALIASES):
                h.work_ok = True                                   # "Was your Amores successful?" -> the note called "Amores"
            out.append(h)
            if len(out) >= k:
                break
        if about_him:                                              # his own life: the poems where he speaks about it come after any strong match
            good = [h for h in out if h.ok()]
            seeds = []
            for c in life_seeds(query):
                seeds += [Hit(h.entry, 12.0 - 0.5 * i, 1.0, h.matched, 5.0, 1) for i, h in enumerate(self.by_cite(c, k=3, exclude=exclude, context=query))]
            have = {h.entry.id for h in good}
            merged = sorted(good + [h for h in seeds if h.entry.id not in have], key=lambda h: -h.score)
            out = (merged + [h for h in out if not h.ok()])[:k * 2 if k > 1 else 1]
        if cite_hits:
            ids = {h.entry.id for h in cite_hits}
            out = (cite_hits + [h for h in out if h.entry.id not in ids])[:k]
        return out[:k]

    def persona_like(self, query: str) -> bool:
        """Is this (nearly) one of the questions the hand-written persona already answers?"""
        if self._persona is None:
            from . import convo as V
            qs = [q for d in V.load_persona() for q in d["q"]]
            qs += [q for th in json.loads((V.HANDWRITTEN / "threads.json").read_text(encoding="utf8"))["threads"]
                   for t in th["turns"] for q in t["q"]]
            self._persona = [set(re.findall(r"[a-z']+", q.lower())) for q in qs]
        w = set(re.findall(r"[a-z']+", query.lower()))
        return bool(w) and any(len(w & p) / len(w | p) >= 0.8 for p in self._persona)

    def retrieve_many(self, query: str, k: int = 3, exclude: set[str] | None = None, veto: bool = True, ratio: float = 0.45) -> list[Hit]:
        """Up to k entries worth showing the model: the best one (same rules as `retrieve`), then any runners-up that also
        pass `ok()` and score at least `ratio` of the best.  The model is trained on exactly this mix, so a weaker second
        note next to the right one is normal and it learns to pick the one that answers."""
        top = self.retrieve(query, exclude=exclude, veto=veto)
        if top is None:
            return []
        out = [top]
        for h in self.search(query, k=max(k * 3, 6), exclude=exclude):
            if len(out) >= k:
                break
            if h.entry.id != top.entry.id and h.ok() and not off_topic(h.entry, query) and h.score >= ratio * top.score and not (veto and h.entry.kind in ("stat", "myth") and self.persona_like(query)):
                out.append(h)
        return out

    def subjects(self, query: str, n: int = 6, exclude: set[str] | None = None) -> list[Hit]:
        """The subjects that might be relevant to a question, best first: a looser net than `retrieve_many`, because these
        are only shown to the model as a list of titles so it can decide what to read.  One entry per title."""
        hits = self.search(query, k=n * 3, exclude=exclude)
        if not hits:
            return []
        top = hits[0].score
        out: list[Hit] = []
        seen: set[str] = set()
        for h in hits:
            key = (h.entry.head or h.entry.id).lower()
            if key in seen or h.score < 2.0 or h.coverage < 0.2 or h.score < 0.2 * top:
                continue
            seen.add(key)
            out.append(h)
            if len(out) >= n:
                break
        return out

    def related(self, hits: list, n: int = 4, exclude: set[str] | None = None, question: str = "") -> list[Hit]:
        """Other entries about the same things as `hits`: the same title in another source (a myth dictionary AND your own
        notes), and entries about the names the notes bring up (Priam, Andromache ...).  Used by deep think so a long answer
        has real material to stand on.  Never repeats an entry already in `hits`; at most two poems; no stat entries."""
        have = {h.entry.id for h in hits} | set(exclude or ())
        about_him = personal(question)
        asked = set(terms(question, query=True))
        queries: list[tuple[str, float]] = []
        for h in hits[:2]:
            if h.entry.title:
                queries.append((h.entry.title, 1.0))
        names: Counter = Counter()
        for h in hits[:3]:
            for w in re.findall(r"\b[A-Z][a-z]{3,}\b", h.entry.body):
                if w.lower() not in asked and w not in (h.entry.title or ""):
                    names[w] += 1
        queries += [(w, 0.5) for w, _ in names.most_common(6)]
        scored: dict[str, tuple[float, Hit]] = {}
        for q, wt in queries:
            for r in self.search(q, k=6, exclude=have):
                if r.entry.kind == "stat" or off_topic(r.entry, question) or (about_him and story_poem(r.entry)) or r.coverage < 0.5 or (wt < 1 and not (r.title_hits or r.entry.kind.startswith("poem"))):
                    continue
                sc = wt * r.score
                if r.entry.id not in scored or scored[r.entry.id][0] < sc:
                    scored[r.entry.id] = (sc, r)
        out, poems = [], 0
        for _, r in sorted(scored.values(), key=lambda x: -x[0]):
            if r.entry.kind.startswith("poem"):
                if poems >= 2:
                    continue
                poems += 1
            out.append(r)
            if len(out) >= n:
                break
        return out

    def retrieve(self, query: str, exclude: set[str] | None = None, veto: bool = True) -> Hit | None:
        """The best hit, only if it is good enough to be worth showing to the model.  Hits from poems, myths and stats
        are vetoed when the question is one the persona already answers well; your own notes are never vetoed."""
        hits = self.search(query, k=1, exclude=exclude)
        if not hits:
            return None
        if not hits[0].ok():
            return None
        if veto and hits[0].entry.kind in ("stat", "myth") + tuple(k for k in ("poem_lat", "poem_eng", "poem_pair")) \
                and self.persona_like(query):
            return None
        return hits[0]


NOTE_SEP = "\n\n---\n\n"


def join_notes(hits, labeled: bool = False) -> str | None:
    """The text that goes in front of the question: one note, or several separated by a rule (see qwen_data.user_content).
    `labeled` adds a line saying what each note is and who speaks in it; only for readers that were not trained on the
    plain format (deep think uses the base model)."""
    def one(h):
        e = h.entry if hasattr(h, "entry") else (h if isinstance(h, Entry) else None)
        return (e.labeled() if labeled else e.note()) if e else str(h)
    notes = [one(h) for h in hits]
    return NOTE_SEP.join(notes) if notes else None


# ------------------------------------------------------------------------------------------
# building the library
# ------------------------------------------------------------------------------------------
# Irregular Latin family words the dictionary-stem gloss misses (pater, patris ... -> father), so an English question about a
# father, mother, brother or wife can find the Latin line.  Added when the library loads, so no rebuild is needed.
_KIN = [(r"pater|patr(?:is|i|em|e|es|um|ibus)|genitor\w*", "father parent"), (r"mater|matr(?:is|i|em|e|es|um|ibus)|genetrix", "mother parent"),
        (r"frater|fratr(?:is|i|em|e|es|um|ibus)", "brother sibling"), (r"soror\w*", "sister sibling"),
        (r"uxor\w*|coniu(?:x|g)\w*|coniunx", "wife husband spouse marriage"), (r"fili(?:us|i|o|um|orum|is)|nat(?:us|i|o|um)", "son child"),
        (r"fili(?:a|ae|am|arum|abus)|nata\w*", "daughter child"), (r"av(?:us|i|o|um)", "grandfather")]
_KIN_RE = [(re.compile(rf"^(?:{p})$"), g) for p, g in _KIN]


def kin_gloss(latin: str) -> str:
    out = []
    for w in re.findall(r"[a-z]+", latinize((latin or "").lower())):
        for rx, g in _KIN_RE:
            if rx.match(w):
                out.append(g)
                break
    return " ".join(dict.fromkeys(out))


def _glosser():
    """A rough Latin -> English gloss, from Whitaker's stems: lets an English question find a Latin passage."""
    stems: dict[str, str] = {}
    for e in C.load_whitaker():
        if e["freq"] not in ("A", "B", "C", "D"):
            continue
        words = [w for w in terms(e["meaning"].split(";")[0].replace("/", " "))][:3]
        if not words:
            continue
        for s in e["stems"].split(" / "):
            s = latinize(s.lower())
            if len(s) >= 3 and s not in stems:
                stems[s] = " ".join(words)

    def gloss(latin: str) -> str:
        out = []
        for w in re.findall(r"[a-z]+", latinize(latin.lower())):
            for n in range(len(w), 2, -1):
                g = stems.get(w[:n])
                if g:
                    out.append(g)
                    break
        return " ".join(out)
    return gloss


def poem_entries(ovid, gloss, lat_lines: int = 4, eng_lines: int = 6, max_chars: int = 420) -> list[Entry]:
    out: list[Entry] = []
    for work, d in ovid.items():
        for kind, key, step in (("poem_lat", "lat", lat_lines), ("poem_eng", "eng", eng_lines),
                                ("poem_eng", "eng_b", eng_lines)):
            for u in d.get(key, []):
                if work == "Heroides" and key != "lat":                # prose cards; no line numbers to cite
                    continue
                for i in range(0, len(u.lines), step):
                    part = u.lines[i:i + step]
                    if len(part) < 2 or len(" ".join(part)) < 40:
                        continue
                    text = "\n".join(part)
                    if len(text) > max_chars:
                        continue
                    a = u.nums[i] if i < len(u.nums) and u.nums[i] else str(i + 1)
                    j = min(i + step, len(u.lines)) - 1
                    b = u.nums[j] if j < len(u.nums) and u.nums[j] else str(j + 1)
                    suffix = "" if kind == "poem_lat" else " (English translation)"
                    cite = f"{u.label}, lines {a}-{b}{suffix}"
                    e = Entry(id=f"{key}:{u.label}:{a}", kind=kind, title=u.label, cite=cite, source="Perseus")
                    if kind == "poem_lat":
                        e.lat, e.gloss = text, gloss(text)
                    else:
                        e.eng = text
                    out.append(e)
    # side-by-side passages, where the corpus can align Latin and English
    for work, d in ovid.items():
        if work == "Heroides":
            continue
        for ed in ("eng", "eng_b"):
            if ed in d:
                for label, lat, eng in C.aligned_pairs(d["lat"], d[ed], max_lat=620, max_eng=820):
                    if len(lat) > 60 and len(eng) > 60:
                        out.append(Entry(id=f"pair:{ed}:{label}", kind="poem_pair", title=label,
                                         cite=f"{label} (Latin and English)", source="Perseus", lat=lat, eng=eng))
    return out


def myth_entries(ovid) -> list[Entry]:
    from . import sft_data as S
    names, _ = S.ovid_vocab(ovid)
    best: dict[str, str] = {}
    for head, body in C.load_smith():
        key = head.split(",")[0].split()[0].strip("'").capitalize() if head else ""
        if names.get(key, 0) >= 2 and S._MYTHIC.search(body[:260]) and not S._HISTORICAL.search(body[:500]):
            if body[:1].islower() and not body.startswith("i.e") and len(body) > 80 and len(body) > len(best.get(key, "")):
                best[key] = body
    return [Entry(id=f"myth:{n}", kind="myth", title=n, text=f"{n}, {S.first_sentences(b, 420)}",
                  source="Smith, Dictionary of Greek and Roman Biography and Mythology") for n, b in best.items()]


def stat_entries(ovid) -> list[Entry]:
    """Numbers that are computed from the Latin text we actually have: never typed in by hand."""
    def n_words(units):
        return sum(len(re.findall(r"[A-Za-z]+", l)) for u in units for l in u.lines)
    lines = {w: sum(len(u.lines) for u in d["lat"]) for w, d in ovid.items()}
    poems = {w: len({u.group for u in d["lat"]}) for w, d in ovid.items()}
    books = {w: len({u.book for u in d["lat"] if u.book}) for w, d in ovid.items()}
    total = sum(lines.values())
    exile = ("Tristia", "Epistulae ex Ponto", "Ibis")
    ex_lines = sum(lines.get(w, 0) for w in exile)
    out = []
    for w, n in lines.items():
        bk = f" in {books[w]} books" if books.get(w, 0) > 1 else ""
        pm = f", {poems[w]} separate poems or sections" if poems[w] > 1 else ""
        out.append(Entry(id=f"stat:lines:{w}", kind="stat", title=f"Length of {w}", source="computed from the Perseus Latin text",
                         text=f"The {w} runs to {n:,} lines of Latin{bk}{pm} (Perseus edition, about {n_words(ovid[w]['lat']):,} words).",
                         tags=["length", "lines", "how long", "how many"],
                         q=[f"How long is the {w}?", f"How many lines does the {w} have?"]))
    big = max(lines, key=lines.get)
    out.append(Entry(id="stat:total", kind="stat", title="How much Ovid survives", source="computed from the Perseus Latin text",
                     text=f"The ten works in this library add up to {total:,} lines of Latin. The longest is the {big} "
                          f"with {lines[big]:,} lines, {lines[big] / total:.0%} of the total.",
                     tags=["total", "survives", "how much", "longest"],
                     q=["How much of your work survives?", "Which is your longest poem?", "How many lines did you write?"]))
    out.append(Entry(id="stat:exile", kind="stat", title="How much Ovid wrote in exile", source="computed from the Perseus Latin text",
                     text=f"Of those {total:,} lines, {ex_lines:,} ({ex_lines / total:.0%}) come from the exile poems: the Tristia "
                          f"({lines.get('Tristia', 0):,} lines), the Epistulae ex Ponto ({lines.get('Epistulae ex Ponto', 0):,}) and the Ibis "
                          f"({lines.get('Ibis', 0):,}). The Fasti ({lines.get('Fasti', 0):,} lines, six books) was also revised in exile.",
                     tags=["exile", "tomis", "share", "percent", "how much"],
                     q=["How much did you write in exile?", "What share of your poetry is exile poetry?"]))
    eng = [w for w, d in ovid.items() if "eng" in d]
    out.append(Entry(id="stat:english", kind="stat", title="Which works have an English translation here", source="computed from the corpus",
                     text=f"English translations are available in this library for: {', '.join(eng)}. "
                          "There is none for the Tristia, Epistulae ex Ponto, Fasti or Ibis, so for those I can only quote the Latin.",
                     tags=["translation", "english"], q=["Which of your poems are translated?", "Do you have an English translation of the Tristia?"]))
    return out


_KEY = re.compile(r"^(title|kind|tags|source|q)\s*:\s*(.*)$", re.I)


def parse_notes(text: str, default_source: str) -> list[Entry]:
    """Blocks separated by a line containing only  ===.  Header lines  key: value  (title, kind, tags, source, q),
    then a blank line, then the text."""
    out = []
    for block in re.split(r"^\s*={3,}\s*$", text, flags=re.M):
        block = block.strip()
        if not block or block.startswith("#!"):
            continue
        head, _, body = block.partition("\n\n")
        meta, rest = {}, []
        for line in head.splitlines():
            m = _KEY.match(line.strip())
            if m:
                meta[m.group(1).lower()] = m.group(2).strip()
            else:
                rest.append(line)
        if "title" not in meta:                      # no header: first line is the title
            body = "\n".join(rest) + ("\n\n" + body if body else "")
            meta["title"], _, body = body.strip().partition("\n")
        if not body.strip():
            continue
        out.append((meta, body.strip(), default_source))
    return out


def note_entries(max_chunk: int = 420) -> list[Entry]:
    entries: list[Entry] = []
    if not LIBRARY_DIR.exists():
        return entries
    for f in sorted(LIBRARY_DIR.rglob("*.txt")):          # also data/library/docs/ (your uploaded documents)
        for n, (meta, body, src) in enumerate(parse_notes(f.read_text(encoding="utf8"), f.stem)):
            kind = clean_kind(meta.get("kind"))
            group = "Documents" if f.parent != LIBRARY_DIR else pretty_name(f.stem)
            sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", body))
            chunks, cur = [], ""
            for s in sentences:                       # long essays become several searchable chunks
                if cur and len(cur) + len(s) > max_chunk:
                    chunks.append(cur)
                    cur = s
                else:
                    cur = f"{cur} {s}".strip()
            if cur:
                chunks.append(cur)
            for j, ch in enumerate(chunks):
                entries.append(Entry(
                    id=f"{f.stem}:{n}:{j}", kind=kind, title=meta["title"], text=ch, group=group,
                    source=meta.get("source", src),
                    tags=[t.strip() for t in meta.get("tags", "").split(",") if t.strip()],
                    q=[q.strip() for q in meta.get("q", "").split("|") if q.strip()]))
    return entries


def build(verbose: bool = True) -> list[Entry]:
    ovid = C.load_ovid()
    gloss = _glosser()
    entries = poem_entries(ovid, gloss) + myth_entries(ovid) + stat_entries(ovid) + note_entries()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text("\n".join(json.dumps(asdict(e), ensure_ascii=False) for e in entries), encoding="utf8")
    if verbose:
        print(f"library: {len(entries):,} entries -> {INDEX_FILE}")
        for k, n in sorted(Counter(e.kind for e in entries).items()):
            print(f"   {k:10s} {n:6d}")
    return entries


def load(rebuild: bool = False) -> Library:
    """Load the built library, adding anything new in data/library/ (so editing your notes needs no rebuild)."""
    if rebuild or not INDEX_FILE.exists():
        entries = build(verbose=False)
    else:
        entries = [Entry(**json.loads(l)) for l in INDEX_FILE.read_text(encoding="utf8").splitlines() if l.strip()]
        entries = [e for e in entries if e.kind in BUILTIN_KINDS] + note_entries()
    for e in entries:
        if e.lat and e.kind.startswith("poem"):
            g = kin_gloss(e.lat)
            if g and g not in e.gloss:
                e.gloss = f"{e.gloss} {g}".strip()
    return Library(entries)


# ------------------------------------------------------------------------------------------
# command line
# ------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ovid library", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["build", "search", "stats", "list", "eval"])
    ap.add_argument("query", nargs="*")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--n", type=int, default=40, help="eval: how many held-out entries to test")
    args, rest = ap.parse_known_args(argv)
    if args.action == "build":
        build()
    elif args.action == "list":
        lib = load()
        for e in lib.entries:
            if e.kind not in BUILTIN_KINDS or e.kind == "stat":
                print(f"[{e.kind}] {e.title}  ({e.source})\n    {e.text[:110]}")
    elif args.action == "stats":
        lib = load()
        print(f"{len(lib.entries):,} entries")
        for k, n in sorted(Counter(e.kind for e in lib.entries).items()):
            print(f"   {k:10s} {n:6d}")
    elif args.action == "search":
        lib = load()
        q = " ".join(args.query)
        for h in lib.search(q, k=args.k):
            print(f"\n{'USED' if h.ok() else 'weak'} | score {h.score:.1f} | coverage {h.coverage:.2f} | rare-term idf {h.specific:.1f} "
                  f"| matched {h.matched}\n{h.entry.note()}")
    else:
        from .rag_eval import main as m
        m(["--preset", args.preset, "--n", str(args.n)] + rest)


if __name__ == "__main__":
    main()
