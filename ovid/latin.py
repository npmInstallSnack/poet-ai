"""Click a Latin word, get its dictionary entry.

The dictionary is Whitaker's WORDS (already downloaded for training).  It lists *stems*, not every inflected form, so
a word is looked up by finding the dictionary stems it starts with: "amores" starts with "am", "amor", "amore"...
Longer stems win, common words win ties.  It is a reading aid, not a parser: it shows the likeliest few entries.
"""
from __future__ import annotations

import re
import threading

from . import corpus as C
from .library import latinize

# the verb "to be" and a few other forms Whitaker's stems cannot reach
_IRREGULAR = {
    **dict.fromkeys("sum es est sumus estis sunt eram eras erat eramus eratis erant ero eris erit erimus eritis erunt "
                    "sim sis sit simus sitis sint essem esses esset essemus essetis essent esse fui fuisti fuit fuimus "
                    "fuistis fuerunt fuere fuerat fuisset fore futurus".split(), ("sum, esse, fui", "verb", "to be, exist")),
    **dict.fromkeys("eo is it imus itis eunt ire ii isse ibam ibat ibo ibis ibit iit itum".split(), ("eo, ire, ii", "verb", "to go")),
    **dict.fromkeys("fero fers fert ferimus fertis ferunt ferre tuli latum".split(), ("fero, ferre, tuli", "verb", "to bear, carry, bring")),
    **dict.fromkeys("possum potes potest possumus potestis possunt posse potui".split(), ("possum, posse, potui", "verb", "to be able, can")),
    **dict.fromkeys("volo vis vult volumus vultis volunt velle volui nolo non malo mavult".split(), ("volo, velle, volui", "verb", "to wish, want")),
    **dict.fromkeys("hic haec hoc huius huic hunc hanc hac hi hae haec horum harum his hos has".split(), ("hic, haec, hoc", "pronoun", "this; the latter")),
    **dict.fromkeys("ille illa illud illius illi illum illam illo illae illos illas illorum illarum illis".split(), ("ille, illa, illud", "pronoun", "that; he, she, it")),
    **dict.fromkeys("is ea id eius ei eum eam eo eae eos eas eorum earum eis iis".split(), ("is, ea, id", "pronoun", "he, she, it; that")),
    **dict.fromkeys("ego mei mihi me nos nostri nobis tu tui tibi te vos vestri vobis".split(), ("ego / tu", "pronoun", "I, me / you")),
    **dict.fromkeys("qui quae quod cuius cui quem quam quo quibus quos quas quorum quarum".split(), ("qui, quae, quod", "pronoun", "who, which, what")),
    **dict.fromkeys("deus dei deo deum dii di dis deos deorum".split(), ("deus, dei", "noun, masc.", "god, deity")),
}
_RANK = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1, "F": 0}
_lock = threading.Lock()
_index: dict[str, list[dict]] | None = None


def _build() -> dict[str, list[dict]]:
    idx: dict[str, list[dict]] = {}
    for e in C.load_whitaker():
        for s in e["stems"].split(" / "):
            s = latinize(s.lower())
            if s and s.isalpha():
                idx.setdefault(s, []).append(e)
    return idx


def ready() -> bool:
    try:
        return (C.RAW / "dict" / "whitaker_DICTLINE.GEN").exists()
    except Exception:
        return False


def _norm(w: str) -> str:
    w = (w or "").lower().replace("æ", "ae").replace("œ", "oe")
    import unicodedata
    w = "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")
    return latinize(re.sub(r"[^a-z]", "", w))


def lookup(word: str, limit: int = 4) -> dict:
    """-> {"word", "found": bool, "entries": [{"lemma","pos","meaning"}], "note": str}"""
    global _index
    w = _norm(word)
    if not w:
        return {"word": word, "found": False, "entries": [], "note": ""}
    if w in _IRREGULAR:
        lemma, pos, mean = _IRREGULAR[w]
        return {"word": word, "found": True, "entries": [{"lemma": lemma, "pos": pos, "meaning": mean}], "note": ""}
    if not ready():
        return {"word": word, "found": False, "entries": [], "note": "The Latin dictionary is not downloaded yet (Train tab, Download)."}
    with _lock:
        if _index is None:
            _index = _build()
    note = ""
    enclitics = [(w[:-len(e)], e) for e in ("que", "ne", "ve") if w.endswith(e) and len(w) > len(e) + 2]
    order = [(w, "")] if w in _index else enclitics + [(w, "")]          # "neque" is a word; "virumque" is virum + que
    for cand, suffix in order:
        scored: dict[int, tuple[float, dict]] = {}
        for n in range(len(cand), 1, -1):
            s = cand[:n]
            ents = _index.get(s)
            if not ents:
                continue
            ending = len(cand) - n
            if n < 3 and ending and not (n == 2 and ending <= 3):   # 1-2 letter stems only match short endings
                continue
            if ending > 6:
                continue
            for e in ents:
                score = n * 10 - ending * 3 + _RANK.get(e["freq"], 0) * 2 + (25 if ending == 0 else 0)
                if id(e) not in scored or scored[id(e)][0] < score:
                    scored[id(e)] = (score, e)
        if scored:
            if suffix:
                note = f"{w[:len(cand)]} + -{suffix}"
            best = sorted(scored.values(), key=lambda t: -t[0])
            seen, out = set(), []
            for _, e in best:
                lemma = e["lemma"] or e["stems"].split(" / ")[0] + "-"
                key = (lemma, e["meaning"][:30])
                if key in seen:
                    continue
                seen.add(key)
                out.append({"lemma": lemma, "pos": e["pos"], "meaning": e["meaning"]})
                if len(out) >= limit:
                    break
            return {"word": word, "found": True, "entries": out, "note": note}
    return {"word": word, "found": False, "entries": [], "note": ""}
