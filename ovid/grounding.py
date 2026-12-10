"""Did the answer say things the library notes do not say?

When Ovid answers from library notes he is told to invent nothing beyond them.  This is the safety net for when he does: it pulls
the specific claims out of the answer (years and other numbers, proper names) and looks each one up in what the model was
allowed to know: the notes, the question, the conversation so far, the persona prompt and the hand-written persona answers.
Whatever is in none of those is reported, so the app can show "not in my notes: ..." instead of staying silent.

It is a spot check, not a proof: it only sees years, numbers and capitalised names, and it stays quiet when unsure.
"""
from __future__ import annotations

import re
from functools import lru_cache

_QUOTED = re.compile(r"[“\"][^”\"]{2,400}[”\"]|\*[^*\n]{2,200}\*|`[^`\n]+`")
_NUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\w])")
_CAP = re.compile(r"\b([A-Z][a-zà-ÿ]{2,}(?:[-'’][A-Za-z]+)?)\b")
_COMMON = set("""The This That There These Those What When Where Why How Who Which Whose And But For Nor Yet Because Although While
Whether Yes Not Now Then Here Some Many Most All Any One Two Three Poet Poets Roman Romans Latin English Greek Greeks Muse Muses God Gods
Goddess Lord Lady Sir Dear Friend Well Indeed Perhaps Surely Truly Still Even Also However Moreover Therefore Thus Once Again Beyond Between
Within Without Before After During Since Until Against Toward Towards About Above Below Under Over Into Onto Upon Yes No Please Thank""".split())


def _norm(w: str) -> str:
    w = w.lower().replace("’", "'")
    w = re.sub(r"'s$", "", w)
    return w[:-1] if len(w) > 4 and w.endswith("s") else w


def _words(text: str) -> set[str]:
    return {_norm(w) for w in re.findall(r"[A-Za-zà-ÿ][A-Za-zà-ÿ'’-]+", text)}


def _nums(text: str) -> set[str]:
    return {m.replace(",", "").rstrip(".") for m in _NUM.findall(text)}


@lru_cache(maxsize=1)
def _known() -> tuple[frozenset, frozenset]:
    """Words and numbers Ovid may use without a note: his own persona prompt and the hand-written persona answers."""
    from .qwen_data import SYSTEM
    words, nums = _words(SYSTEM), _nums(SYSTEM)
    try:
        from .convo import load_persona
        for d in load_persona():
            a = d.get("a") or d.get("answer") or ""
            text = " ".join(map(str, a)) if isinstance(a, list) else str(a)
            words |= _words(text)
            nums |= _nums(text)
    except Exception:                                    # no persona file yet: the system prompt alone is enough to stay quiet
        pass
    return frozenset(words), frozenset(nums)


def specifics(answer: str) -> list[tuple[str, str]]:
    """-> [("num", "1200"), ("name", "Cyprus"), ...] in order, outside quotations and ignoring sentence-opening words."""
    text = _QUOTED.sub(" ", answer)
    out, seen = [], set()
    for m in _NUM.finditer(text):
        n = m.group(1).replace(",", "").rstrip(".")
        if n not in seen:
            seen.add(n)
            out.append(("num", n))
    for sent in re.split(r"(?<=[.!?:;])\s+|\n+", text):
        ws = list(_CAP.finditer(sent))
        for i, m in enumerate(ws):
            w = m.group(1)
            if m.start() == 0 or w in _COMMON or (m.start() > 1 and sent[m.start() - 2:m.start()] in (". ", "! ", "? ")):
                continue
            if w.lower() not in seen:
                seen.add(w.lower())
                out.append(("name", w))
    return out


def unsupported(answer: str, notes: str | None, question: str = "", history=()) -> list[str]:
    """The specifics in `answer` that appear in none of the notes, the question, the earlier conversation or the persona."""
    if not notes or not answer.strip():
        return []
    kw, kn = _known()
    ctx = " ".join([notes, question] + [str(x) for t in history for x in t[:3] if x])
    words, nums = _words(ctx) | kw, _nums(ctx) | kn
    out = []
    for kind, v in specifics(answer):
        if kind == "num":
            if v not in nums and not (len(v) > 3 and any(v in n or n in v for n in nums if len(n) > 3)):
                out.append(v)
        elif _norm(v) not in words and v.lower() not in ctx.lower():
            out.append(v)
    return out[:6]
