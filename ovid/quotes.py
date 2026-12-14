"""Quotation audit: every quotation in an answer must really be in the notes, and must not be credited to the wrong person.

A small model reads "Thy father (Daphne) could consent ..." in a passage from a story and writes "my father said ...".  Nothing
in training can promise it will never do that, so this is checked after the fact, at answer time, with no retraining:

  * a quotation of five or more words must be found (nearly word for word) in the notes, the question or the conversation;
  * a quotation that IS in a story poem must not be put in the mouth of Ovid or his family ("my father's words ...").

`audit` reports the problems; `scrub` removes the sentences that carry them so a made-up or mis-credited quote never reaches
the page.  It is a spot check built on simple rules, so it only judges quotations (text between quotation marks).
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from .library import AUTOBIOGRAPHY, NOTE_SEP

_QUOTE = re.compile(r"[“\"]([^”\"\n]{12,600})[”\"]")
_KIN = re.compile(r"\b(?:my|his|her|our)\s+(?:own\s+)?(?:father|mother|brother|wife|husband|teacher|family|parents?|friends?|daughter)(?:'s|’s)?\b|"
                  r"\bI\s+(?:quote|quoted|wrote|write|said|say|heard|recall)\b", re.I)
MIN_WORDS = 5


def _norm(t: str) -> str:
    t = t.lower().replace("’", "'")
    return re.sub(r"\s+", " ", re.sub(r"[^a-zà-ÿ0-9' ]+", " ", t)).strip()


def _in(needle: str, hay: str, slack: float = 0.88) -> bool:
    """Is `needle` in `hay`, allowing a word or two of difference?"""
    if not needle:
        return True
    if needle in hay:
        return True
    m = SequenceMatcher(None, needle, hay, autojunk=False).find_longest_match(0, len(needle), 0, len(hay))
    return m.size >= slack * len(needle)


def _fragments(quote: str) -> list[str]:
    """A quotation may skip words ('...' or '…'): each stretch has to be found on its own."""
    parts = re.split(r"\.\.\.|…|\[[^\]]*\]", quote)
    return [n for n in (_norm(p) for p in parts) if len(n.split()) >= 3]


def _chunks(notes: str) -> list[tuple[str, str]]:
    """[(heading, normalised text)] for each note in the notes block."""
    out = []
    for c in notes.split(NOTE_SEP):
        head = c.strip().splitlines()[0] if c.strip() else ""
        out.append((head, _norm(c)))
    return out


def _sentence_of(text: str, start: int, end: int) -> tuple[int, int]:
    a = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start), text.rfind("! ", 0, start), text.rfind("? ", 0, start))
    a = 0 if a < 0 else a + 1
    cands = [i for i in (text.find(". ", end), text.find("\n", end), text.find("! ", end), text.find("? ", end)) if i >= 0]
    b = min(cands) + 1 if cands else len(text)
    return a, b


_EN = set("the and of to a an in is i my you that it was for with as he his not but be on are this by me your have had from at or so we".split())


_LAT_END = re.compile(r"(?:us|um|ae|am|em|is|os|as|es|em|ibus|que|ne|at|ant|ent|unt|it|ut|or|ur|ere|are|ire|a|o|i|e|u)$")


def latin_ish(q: str) -> bool:
    """Is this quotation (probably) Latin, not English?  Few of its words are common English words."""
    ws = re.findall(r"[a-zà-ÿ]+", q.lower())
    if len(ws) < MIN_WORDS or sum(w in _EN for w in ws) / len(ws) >= 0.08:
        return False
    return sum(bool(_LAT_END.search(w)) for w in ws) / len(ws) >= 0.4      # ...and they end the way Latin words do


def audit(text: str, notes: str | None, question: str = "", history=(), latin: bool = False) -> list[dict]:
    """-> [{"quote", "why": "not in notes" | "story poem" | "latin", "span": (start, end)}], in order of appearance.
    With latin=True any Latin the writer quotes is flagged too, even if it is copied from the notes: a small model that copies
    Latin also translates it in its own words, and gets it wrong."""
    if not text:
        return []
    chunks = _chunks(notes or "")
    world = _norm(" ".join([question] + [str(x) for t in history for x in t[:2] if x]))
    out = []
    for m in _QUOTE.finditer(text):
        q = m.group(1)
        if len(q.split()) < MIN_WORDS:
            continue
        if latin and latin_ish(q):
            out.append({"quote": q, "why": "latin", "span": _sentence_of(text, m.start(), m.end())})
            continue
        frags = _fragments(q) or [_norm(q)]
        owner = None
        found = True
        for f in frags:
            hit = next((c for c in chunks if _in(f, c[1])), None)
            if hit is None and not _in(f, world):
                found = False
                break
            owner = owner or hit
        span = _sentence_of(text, m.start(), m.end())
        if not found:
            out.append({"quote": q, "why": "not in notes", "span": span})
        elif owner is not None and _is_story(owner[0]) and _KIN.search(text[span[0]:span[1]] + " " + text[max(0, span[0] - 160):span[0]]):
            out.append({"quote": q, "why": "story poem", "span": span})
    return out


def _is_story(head: str) -> bool:
    """A note heading that is a poem citation ("Metamorphoses 1, lines 3-8 ...", as library.Entry.head makes them) for a
    poem other than Tristia / Epistulae ex Ponto."""
    return bool(re.search(r"\blines?\b|\(English translation\)|\(Latin and English\)", head)) and not AUTOBIOGRAPHY.match(head)


_ORPHAN = re.compile(r"\s*(?:These|This|Those|The)\s+(?:lines?|quot\w+|passages?|verses?|words|couplets?)\b[^.!?\n]*[.!?]")


def scrub(text: str, problems: list[dict]) -> str:
    """The answer without the sentences that carry a bad quotation."""
    if not problems:
        return text
    cut = []
    for p in problems:
        a, b = p["span"]
        cut.append((a, b))
    keep, pos = [], 0
    for a, b in sorted(set(cut)):
        if a < pos:
            continue
        keep.append(text[pos:a])
        pos = b
        m = _ORPHAN.match(text, pos)                    # "These lines show ..." now points at nothing
        if m:
            pos = m.end()
    keep.append(text[pos:])
    out = "".join(keep)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n[ \t]+", "\n", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def describe(problems: list[dict]) -> list[str]:
    """Short lines for the page: what was left out and why."""
    out = []
    for p in problems:
        q = p["quote"].strip()
        q = q if len(q) <= 60 else q[:57].rstrip() + "..."
        why = {"not in notes": "not in my notes", "latin": "my own Latin and translation can't be trusted"}.get(p["why"], "from a story, not about my own life")
        out.append(f"“{q}” ({why})")
    return out
