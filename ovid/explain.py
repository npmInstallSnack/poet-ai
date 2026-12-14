"""Say what a quoted passage is about.

The Ovid fine-tune learned that when a question points at a poem, the answer is the passage pasted in.  That is a citation,
not an answer: "Tristia 2.1, lines 493-496: his ego deceptus ..." tells a student nothing.  Retraining would teach it to
explain; this does not need any.  After an answer that is mostly a pasted passage, the model is asked (as a separate, strictly
grounded step) to say in plain English what the passage means, who is speaking and how it fits the work, and that is added
under the quotation.

It is grounded on purpose: the explainer is shown only the passage, its title, one line on what the work is, and rough
dictionary hints, and is told to add nothing else.  A reply that is empty, a refusal, or says nothing is dropped, so the worst
case is the answer you had before.

The one-line descriptions of the works below are built into the program as a hint for this step.  They are not library content
and are never quoted as a source; edit WORKS to correct one."""
from __future__ import annotations

import re

from .library import AUTOBIOGRAPHY

WORKS = {
    "Metamorphoses": "an epic poem in fifteen books of myths in which people and gods change shape",
    "Amores": "his early love poems, in three books",
    "Ars Amatoria": "a three-book guide in verse to finding and keeping love, with advice for men and for women",
    "Remedia Amoris": "a poem of advice on getting over love",
    "Medicamina Faciei Femineae": "a short poem on women's cosmetics",
    "Heroides": "letters in verse from women of myth to the men who left them",
    "Fasti": "a poem on the Roman festival calendar, month by month",
    "Tristia": "five books of poems of sorrow written from his exile at Tomis, on the Black Sea",
    "Epistulae ex Ponto": "letters in verse from exile, addressed to friends and to his wife",
    "Ibis": "a curse poem against an enemy",
}

GIST_SYSTEM = (
    "You help a student understand one passage of Ovid's poetry. Write 2 to 4 plain sentences in the first person, as Ovid "
    "explaining his own lines. First say what the passage is about, who is speaking and to whom, then give its meaning in "
    "everyday English, then (if it helps) how it fits the poem. Use ONLY what is given below: the passage, its title, what the "
    "work is, and the rough dictionary hints. Do not add facts, names, dates or quotations that are not given. Do not repeat the "
    "Latin. If a line is unclear, say so instead of guessing."
)


def _norm(t: str) -> str:
    return " ".join(re.sub(r"[^a-zà-ÿ ]+", " ", t.lower()).split())


def work_of(entry) -> str:
    """'Tristia 2.1' -> 'Tristia' (the work a passage belongs to), or ''."""
    t = (entry.title or entry.cite or "")
    for w in sorted(WORKS, key=len, reverse=True):
        if t.lower().startswith(w.lower()):
            return w
    return ""


def quoted_share(text: str, entry) -> float:
    """What fraction of the passage's lines appear (nearly word for word) in the answer."""
    lines = [_norm(l) for l in entry.body.splitlines() if len(_norm(l).split()) >= 3]
    if not lines:
        return 0.0
    hay = _norm(text)
    return sum(1 for l in lines if l in hay or (len(l) > 20 and l[:max(20, len(l) * 3 // 4)] in hay)) / len(lines)


def remainder_words(text: str, entry) -> int:
    """How many words of the answer are NOT the pasted passage or its citation line."""
    rest = text
    for l in entry.body.splitlines():
        if l.strip():
            rest = rest.replace(l.strip(), " ")
    rest = re.sub(r"(?im)^.*\b(?:lines?\s+\d+\s*[-–]\s*\d+|[A-Z][a-z]+ \d+(?:\.\d+)?)\b.*:\s*$", " ", rest)      # "Tristia 2.1, lines 493-496:"
    return len(re.findall(r"[A-Za-zÀ-ÿ']+", rest))


def bare_quote(text: str, hits) -> object | None:
    """The poem entry the answer just pastes (and says almost nothing else), or None."""
    if not text or not hits:
        return None
    for h in hits:
        e = h.entry
        if e.kind.startswith("poem") and quoted_share(text, e) >= 0.6 and remainder_words(text, e) < 18:
            return e
    return None


def _user(entry, gloss_words: int = 45) -> str:
    work = work_of(entry)
    who = ("Ovid speaks here about his own life." if AUTOBIOGRAPHY.match(entry.cite or entry.title or "")
           else "Everything said in this passage is said by a character in the story, or by the poet telling it.")
    parts = [f"Title: {entry.cite or entry.title}"]
    if work:
        parts.append(f"The work: {work}, {WORKS[work]}.")
    parts.append(who)
    if entry.lat:
        parts.append(f"The passage (Latin):\n{entry.lat}")
    if entry.eng:
        parts.append(f"The passage (English translation):\n{entry.eng}")
    if entry.lat and not entry.eng and entry.gloss:
        parts.append("Rough dictionary hints (words that occur in it, unordered): " + " ".join(entry.gloss.split()[:gloss_words]))
    parts.append("Say what this passage is about and what it means, in plain English.")
    return "\n".join(parts)


def gist(model, entry, s: dict, on_text=None, cancelled=lambda: False, max_new: int = 220) -> str:
    """The plain-English explanation of `entry`, or '' if the model gave nothing usable."""
    from .deepthink import is_junk
    plain = model
    if s.get("deep_base", True) and hasattr(model, "plain"):
        try:
            plain = model.plain()                      # the Ovid fine-tune answers in persona; the plain Qwen follows the instruction
        except Exception:
            plain = model
    out = plain.complete(GIST_SYSTEM, [(_user(entry), None)], s, on_text, cancelled, max_new, 0.25).strip()
    out = re.sub(r"^\s*(?:\*\*)?(?:in plain english|what it says|explanation)\s*:?\s*(?:\*\*)?\s*", "", out, flags=re.I)
    if cancelled() or len(out.split()) < 8 or is_junk(out) or re.search(r"\bI (?:cannot|can't|am unable)\b", out[:120], re.I):
        return ""
    from .deepthink import trim_sentence
    return trim_sentence(out)


LEAD = "**What it says:** "


def add_gist(model, hits, text: str, s: dict, gen: dict, cancelled=lambda: False, proof=None, question: str = "") -> str:
    """If `text` is just a pasted passage, stream the explanation under it.  Returns the (possibly extended) answer."""
    entry = bare_quote(text, hits)
    if entry is None:
        return text
    base = text.rstrip()
    from .library import _WANTS_TEXT
    swap = bool(question) and not _WANTS_TEXT.search(question)      # nobody asked for the words: say what they mean instead of pasting them
    cite = entry.cite or entry.title

    def show(t: str) -> None:
        t = proof.fix(t, final=False) if proof else t
        gen["text"] = f"{t}\n\n*({cite})*" if swap else f"{base}\n\n{LEAD}{t}"

    try:
        g = gist(model, entry, s, show, cancelled)
    except Exception:                                   # an explanation is a bonus: never lose the answer for it
        g = ""
    if not g:
        gen["text"] = base
        return base
    if proof:
        g = proof.fix(g, final=True)
    work = work_of(entry)
    gen["_ctx"] = f"{WORKS.get(work, '')} {work}"       # words the explanation may use without being flagged as 'not in my notes'
    gen["gist"] = entry.head
    final = f"{g}\n\n*({cite})*" if swap else f"{base}\n\n{LEAD}{g}"
    gen["text"] = final
    return final


def latin_only(entry) -> bool:
    return entry.kind.startswith("poem") and bool(entry.lat) and not entry.eng


def plain_notes(model, hits, s: dict, cancelled=lambda: False, limit: int = 3) -> str:
    """A short plain-English reading of the Latin-only passages among `hits`, to sit under the notes.  A 3B model can't
    really read Latin and fills the gap with inventions; this gives deep think something true to build on.  '' if none."""
    lines = []
    for h in hits:
        if len(lines) >= limit or cancelled():
            break
        e = h.entry
        if not latin_only(e):
            continue
        try:
            g = gist(model, e, s, None, cancelled, 110)
        except Exception:
            g = ""
        if g:
            lines.append(f"- {e.cite or e.title}: {g}")
    if not lines:
        return ""
    works = []
    for h in hits:
        w = work_of(h.entry)
        if w and w in WORKS and f"{w}: " not in "".join(works):
            works.append(f"{w}: {WORKS[w]}.")
    head = ("About the works: " + " ".join(works) + "\n") if works else ""
    return head + "In plain English, what the Latin passages above say (a reader's summary of exactly those lines):\n" + "\n".join(lines)
