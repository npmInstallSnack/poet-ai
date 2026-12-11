"""Deep think: one pass of private thinking, repeated until the model feels it has a deep outline, then a long answer.

No training is involved.  It is only prompting: the model is asked to (1) think in notes, (2) say whether the outline is
deep enough ([MORE] / [READY]), and (3) write a detailed deep-dive answer from its own notes.

Why the plain model: the Ovid fine-tune is trained on short in-character replies, so it ignores planning instructions,
forgets the [MORE]/[READY] tags and answers a hard question with a deflection.  When the model has a `plain()` (the same
Qwen without the Ovid adapter) that is used for the thinking and the writing, and Ovid's voice comes from the prompt.
`model` is anything with  complete(system, turns, s, on_text, cancelled, max_new, temp, prefix)."""
from __future__ import annotations

import time
import re

from .qwen_data import SYSTEM, system_extras, user_content

MORE, READY = "[MORE]", "[READY]"
TAG = re.compile(r"\[(MORE|READY)\]", re.I)
MIN_WORDS = 150                                   # a deep dive shorter than this is a failed attempt

THINK_SYSTEM = (
    "You are the private thinking mind of Ovid, the Roman poet, an AI persona rebuilt from his verses. Nobody reads these "
    "notes but you: they are only used to plan the final reply. You are careful, curious and honest. Think in short, concrete "
    "notes in plain language (not in character), using bullets or numbers."
)

THINK_ASK = (
    "Think this through in notes. Work out: (1) what the person is really asking and what would help them most; "
    "(2) what is actually known, using the Library note if there is one, saying honestly what you are unsure of and never "
    "inventing a Latin quotation, line number or source; (3) the key points, with specific names, dates and examples, and a "
    "surprising or illuminating angle; (4) common misunderstandings; (5) a draft outline of 3 to 5 headed sections for a "
    "genuine, detailed, helpful answer. Be demanding with yourself: vague generalities are not enough. "
    f"Finish with a last line that is exactly {MORE} if your outline is not yet deep enough to support a genuine, detailed, "
    f"helpful answer, or exactly {READY} if it is."
)

DEEP_SYSTEM = (
    SYSTEM.split(" Answer the question")[0] + " You are in DEEP DIVE mode: you have thought carefully and your private "
    "notes are given below. Write a genuine, detailed, helpful answer in your own voice as Ovid, warm and a little witty "
    "but substantive, the way a thoughtful expert writes a deep dive. Length: roughly 350 to 650 words, longer than a "
    "normal reply but shorter than an essay. Start with a direct answer in one or two sentences. Then give 3 to 5 short "
    "sections, each opening with a bold heading like **Heading**, with concrete names, dates, examples and reasoning (a "
    "short list is fine where it helps). Finish with a brief takeaway or a useful next step. Follow your notes but do not "
    "mention that you have notes. Use what was said earlier in the conversation. When a [Library note] is given, build on "
    "it and invent nothing beyond it. Never invent a Latin quotation, a line number or a source: quote Latin only when it "
    "is in a [Library note], and otherwise say plainly that you do not have the text to hand. Always answer the question: "
    "never say it is beyond you."
)

GROUNDED = (
    " LIBRARY RULE: when [Library note(s)] are given they are the ONLY source of facts about the subject. Name nothing, date nothing and "
    "describe nothing that they do not say: no extra people, places, battles, relatives, dates or causes, however plausible. Anything "
    "else you might know goes under 'unsure' and is NOT stated as fact. If the notes are short, the answer is short (this overrides any length target). If they only "
    "partly answer the question, say what they cover and plainly say your notes stop there. Each note says what it is. A passage from a "
    "poem that tells a story is spoken by a character in that story: never present it as something Ovid, his father or any real person "
    "said or wrote about his own life, and never use it as evidence about him. Put words in quotation marks only when they are copied "
    "exactly from a note."
)


def trim_sentence(text: str) -> str:
    """A reply that hit the token limit ends mid-sentence: cut it back to the last full sentence (or heading line)."""
    t = text.rstrip()
    if not t or re.search(r"[.!?\"”’)\]*_]$", t):
        return text
    cut = max(t.rfind(". "), t.rfind("! "), t.rfind("? "), t.rfind(".\n"), t.rfind("!\n"), t.rfind("?\n"))
    return t[:cut + 1].rstrip() if cut >= 12 else t


_JUNK = re.compile(r"\b(?:i do not follow|say it again|i don'?t understand|pressed a key|as if explaining|beyond what a (?:real )?poet|i cannot (?:help|answer|assist)|i can'?t (?:help|answer))", re.I)


def verdict(text: str) -> tuple[str, str | None]:
    """(notes without the tag, 'more' | 'ready' | None).  The last tag in the text wins."""
    tags = TAG.findall(text)
    clean = re.sub(r"^\s*\[/?Library notes?\]\s*$", "", TAG.sub("", text), flags=re.M).strip()
    return clean, (tags[-1].lower() if tags else None)


def words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def is_junk(text: str) -> bool:
    """A planning round that is not notes: too short, a refusal, or the model talking about the conversation itself."""
    return words(text) < 12 or bool(_JUNK.search(text[:400]))


def _turns(history: list, memory: int) -> list:
    return [(q, a) for q, a, *_ in list(history)[-max(0, min(memory, 3)):]] if memory else []


def headings(notes: str, n: int = 5) -> list[str]:
    """Section titles from the notes' outline (numbered or bulleted lines, **bold** lines), used if the long answer fails."""
    found: list[str] = []
    for line in notes.splitlines():
        m = re.match(r"^\s*(?:\d+[.)]|[-*•]|#{1,3})\s*(?:\*\*)?(?:section\s*\d*\s*[:.-]\s*)?([A-Z][^:\n]{3,60}?)(?:\*\*)?\s*(?::.*)?$", line) or re.match(r"^\s*\*\*([^*\n]{3,60})\*\*\s*:?\s*$", line)
        if m and not re.match(r"(?:round|outline|notes?|key points?|what|common|draft|question)\b", m.group(1), re.I):
            h = m.group(1).strip(" *:.")
            if h and h not in found and words(h) <= 9:
                found.append(h)
    return found[:n]


def run(model, history: list, line: str, note: str | None, s: dict, gen: dict, cancelled=lambda: False) -> str:
    """Think, then answer.  Progress is published on `gen` (gen['thinking'], gen['text']) for the page to poll."""
    lo, hi = max(1, int(s.get("deep_min", 2))), max(1, min(8, int(s.get("deep_rounds", 4))))
    lo = min(lo, hi)
    via = "your Ovid model"
    if s.get("deep_base", True) and hasattr(model, "plain"):
        try:                                           # the same Qwen without the Ovid adapter: far better at following a plan
            plain = model.plain()
            if plain is not model:
                via = "plain Qwen"
            model = plain
        except Exception as e:                         # not enough memory for a second copy, no network for the base, ...
            gen["thinking_note"] = f"Could not load the plain Qwen ({type(e).__name__}); using your Ovid model instead."
    question = user_content(line, note)
    rule = GROUNDED if note else ""
    context = _turns(history, int(s.get("memory", 6)))
    rounds: list[dict] = []
    t0 = time.time()
    gen["thinking"] = {"rounds": rounds, "active": True, "max": hi, "n": 0, "via": via, "t0": t0, "secs": 0.0}
    notes, bad = "", 0
    for n in range(1, hi + 1):
        if cancelled():
            break
        if n == 1 or not notes:
            ask = f"{question}\n\n{THINK_ASK}"
        else:
            prompt = ("Look critically at your notes. Is each section specific, accurate and rich in real detail rather than "
                      "generalities? What is missing, thin or unchecked? Add the missing material, correct mistakes and sharpen the outline.")
            if n == hi:
                prompt += f" This is your last round, so finish the outline and end with {READY}."
            ask = f"{question}\n\nYour notes so far:\n{notes}\n\n{prompt} Write the new, complete notes, ending with {MORE} or {READY}."
        r = {"text": "", "verdict": None}
        rounds.append(r)
        gen["thinking"]["n"] = n

        def on_text(t: str, r=r) -> None:
            r["text"] = verdict(t)[0]

        raw = model.complete(THINK_SYSTEM + rule + system_extras(s), context + [(ask, None)], s, on_text, cancelled, 450, 0.5)
        r["text"], tag = verdict(raw)
        if cancelled():
            break
        if is_junk(r["text"]):                         # not notes: keep it out of the plan, and give up after two in a row
            r["verdict"], r["skipped"] = "skipped", True
            bad += 1
            if bad >= 2 or (n >= lo and notes):
                break
            continue
        bad = 0
        # every round rewrites the complete notes, so the latest ones win; if one came back much thinner, keep both
        notes = r["text"] if not notes or words(r["text"]) >= 0.6 * words(notes) else f"{notes}\n\n(More)\n{r['text']}"
        # no tag at all: a full set of notes is good enough; a thin one needs another round
        tag = tag or ("ready" if words(r["text"]) >= 150 and n >= lo else "more")
        if n >= lo and tag == "ready":
            r["verdict"] = "ready"
            break
        r["verdict"] = "more"
    gen["thinking"]["active"] = False
    gen["thinking"]["secs"] = round(time.time() - t0, 1)
    if cancelled():
        return ""
    text = _write(model, context, question, notes, s, gen, cancelled, rule, note)
    return _audit(gen, text, note, line, history)


def _audit(gen: dict, text: str, note: str | None, line: str, history) -> str:
    """Take out any quotation that is not really in the notes, or that credits a story to Ovid's own life (see quotes.py)."""
    if not note or not text:
        return text
    try:
        from . import quotes
        found = quotes.audit(text, note, line, history)
        if found:
            text = quotes.scrub(text, found)
            gen["removed"] = quotes.describe(found)
            gen["text"] = text
    except Exception:                                  # a safety net must never break the answer
        pass
    return text


def _complete_sentence(model, system: str, turns: list, s: dict, stream, cancelled, text: str, tries: int = 3, tokens: int = 320) -> str:
    """The answer ran out of tokens in the middle of a sentence: let the model carry on from exactly where it stopped
    (its own words are fed back as the start of its reply), a few times, until it reaches a full stop."""
    for _ in range(tries):
        if cancelled() or _ends_cleanly(text):
            break
        more = model.complete(system, turns, s, stream, cancelled, tokens, 0.5, text)
        if not more or len(more.strip()) <= len(text.strip()):
            break
        text = more
    return text


def _ends_cleanly(text: str) -> bool:
    return not text.strip() or bool(re.search(r"[.!?\"”’)\]*_`]$", text.rstrip()))


def _done(gen: dict, text: str) -> str:
    text = trim_sentence(text)
    gen["text"] = text
    return text


def _write(model, context: list, question: str, notes: str, s: dict, gen: dict, cancelled, rule: str = "", note: str | None = None) -> str:
    def stream(t: str) -> None:
        gen["text"] = t

    mem = f"[Your private notes]\n{notes.strip()[:3500]}\n\n" if notes.strip() else ""
    base = f"{question}\n\n{mem}Now write the deep-dive answer."
    tokens = int(s.get("deep_tokens", 1000))
    min_words = MIN_WORDS
    if note:                                           # grounded: never pad past what the notes can support
        tokens = min(tokens, max(260, 7 * words(note) + 160))
        min_words = 50 if words(note) < 150 else MIN_WORDS
    DEEP = DEEP_SYSTEM + rule
    out = model.complete(DEEP + system_extras(s), context + [(base, None)], s, stream, cancelled, tokens, 0.55)
    if cancelled() or words(out) >= min_words:
        return _done(gen, _complete_sentence(model, DEEP + system_extras(s), context + [(base, None)], s, stream, cancelled, out))
    # attempt 2: it deflected or stopped early.  Insist, and start the reply for it so it cannot open with a refusal.
    again = base + (f"\n\nYour last attempt was only {words(out)} words, far too short. {'Write at least 350 words, in 3 to 5 bold-headed sections, and answer the question directly: it is something you know well.' if not note else 'Answer the question directly from the library notes only.'}")
    out2 = model.complete(DEEP + system_extras(s), context + [(again, None)], s, stream, cancelled, tokens, 0.65, "**")
    if cancelled() or words(out2) >= min_words:
        return _done(gen, _complete_sentence(model, DEEP + system_extras(s), context + [(again, None)], s, stream, cancelled, out2))
    # attempt 3: build the dive one section at a time; each paragraph is short, which every model can do
    heads = headings(notes) or ["The short answer", "The heart of it", "Why it matters"]
    parts: list[str] = []
    for i, h in enumerate(heads):
        if cancelled():
            break
        ask = (f"{question}\n\n{mem}Write ONE section of the deep dive, titled \"{h}\": 90 to 140 words of concrete, specific, "
               f"helpful explanation in your own voice. {'Open with a direct answer to the question. ' if i == 0 else ''}Write only the paragraph, no title.")
        body = model.complete(DEEP + system_extras(s), context + [(ask, None)], s, None, cancelled, 260, 0.6).strip()
        if body and not is_junk(body):
            parts.append(f"**{h}**\n{body}")
            gen["text"] = "\n\n".join(parts)
    return _done(gen, "\n\n".join(parts) if parts else (out2 or out))
