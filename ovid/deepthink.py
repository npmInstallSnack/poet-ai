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
TAG = re.compile(r"[\[(]\s*(MORE|READY)\s*[\])]", re.I)
SEARCH = re.compile(r"^[ \t]*(?:[-*\u2022]\s*)?\**Search\**\s*:\s*\**(.+?)\**[ \t]*$", re.I | re.M)
LEAK = re.compile(r"\s*\((?:notes|sure|unsure)\)", re.I)
MIN_WORDS = 150                                   # a deep dive shorter than this is a failed attempt

THINK_SYSTEM = (
    "You are the private thinking mind of Ovid, the Roman poet, an AI persona rebuilt from his verses. Nobody reads these "
    "notes but you: they are only used to plan the final reply. You are careful, curious and honest. Think in short, concrete "
    "notes in plain language (not in character), using bullets or numbers."
)

THINK_ASK = (
    "Think this through in notes. Work out: (1) what the person is really asking and what would help them most; "
    "(2) what is actually known: the facts the Library notes give first, then only facts you are certain of. Tag every fact "
    "(notes) if a Library note says it, (sure) if you are certain it is true, or (unsure) if you are not; unsure facts go under a "
    "separate heading 'Unsure' and are never used. Never invent a Latin quotation, book number, line number, plot detail or source; "
    "(3) the key points, with specific names, dates and examples, and a surprising or illuminating angle; (4) common misunderstandings; "
    "(5) a draft outline of 3 to 5 headed sections for a genuine, detailed, helpful answer. Vague generalities are not enough, but "
    "neither is anything you are not sure of. If the library could confirm or add something, end your notes with up to 3 lines of "
    "the form `Search: <2 to 5 keywords>` (a work and number such as 'Tristia 4.10' works well). "
    f"Finish with a last line that is exactly {MORE} if your outline is not yet deep enough, or exactly {READY} if it is."
)

CRITIQUE = (
    "Check your notes. (a) Go through every fact: keep it only if a Library note says it or you are certain; DELETE anything "
    "unsure, guessed or contradicted by a Library note. (b) Add what the new Library notes tell you. (c) Do not just copy your "
    "notes again: if nothing needs to change, write only 'No changes' and finish with " + READY + ". (d) If something important is "
    "still unchecked, end with up to 3 lines of the form `Search: <2 to 5 keywords>`. Otherwise write the complete new notes, with "
    f"(notes) or (sure) after each fact, and finish with {MORE} or {READY}."
)

HONEST = (
    " HONESTY RULE: say only what you are sure is true. If you are not sure of a name, a date, a book or line number, a quotation or "
    "what happens in a story, leave it out or say plainly that you are not sure. Never invent or guess a source. A shorter answer "
    "that is true beats a longer one that is padded. Where you have no note for something, stay general rather than specific."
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
    "exactly from a note. Never write Latin yourself and never translate Latin on your own: say in English what a passage says, using the "
    "plain-English readings in the notes, and name the passage exactly as the note does (for example Tristia 4.10, lines 21-24)."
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


def similar(a: str, b: str) -> float:
    """How alike two sets of notes are, 0 to 1 (shared words / all words)."""
    x, y = set(re.findall(r"[a-z']{3,}", a.lower())), set(re.findall(r"[a-z']{3,}", b.lower()))
    return len(x & y) / len(x | y) if x and y else 0.0


def _read(lib, queries: list[str], have: set, pool: str, about_him: bool, context: str = "", budget: int = 5600, k: int = 2) -> tuple[str, list, list]:
    """Look each query up in the library and add what is found to the notes the model reads.
    -> (new pool, [Hit read], [{"query", "found": [heads], "fixed": ["Trista -> tristia"]}])"""
    from .library import NOTE_SEP
    got, log = [], []
    for q in queries[:3]:
        _, fixes = lib.correct_query(q)
        heads = []
        for h in lib.read(q, k=k, exclude=have, about_him=about_him, context=context):
            txt = h.entry.labeled()
            if len(pool) + len(txt) + len(NOTE_SEP) > budget:
                continue
            pool = f"{pool}{NOTE_SEP}{txt}" if pool else txt
            have.add(h.entry.id)
            heads.append(h.entry.head)
            got.append(h)
        log.append({"query": q, "found": heads, "fixed": [f"{a} → {b}" for a, b in fixes]})
    return pool, got, log


def run(model, history: list, line: str, note: str | None, s: dict, gen: dict, cancelled=lambda: False, lib=None, seen=()) -> str:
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
    from .library import personal
    about_him = personal(line)
    pool = note or ""                                  # the library notes the model reads (grows as it looks things up)
    have, entries, looked = set(seen), [], 0
    context = _turns(history, int(s.get("memory", 6)))
    rounds: list[dict] = []
    t0 = time.time()
    gen["thinking"] = {"rounds": rounds, "active": True, "max": hi, "n": 0, "via": via, "t0": t0, "secs": 0.0}
    notes, bad, said = "", 0, ""
    for n in range(1, hi + 1):
        if cancelled():
            break
        question = user_content(line, pool or None)
        rule = (GROUNDED if pool else "") + HONEST
        if n == 1 or not notes:
            ask = f"{question}\n\n{THINK_ASK}"
        else:
            ask = f"{question}\n\nYour notes so far:\n{notes}\n\n{said}{CRITIQUE}"
            if n == hi:
                ask += f" This is your last round, so finish and end with {READY}."
        r = {"text": "", "verdict": None}
        rounds.append(r)
        gen["thinking"]["n"] = n

        def on_text(t: str, r=r) -> None:
            r["text"] = SEARCH.sub("", verdict(t)[0]).strip()

        raw = model.complete(THINK_SYSTEM + rule + system_extras(s), context + [(ask, None)], s, on_text, cancelled, 450, 0.35)
        text, tag = verdict(raw)
        wants = [w.strip(" `*") for w in SEARCH.findall(text) if w.strip(" `*").lower() not in ("none", "nothing", "n/a", "")]
        text = SEARCH.sub("", text).strip()
        r["text"] = text
        if cancelled():
            break
        if n > 1 and notes and re.match(r"\W*no changes", text, re.I):          # it says the notes are fine as they are
            r["text"], r["same"], r["verdict"] = "No changes: the notes stand.", True, "ready"
            if not wants:
                break
            text = ""
        elif is_junk(text):                            # not notes: keep it out of the plan, and give up after two in a row
            r["verdict"], r["skipped"] = "skipped", True
            bad += 1
            if bad >= 2 or (n >= lo and notes):
                break
            continue
        bad = 0
        if text:
            if notes and similar(text, notes) >= 0.8:  # a copy of the last notes: that is not a round of thinking
                r["same"] = True
                r["text"] = "The notes did not change."
                text = ""
        # look up what it asked to see (or, on the first round with no notes at all, the question itself)
        if lib is not None and (wants or (n == 1 and not pool)) and looked < 8:
            wants = [w for w in wants if w.lower() not in {q.lower() for rd in rounds[:-1] for q in [x["query"] for x in rd.get("reads", [])]}]
            queries = (wants or [line])[:3]
            pool, got, log = _read(lib, queries, have, pool, about_him, context=line)
            looked += len(queries)
            entries += got
            r["reads"] = log
            said = ("You asked to look these up. " + "; ".join(
                f"'{x['query']}': " + ("found " + ", ".join(x["found"]) + " (now in the Library notes above)" if x["found"] else "nothing in the library, so do NOT state facts about it")
                for x in log) + ".\n\n")
        elif lib is not None:
            said = ""
        if text:
            # every round rewrites the complete notes, so the latest ones win; if one came back much thinner, keep both
            notes = text if not notes or words(text) >= 0.6 * words(notes) else f"{notes}\n\n(More)\n{text}"
        elif r.get("same") and not r.get("reads"):
            r["verdict"] = "ready"
            break
        # no tag at all: a full set of notes is good enough; a thin one needs another round
        tag = tag or ("ready" if words(r["text"]) >= 150 and n >= lo else "more")
        if n >= lo and tag == "ready" and not (r.get("reads") and any(x["found"] for x in r["reads"]) and n < hi and not r.get("same")):
            r["verdict"] = "ready"
            break
        r["verdict"] = "more"
    gen["thinking"]["active"] = False
    gen["thinking"]["secs"] = round(time.time() - t0, 1)
    if cancelled():
        return ""
    gen["_deep_note"] = pool or None                    # everything the model was allowed to know, for the checks and the page
    gen["_read"] = entries                              # library entries it looked up itself while thinking
    question = user_content(line, pool or None)
    text = _write(model, context, question, notes, s, gen, cancelled, (GROUNDED if pool else "") + HONEST, pool or None)
    return _audit(gen, text, pool or None, line, history)


def _audit(gen: dict, text: str, note: str | None, line: str, history) -> str:
    """Take out any quotation that is not really in the notes, or that credits a story to Ovid's own life (see quotes.py)."""
    if not text:
        return text
    text = LEAK.sub("", text)                          # (notes) / (sure) tags from the private notes must not show
    proof = gen.get("_proof")
    if proof is not None:                              # spelling, with everything it read while thinking counted as known words
        try:
            proof.learn(note or "")
            text = proof.fix(text, final=True)
            gen["proofread"] = proof.changes()
        except Exception:
            pass
    removed: list[str] = []
    try:
        from . import quotes, refcheck
        if note:
            found = quotes.audit(text, note, line, history, latin=True)
            if found:
                text = quotes.scrub(text, found)
                removed += quotes.describe(found)
        wrong = refcheck.audit(text)                   # "Orpheus in Metamorphoses 15": the book is wrong, with or without notes
        if wrong:
            text = refcheck.scrub(text, wrong)
            removed += refcheck.describe(wrong)
    except Exception:                                  # a safety net must never break the answer
        pass
    if removed:
        gen["removed"] = removed
    gen["text"] = text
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
    proof = gen.get("_proof")

    def stream(t: str) -> None:
        gen["text"] = proof.fix(t, final=False) if proof else t

    mem = f"[Your private notes]\n{notes.strip()[:4500]}\n\n" if notes.strip() else ""
    base = (f"{question}\n\n{mem}Now write the deep-dive answer. Use only facts tagged (notes) or (sure) and the Library notes; leave out "
            "anything tagged (unsure) or listed under Unsure, and do not print the tags. If your notes are thin, say so briefly rather than padding.")
    tokens = int(s.get("deep_tokens", 1000))
    min_words = MIN_WORDS
    if note:                                           # grounded: never pad past what the notes can support
        tokens = min(tokens, max(260, 7 * words(note) + 160))
        min_words = 50 if words(note) < 150 else MIN_WORDS
    DEEP = DEEP_SYSTEM + rule
    out = model.complete(DEEP + system_extras(s), context + [(base, None)], s, stream, cancelled, tokens, 0.45 if note else 0.5)
    if cancelled() or words(out) >= min_words:
        return _done(gen, _complete_sentence(model, DEEP + system_extras(s), context + [(base, None)], s, stream, cancelled, out))
    # attempt 2: it deflected or stopped early.  Insist, and start the reply for it so it cannot open with a refusal.
    again = base + (f"\n\nYour last attempt was only {words(out)} words, far too short. {'Write at least 350 words, in 3 to 5 bold-headed sections, and answer the question directly: it is something you know well.' if not note else 'Answer the question directly from the library notes only.'}")
    out2 = model.complete(DEEP + system_extras(s), context + [(again, None)], s, stream, cancelled, tokens, 0.55, "**")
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
        body = model.complete(DEEP + system_extras(s), context + [(ask, None)], s, None, cancelled, 260, 0.5).strip()
        if body and not is_junk(body):
            parts.append(f"**{h}**\n{body}")
            gen["text"] = "\n\n".join(parts)
    return _done(gen, "\n\n".join(parts) if parts else (out2 or out))
