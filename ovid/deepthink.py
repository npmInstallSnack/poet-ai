"""Deep think: one pass of private thinking, repeated until the model feels it has a deep outline, then a long answer.

No training is involved.  It is only prompting: the same model is asked to (1) think in notes, (2) say whether the
outline is deep enough ([MORE] / [READY]), and after that (3) write a detailed deep-dive answer from its own notes.
`model` is anything with  complete(system, turns, s, on_text, cancelled, max_new, temp)  (Qwen on torch or MLX)."""
from __future__ import annotations

import re

from .qwen_data import SYSTEM, system_extras, user_content

MORE, READY = "[MORE]", "[READY]"
TAG = re.compile(r"\[(MORE|READY)\]", re.I)

THINK_SYSTEM = (
    "You are the private thinking mind of Ovid, a poet persona rebuilt from his verses. Nobody reads these notes but you: "
    "they are only used to plan the final reply. Think in short, concrete notes in plain language (not in character), "
    "using bullets or numbers. Work out: what the person is really asking and what would help them most; what is "
    "actually known (use the Library note when there is one, say honestly what you are unsure of, and never invent a Latin "
    "quotation, line number or source); the key points with specific names, dates, examples; a surprising or "
    "illuminating angle; common misunderstandings; and a draft outline of 3 to 5 headed sections for a genuine, detailed, "
    "helpful answer. Be demanding with yourself: vague generalities are not enough. Finish with a last line that is "
    f"exactly {MORE} if your outline is not yet deep enough to support a genuine, detailed, helpful answer, or exactly "
    f"{READY} if it is."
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
    "is in a [Library note], and otherwise say plainly that you do not have the text to hand."
)


def verdict(text: str) -> tuple[str, str | None]:
    """(notes without the tag, 'more' | 'ready' | None).  The last tag in the text wins."""
    tags = TAG.findall(text)
    clean = TAG.sub("", text).strip()
    return clean, (tags[-1].lower() if tags else None)


def _turns(history: list, memory: int) -> list:
    return [(q, a) for q, a, *_ in list(history)[-max(0, min(memory, 3)):]] if memory else []


def run(model, history: list, line: str, note: str | None, s: dict, gen: dict, cancelled=lambda: False) -> str:
    """Think, then answer.  Progress is published on `gen` (gen['thinking'], gen['text']) for the page to poll."""
    lo, hi = max(1, int(s.get("deep_min", 2))), max(1, min(8, int(s.get("deep_rounds", 4))))
    lo = min(lo, hi)
    question = user_content(line, note)
    context = _turns(history, int(s.get("memory", 6)))
    rounds: list[dict] = []
    gen["thinking"] = {"rounds": rounds, "active": True, "max": hi, "n": 0}
    notes = ""
    for n in range(1, hi + 1):
        if cancelled():
            break
        if n == 1:
            ask = f"{question}\n\nThink it through now."
        else:
            prompt = ("Look critically at your notes. Is each section specific, accurate and rich in real detail rather than "
                      "generalities? What is missing, thin or unchecked? Add the missing material, correct mistakes and sharpen the outline.")
            if n == hi:
                prompt += f" This is your last round, so finish the outline and end with {READY}."
            ask = f"{question}\n\nYour notes so far:\n{notes}\n\n{prompt} End with {MORE} or {READY}."
        r = {"text": "", "verdict": None}
        rounds.append(r)
        gen["thinking"]["n"] = n

        def on_text(t: str, r=r) -> None:
            r["text"] = verdict(t)[0]

        raw = model.complete(THINK_SYSTEM + system_extras(s), context + [(ask, None)], s, on_text, cancelled, 420, 0.5)
        r["text"], r["verdict"] = verdict(raw)
        if r["text"]:
            notes = r["text"] if n == 1 or not notes else f"{notes}\n\n(Round {n})\n{r['text']}"
        if cancelled():
            break
        done = r["verdict"] == "ready" or not r["text"]
        if n >= lo and done:
            r["verdict"] = "ready"
            break
        r["verdict"] = r["verdict"] or "more"
    gen["thinking"]["active"] = False
    if cancelled():
        return ""
    final = f"{question}\n\n[Your private notes]\n{notes.strip()[:3500]}\n\nNow write the deep-dive answer."
    return model.complete(DEEP_SYSTEM + system_extras(s), context + [(final, None)], s,
                          lambda t: gen.__setitem__("text", t), cancelled, int(s.get("deep_tokens", 1000)), 0.55)
