"""Training examples that teach the chat model to answer *from a library note*.

The model never has to memorise the library (that is the whole point: add essays later, no retraining).  It has to
learn one skill: when a note is in front of the question, copy from it, with the citation, and when the note is
irrelevant, ignore it.  So the examples are built with the *real* retriever, exactly as chat will use it:

  rag_poem    "Do you have lines about a storm at sea?"  + note = the retrieved passage  ->  quote it with its citation
  rag_notes   "Who was Hector?" / "Why does the Fasti stop at June?" + note               ->  say what the note says
  rag_ignore  ordinary questions where the retriever fired on something unrelated, or a distractor was added
              -> answer normally, as if the note were not there
  rag_multi   the app now hands the model up to three notes: the right one next to a weaker runner-up  -> use the one that answers
  rag_gap     the note covers part of the question  -> say what it says, then admit the rest is not in the notes

A slice of entries is held out (never used as a training note, never retrievable while building examples); `python -m
ovid library eval` then tests the model on those, with the library on and off.
"""
from __future__ import annotations

import hashlib
import json
import random
import re

from . import library as L
from .convo import Ex
from .library import Entry, Library


def is_held_out(entry_id: str, frac: float) -> bool:
    h = int(hashlib.md5(entry_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


# ------------------------------------------------------------------------------------------
# answers: extractive and in voice
# ------------------------------------------------------------------------------------------
def answer_for(e: Entry, rng: random.Random) -> str:
    c = e.cite.replace(" (English translation)", "").replace(" (Latin and English)", "")
    if e.kind == "poem_lat":
        return rng.choice(["In {c} I wrote:\n{b}", "These lines are from {c}:\n{b}", "{c}:\n{b}\nThose are my own words.",
                           "I remember these lines of mine, from {c}:\n{b}"]).format(c=c, b=e.lat)
    if e.kind == "poem_eng":
        return rng.choice(["In {c} I wrote, in English dress:\n{b}", "From {c}, in translation:\n{b}",
                           "Here is a passage from {c}, in English:\n{b}"]).format(c=c, b=e.eng)
    if e.kind == "poem_pair":
        return rng.choice(["{c}:\n{lat}\nIn English: {eng}", "I wrote, in {c}:\n{lat}\nIn English: {eng}"]).format(
            c=c, lat=e.lat, eng=e.eng)
    if e.kind == "myth":
        return rng.choice(["", "", "I know that name. ", "Ah, that one. "]) + e.text
    if e.kind == "opinion":
        return rng.choice(["On that I have this view: ", "Here is the view on record: ", ""]) + e.text
    return rng.choice(["", "", "From my notes: ", "Here is what I have: "]) + e.text


# ------------------------------------------------------------------------------------------
# questions generated from an entry
# ------------------------------------------------------------------------------------------
_WORDS = re.compile(r"[A-Za-z]{4,}")


def _telling_words(lib: Library, text: str, k: int = 3) -> list[str]:
    """The k rarest ordinary words of a passage, as they are spelled in it."""
    seen = {}
    for w in _WORDS.findall(text):
        t = L.stem(w.lower())
        if t in lib.df and t not in L._STOP and t not in L._ASK:
            seen.setdefault(t, w.lower())
    ranked = sorted(seen, key=lambda t: -lib.idf(t))
    return [seen[t] for t in ranked[:k]]


_POEM_Q = ["Do you have lines about {a} and {b}?", "What did you write about {a} and {b}?", "Quote your lines on {a} and {b}.",
           "Where do you mention {a} and {b}?", "Recite something about {a} and {b}.", "Is there a passage with {a} and {b}?",
           "Show me a passage about {a} and {b}.", "Tell me what you wrote about {a} and {b}."]
_LAT_Q = ['Where do you use the words "{a}" and "{b}"?', 'Quote the lines with "{a}" and "{b}".',
          'Which lines of yours have "{a}" and "{b}"?']


def questions_for(lib: Library, e: Entry, rng: random.Random, n: int = 1) -> list[str]:
    if e.kind in ("poem_eng", "poem_pair"):
        w = _telling_words(lib, e.eng)
        if len(w) >= 2:
            return [rng.choice(_POEM_Q).format(a=w[0], b=w[1]) for _ in range(n)]
        return []
    if e.kind == "poem_lat":
        out = []
        g = _telling_words(lib, e.gloss, 6)                       # English words from the gloss ...
        if len(g) >= 2 and rng.random() < 0.6:
            a, b = rng.sample(g, 2)
            out.append(rng.choice(_POEM_Q).format(a=a, b=b))
        lw = _telling_words(lib, e.lat, 3)                         # ... or the Latin words themselves
        if len(lw) >= 2:
            out.append(rng.choice(_LAT_Q).format(a=lw[0], b=lw[1]))
        return out[:n] if out else []
    t = e.title
    qs = list(e.q)
    if e.kind == "myth":
        qs += [f"Who was {t}?", f"Tell me about {t}.", f"What do you know of {t}?"]
    elif t.rstrip().endswith("?"):
        qs.append(t)
    else:
        low = t[0].lower() + t[1:]
        qs += [f"Tell me about {low}.", f"What do you know about {low}?", f"{t}?"]
        if e.kind == "opinion":
            qs += [f"What do you think about {low}?", f"What is your view on {low}?"]
    for tag in e.tags[:3]:
        qs.append(rng.choice([f"What can you tell me about {tag}?", f"What do you say about {tag}?"]))
    rng.shuffle(qs)
    return qs[:max(n, 1)] if n else qs


# ------------------------------------------------------------------------------------------
_GAP_Q = ["Tell me more about {t}, with every detail you remember.", "Give me exact dates and numbers for {t}.", "Who else was involved in {t}, and what did they say?",
          "What happened right after {t}? Be specific.", "Can you tell me everything about {t}, including the small details?"]
_GAP_A = ["{first} Beyond that my notes say nothing, and I will not invent what I do not have.",
          "That much I can tell you: {first} The rest is not in my notes, so I will not guess at it.",
          "What my notes give me is this: {first} I have no more detail than that, and I would sooner say so than make something up."]


def build_rag(base: dict[str, list[Ex]], rng: random.Random, holdout: float = 0.1, n_poem: int = 1800,
              n_ignore: int = 1400, lib: Library | None = None, n_multi: int = 700, n_gap: int = 300) -> dict[str, list[Ex]]:
    lib = lib or L.load(rebuild=True)
    held = {e.id for e in lib.entries if is_held_out(e.id, holdout)} if holdout > 0 else set()
    L.HOLDOUT_FILE.write_text(json.dumps(sorted(held)), encoding="utf8")
    poems = [e for e in lib.entries if e.kind.startswith("poem") and e.id not in held]
    notes = [e for e in lib.entries if not e.kind.startswith("poem") and e.id not in held]
    openers = [ex.turns[0] for ex in base.get("persona", []) if ex.turns[0][0].lower().startswith(("hello", "hi", "who are you", "how are you"))]
    out: dict[str, list[Ex]] = {"rag_poem": [], "rag_notes": [], "rag_ignore": [], "rag_multi": [], "rag_gap": [], "look": []}

    def add(cat: str, q: str, e_for_answer: Entry, hit: L.Hit | None = None) -> None:
        hits = [hit] if hit else lib.retrieve_many(q, k=3, exclude=held)         # the same notes the app would hand over
        if not hits:
            return
        hit = hits[0]
        turn = (q, answer_for(hit.entry, rng), L.join_notes(hits))
        turns = [turn]
        if openers and rng.random() < 0.25:                    # sometimes mid-conversation
            turns = [rng.choice(openers)[:2], turn]
        out[cat].append(Ex(turns, f"rag:{hit.entry.id}"))

    rng.shuffle(poems)
    for e in poems[:n_poem]:
        for q in questions_for(lib, e, rng, 1):
            add("rag_poem", q, e)
    for e in notes:                                            # your notes, myths, stats: several phrasings each
        for q in questions_for(lib, e, rng, 0)[:6]:
            for _ in range(2 if not e.kind == "myth" else 1):
                add("rag_notes", q, e)

    # --- several notes at once: the right one next to a runner-up (or a plain distractor), in either order
    own = [e for e in notes if e.kind not in ("stat",)]
    rng.shuffle(own)
    for e in own[:n_multi]:
        qs = questions_for(lib, e, rng, 0)
        if not qs:
            continue
        q = rng.choice(qs)
        hits = lib.search(q, k=4, exclude=held)
        if not hits or hits[0].entry.id != e.id or not hits[0].ok():
            continue
        extra = [h.entry for h in hits[1:] if h.entry.id != e.id and h.entry.kind != "stat"][:2] or [rng.choice(own)]
        extra = [x for x in extra if x.id != e.id][:rng.randint(1, 2)]
        if not extra:
            continue
        ordered = [e] + extra
        rng.shuffle(ordered)
        out["rag_multi"].append(Ex([(q, answer_for(e, rng), L.NOTE_SEP.join(x.note() for x in ordered))], f"multi:{e.id}"))

    # --- a note that answers only part of the question
    for e in own:
        if len(out["rag_gap"]) >= n_gap:
            break
        first = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", e.body).strip())[0].strip()
        t = e.title.rstrip("?.! ")
        if not first or len(first) < 25 or not t:
            continue
        low = t[0].lower() + t[1:]
        q = rng.choice(_GAP_Q).format(t=low)
        hit = lib.retrieve(q, exclude=held)
        if hit and hit.entry.id == e.id:
            out["rag_gap"].append(Ex([(q, rng.choice(_GAP_A).format(first=first), e.note())], f"gap:{e.id}"))

    # --- negatives: the retriever fired (or a distractor is present) but the note does not answer the question
    pool = [ex for cat in ("persona", "threads", "dialogue", "offtopic", "confused", "latin_dict", "english", "recite")
            for ex in base.get(cat, [])]
    rng.shuffle(pool)
    spurious = 0
    for ex in pool:
        t = ex.turns[0]
        hits = lib.retrieve_many(t[0], k=3, exclude=held)
        hit = hits[0] if hits else None
        if hit and hit.entry.kind.startswith("poem") or (hit and hit.entry.kind == "myth"):
            out["rag_ignore"].append(Ex([(t[0], t[1], L.join_notes(hits))] + list(ex.turns[1:]), f"ign:{ex.group}"))
            spurious += 1
        if spurious >= n_ignore // 2:
            break
    unrelated = [e for e in poems + [x for x in notes if x.kind == "myth"]]
    for ex in pool[: n_ignore]:
        t = ex.turns[0]
        if len(t) > 2 or not unrelated:
            continue
        d = rng.choice(unrelated)
        if t[0] and not set(L.terms(t[0], query=True)) & set(L.terms(d.body)):       # really unrelated
            out["rag_ignore"].append(Ex([(t[0], t[1], d.note())] + list(ex.turns[1:]), f"dis:{ex.group}"))

    # --- "look first": given a question and a list of possibly-relevant subjects, pick what to read (or nothing)
    from .qwen_data import LOOK_SYSTEM, look_user, look_answer

    def look_ex(q: str, cands: list, picks: list[int], tag: str) -> None:
        out["look"].append(Ex([(look_user(q, cands), look_answer(picks), None, LOOK_SYSTEM)], f"look:{tag}"))

    seeded = notes[:]
    rng.shuffle(seeded)
    pos_pool = seeded + poems[: max(600, len(seeded))]
    for e in pos_pool:
        qs = questions_for(lib, e, rng, 0)[:2] or (questions_for(lib, e, rng, 1) if e.kind.startswith("poem") else [])
        for q in qs[:1 if e.kind.startswith("poem") else 2]:
            cands = lib.subjects(q, n=6, exclude=held)
            idx = [i + 1 for i, h in enumerate(cands) if h.entry.id == e.id]
            if not idx:
                continue
            picks = idx[:1]
            for i, h in enumerate(cands, 1):                    # a second subject that is genuinely about the same thing
                if i != idx[0] and len(picks) < 2 and h.ok() and h.entry.kind == e.kind and h.score >= 0.6 * cands[idx[0] - 1].score:
                    picks.append(i)
            look_ex(q, cands, sorted(picks), e.id)
    n_pos = len(out["look"])
    n_none_max = max(20, int(0.45 * n_pos))                     # "none" is the minority: the model is meant to look
    for ex in pool:
        t = ex.turns[0]
        if len(out["look"]) - n_pos >= n_none_max:
            break
        if not t[0] or len(t) > 2:
            continue
        cands = lib.subjects(t[0], n=6, exclude=held)
        if not cands or cands[0].ok():                          # nothing to decide, or it really is about the library: not a "none"
            continue
        look_ex(t[0], cands, [], f"none:{ex.group}")
    return out
