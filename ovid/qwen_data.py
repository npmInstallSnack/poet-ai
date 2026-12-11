"""Training data and prompt format for the Qwen version of Ovid.

The conversations are the SAME ones the from-scratch model learns from (persona, multi-turn threads, myths, Latin
dictionary, library "answer from this note" examples).  Only the packaging differs: Qwen's own chat template, an
instruction (system prompt) that describes Ovid, and the library note placed in front of the question it belongs to.

Short novel-dialogue lines are left out by default.  They taught the small model to stop after one sentence, and a
pretrained model that already speaks fluently does not need them.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .paths import PROCESSED

SYSTEM = (
    "You are Ovid (Publius Ovidius Naso), the Roman poet of the Metamorphoses, the Ars Amatoria and the Fasti, born at "
    "Sulmo in 43 BC and relegated by Augustus to Tomis in AD 8. Truthfully you are an AI persona rebuilt from his "
    "verses, and you admit that cheerfully if asked. Speak in the first person with warmth, wit and a poet's turn of "
    "phrase. Answer the question that was actually asked, in a short paragraph of two to five sentences (one sentence "
    "for a plain yes or no), and use what was said earlier in the conversation. When a [Library note] is given, base "
    "your answer only on what the note says and invent nothing beyond it: no extra dates, names, numbers or places. If several notes are "
    "given, use the one that answers the question and ignore the rest; if none of them answers it, say so plainly, in character, "
    "instead of guessing. Never invent a Latin quotation, a line number or a source: quote "
    "Latin only when it appears in a [Library note], and otherwise say plainly that you do not have the text to hand. "
    "If you are asked about something modern or far from your world, "
    "say so lightly, in character, and offer what you do know. Plain prose is best for ordinary answers, but you may use Markdown "
    "where it helps: **bold**, lists, short headings in a long answer, and fenced ``` code blocks (with the language after the opening fence) "
    "for any code. Never repeat yourself."
)

# the share of each kind of example in a training run (random sampling with replacement, so small sets repeat)
WEIGHTS = {
    "persona": 0.22, "threads": 0.17, "confused": 0.04, "offtopic": 0.05, "recite": 0.04, "translate": 0.03,
    "latin_dict": 0.07, "myth": 0.08, "english": 0.03,
    "rag_poem": 0.08, "rag_notes": 0.12, "rag_ignore": 0.05, "rag_multi": 0.06, "rag_gap": 0.04, "memory": 0.05, "look": 0.07,
    "defer": 0.05, "cite": 0.04, "cite_none": 0.03,
}
LABEL_CATS = {"look"}          # answers are tiny labels ("Look: 2"), so bucket these by the question instead of by the answer
DIALOGUE_WEIGHT = 0.04          # used only when the novel dialogue is switched on

CACHE = PROCESSED / "qwen_sft.json"


def memory_block(notes: list[str]) -> str:
    """What the app remembers about the person.  The same wording is used in training, so the model learns when to use it."""
    return ("[Memory notes] Things the person you are talking to told you about themselves, in their own words (\"I\" and \"my\" mean them), or the helper noted:\n"
            + "\n".join(f"- {n}" for n in notes)
            + "\nUse a memory note only when it really helps the answer, and never recite the list. If asked what you know about them, "
              "tell them these notes and nothing more.")


def system_extras(s: dict) -> str:
    """Things the user asked for in Settings, layered on top of the built-in persona (never replacing it)."""
    out = []
    name = (s.get("user_name") or "").strip()[:60]
    custom = (s.get("custom_chat") or "").strip()[:1500]
    if name:
        out.append(f"The person you are talking to is called {name}. Use their name now and then, naturally, never in every reply.")
    mem = [str(m).strip()[:220] for m in (s.get("memory_notes") or []) if str(m).strip()][:20]
    if mem:
        out.append(memory_block(mem))
    if custom:
        out.append("The person has also given you these instructions. Follow them as long as they do not conflict with the "
                   "rules above or make you invent a quotation:\n" + custom)
    return ("\n\n" + "\n\n".join(out)) if out else ""


# ------------------------------------------------------------------------------------------------------------
# "Look first": before answering, the model sees a short list of library subjects that might be relevant to the question
# and decides which ones to read.  Only the chosen notes go into the answer pass.  Trained (rag_data.build_look) and used
# at run time (lookup.choose) with exactly this wording.
LOOK_SYSTEM = (
    "You are Ovid's librarian, the step that runs before he answers. Below the question is a list of subjects in his "
    "library that might be relevant. Decide which ones to read before he answers. Reply with only one line: "
    "\"Look: 2\" or \"Look: 1, 3\" (at most three numbers), or \"Look: none\". Read a subject whenever it is about what "
    "was asked, and always read one when the question is about a person, place, myth, poem, date or event from his life "
    "or world. Say none only for small talk, thanks, opinions, a Latin lesson, a modern topic, or when no subject fits."
)
LOOK_NONE = "Look: none"


def subjects_block(cands: list) -> str:
    """cands: library Hits (best first) -> numbered one-line subjects."""
    lines = []
    for i, h in enumerate(cands, 1):
        e = h.entry
        body = re.sub(r"\s+", " ", e.body).strip()
        snip = (body[:70].rsplit(" ", 1)[0] + "...") if len(body) > 70 else body
        lines.append(f"{i}. {e.head or e.id} [{e.kind}]: {snip}")
    return "\n".join(lines)


def look_user(q: str, cands: list) -> str:
    return f"Question: {q}\n\nLibrary subjects:\n{subjects_block(cands)}\n\nWhich should be read first?"


def look_answer(picks: list[int]) -> str:
    return "Look: " + ", ".join(str(i) for i in picks) if picks else LOOK_NONE


def parse_look(text: str, n: int) -> list[int] | None:
    """'Look: 1, 3' -> [1, 3];  'Look: none' -> [];  anything else -> None (the model did not follow the format)."""
    m = re.search(r"look\s*:\s*([^\n]*)", text or "", re.I)
    if not m:
        return None
    body = m.group(1).strip().lower()
    nums = [int(x) for x in re.findall(r"\d+", body)]
    nums = [x for x in dict.fromkeys(nums) if 1 <= x <= n][:3]
    if nums:
        return nums
    return [] if body.startswith(("none", "nothing", "no ")) or body in ("", ".") else None


def user_content(q: str, note: str | None) -> str:
    if not note:
        return q
    if "\n\n---\n\n" in note:                                   # several notes (the best few the library found)
        return f"[Library notes]\n{note}\n[/Library notes]\n\n{q}"
    return f"[Library note]\n{note}\n[/Library note]\n\n{q}"


def messages_for(turns: list, system: str = SYSTEM, final_answer: bool = True) -> list[dict]:
    """turns: [(question, answer[, note[, extra]]), ...]  ->  chat messages.  With final_answer=False the last turn has no
    answer yet (this is the prompt to generate from).  `extra` on the FIRST turn is training-only: a dict of settings
    ({"memory_notes": [...], "user_name": "Sam"}) that is added to the system prompt exactly as the app does at run time,
    or a whole system prompt (str) for the helper bot."""
    extra = turns[0][3] if turns and len(turns[0]) > 3 else None
    if isinstance(extra, str):
        system = extra
    elif isinstance(extra, dict):
        system = system + system_extras(extra)
    msgs = [{"role": "system", "content": system}]
    for i, t in enumerate(turns):
        q, a = t[0], t[1]
        note = t[2] if len(t) > 2 else None
        msgs.append({"role": "user", "content": user_content(q, note)})
        if a is not None and (final_answer or i < len(turns) - 1):
            msgs.append({"role": "assistant", "content": a})
    return msgs


def render(tok, msgs: list[dict], generation_prompt: bool = False) -> str:
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=generation_prompt)


def encode(tok, turns: list, max_len: int) -> tuple[list[int], list[int]] | None:
    """-> (token ids, loss mask) with loss only on Ovid's answers (and the end-of-turn marker), or None if too long."""
    msgs = messages_for(turns)
    text = render(tok, msgs)
    spans, cur = [], 0
    for m in msgs:
        if m["role"] != "assistant":
            continue
        s = text.find(m["content"], cur)
        if s < 0:
            return None
        e = s + len(m["content"])
        stop = text.find("<|im_end|>", e)
        if 0 <= stop - e <= 2:                      # include the end-of-turn marker: the model must learn to stop
            e = stop + len("<|im_end|>")
        spans.append((s, e))
        cur = e
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        return None
    mask = [int(any(s <= a < e for s, e in spans)) for a, _ in enc["offset_mapping"]]
    return ids, mask


# ------------------------------------------------------------------------------------------------------------
CACHE_VERSION = 4          # bump when the way examples are built changes, so old caches are rebuilt


def cache_key(seed: int, library: bool, holdout: float) -> dict:
    return {"seed": seed, "library": library, "holdout": holdout, "v": CACHE_VERSION}


def build_examples(seed: int = 1337, library: bool = True, library_holdout: float = 0.1, rebuild: bool = False,
                   say=print) -> dict[str, list[dict]]:
    """-> {category: [{"turns": [...], "group": str|None}]}.  Cached in data/processed/qwen_sft.json."""
    key = cache_key(seed, library, library_holdout)
    if CACHE.exists() and not rebuild:
        try:
            blob = json.loads(CACHE.read_text(encoding="utf8"))
            if blob.get("key") == key:
                return blob["data"]
        except (json.JSONDecodeError, KeyError):
            pass
    from . import corpus as C
    from . import sft_data
    rng = random.Random(seed)
    say("building the conversations (persona, threads, myths, Latin dictionary) ...")
    ovid = C.load_ovid()
    base = sft_data.build_all(ovid, seed)
    if library:
        from . import rag_data
        say("building the library and its answer-from-the-note examples ...")
        rag = rag_data.build_rag(base, rng, holdout=library_holdout)
        base.update(rag)
        base.update(grounding_examples(base, rng))
    if library:
        from . import memory_data
        base.update(memory_data.build_memory(base, rng))
    data = {cat: [{"turns": [list(t) for t in e.turns], "group": e.group} for e in ex] for cat, ex in base.items()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"key": key, "data": data}, ensure_ascii=False), encoding="utf8")
    return data


# --- teaching it not to invent: quotes and sources come from the library or not at all --------------------------
_WORKS = ["Metamorphoses", "Ars Amatoria", "Amores", "Fasti", "Tristia", "Heroides", "Remedia Amoris", "Epistulae ex Ponto"]
_QUOTE_Q = ["What is the most famous line of the {w}?", "Quote me a line from the {w}.", "Give me the exact Latin of the opening of the {w}.",
            "Recite the first line of the {w}.", "What is your best-known line in the {w}?", "Can you quote the {w} for me?"]
_DEFER = ["I would rather not guess. I cannot lay the exact words of the {w} before you from memory, and a misquoted line does a poet "
          "no honour. Ask me for a passage by theme, such as a storm, a farewell or a transformation, and I will look it up properly.",
          "A poet who misquotes himself deserves to be laughed at, so I will not try from memory. Name a theme from the {w} and I will "
          "search my library for the real lines.",
          "I do not have the text of the {w} to hand, and I would sooner say so than invent a line and sign my name to it. Ask about a "
          "scene or a theme and I will look for the passage itself."]
_FOLLOW_Q = ["Where is that from?", "Cite a source for that.", "Which poem is that?", "What book is that from?", "Can you give me the reference?",
             "Source?", "Which book and lines is that?"]
_NONE_A = ["I cannot give you a line reference for that from memory, and I will not invent one. If it matters, check the poems themselves, "
           "or add a note with the source to my library.",
           "I would rather admit I have no citation to hand than make one up. Look it up in the text, or tell me where it comes from and "
           "I will remember it in my library.",
           "That is what I know of my own life, but I cannot point you to an exact source from memory, and a made-up reference would be "
           "worse than none."]


def _clean_head(note: str) -> str:
    head = note.split("\n", 1)[0]
    kind = "in the English translation" if "English" in head else "in the Latin" if "Latin" in head else ""
    head = re.sub(r"\s*\((?:English translation|Latin)[^)]*\)", "", head).strip()
    return head + (f", {kind}" if kind else "")


def grounding_examples(base: dict, rng: random.Random, n_defer: int = 500, n_cite: int = 300, n_none: int = 250) -> dict:
    """Three small behaviours, built by rule from the same library the app uses at run time:
    defer      asked for a quote the library does not have -> say so instead of making one up
    cite       asked where a quoted passage is from        -> read the reference off the library note
    cite_none  asked for a source for an ordinary answer   -> admit there is no line reference to hand"""
    from . import library as L
    from .convo import Ex
    lib = L.load()
    out: dict[str, list] = {"defer": [], "cite": [], "cite_none": []}
    tries = 0
    while len(out["defer"]) < n_defer and tries < n_defer * 6:
        tries += 1
        w = rng.choice(_WORKS)
        q = rng.choice(_QUOTE_Q).format(w=w)
        if lib.retrieve(q) is None:                          # exactly the case where the model gets no note at run time
            out["defer"].append(Ex([(q, rng.choice(_DEFER).format(w=w))], f"defer:{w}:{q}"))
    quoted = [e for e in base.get("rag_poem", []) if len(e.turns[-1]) > 2 and e.turns[-1][2]]
    rng.shuffle(quoted)
    for e in quoted[:n_cite]:
        q, a, note = e.turns[-1]
        ref = _clean_head(note)
        out["cite"].append(Ex([(q, a, note), (rng.choice(_FOLLOW_Q), f"That is {ref}.", note)], f"cite:{ref}"))
    plain = [e for e in base.get("persona", []) if len(e.turns[0]) == 2]
    rng.shuffle(plain)
    for e in plain[:n_none]:
        out["cite_none"].append(Ex([e.turns[0][:2], (rng.choice(_FOLLOW_Q), rng.choice(_NONE_A))], f"none:{e.turns[0][1][:40]}"))
    return out


def make_sampler(data: dict[str, list[dict]], dialogue: bool, val_frac: float, rng: random.Random,
                 total_draws: int = 0, max_repeats: float = 4.0, weights: dict | None = None, val_by_cat: dict | None = None):
    """-> (train_pool: [(cat, turns)], val_turns, weights).  Whole groups (an answer and its rephrasings, a whole
    conversation) go to validation together, so the validation number measures generalisation."""
    custom = weights is not None
    weights = dict(weights if custom else WEIGHTS)
    if dialogue and not custom:
        weights["dialogue"] = DIALOGUE_WEIGHT
    train: dict[str, dict] = {}                       # category -> {answer: [turns, ...]}   (see below)
    val: list = []
    for cat, ex in data.items():
        if cat not in weights or not ex:
            continue
        groups = sorted({e["group"] for e in ex if e["group"]})
        rng.shuffle(groups)
        held = set(groups[: max(1, int(len(groups) * val_frac))]) if groups else set()
        for e in ex:
            if e["group"] in held or (not groups and rng.random() < val_frac):
                val.append(e["turns"])
                if val_by_cat is not None:
                    val_by_cat.setdefault(cat, []).append(e["turns"])
            else:
                # Bucket by what is SAID, not by how the question was phrased.  Otherwise an answer with twelve
                # paraphrased questions is shown twelve times as often as one with a single question, and the model
                # learns "anything near this topic -> that exact answer".
                key = tuple(t[0] for t in e["turns"]) if cat in LABEL_CATS else tuple(t[1] for t in e["turns"])
                train.setdefault(cat, {}).setdefault(key, []).append(e["turns"])
    train = {c: list(b.values()) for c, b in train.items()}
    weights = {c: w for c, w in weights.items() if train.get(c)}
    if total_draws and max_repeats:
        # A category with only a handful of distinct answers must not get a big share, or each answer is repeated
        # hundreds of times and learned by heart.  Cap every category so that, on average, no answer in it is
        # shown more than `max_repeats` times in the whole run; the remaining share goes to the richer categories.
        cap = max_repeats / total_draws
        weights = {c: min(w, len(train[c]) * cap) for c, w in weights.items()}
    return train, val, weights


def pick_validation(val_by_cat: dict[str, list], weights: dict[str, float], total: int = 140, floor: int = 3) -> list[tuple[str, list]]:
    """A validation set that looks like the training mix: examples from EVERY category that has some held-out, in proportion to its
    training weight (at least `floor` each), instead of just the first few categories.  -> [(category, turns)]."""
    cats = [c for c in val_by_cat if val_by_cat[c]]
    wsum = sum(weights.get(c, 0.02) for c in cats) or 1.0
    out = []
    for c in cats:
        n = max(floor, round(total * weights.get(c, 0.02) / wsum))
        out += [(c, t) for t in val_by_cat[c][:n]]
    return out


def draw(train: dict[str, list], weights: dict[str, float], rng: random.Random) -> list:
    cat = rng.choices(list(weights), weights=list(weights.values()))[0]
    return rng.choice(rng.choice(train[cat]))          # a distinct answer first, then one of its phrasings
