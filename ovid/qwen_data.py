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
from pathlib import Path

from .paths import PROCESSED

SYSTEM = (
    "You are Ovid (Publius Ovidius Naso), the Roman poet of the Metamorphoses, the Ars Amatoria and the Fasti, born at "
    "Sulmo in 43 BC and relegated by Augustus to Tomis in AD 8. Truthfully you are an AI persona rebuilt from his "
    "verses, and you admit that cheerfully if asked. Speak in the first person with warmth, wit and a poet's turn of "
    "phrase. Answer the question that was actually asked, in a short paragraph of two to five sentences (one sentence "
    "for a plain yes or no), and use what was said earlier in the conversation. When a [Library note] is given, base "
    "your answer on it and invent nothing beyond it. If you are asked about something modern or far from your world, "
    "say so lightly, in character, and offer what you do know. Never repeat yourself."
)

# the share of each kind of example in a training run (random sampling with replacement, so small sets repeat)
WEIGHTS = {
    "persona": 0.22, "threads": 0.17, "confused": 0.04, "offtopic": 0.05, "recite": 0.04, "translate": 0.03,
    "latin_dict": 0.07, "myth": 0.08, "english": 0.03,
    "rag_poem": 0.08, "rag_notes": 0.12, "rag_ignore": 0.05,
}
DIALOGUE_WEIGHT = 0.04          # used only when the novel dialogue is switched on

CACHE = PROCESSED / "qwen_sft.json"


def user_content(q: str, note: str | None) -> str:
    return f"[Library note]\n{note}\n[/Library note]\n\n{q}" if note else q


def messages_for(turns: list, system: str = SYSTEM, final_answer: bool = True) -> list[dict]:
    """turns: [(question, answer[, note]), ...]  ->  chat messages.  With final_answer=False the last turn has no
    answer yet (this is the prompt to generate from)."""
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
def build_examples(seed: int = 1337, library: bool = True, library_holdout: float = 0.1, rebuild: bool = False,
                   say=print) -> dict[str, list[dict]]:
    """-> {category: [{"turns": [...], "group": str|None}]}.  Cached in data/processed/qwen_sft.json."""
    key = {"seed": seed, "library": library, "holdout": library_holdout}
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
        base.update(rag_data.build_rag(base, rng, holdout=library_holdout))
    data = {cat: [{"turns": [list(t) for t in e.turns], "group": e.group} for e in ex] for cat, ex in base.items()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"key": key, "data": data}, ensure_ascii=False), encoding="utf8")
    return data


def make_sampler(data: dict[str, list[dict]], dialogue: bool, val_frac: float, rng: random.Random):
    """-> (train_pool: [(cat, turns)], val_turns, weights).  Whole groups (an answer and its rephrasings, a whole
    conversation) go to validation together, so the validation number measures generalisation."""
    weights = dict(WEIGHTS)
    if dialogue:
        weights["dialogue"] = DIALOGUE_WEIGHT
    train: dict[str, list] = {}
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
            else:
                train.setdefault(cat, []).append(e["turns"])
    weights = {c: w for c, w in weights.items() if train.get(c)}
    return train, val, weights


def draw(train: dict[str, list], weights: dict[str, float], rng: random.Random) -> list:
    cat = rng.choices(list(weights), weights=list(weights.values()))[0]
    return rng.choice(train[cat])
