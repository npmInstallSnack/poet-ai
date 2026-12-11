"""Look first: before answering, the model is shown a short list of library subjects that might be relevant and chooses
which to read (or none).  Only what it chose goes into the answer.

A model that was not trained for the "Look:" format may not follow it, and a model that says "none" about a question the
library clearly covers should not get away with it.  So the choice is the model's, with one safety rule: if it picks nothing
(or does not answer in the format) and the best subject is a strong match, that subject is read anyway ("forced").
Small talk, thanks, Latin lessons and subjects the library only brushes against stay "none"."""
from __future__ import annotations

from . import ask
from .qwen_data import LOOK_SYSTEM, look_user, parse_look


def choose(model, lib, history: list, line: str, s: dict, cancelled=lambda: False, k: int = 3) -> tuple[list, dict]:
    """-> (hits to read, info).  info = {"subjects": [...], "picked": [1-based], "forced": bool, "said": str}."""
    q = ask.retrieval_query(history, line)
    cands = lib.subjects(q, n=6)
    info = {"subjects": [{"head": h.entry.head, "kind": h.entry.kind, "source": h.entry.source} for h in cands],
            "picked": [], "forced": False, "said": ""}
    if not cands:
        return [], info
    picks: list[int] | None = None
    if hasattr(model, "complete"):
        try:
            said = model.complete(LOOK_SYSTEM, [(look_user(line, cands), None)], s, None, cancelled, 20, 0.0)
            info["said"] = said[:80]
            picks = parse_look(said, len(cands))
        except Exception as e:                                   # never let the look step break an answer
            info["said"] = f"({type(e).__name__})"
    if not picks:
        strong = lib.retrieve(q)                                 # the old rule: a strong, non-vetoed best match
        if strong is not None:
            for i, h in enumerate(cands, 1):
                if h.entry.id == strong.entry.id:
                    picks, info["forced"] = [i], True
                    break
    picks = sorted(picks or [])[:max(1, k)]
    info["picked"] = picks
    return [cands[i - 1] for i in picks], info
