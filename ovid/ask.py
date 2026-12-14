"""Build the exact prompt chat uses, so chat, the retrain demo and `library eval` all agree with training.

    history = [(question, answer, note_or_None), ...]
    <|myth|> note <|user|> question <|ovid|> answer <|end|>   (note only when the library found something good)
"""
from __future__ import annotations

import re

import torch

from . import tokenizer as T


def turn_text(q: str, a: str | None, note: str | None) -> str:
    s = (f"<|myth|>{note}" if note else "") + f"<|user|>{q}<|ovid|>"
    return s if a is None else s + f"{a}<|end|>"


_FOLLOW = re.compile(r"\b(cite|citation|sources?|references?|where (?:is|was|does|did|do) (?:that|this|it)|"
                     r"(?:which|what) (?:poem|book|work|line)|exact (?:latin|words|line)|quote (?:that|it)|"
                     r"translate (?:that|it|this)|what (?:does|did) (?:that|it|this) mean|say (?:that|it) in latin)\b", re.I)


# "that", "this one", "in English", "tell me more": a question that only makes sense next to the last answer
_DEIXIS = re.compile(r"\b(?:that|this|it|those|these|them|one|above|again)\b|\bin (?:english|latin|plain english|simple terms)\b|"
                     r"\b(?:translat\w*|mean(?:s|ing)?|explain|elaborate|continue|go on|more|simpler|shorter|longer|rephrase|repeat|paraphrase)\b", re.I)


def is_follow_up(history, line: str) -> bool:
    """Is `line` about the previous answer (so it must be searched together with it)?"""
    if not history or len(line.split()) > 12:
        return False
    if _FOLLOW.search(line):
        return True
    if not _DEIXIS.search(line):
        return False
    from .library import terms
    names = re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}", line)     # a name in the middle ("...like in Tomis?") is a new topic
    return not names and len(terms(line, query=True)) <= 1      # "what is that in english", "tell me more about this one"


NO_POEMS = "nopoemsmarker"                 # tells library.about_work: a question about the work, give notes not passages


def retrieval_query(history, line: str) -> str:
    """"Cite a source for that" or "what is that in English" means nothing on its own: look up what Ovid just said (and
    the passage it quoted), not the follow-up words."""
    if is_follow_up(history, line):
        from .library import WORK_ALIASES, _WANTS_TEXT, personal
        prev_q, prev_a = history[-1][0], history[-1][1]
        works = list(dict.fromkeys(name for pat, name in WORK_ALIASES if re.search(pat, f"{prev_q} {prev_a}", re.I)))
        if works and not _WANTS_TEXT.search(line) and not _WANTS_TEXT.search(prev_a) and not personal(f"{prev_q} {line}"):
            # "Was it successful?" after an answer about the Amores: ask about the work, not about the words of the answer
            return f"{' '.join(works[:2])} {prev_q} {line} {NO_POEMS}"
        return f"{prev_a} {line}"
    return line


def make_prompt(history, line: str, lib, tok, block: int, max_new: int, memory: int = 6, exclude=None):
    """-> (prompt, hit).  Drops the oldest exchanges until prompt + answer fit the model's window."""
    hit = lib.retrieve(retrieval_query(history, line), exclude=exclude) if lib is not None else None
    note = hit.entry.note() if hit else None
    recent = list(history[-memory:]) if memory else []
    while True:
        prompt = "".join(turn_text(q, a, n) for q, a, n in recent) + turn_text(line, None, note)
        if not recent or len(tok.encode(prompt).ids) + max_new <= block:
            return prompt, hit
        recent = recent[1:]


def reply(model, tok, device, prompt: str, max_new: int = 200, temperature: float = 0.7, top_k: int = 40,
          on_token=None, repetition_penalty: float = 1.0) -> str:
    ids = torch.tensor([tok.encode(prompt).ids], device=device)
    out = model.generate(ids, max_new_tokens=max_new, temperature=temperature, top_k=top_k,
                         repetition_penalty=repetition_penalty, stop_ids=(T.END, T.EOS, T.USER), on_token=on_token)
    return tok.decode(out).strip()
