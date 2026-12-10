"""Byte-level BPE tokenizer trained on *our* corpus (Latin + English + dictionary text).

Byte-level means no <unk>: any Latin, English or accented character can be encoded.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# order matters: ids are assigned in this order
SPECIAL = [
    "<|pad|>",      # 0  padding (never predicted)
    "<|eos|>",      # 1  end of document
    "<|latin|>",    # 2  Latin Ovid
    "<|english|>",  # 3  English translations of Ovid
    "<|pair|>",     # 4  Latin + English side by side
    "<|dict|>",     # 5  dictionary text
    "<|myth|>",     # 6  mythology / biography reference
    "<|grammar|>",  # 7  Latin grammar
    "<|book|>",     # 8  general English books
    "<|user|>",     # 9  chat: the person talking
    "<|ovid|>",     # 10 chat: Ovid answering
    "<|end|>",      # 11 chat: end of Ovid's turn
]
PAD, EOS, LATIN, ENGLISH, PAIR, DICT, MYTH, GRAMMAR, BOOK, USER, OVID, END = range(len(SPECIAL))


def train_tokenizer(texts: Iterable[str], vocab_size: int, path: Path) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return tok


def load_tokenizer(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def encode(tok: Tokenizer, text: str) -> list[int]:
    """Encode text, understanding the literal special-token strings (e.g. '<|latin|>')."""
    return tok.encode(text).ids


def decode(tok: Tokenizer, ids: list[int], skip_special: bool = False) -> str:
    return tok.decode(ids, skip_special_tokens=skip_special)
