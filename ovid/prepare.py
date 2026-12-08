"""raw downloads  ->  clean text  ->  tokenizer  ->  token files for training.

    python -m ovid prepare [--vocab-size 4096] [--block-size 512]

Outputs (all in data/processed/):
    tokenizer.json            the BPE tokenizer
    pretrain/<source>.train.bin / .val.bin   uint16 token streams, one per source
    sft.pt                    chat examples (token ids + loss masks), by category
    meta.json                 sizes + default sampling weights
    text/<source>.txt         human-readable copy of every source (go read it!)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time

import numpy as np
import torch

from . import corpus as C
from . import sft_data
from . import tokenizer as T
from .paths import PROCESSED

# default share of each training batch drawn from each source during pre-training
DEFAULT_WEIGHTS = {
    "ovid_latin": 0.17,
    "ovid_english": 0.19,
    "ovid_pairs": 0.05,
    "persona_text": 0.04,
    "whitaker": 0.07,
    "webster": 0.07,
    "myth": 0.12,
    "grammar": 0.04,
    "books": 0.19,
    "extra_ovid": 0.06,        # only used if you added more translations
}
# chat fine-tuning mix
DEFAULT_SFT_WEIGHTS = {
    "persona": 0.30, "recite": 0.07, "translate": 0.05, "latin_dict": 0.13,
    "myth": 0.11, "english": 0.06, "general": 0.28,
}


def _cap(docs: list[str], max_chars: int, rng: random.Random) -> list[str]:
    docs = docs[:]
    rng.shuffle(docs)
    out, n = [], 0
    for d in docs:
        if n + len(d) > max_chars:
            break
        out.append(d)
        n += len(d)
    return out


def build_sources(rng: random.Random):
    """-> ({source: [documents]}, ovid_data)"""
    ovid = C.load_ovid()
    src: dict[str, list[str]] = {}

    # --- Ovid himself ---------------------------------------------------------------------
    lat_docs, eng_docs, pair_docs = [], [], []
    for work, d in ovid.items():
        for label, lines in C.chunk_units(d["lat"]):
            lat_docs.append(f"<|latin|>{label}\n" + "\n".join(lines) + "<|eos|>")
        for ed in ("eng", "eng_b"):
            if ed in d:
                for label, lines in C.chunk_units(d[ed]):
                    eng_docs.append(f"<|english|>{label} (English)\n" + "\n".join(lines) + "<|eos|>")
                if work != "Heroides":
                    # long pairs are fine for pre-training: windows are random slices of the document
                    for label, lat, eng in C.aligned_pairs(d["lat"], d[ed], max_lat=2400, max_eng=3400):
                        pair_docs.append(f"<|pair|>{label}\nLatin:\n{lat}\nEnglish:\n{eng}<|eos|>")
    src["ovid_latin"], src["ovid_english"], src["ovid_pairs"] = lat_docs, eng_docs, pair_docs

    extra = []
    for name, text in C.load_extra_texts():
        text = C.clean_prose(text)
        for i in range(0, len(text), 2400):
            extra.append(f"<|english|>{name}\n{text[i:i + 2400]}<|eos|>")
    src["extra_ovid"] = extra

    # --- persona (first-person text, in chat voice) ----------------------------------------
    src["persona_text"] = [f"<|ovid|>{a}<|end|>" for a in
                           dict.fromkeys(a for _, a in sft_data.persona_pairs(rng))]

    # --- dictionaries ----------------------------------------------------------------------
    wh = [e for e in C.load_whitaker() if e["lemma"]]
    wh.sort(key=lambda e: e["lemma"])
    lines = [f"{e['lemma']} ({e['pos']}): {e['meaning']}" for e in wh]
    src["whitaker"] = ["<|dict|>Latin-English dictionary\n" + "\n".join(lines[i:i + 8]) + "<|eos|>"
                       for i in range(0, len(lines), 8)]

    names, words = sft_data.ovid_vocab(ovid)
    web = C.load_webster(max_def_chars=420)
    web.sort(key=lambda kv: -words.get(kv[0].lower(), 0))     # words Ovid's translators use first
    web_lines = [f"{w}: {d}" for w, d in web[:40000]]
    src["webster"] = _cap(["<|dict|>English dictionary\n" + "\n".join(web_lines[i:i + 5]) + "<|eos|>"
                           for i in range(0, len(web_lines), 5)], 5_500_000, rng)

    # --- mythology / biography (only names that actually occur in Ovid's English) ----------
    myth_docs = []
    for head, body in C.load_smith():
        key = head.split(",")[0].split()[0].strip("'").capitalize() if head else ""
        if names.get(key, 0) >= 2 or "Ovid" in head or "OVIDIUS" in body[:40]:
            myth_docs.append(f"<|myth|>{head}\n{body[:1500]}<|eos|>")
    src["myth"] = _cap(myth_docs, 6_000_000, rng)

    gram = [f"<|grammar|>{p[:1400]}<|eos|>" for p in C.load_grammar()]
    src["grammar"] = _cap(gram, 2_000_000, rng)

    # --- general English: poetry / Bible / novels (fluency, rhythm, mythic register) -------
    books = []
    caps = {"bible-kjv": 1_400_000, "melville-moby_dick": 900_000}
    for name, text in C.load_gutenberg_bg().items():
        text = C.clean_prose(text)[: caps.get(name, 10**9)]
        for i in range(0, len(text), 2000):
            books.append(f"<|book|>{text[i:i + 2000]}<|eos|>")
    src["books"] = _cap(books, 7_000_000, rng)
    return src, ovid


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ovid prepare")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--block-size", type=int, default=512, help="longest chat example kept (tokens)")
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--new-tokenizer", action="store_true",
                    help="retrain the tokenizer even if one exists (this invalidates existing checkpoints!)")
    args = ap.parse_args(argv)

    t0 = time.time()
    rng = random.Random(args.seed)
    print("1/5 reading & cleaning sources ...")
    src, ovid = build_sources(rng)
    sft_text = sft_data.build_all(ovid, args.seed)

    (PROCESSED / "text").mkdir(exist_ok=True)
    (PROCESSED / "pretrain").mkdir(exist_ok=True)
    for name, docs in src.items():
        (PROCESSED / "text" / f"{name}.txt").write_text("\n\n".join(docs), encoding="utf8")
        print(f"    {name:14s} {len(docs):7d} docs {sum(map(len, docs)) / 1e6:7.2f} M chars")
    for name, ex in sft_text.items():
        (PROCESSED / "text" / f"sft_{name}.txt").write_text(
            "\n\n".join(f"Q: {q}\nA: {a}" for q, a in ex), encoding="utf8")
        print(f"    sft/{name:10s} {len(ex):7d} examples")

    tok_path = PROCESSED / "tokenizer.json"
    def texts():
        for docs in src.values():
            yield from docs
        for ex in sft_text.values():
            for q, a in ex:
                yield q
                yield a
    if tok_path.exists() and not args.new_tokenizer:
        print("2/5 reusing the existing tokenizer (so old checkpoints stay valid; --new-tokenizer to retrain)")
        tok = T.load_tokenizer(tok_path)
    else:
        print("2/5 training the tokenizer ...")
        tok = T.train_tokenizer(texts(), args.vocab_size, tok_path)
    print(f"    vocab size {tok.get_vocab_size()}")

    print("3/5 encoding pre-training sources ...")
    meta = {"vocab_size": tok.get_vocab_size(), "sources": {}, "weights": {}, "sft_weights": DEFAULT_SFT_WEIGHTS}
    for name, docs in src.items():
        if not docs:
            continue
        docs = docs[:]
        rng.shuffle(docs)
        n_val = max(1, int(len(docs) * args.val_frac))
        parts = {"val": docs[:n_val], "train": docs[n_val:]}
        counts = {}
        for split, ds in parts.items():
            ids: list[int] = []
            for enc in tok.encode_batch(ds):
                ids.extend(enc.ids)
            arr = np.array(ids, dtype=np.uint16)
            arr.tofile(PROCESSED / "pretrain" / f"{name}.{split}.bin")
            counts[split] = int(arr.size)
        meta["sources"][name] = counts
        meta["weights"][name] = DEFAULT_WEIGHTS.get(name, 0.0)
        print(f"    {name:14s} train {counts['train']:>10,d} tok   val {counts['val']:>8,d} tok")

    print("4/5 encoding chat examples ...")
    sft: dict[str, dict[str, list]] = {}
    for cat, ex in sft_text.items():
        qs = tok.encode_batch([q for q, _ in ex])
        as_ = tok.encode_batch([a for _, a in ex])
        rows = []
        for q, a in zip(qs, as_):
            ids = [T.USER] + q.ids + [T.OVID]
            start = len(ids)
            ids = ids + a.ids + [T.END]
            if len(ids) <= args.block_size:
                rows.append((np.array(ids, dtype=np.uint16), start))
        rng.shuffle(rows)
        n_val = max(1, int(len(rows) * args.val_frac)) if rows else 0
        sft[cat] = {"val": rows[:n_val], "train": rows[n_val:]}
        print(f"    {cat:11s} {len(rows) - n_val:6d} train / {n_val:4d} val "
              f"(dropped {len(ex) - len(rows)} too long)")
    torch.save(sft, PROCESSED / "sft.pt")
    meta["block_size_sft"] = args.block_size

    print("5/5 writing meta.json")
    (PROCESSED / "meta.json").write_text(json.dumps(meta, indent=2))
    tot = sum(c["train"] for c in meta["sources"].values())
    print(f"\nDone in {time.time() - t0:.0f}s.  {tot / 1e6:.1f} M pre-training tokens.")
    print("Next:  python -m ovid train --preset small")


if __name__ == "__main__":
    main()
