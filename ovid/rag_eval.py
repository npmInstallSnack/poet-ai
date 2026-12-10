"""Does the library help?  An experiment you can put in the report.

    python -m ovid library eval --preset medium

Takes library entries the model was NEVER trained on (held out by `retrain`), asks a question about each, and answers it
twice: with the library off (Ovid from memory) and with it on (retrieval + the note).  Reports
  retrieval   how often the right entry was the top hit, and how often anything was retrieved at all
  recall      share of the entry's telling words that appear in the answer  (1.0 = everything was said)
  cited       for poems, how often the answer carries the right citation
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from . import ask
from . import library as L
from . import rag_data
from . import tokenizer as T
from .paths import CKPT, PROCESSED
from .train import load_ckpt, pick_device


def recall(answer: str, e: L.Entry) -> float:
    want = {L.stem(w.lower()) for w in re.findall(r"[A-Za-z]{5,}", e.body) if L.stem(w.lower()) not in L._STOP}
    if not want:
        return 0.0
    got = {L.stem(w.lower()) for w in re.findall(r"[A-Za-z]{3,}", answer)}
    return len(want & got) / len(want)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ovid library eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--show", type=int, default=4, help="print this many example answers")
    args = ap.parse_args(argv)

    if not L.HOLDOUT_FILE.exists():
        raise SystemExit("No held-out entries yet. Run `python -m ovid retrain` (it holds out 10% of the library).")
    held = set(json.loads(L.HOLDOUT_FILE.read_text()))
    lib = L.load()
    rng = random.Random(args.seed)
    ents = [e for e in lib.entries if e.id in held]
    notes = [e for e in ents if not e.kind.startswith("poem")]
    poems = [e for e in ents if e.kind.startswith("poem")]
    rng.shuffle(notes), rng.shuffle(poems)
    pick = notes[: args.n // 2] + poems[: args.n - min(len(notes), args.n // 2)]

    device = pick_device(args.device)
    path = Path(args.ckpt) if args.ckpt else CKPT / f"{args.preset}_sft.pt"
    model, _ = load_ckpt(path, device)
    model.eval()
    tok = T.load_tokenizer(PROCESSED / "tokenizer.json")
    block = model.cfg.block_size

    rows = defaultdict(lambda: defaultdict(list))
    shown = 0
    for e in pick:
        qs = rag_data.questions_for(lib, e, rng, 1)
        if not qs:
            continue
        q = qs[0]
        group = "poems" if e.kind.startswith("poem") else "notes / myths / stats"
        hit = lib.retrieve(q)
        r = rows[group]
        r["top1"].append(1.0 if hit and hit.entry.id == e.id else 0.0)
        r["any"].append(1.0 if hit else 0.0)
        off = ask.reply(model, tok, device, ask.turn_text(q, None, None), 220, 0.35)
        p_on, _ = ask.make_prompt([], q, lib, tok, block, 220, 0)
        on = ask.reply(model, tok, device, p_on, 220, 0.35)
        r["recall off"].append(recall(off, e))
        r["recall on"].append(recall(on, e))
        if e.kind.startswith("poem"):
            r["cited on"].append(1.0 if e.cite.split(", lines")[0] in on else 0.0)
            r["cited off"].append(1.0 if e.cite.split(", lines")[0] in off else 0.0)
        if shown < args.show:
            shown += 1
            print(f"\n--- {e.id}\nQ: {q}\nretrieved: {hit.entry.id if hit else None}\n"
                  f"OFF: {off[:200]!r}\nON : {on[:200]!r}")

    print("\n=== library on vs off, entries the model never trained on ===")
    for group, r in rows.items():
        n = len(r["top1"])
        print(f"\n{group}  (n={n})")
        for k in ("top1", "any", "recall off", "recall on", "cited off", "cited on"):
            if r.get(k):
                print(f"   {k:11s} {sum(r[k]) / len(r[k]):.2f}")
    print("\ntop1 = right entry was the best hit; any = something good enough was retrieved; recall = telling words said")


if __name__ == "__main__":
    main()
