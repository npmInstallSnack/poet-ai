"""One command to (re)train the chat stage of an existing model, without touching pre-training.

    python -m ovid retrain                       # medium preset, ~2500 steps
    python -m ovid retrain --preset small --max-minutes 20
    python -m ovid retrain --from-sft            # keep going from the current chat model instead of starting fresh

What it does:
  1. rebuilds only the chat data (ovid/convo.py: conversational grammar, threads, real dialogue ...) and the library
     examples (ovid/rag_data.py: answering from a note); the tokenizer and the big pre-training files are NOT touched
  2. backs up your current checkpoints/<preset>_sft.pt  ->  <preset>_sft_prev.pt
  3. fine-tunes from checkpoints/<preset>_pretrain.pt (the pre-trained model: all the Ovid it has read stays)
  4. prints a short test conversation
"""
from __future__ import annotations

import argparse
import shutil
import time

import torch

from . import ask
from . import prepare
from . import tokenizer as T
from .paths import CKPT, PROCESSED
from .train import load_ckpt, pick_device
from . import train as trainmod

DEMO = [
    ["Were you exiled?", "Why?", "Where to?", "Was it cold?", "Did Augustus ever forgive you?"],
    ["Did you have a brother?", "What happened to him?"],
    ["Are you an AI?"],
    ["asdkjfhsd"],
    ["What is pizza?"],
    ["Hello", "Who are you?", "Thanks!"],
    ["Do you have lines about a storm at sea?"],
    ["Why does the Fasti stop at June?"],
    ["How much of your poetry was written in exile?"],
    ["Who was Hector?"],
]


def run_demo(ckpt, device, use_library: bool = True) -> None:
    from . import library
    model, _ = load_ckpt(ckpt, device)
    model.eval()
    tok = T.load_tokenizer(PROCESSED / "tokenizer.json")
    lib = library.load() if use_library else None
    print("\n=== demo conversations (temperature 0.5) ===")
    for conv in DEMO:
        hist = []
        for q in conv:
            prompt, hit = ask.make_prompt(hist, q, lib, tok, model.cfg.block_size, 200)
            a = ask.reply(model, tok, device, prompt, 200, 0.35 if hit else 0.5,
                          repetition_penalty=1.0)
            hist.append((q, a, hit.entry.note() if hit else None))
            print(f"you  > {q}\novid > {a}" + (f"\n       [library: {hit.entry.head}]" if hit else ""))
        print()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ovid retrain", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--steps", type=int, default=2500, help="chat fine-tuning steps")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop cleanly after this long")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3, help="base LR; the chat stage uses 0.4x this")
    ap.add_argument("--from-sft", action="store_true", help="continue from the current chat model, not the pre-trained one")
    ap.add_argument("--skip-prepare", action="store_true", help="reuse the chat data already in data/processed")
    ap.add_argument("--holdout", type=float, default=0.0,
                    help="hold out this fraction of answers/dialogues for an honest validation score (e.g. 0.1)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--no-demo", action="store_true")
    ap.add_argument("--no-library", action="store_true",
                    help="skip the retrieval examples (the chat model then cannot use library notes)")
    ap.add_argument("--library-holdout", type=float, default=0.1,
                    help="share of library entries never trained on, kept for `library eval`")
    args, extra = ap.parse_known_args(argv)         # anything else (--grad-accum, --warmup, --replicas ...) goes to the trainer

    pre = CKPT / f"{args.preset}_pretrain.pt"
    sft = CKPT / f"{args.preset}_sft.pt"
    if not pre.exists():
        raise SystemExit(f"No pre-trained {args.preset} model at {pre}.\n"
                         f"Train it first:  python -m ovid train --preset {args.preset} --stage pretrain")
    init = sft if (args.from_sft and sft.exists()) else pre

    if not args.skip_prepare:
        prepare.main(["--sft-only", "--seed", str(args.seed), "--sft-holdout", str(args.holdout)]
                     + ([] if args.no_library else ["--library", "--library-holdout", str(args.library_holdout)]))

    if sft.exists():
        prev = CKPT / f"{args.preset}_sft_prev.pt"
        shutil.copy2(sft, prev)
        sft.unlink()                        # so the new run's best checkpoint cannot be confused with the old one
        print(f"(your previous chat model is saved as {prev.name})")

    t0 = time.time()
    targs = ["--preset", args.preset, "--stage", "sft", "--sft-steps", str(args.steps), "--init", str(init),
             "--device", args.device, "--precision", args.precision, "--batch-size", str(args.batch_size),
             "--lr", str(args.lr), "--eval-every", "250", "--log-every", "50", "--seed", str(args.seed)]
    if args.max_minutes:
        targs += ["--max-minutes", str(args.max_minutes)]
    targs += extra
    trainmod.main(targs)
    print(f"\nchat training took {(time.time() - t0) / 60:.1f} min")
    if not args.no_demo:
        run_demo(sft, pick_device(args.device), not args.no_library)
    print(f"Talk to it:  python -m ovid chat --preset {args.preset}")


if __name__ == "__main__":
    main()
