"""Two-stage training.

  stage 1  pretrain   learn Latin, Ovid's English translations, dictionaries, mythology, English
  stage 2  sft        learn to answer as Ovid in the  <|user|> question <|ovid|> answer <|end|>  format

    python -m ovid train --preset small                # both stages, one after the other
    python -m ovid train --preset small --stage pretrain --max-minutes 90
    python -m ovid train --preset small --stage sft
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import tokenizer as T
from .model import GPT, PRESETS, GPTConfig
from .paths import CKPT, PROCESSED


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_ctx(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()          # fp32 on cpu / mps: slower but safest


# ------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------
class PretrainData:
    def __init__(self, block: int, weights: dict[str, float] | None, seed: int):
        meta = json.loads((PROCESSED / "meta.json").read_text())
        w = weights or meta["weights"]
        self.block = block
        self.rng = np.random.default_rng(seed)
        self.names, self.train, self.val, probs = [], {}, {}, []
        for name, cnt in meta["sources"].items():
            if w.get(name, 0) <= 0 or cnt["train"] < block + 2:
                continue
            self.names.append(name)
            self.train[name] = np.memmap(PROCESSED / "pretrain" / f"{name}.train.bin", dtype=np.uint16, mode="r")
            self.val[name] = np.memmap(PROCESSED / "pretrain" / f"{name}.val.bin", dtype=np.uint16, mode="r")
            probs.append(w[name])
        self.probs = np.array(probs) / sum(probs)

    def batch(self, B: int, split: str, device, source: str | None = None):
        data = self.train if split == "train" else self.val
        xs, ys = [], []
        for _ in range(B):
            name = source or self.names[self.rng.choice(len(self.names), p=self.probs)]
            d = data[name]
            hi = len(d) - self.block - 1
            i = int(self.rng.integers(0, max(hi, 1)))
            chunk = np.asarray(d[i:i + self.block + 1], dtype=np.int64)
            if len(chunk) < self.block + 1:
                chunk = np.pad(chunk, (0, self.block + 1 - len(chunk)))
            xs.append(chunk[:-1]); ys.append(chunk[1:])
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        return x, y


class SFTData:
    def __init__(self, block: int, weights: dict[str, float] | None, seed: int):
        meta = json.loads((PROCESSED / "meta.json").read_text())
        self.data = torch.load(PROCESSED / "sft.pt", weights_only=False)
        w = weights or meta["sft_weights"]
        self.cats = [c for c in self.data if len(self.data[c]["train"]) >= 20 and w.get(c, 0) > 0]
        self.probs = np.array([w[c] for c in self.cats]) / sum(w[c] for c in self.cats)
        self.block = block
        self.rng = np.random.default_rng(seed)

    def batch(self, B: int, split: str, device, cat: str | None = None):
        rows = []
        for _ in range(B):
            c = cat or self.cats[self.rng.choice(len(self.cats), p=self.probs)]
            pool = self.data[c][split] or self.data[c]["train"]
            rows.append(pool[int(self.rng.integers(len(pool)))])
        L = min(max(len(r[0]) for r in rows), self.block + 1)
        x = np.zeros((B, L - 1), dtype=np.int64)
        y = np.full((B, L - 1), -100, dtype=np.int64)
        for b, (ids, start) in enumerate(rows):
            ids = ids[:L].astype(np.int64)
            n = len(ids) - 1
            x[b, :n] = ids[:-1]
            y[b, :n] = ids[1:]
            y[b, : max(start - 1, 0)] = -100         # no loss on the question
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


# ------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------
def lr_at(progress: float, lr: float, warmup: float, min_ratio: float = 0.1) -> float:
    if progress < warmup:
        return lr * (progress + 1e-8) / warmup
    p = min(1.0, (progress - warmup) / max(1e-8, 1 - warmup))
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def make_optimizer(model: GPT, lr: float, wd: float = 0.1):
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(model, data, stage, device, batches=12, B=16) -> dict[str, float]:
    model.eval()
    out = {}
    cats = data.names if stage == "pretrain" else data.cats
    for c in cats:
        losses = []
        for _ in range(batches if stage == "pretrain" else max(2, batches // 3)):
            x, y = data.batch(B, "val", device, c)
            with autocast_ctx(device):
                _, loss, _ = model(x, y)
            losses.append(loss.item())
        out[c] = float(np.mean(losses))
    w = dict(zip(cats, data.probs))
    out["mix"] = float(sum(out[c] * w[c] for c in cats))
    model.train()
    return out


def preview(model, tok, device, stage: str, max_new=90) -> str:
    model.eval()
    lines = []
    prompts = (["<|latin|>Tristia 4.10\n", "<|english|>Metamorphoses 1 (English)\n"] if stage == "pretrain"
               else ["<|user|>Who are you?<|ovid|>", "<|user|>Why were you exiled?<|ovid|>"])
    for p in prompts:
        ids = torch.tensor([tok.encode(p).ids], device=device)
        out = model.generate(ids, max_new_tokens=max_new, temperature=0.8, top_k=40,
                             stop_ids=(T.EOS, T.END))
        lines.append("   " + (p.replace("\n", " ⏎ ") + "▍" + tok.decode(out)).replace("\n", " ⏎ ")[:420])
    model.train()
    return "\n".join(lines)


def save_ckpt(path: Path, model: GPT, opt, step: int, best: float, stage: str, args, hist) -> None:
    torch.save({"model": model.state_dict(), "config": model.cfg.to_dict(), "step": step, "best_val": best,
                "stage": stage, "opt": opt.state_dict() if opt else None, "args": vars(args), "history": hist}, path)


def load_ckpt(path: Path, device) -> tuple[GPT, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    return model, ck


# ------------------------------------------------------------------------------------------
# the training loop
# ------------------------------------------------------------------------------------------
def run_stage(args, stage: str) -> Path:
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tok = T.load_tokenizer(PROCESSED / "tokenizer.json")
    meta = json.loads((PROCESSED / "meta.json").read_text())
    out_path = CKPT / f"{args.preset}_{stage}.pt"
    last_path = CKPT / f"{args.preset}_{stage}.last.pt"

    # model ---------------------------------------------------------------------------------
    start_step, best, hist = 0, float("inf"), []
    if stage == "sft":
        init = Path(args.init) if args.init else CKPT / f"{args.preset}_pretrain.pt"
        if not init.exists():
            raise SystemExit(f"No pre-trained checkpoint at {init}. Run the pretrain stage first.")
        model, _ = load_ckpt(init, device)
        print(f"initialised from {init}")
    else:
        cfg = GPTConfig(vocab_size=meta["vocab_size"], **PRESETS[args.preset])
        if args.block_size:
            cfg.block_size = args.block_size
        model = GPT(cfg).to(device)
    cfg = model.cfg
    block = min(cfg.block_size, args.block_size or cfg.block_size)
    opt = make_optimizer(model, args.lr * (0.4 if stage == "sft" else 1.0))
    base_lr = args.lr * (0.4 if stage == "sft" else 1.0)

    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt"):
            opt.load_state_dict(ck["opt"])
        start_step, best, hist = ck["step"], ck["best_val"], ck.get("history", [])
        print(f"resumed {last_path.name} at step {start_step}")

    data = (PretrainData(block, None, args.seed) if stage == "pretrain" else SFTData(block, None, args.seed))
    steps = args.steps or (args.pretrain_steps if stage == "pretrain" else args.sft_steps)
    B, accum = args.batch_size, args.grad_accum
    tokens_per_step = B * accum * block
    print(f"\n=== stage: {stage}   preset: {args.preset}   device: {device}")
    print(f"    params {model.num_params() / 1e6:.2f} M | block {block} | batch {B}x{accum} | "
          f"{steps} steps | {tokens_per_step / 1e3:.0f}k tokens/step | lr {base_lr:g}")
    if args.max_minutes:
        print(f"    time budget {args.max_minutes} min (the LR schedule is stretched to fit it)")

    model.train()
    t0, tlast = time.time(), time.time()
    budget = args.max_minutes * 60 if args.max_minutes else None
    run_loss, run_n = 0.0, 0
    step = start_step
    while step < steps:
        elapsed = time.time() - t0
        if budget and elapsed > budget:
            print(f"    time budget reached at step {step}")
            break
        progress = max(step / steps, (elapsed / budget) if budget else 0.0)
        lr = lr_at(progress, base_lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(accum):
            x, y = data.batch(B, "train", device)
            with autocast_ctx(device):
                _, loss, _ = model(x, y)
            (loss / accum).backward()
            run_loss += loss.item(); run_n += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1

        if step % args.log_every == 0:
            dt = (time.time() - tlast) / args.log_every
            tlast = time.time()
            print(f"step {step:6d}/{steps} | loss {run_loss / run_n:.3f} | lr {lr:.2e} | "
                  f"{dt:.2f}s/step | {tokens_per_step / dt / 1e3:.1f}k tok/s | {(time.time() - t0) / 60:.1f} min")
            run_loss, run_n = 0.0, 0
        if step % args.eval_every == 0 or step == steps:
            ev = evaluate(model, data, stage, device)
            hist.append({"step": step, **ev})
            per = "  ".join(f"{k}:{v:.2f}" for k, v in ev.items() if k != "mix")
            print(f"  >> val mix {ev['mix']:.3f}   [{per}]")
            print(preview(model, tok, device, stage))
            if ev["mix"] < best:
                best = ev["mix"]
                save_ckpt(out_path, model, None, step, best, stage, args, hist)
            save_ckpt(last_path, model, opt, step, best, stage, args, hist)

    ev = evaluate(model, data, stage, device)
    hist.append({"step": step, **ev})
    print(f"  final val mix {ev['mix']:.3f}  (best {min(best, ev['mix']):.3f})")
    if ev["mix"] < best or not out_path.exists():
        best = ev["mix"]
        save_ckpt(out_path, model, None, step, best, stage, args, hist)
    save_ckpt(last_path, model, opt, step, best, stage, args, hist)
    print(f"saved {out_path}")
    return out_path


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--preset", default="small", choices=list(PRESETS))
    ap.add_argument("--stage", default="both", choices=["both", "pretrain", "sft"])
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--steps", type=int, default=0, help="override the step count of the stage(s)")
    ap.add_argument("--pretrain-steps", type=int, default=6000)
    ap.add_argument("--sft-steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--block-size", type=int, default=0, help="train on shorter windows than the preset (faster)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.03, help="fraction of steps spent warming up")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop (cleanly) after this long, per stage")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--init", default="", help="checkpoint to start the sft stage from")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/<preset>_<stage>.last.pt")
    ap.add_argument("--seed", type=int, default=1337)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ovid train")
    add_args(ap)
    args = ap.parse_args(argv)
    if args.stage in ("both", "pretrain"):
        run_stage(args, "pretrain")
    if args.stage in ("both", "sft"):
        run_stage(args, "sft")


if __name__ == "__main__":
    main()
