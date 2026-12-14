"""Two-stage training.

  stage 1  pretrain   learn Latin, Ovid's English translations, dictionaries, mythology, English
  stage 2  sft        learn to answer as Ovid in the  <|user|> question <|ovid|> answer <|end|>  format

    python -m ovid train --preset small                # both stages, one after the other
    python -m ovid train --preset small --stage pretrain --max-minutes 90
    python -m ovid train --preset small --stage sft
    python -m ovid train --preset medium --precision bf16                  # half-precision matmuls
    python -m ovid train --preset medium --replicas 3 --sync-every 50      # parallel replicas + weight averaging
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import tokenizer as T
from .model import GPT, PRESETS, GPTConfig
from .paths import CKPT, PROCESSED


def pick_device(name: str = "auto") -> torch.device:
    if name not in ("auto", "mlx", ""):
        try:
            return torch.device(name)
        except (RuntimeError, ValueError):
            pass                                          # not a PyTorch device: pick one
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_precision(device: torch.device, precision: str, say=print) -> str:
    """'auto' -> bf16 on CUDA, fp32 elsewhere.  An explicit choice is tested with a tiny matmul and
    falls back to fp32 (with a warning) if this device/PyTorch build can't do it."""
    if precision == "auto":
        precision = "bf16" if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else "fp32"
    if precision == "fp32":
        return "fp32"
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    try:
        a = torch.randn(8, 8, device=device)
        with torch.autocast(device.type, dtype=dt):
            b = a @ a
        if b.dtype != dt:
            raise RuntimeError(f"autocast did not produce {precision}")
        if precision == "fp16":
            torch.amp.GradScaler(device.type)           # fp16 needs loss scaling; make sure it exists
        return precision
    except Exception as e:  # noqa: BLE001
        say(f"    !! precision {precision} is not supported on {device.type} here ({e}); using fp32")
        return "fp32"


def autocast_ctx(device: torch.device, precision: str = "fp32"):
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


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
        for b, (ids, m) in enumerate(rows):
            ids = ids[:L].astype(np.int64)
            n = len(ids) - 1
            x[b, :n] = ids[:-1]
            y[b, :n] = ids[1:]
            if np.ndim(m) == 0:                         # v1 rows: (ids, index where the answer starts)
                y[b, : max(int(m) - 1, 0)] = -100       # no loss on the question
            else:                                       # v2 rows: (ids, mask) -- loss on every Ovid turn
                y[b, :n] = np.where(np.asarray(m[:L])[1:n + 1] > 0, ids[1:], -100)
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
def evaluate(model, data, stage, device, precision="fp32", batches=12, B=16) -> dict[str, float]:
    model.eval()
    out = {}
    cats = data.names if stage == "pretrain" else data.cats
    for c in cats:
        losses = []
        for _ in range(batches if stage == "pretrain" else max(2, batches // 3)):
            x, y = data.batch(B, "val", device, c)
            with autocast_ctx(device, precision):
                _, loss, _ = model(x, y)
            losses.append(loss.item())
        out[c] = float(np.mean(losses))
    w = dict(zip(cats, data.probs))
    out["mix"] = float(sum(out[c] * w[c] for c in cats))
    model.train()
    return out


def _reply(model, tok, device, prompt: str, max_new: int) -> str:
    ids = torch.tensor([tok.encode(prompt).ids], device=device)
    out = model.generate(ids, max_new_tokens=max_new, temperature=0.7, top_k=40, stop_ids=(T.EOS, T.END, T.USER))
    return tok.decode(out).strip()


def preview(model, tok, device, stage: str, max_new=90) -> str:
    model.eval()
    lines = []
    if stage == "pretrain":
        for p in ["<|latin|>Tristia 4.10\n", "<|english|>Metamorphoses 1 (English)\n"]:
            ids = torch.tensor([tok.encode(p).ids], device=device)
            out = model.generate(ids, max_new_tokens=max_new, temperature=0.8, top_k=40, stop_ids=(T.EOS, T.END))
            lines.append("   " + (p.replace("\n", " ⏎ ") + "▍" + tok.decode(out)).replace("\n", " ⏎ ")[:420])
    else:                                              # a short conversation, so you can watch context start to work
        ctx = ""
        for q in ["Were you exiled?", "Why?", "asdkfjhasd"]:
            if q == "asdkfjhasd":
                ctx = ""
            a = _reply(model, tok, device, f"{ctx}<|user|>{q}<|ovid|>", max_new)
            ctx += f"<|user|>{q}<|ovid|>{a}<|end|>"
            lines.append(f"   you: {q}\n   ovid: {a}"[:420])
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
# parallel replicas with periodic weight averaging  ("local SGD" / federated averaging)
#
#   K processes each train their own copy of the model on different random batches.  Every
#   `--sync-every` steps they average their weights (and, by default, Adam's moment estimates) and
#   carry on from the average.  On ONE GPU this can't add compute; it can only use GPU time that a
#   single process leaves idle, so measure the aggregate tok/s it reports.
# ------------------------------------------------------------------------------------------
class Averager:
    def __init__(self, rank: int, world: int, buf: torch.Tensor, barrier, ctrl: torch.Tensor, with_opt: bool):
        self.rank, self.world, self.buf, self.barrier, self.ctrl, self.with_opt = rank, world, buf, barrier, ctrl, with_opt

    def _flat(self, model, opt) -> torch.Tensor:
        ps = list(model.parameters())
        parts = [p.detach().float().flatten() for p in ps]
        if self.with_opt:
            for p in ps:
                st = opt.state[p]
                parts += [st["exp_avg"].float().flatten(), st["exp_avg_sq"].float().flatten()]
        return torch.cat(parts).cpu()

    @torch.no_grad()
    def _load(self, model, opt, flat: torch.Tensor) -> None:
        dev = next(model.parameters()).device
        flat = flat.to(dev)
        ps, i = list(model.parameters()), 0
        for p in ps:
            n = p.numel(); p.copy_(flat[i:i + n].view_as(p)); i += n
        if self.with_opt:
            for p in ps:
                st = opt.state[p]
                for key in ("exp_avg", "exp_avg_sq"):
                    n = p.numel(); st[key].copy_(flat[i:i + n].view_as(p)); i += n

    def average(self, model, opt, want_stop: bool = False, timeout: float = 3600) -> bool:
        """All ranks must call this at the same step.  Returns True if rank 0 asked everyone to stop."""
        if self.rank == 0:
            self.ctrl[0] = 1 if want_stop else 0
        self.buf[self.rank].copy_(self._flat(model, opt))
        self.barrier.wait(timeout)
        self._load(model, opt, self.buf.mean(0))
        stop = bool(self.ctrl[0].item())
        self.barrier.wait(timeout)               # nobody overwrites the buffer before everyone has read it
        return stop


def _param_count(args, stage: str) -> int:
    if stage == "sft":
        init = Path(args.init) if args.init else CKPT / f"{args.preset}_pretrain.pt"
        cfg = GPTConfig(**torch.load(init, map_location="cpu", weights_only=False)["config"])
    else:
        meta = json.loads((PROCESSED / "meta.json").read_text())
        cfg = GPTConfig(vocab_size=meta["vocab_size"], **PRESETS[args.preset])
    return GPT(cfg).num_params()


def _worker(rank, world, args, stage, buf, barrier, ctrl):
    try:
        dev = pick_device(args.device)
        if dev.type == "cpu":                    # don't let K processes fight over every core
            torch.set_num_threads(max(1, (os.cpu_count() or 1) // world))
        run_stage(args, stage, Averager(rank, world, buf, barrier, ctrl, not args.avg_params_only), rank, world)
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)


def run_parallel(args, stage: str) -> None:
    import torch.multiprocessing as mp
    world = args.replicas
    n = _param_count(args, stage) * (1 if args.avg_params_only else 3)
    print(f"parallel mode: {world} replicas, averaging every {args.sync_every} steps "
          f"({'weights only' if args.avg_params_only else 'weights + Adam state'}; "
          f"shared buffer {world * n * 4 / 1e6:.0f} MB)")
    ctx = mp.get_context("spawn")
    buf = torch.zeros(world, n).share_memory_()
    ctrl = torch.zeros(1, dtype=torch.int32).share_memory_()
    barrier = ctx.Barrier(world)
    procs = [ctx.Process(target=_worker, args=(r, world, args, stage, buf, barrier, ctrl)) for r in range(world)]
    for p in procs:
        p.start()
    try:
        while any(p.is_alive() for p in procs):
            time.sleep(1)
            bad = [p for p in procs if p.exitcode not in (None, 0)]
            if bad:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                raise SystemExit("a replica crashed (see the traceback above)")
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()
        raise


# ------------------------------------------------------------------------------------------
# the training loop
# ------------------------------------------------------------------------------------------
def run_stage(args, stage: str, comm: Averager | None = None, rank: int = 0, world: int = 1) -> Path:
    log = print if rank == 0 else (lambda *a, **k: None)
    device = pick_device(args.device)
    precision = resolve_precision(device, args.precision, log)
    torch.manual_seed(args.seed)               # same seed on every replica => identical initial weights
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
        log(f"initialised from {init}")
    else:
        cfg = GPTConfig(vocab_size=meta["vocab_size"], **PRESETS[args.preset])
        if args.block_size:
            cfg.block_size = args.block_size
        model = GPT(cfg).to(device)
    cfg = model.cfg
    block = min(cfg.block_size, args.block_size or cfg.block_size)
    base_lr = args.lr * (0.4 if stage == "sft" else 1.0)
    opt = make_optimizer(model, base_lr)
    scaler = torch.amp.GradScaler(device.type, enabled=(precision == "fp16"))

    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt"):
            opt.load_state_dict(ck["opt"])
        start_step, best, hist = ck["step"], ck["best_val"], ck.get("history", [])
        log(f"resumed {last_path.name} at step {start_step}")

    data = (PretrainData(block, None, args.seed + 7919 * rank) if stage == "pretrain"
            else SFTData(block, None, args.seed + 7919 * rank))   # different batches on every replica
    steps = args.steps or (args.pretrain_steps if stage == "pretrain" else args.sft_steps)
    B, accum = args.batch_size, args.grad_accum
    tokens_per_step = B * accum * block * world                    # aggregate over all replicas
    sync = args.sync_every if comm else 0
    eval_every = args.eval_every
    if comm:                                                       # evaluate right after an averaging step
        eval_every = max(sync, round(eval_every / sync) * sync)
    log(f"\n=== stage: {stage}   preset: {args.preset}   device: {device}   precision: {precision}"
        + (f"   replicas: {world}" if comm else ""))
    log(f"    params {model.num_params() / 1e6:.2f} M | block {block} | batch {B}x{accum}"
        + (f" x {world} replicas" if comm else "")
        + f" | {steps} steps | {tokens_per_step / 1e3:.0f}k tokens/step | lr {base_lr:g}")
    if args.max_minutes:
        log(f"    time budget {args.max_minutes} min (the LR schedule is stretched to fit it)")

    model.train()
    t0, tlast = time.time(), time.time()
    budget = args.max_minutes * 60 if args.max_minutes else None
    run_loss = torch.zeros((), device=device)           # stays on the GPU: no per-step sync
    run_n = 0
    step = start_step
    stopped = False
    while step < steps and not stopped:
        elapsed = time.time() - t0
        if budget and elapsed > budget and not comm:
            log(f"    time budget reached at step {step}")
            break
        progress = max(step / steps, (elapsed / budget) if budget else 0.0)
        lr = lr_at(progress, base_lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(accum):
            x, y = data.batch(B, "train", device)
            with autocast_ctx(device, precision):
                _, loss, _ = model(x, y)
            scaler.scale(loss / accum).backward()
            run_loss += loss.detach(); run_n += 1
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1

        synced = False
        if comm and (step % sync == 0 or step == steps):
            want_stop = bool(budget and (time.time() - t0) > budget)
            stopped = comm.average(model, opt, want_stop)
            synced = True
            if args.debug_sync:
                print(f"    [rank {rank}] step {step} weight checksum "
                      f"{sum(p.double().sum().item() for p in model.parameters()):.6f}")
            if stopped:
                log(f"    time budget reached at step {step}")

        if step % args.log_every == 0 and rank == 0:
            dt = (time.time() - tlast) / args.log_every
            tlast = time.time()
            print(f"step {step:6d}/{steps} | loss {float(run_loss) / max(run_n, 1):.3f} | lr {lr:.2e} | "
                  f"{dt:.2f}s/step | {tokens_per_step / dt / 1e3:.1f}k tok/s"
                  f"{' (all replicas)' if comm else ''} | {(time.time() - t0) / 60:.1f} min")
            run_loss.zero_(); run_n = 0
        at_eval = (step % eval_every == 0 or step == steps or stopped)
        if at_eval and rank == 0 and (not comm or synced):
            ev = evaluate(model, data, stage, device, precision)
            hist.append({"step": step, **ev})
            per = "  ".join(f"{k}:{v:.2f}" for k, v in ev.items() if k != "mix")
            print(f"  >> val mix {ev['mix']:.3f}   [{per}]")
            print(preview(model, tok, device, stage))
            if ev["mix"] < best:
                best = ev["mix"]
                save_ckpt(out_path, model, None, step, best, stage, args, hist)
            save_ckpt(last_path, model, opt, step, best, stage, args, hist)

    if rank == 0:
        ev = evaluate(model, data, stage, device, precision)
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
    ap.add_argument("--precision", default="fp32", choices=["auto", "fp32", "bf16", "fp16"],
                    help="matmul precision. bf16/fp16 are often much faster on GPUs (falls back to fp32 if unsupported)")
    ap.add_argument("--replicas", type=int, default=1,
                    help="train this many copies in parallel processes and average their weights (experimental)")
    ap.add_argument("--sync-every", type=int, default=50, help="steps between weight averaging (with --replicas)")
    ap.add_argument("--avg-params-only", action="store_true",
                    help="average only the weights, keep each replica's own Adam state")
    ap.add_argument("--debug-sync", action="store_true", help="print a weight checksum per replica after each sync")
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
    for stage in ("pretrain", "sft"):
        if args.stage in ("both", stage):
            if args.replicas > 1:
                run_parallel(args, stage)
            else:
                run_stage(args, stage)


if __name__ == "__main__":
    main()
