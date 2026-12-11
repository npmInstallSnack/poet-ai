"""LoRA fine-tuning of a pretrained Qwen into Ovid.

LoRA freezes Qwen and trains small add-on matrices (a fraction of a percent of the weights) so Qwen keeps all the
language it already knows and learns Ovid's voice, his story, and how to answer from a library note.

The log lines deliberately look like the from-scratch trainer's, so the app's Train tab (chart, ETA, history) works
for both without knowing the difference.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import signal
import time
from pathlib import Path

from . import qwen as Q
from . import qwen_data as D
from .paths import CKPT


def answer_loss(model, ids, att, lab):
    """Summed cross-entropy over Ovid's answer tokens only -> (loss, number of answer tokens).

    The obvious way, `model(...).logits`, scores EVERY position against all ~152,000 words and then throws most of it away
    (the question, the notes and the padding are not trained on).  That one tensor, and its gradient, is gigabytes for a
    batch of long examples.  Instead run the transformer, pick out the hidden states at the answer positions, and apply the
    output layer to just those.  The loss is identical; the memory is a fraction."""
    import torch.nn.functional as F
    tgt = lab[:, 1:]
    keep = tgt != -100
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner, head = getattr(base, "model", None), getattr(base, "lm_head", None)
    if inner is None or head is None:                              # an unfamiliar architecture: the plain way
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
        return F.cross_entropy(logits[keep].float(), tgt[keep], reduction="sum"), int(keep.sum())
    hid = inner(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    return F.cross_entropy(head(hid[keep]).float(), tgt[keep], reduction="sum"), int(keep.sum())


def gb_in_use(device) -> str:
    """'12.3' (GB the GPU is holding) or '' when it cannot be measured; shown in the log so a run that is swapping is obvious."""
    try:
        import torch
        if device.type == "mps":
            return f"{torch.mps.driver_allocated_memory() / 1e9:.1f}"
        if device.type == "cuda":
            return f"{torch.cuda.max_memory_allocated() / 1e9:.1f}"
    except Exception:
        pass
    return ""


def lr_schedule(step: int, steps: int, lr: float, warmup: float) -> float:
    w = max(1, int(steps * warmup))
    if step <= w:
        return lr * step / w
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, steps - w))))


def write_meta(path: Path, a, step: int, val_loss: float, total: int, n_train: int, extra: dict | None = None) -> None:
    helper = a.task == "helper"
    meta = {"base": a.base, "steps": step, "val": val_loss, "rank": a.rank, "alpha": a.alpha, "lr": a.lr,
            "system": D.SYSTEM, "task": a.task, "trained_at": time.time(), "params_total_m": round(total / 1e6, 1),
            "params_trained_m": round(n_train / 1e6, 2), "dialogue": a.dialogue, "library": not a.no_library,
            **({"prompt": "compact"} if helper else {}), **(extra or {})}
    (path / Q.META).write_text(json.dumps(meta, indent=1), encoding="utf8")


def swap_in(tmp_dir: Path, final_dir: Path, name: str) -> None:
    """The new fine-tune replaces the old one, which is kept next to it as <name>_prev."""
    if final_dir.exists():
        prev = CKPT / (name + "_prev")
        if prev.exists():
            shutil.rmtree(prev)
        final_dir.rename(prev)
    tmp_dir.rename(final_dir)
    print(f"saved {final_dir}  ({sum(f.stat().st_size for f in final_dir.rglob('*') if f.is_file()) / 1e6:.0f} MB)", flush=True)


def get_args(argv):
    ap = argparse.ArgumentParser(prog="python -m ovid qwen train", description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default=Q.BASES[1][0], help="Hugging Face id or a local folder")
    ap.add_argument("--name", default="", help="output folder name in checkpoints/ (default: <base>-ovid)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=640, help="longest training example, in tokens")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", default="all", help="all | attention (q,k,v,o only)")
    ap.add_argument("--engine", default="torch", choices=["torch", "mlx"], help="torch (PyTorch, runs anywhere) or mlx (Apple's MLX: a Mac, usually faster and lighter on memory)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--grad-checkpoint", action="store_true", help="use less memory, a bit slower")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--patience", type=int, default=3, help="stop early after this many checks in a row without a real improvement in validation loss (0 = never); the best version is kept either way")
    ap.add_argument("--min-delta", type=float, default=0.005, help="how much lower validation loss must get to count as an improvement")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--no-library", action="store_true", help="skip the answer-from-a-note examples")
    ap.add_argument("--library-holdout", type=float, default=0.1)
    ap.add_argument("--dialogue", action="store_true", help="also use the short novel-dialogue lines (not recommended)")
    ap.add_argument("--rebuild-data", action="store_true")
    ap.add_argument("--max-repeats", type=float, default=4.0,
                    help="show no distinct answer more than this many times on average (0 = off); stops canned lines being memorised")
    ap.add_argument("--task", default="ovid", choices=["ovid", "helper"], help="helper: train the in-app help bot instead (python -m ovid helper train)")
    ap.add_argument("--from-adapter", default="", help="continue training an existing fine-tune (folder name)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = get_args(argv)
    ok, why = Q.available()
    if not ok:
        raise SystemExit(why)
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer
    from .train import pick_device

    if not Q.is_cached(a.base):
        raise SystemExit(f"{a.base} is not downloaded yet. Run:  python -m ovid qwen download --base {a.base}")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = pick_device(a.device)
    dtype, precision = Q.pick_dtype(device, a.precision)
    helper = a.task == "helper"
    name = a.name or f"{Q.slug(a.base)}-{'helper' if helper else 'ovid'}"
    final_dir, tmp_dir = CKPT / name, CKPT / (name + ".training")

    # ---- data
    if helper:
        from . import helper_train as HT
        data = HT.build_examples(a.seed)
        val_by_cat: dict = {}
        train, val_turns, weights = D.make_sampler(data, False, max(a.val_frac, 0.08), rng, 0, 0, HT.WEIGHTS, val_by_cat)
    else:
        data = D.build_examples(a.seed, library=not a.no_library, library_holdout=a.library_holdout, rebuild=a.rebuild_data)
        val_by_cat = {}
        train, val_turns, weights = D.make_sampler(data, a.dialogue, a.val_frac, rng, a.steps * a.batch_size * a.grad_accum, a.max_repeats, None, val_by_cat)
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    print("training mix: " + ", ".join(f"{c} {w / sum(weights.values()):.0%}" for c, w in weights.items()), flush=True)

    def make(turns):
        return D.encode(tok, turns, a.max_len)

    val = [(c, r) for c, r in ((c, make(t)) for c, t in D.pick_validation(val_by_cat, weights)) if r]          # (category, encoded row)
    if not val:
        raise SystemExit("no validation examples fit; raise --max-len")

    if a.engine == "mlx":
        from . import qwen_train_mlx as M
        return M.run(a, dict(tok=tok, train=train, weights=weights, val=val, rng=rng, name=name, final_dir=final_dir, tmp_dir=tmp_dir, helper=helper))

    # ---- model
    print(f"loading {a.base} ...", flush=True)
    model = Q.load_base(a.base, dtype)
    model.config.use_cache = False
    if a.grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if a.from_adapter:
        src = CKPT / Path(a.from_adapter).name
        model = PeftModel.from_pretrained(model, str(src), is_trainable=True)
    else:
        mods = ["q_proj", "k_proj", "v_proj", "o_proj"] + ([] if a.targets == "attention" else ["gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=mods,
                                                 task_type="CAUSAL_LM"))
    model.to(device)
    total = sum(p.numel() for p in model.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    for p in params:
        p.data = p.data.float()                                   # adapters train in fp32, the frozen base stays small
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))

    B, accum, steps = a.batch_size, a.grad_accum, a.steps
    print(f"\n=== stage: sft   preset: qwen   device: {device}   precision: {precision}", flush=True)
    print(f"    params {total / 1e6:.2f} M | block {a.max_len} | batch {B}x{accum} | {steps} steps | "
          f"lora rank {a.rank} trains {n_train / 1e6:.2f} M ({n_train / total:.2%}) | lr {a.lr:g}", flush=True)

    def batch_of(rows):
        n = max(len(r[0]) for r in rows)
        ids = torch.full((len(rows), n), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(rows), n), -100, dtype=torch.long)
        att = torch.zeros((len(rows), n), dtype=torch.long)
        for i, (x, m) in enumerate(rows):
            ids[i, :len(x)] = torch.tensor(x)
            att[i, :len(x)] = 1
            lab[i, :len(x)] = torch.tensor([t if k else -100 for t, k in zip(x, m)])
        return ids.to(device), att.to(device), lab.to(device)

    def loss_sum(rows):
        ids, att, lab = batch_of(rows)
        return answer_loss(model, ids, att, lab)

    by_cat_last: dict = {}

    def evaluate() -> float:
        """Token-weighted validation loss over the mixed set; also remembers the loss of each category (by_cat_last)."""
        model.eval()
        sums: dict[str, list] = {}
        with torch.no_grad():
            cats = list(dict.fromkeys(c for c, _ in val))
            for c in cats:
                rows = [r for cc, r in val if cc == c]
                for i in range(0, len(rows), 4):
                    s, k = loss_sum(rows[i:i + 4])
                    acc = sums.setdefault(c, [0.0, 0])
                    acc[0] += float(s)
                    acc[1] += k
        model.train()
        by_cat_last.clear()
        by_cat_last.update({c: a_[0] / max(a_[1], 1) for c, a_ in sums.items()})
        return sum(a_[0] for a_ in sums.values()) / max(sum(a_[1] for a_ in sums.values()), 1)

    def save(path: Path, step: int, val_loss: float) -> None:
        if path.exists():
            shutil.rmtree(path)
        model.save_pretrained(path)
        write_meta(path, a, step, val_loss, total, n_train)

    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))

    def lr_at(step: int) -> float:
        return lr_schedule(step, steps, a.lr, a.warmup)

    stale, best_step, early, peak_gb = 0, 0, False, 0.0
    best, t0, tlast, run_loss, run_n, tok_count, win = float("inf"), time.time(), time.time(), 0.0, 0, 0, 0
    model.train()
    v0 = evaluate()
    print(f"  >> val mix {v0:.3f}   [before training]   ({len(val)} held-out examples from {len(by_cat_last)} kinds)", flush=True)
    step = 0
    while step < steps and not stop["now"]:
        step += 1
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        rows = []
        while len(rows) < B * accum:
            r = make(D.draw(train, weights, rng))
            if r:
                rows.append(r)
        n_target = sum(sum(m) for _, m in rows)
        rows.sort(key=lambda r: len(r[0]))                      # similar lengths together: less padding (the sum over the step is the same)
        for i in range(0, len(rows), B):
            s, _ = loss_sum(rows[i:i + B])
            peak_gb = max(peak_gb, float(gb_in_use(device) or 0))          # right after the forward pass: activations are alive, so this is close to the peak
            (s / n_target).backward()                           # one average over every answer token in the step
            run_loss += float(s.detach())
        run_n += n_target
        tok_count += sum(len(x) for x, _ in rows)
        win += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device.type == "mps" and step % 5 == 0:
            torch.mps.empty_cache()                             # the Apple GPU allocator hoards memory; hand it back so the Mac does not swap
        if step % a.log_every == 0 or step == steps:
            dt = (time.time() - tlast) / max(win, 1)
            print(f"step {step:6d}/{steps} | loss {run_loss / max(run_n, 1):.3f} | lr {lr_at(step):.2e} | "
                  f"{dt:.2f}s/step | {tok_count / max(win, 1) / max(dt, 1e-6) / 1e3:.1f}k tok/s"
                  + (f" | mem {peak_gb:.1f} GB" if peak_gb else "") + f" | {(time.time() - t0) / 60:.1f} min",
                  flush=True)
            run_loss, run_n, tlast, tok_count, win, peak_gb = 0.0, 0, time.time(), 0, 0, 0.0
        if a.max_minutes and (time.time() - t0) / 60 >= a.max_minutes:
            print(f"    time budget reached at step {step}", flush=True)
            stop["now"] = True
        if step % a.eval_every == 0 or step == steps or stop["now"]:
            v = evaluate()
            print(f"  >> val mix {v:.3f}", flush=True)
            print("     by kind: " + ", ".join(f"{c} {x:.2f}" for c, x in sorted(by_cat_last.items(), key=lambda kv: -kv[1])), flush=True)
            if v < best - a.min_delta:
                stale = 0
            else:
                stale += 1
            if v < best:                                        # keep the BEST version, not the last: later steps may
                best, best_step = v, step                       # start to memorise the training answers
                save(tmp_dir, step, v)
                print(f"     (best so far, saved at step {step})", flush=True)
            if a.patience and stale >= a.patience and not stop["now"] and step < steps:
                print(f"    validation has not improved for {stale} checks: stopping early at step {step} "
                      f"(the best version, from step {best_step}, is kept; training any longer only memorises)", flush=True)
                early = True
                break

    final = evaluate()
    print(f"  final val mix {final:.3f}  (best {min(best, final):.3f})", flush=True)
    if final < best or not tmp_dir.exists():
        best = final
        save(tmp_dir, step, final)
    print(f"keeping the best version (val {best:.3f})", flush=True)
    swap_in(tmp_dir, final_dir, name)
    sample = ["make it dark mode", "remember that I play piano", "how do I add a library note?"] if helper else ["Were you exiled?", "Why?"]
    try:
        model.eval()
        model.config.use_cache = True
        hist, text = [], ""
        for q in sample:
            from .qwen_data import messages_for, render
            turns = [(x, y, None) for x, y in hist] + [(q, None, None)]
            if helper:
                from .ui import helper as HH
                msgs = messages_for(turns, HH.system_prompt({"theme": "system", "text_size": 1.0}, compact=True), final_answer=False)
                hist = []
            else:
                msgs = messages_for(turns, final_answer=False)
            ids = tok(render(tok, msgs, True), add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            end = tok.convert_tokens_to_ids("<|im_end|>")
            with torch.no_grad():
                out = model.generate(input_ids=ids, max_new_tokens=90, do_sample=False,
                                     eos_token_id=[end] if isinstance(end, int) and end >= 0 else tok.eos_token_id, pad_token_id=tok.pad_token_id)
            text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
            print(f"   you > {q}\n   ovid> {text}", flush=True)
            hist.append((q, text))
    except Exception as e:
        print(f"   (preview skipped: {e})")
