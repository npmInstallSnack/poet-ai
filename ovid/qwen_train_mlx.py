"""LoRA fine-tuning of Qwen on Apple's MLX:  python -m ovid qwen train --engine mlx

The same job as qwen_train.py (same data, same weighted sampler, same validation set, same log lines, same early stopping and
best-checkpoint rules) with the model maths done by MLX instead of PyTorch.  On a Mac, MLX works directly in unified memory and
usually trains faster and in much less memory than PyTorch on the Apple GPU ("mps").

The adapter is saved in the PEFT format, exactly like the PyTorch trainer does, so everything else keeps working unchanged:
the chat (PyTorch or MLX), the helper, the model menu, copying the folder to another computer.  MLX keeps a LoRA pair as
`lora_a` (in x r) and `lora_b` (r x out); PEFT keeps `lora_A.weight` (r x in) and `lora_B.weight` (out x r), the transposes.
MLX multiplies the update by `scale`, PEFT by alpha/r, so scale = alpha/r makes the two identical.
"""
from __future__ import annotations

import json
import shutil
import signal
import time
from pathlib import Path

from . import qwen as Q
from . import qwen_data as D
from .paths import CKPT

PEFT_PREFIX = "base_model.model."


def lora_keys(targets: str) -> list[str]:
    keys = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
    return keys if targets == "attention" else keys + ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def to_peft(flat: dict) -> dict:
    """{'model.layers.0.self_attn.q_proj.lora_a': (in, r)} -> {'base_model.model.model.layers.0...lora_A.weight': (r, in)}.
    Arrays may be anything with .T (numpy / mlx)."""
    out = {}
    for k, v in flat.items():
        if k.endswith(".lora_a"):
            out[PEFT_PREFIX + k[: -len(".lora_a")] + ".lora_A.weight"] = v.T
        elif k.endswith(".lora_b"):
            out[PEFT_PREFIX + k[: -len(".lora_b")] + ".lora_B.weight"] = v.T
    return out


def from_peft(flat: dict) -> dict:
    """The reverse of to_peft (used to continue training an existing PEFT fine-tune)."""
    out = {}
    for k, v in flat.items():
        k = k[len(PEFT_PREFIX):] if k.startswith(PEFT_PREFIX) else k
        if k.endswith(".lora_A.weight"):
            out[k[: -len(".lora_A.weight")] + ".lora_a"] = v.T
        elif k.endswith(".lora_B.weight"):
            out[k[: -len(".lora_B.weight")] + ".lora_b"] = v.T
    return out


def save_adapter(path: Path, model, rank: int, alpha: float, dropout: float, keys: list[str], base: str) -> None:
    """Write the model's LoRA weights as a PEFT adapter folder (adapter_model.safetensors + adapter_config.json)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    flat = {k: v.astype(mx.float32) for k, v in tree_flatten(model.trainable_parameters())}
    mx.save_safetensors(str(path / "adapter_model.safetensors"), to_peft(flat), metadata={"format": "pt"})
    from peft import LoraConfig
    LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=[k.split(".")[-1] for k in keys],
               task_type="CAUSAL_LM", base_model_name_or_path=base).save_pretrained(str(path))


def run(a, env: dict) -> None:
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        import numpy as np
        from mlx.utils import tree_flatten, tree_map
        from mlx_lm import load
        from mlx_lm.tuner.utils import linear_to_lora_layers
    except Exception as e:
        raise SystemExit(f"MLX is not installed ({e}). On a Mac: pip install mlx-lm   (or train with --engine torch)")
    from . import qwen_train as T
    tok, train, weights, val = env["tok"], env["train"], env["weights"], env["val"]
    rng, name, final_dir, tmp_dir, helper = env["rng"], env["name"], env["final_dir"], env["tmp_dir"], env["helper"]
    mx.random.seed(a.seed)

    print(f"loading {a.base} (MLX) ...", flush=True)
    model, mtok = load(a.base)
    model.freeze()
    n_layers = len(model.layers)
    keys = lora_keys(a.targets)
    linear_to_lora_layers(model, n_layers, {"rank": a.rank, "scale": a.alpha / a.rank, "dropout": a.dropout, "keys": keys})
    if a.from_adapter:
        src = CKPT / Path(a.from_adapter).name
        model.load_weights(list(from_peft(mx.load(str(src / "adapter_model.safetensors"))).items()), strict=False)
    if a.grad_checkpoint:
        try:
            from mlx_lm.tuner.trainer import grad_checkpoint
            grad_checkpoint(model.layers[0])                     # patches the layer class, so every layer is checkpointed
        except Exception as e:                                   # a different mlx-lm version: carry on without it
            print(f"    (gradient checkpointing is not available in this mlx-lm: {e})", flush=True)
    total = sum(v.size for _, v in tree_flatten(model.parameters()))
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    model.train()
    mx.eval(model.parameters())

    B, accum, steps = a.batch_size, a.grad_accum, a.steps
    print(f"\n=== stage: sft   preset: qwen   device: mlx   precision: bf16", flush=True)
    print(f"    params {total / 1e6:.2f} M | block {a.max_len} | batch {B}x{accum} | {steps} steps | "
          f"lora rank {a.rank} trains {n_train / 1e6:.2f} M ({n_train / total:.2%}) | lr {a.lr:g}", flush=True)

    tied = bool(getattr(model.args, "tie_word_embeddings", False))

    def head(h):
        return model.model.embed_tokens.as_linear(h) if tied else model.lm_head(h)

    def pack(rows):
        """rows: [(ids, answer_mask)] -> ids (B, L) int32 padded on the right (causal attention never looks right, so no mask is
        needed), the flat positions whose NEXT token is an answer token, and those target tokens."""
        n = max(len(r[0]) for r in rows)
        ids = np.zeros((len(rows), n), dtype=np.int32)
        lab = np.full((len(rows), n), -100, dtype=np.int64)
        for i, (x, m) in enumerate(rows):
            ids[i, :len(x)] = x
            lab[i, :len(x)] = [t if k else -100 for t, k in zip(x, m)]
        tgt = lab[:, 1:]
        keep = (tgt != -100).reshape(-1)
        idx = np.nonzero(keep)[0].astype(np.int32)
        return mx.array(ids), mx.array(idx), mx.array(tgt.reshape(-1)[idx].astype(np.int32)), int(keep.sum())

    def loss_fn(model, ids, idx, tgt, denom):
        h = model.model(ids)                                     # (B, L, D)
        h = h[:, :-1].reshape(-1, h.shape[-1])[idx]              # only the answer positions go through the 152k-word output layer
        ce = nn.losses.cross_entropy(head(h).astype(mx.float32), tgt, reduction="sum")
        return ce / denom

    value_and_grad = nn.value_and_grad(model, loss_fn)
    by_cat_last: dict = {}

    def evaluate() -> float:
        model.eval()
        sums: dict[str, list] = {}
        for c in dict.fromkeys(c for c, _ in val):
            rows = [r for cc, r in val if cc == c]
            for i in range(0, len(rows), 4):
                ids, idx, tgt, k = pack(rows[i:i + 4])
                s = loss_fn(model, ids, idx, tgt, 1.0)
                mx.eval(s)
                acc = sums.setdefault(c, [0.0, 0])
                acc[0] += float(s)
                acc[1] += k
        model.train()
        by_cat_last.clear()
        by_cat_last.update({c: x[0] / max(x[1], 1) for c, x in sums.items()})
        return sum(x[0] for x in sums.values()) / max(sum(x[1] for x in sums.values()), 1)

    def save(path: Path, step: int, val_loss: float) -> None:
        save_adapter(path, model, a.rank, a.alpha, a.dropout, keys, a.base)
        T.write_meta(path, a, step, val_loss, total, n_train, {"engine": "mlx"})

    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))

    opt = optim.AdamW(learning_rate=a.lr, betas=[0.9, 0.99], weight_decay=0.0)
    best, stale, best_step = float("inf"), 0, 0
    t0 = tlast = time.time()
    run_loss, run_n, tok_count, win = 0.0, 0, 0, 0
    v0 = evaluate()
    print(f"  >> val mix {v0:.3f}   [before training]   ({len(val)} held-out examples from {len(by_cat_last)} kinds)", flush=True)
    try:
        mx.reset_peak_memory()
    except Exception:
        pass
    step = 0
    while step < steps and not stop["now"]:
        step += 1
        opt.learning_rate = T.lr_schedule(step, steps, a.lr, a.warmup)
        rows = []
        while len(rows) < B * accum:
            r = D.encode(tok, D.draw(train, weights, rng), a.max_len)
            if r:
                rows.append(r)
        n_target = sum(sum(m) for _, m in rows)
        rows.sort(key=lambda r: len(r[0]))
        acc = None
        for i in range(0, len(rows), B):
            ids, idx, tgt, _ = pack(rows[i:i + B])
            s, g = value_and_grad(model, ids, idx, tgt, float(max(n_target, 1)))
            acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
            mx.eval(s, acc)
            run_loss += float(s) * max(n_target, 1)
        run_n += n_target
        tok_count += sum(len(x) for x, _ in rows)
        win += 1
        acc, _ = optim.clip_grad_norm(acc, 1.0)
        opt.update(model, acc)
        mx.eval(model.parameters(), opt.state)
        if step % a.log_every == 0 or step == steps:
            dt = (time.time() - tlast) / max(win, 1)
            try:
                peak = mx.get_peak_memory() / 1e9
                mx.reset_peak_memory()
            except Exception:
                peak = 0.0
            print(f"step {step:6d}/{steps} | loss {run_loss / max(run_n, 1):.3f} | lr {T.lr_schedule(step, steps, a.lr, a.warmup):.2e} | "
                  f"{dt:.2f}s/step | {tok_count / max(win, 1) / max(dt, 1e-6) / 1e3:.1f}k tok/s"
                  + (f" | mem {peak:.1f} GB" if peak else "") + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
            run_loss, run_n, tlast, tok_count, win = 0.0, 0, time.time(), 0, 0
        if a.max_minutes and (time.time() - t0) / 60 >= a.max_minutes:
            print(f"    time budget reached at step {step}", flush=True)
            stop["now"] = True
        if step % a.eval_every == 0 or step == steps or stop["now"]:
            v = evaluate()
            print(f"  >> val mix {v:.3f}", flush=True)
            print("     by kind: " + ", ".join(f"{c} {x:.2f}" for c, x in sorted(by_cat_last.items(), key=lambda kv: -kv[1])), flush=True)
            stale = 0 if v < best - a.min_delta else stale + 1
            if v < best:
                best, best_step = v, step
                save(tmp_dir, step, v)
                print(f"     (best so far, saved at step {step})", flush=True)
            if a.patience and stale >= a.patience and not stop["now"] and step < steps:
                print(f"    validation has not improved for {stale} checks: stopping early at step {step} "
                      f"(the best version, from step {best_step}, is kept; training any longer only memorises)", flush=True)
                break

    final = evaluate()
    print(f"  final val mix {final:.3f}  (best {min(best, final):.3f})", flush=True)
    if final < best or not tmp_dir.exists():
        best = final
        save(tmp_dir, step, final)
    print(f"keeping the best version (val {best:.3f})", flush=True)
    T.swap_in(tmp_dir, final_dir, name)
    try:                                                          # a short preview of what it learned, same prompts as the PyTorch trainer
        from mlx_lm import generate
        sample = ["make it dark mode", "remember that I play piano", "how do I add a library note?"] if helper else ["Were you exiled?", "Why?"]
        hist = []
        for q in sample:
            turns = [(x, y, None) for x, y in hist] + [(q, None, None)]
            if helper:
                from .ui import helper as HH
                msgs = D.messages_for(turns, HH.system_prompt({"theme": "system", "text_size": 1.0}, compact=True), final_answer=False)
                hist = []
            else:
                msgs = D.messages_for(turns, final_answer=False)
            ids = tok(D.render(tok, msgs, True), add_special_tokens=False)["input_ids"]
            text = generate(model, mtok, prompt=ids, max_tokens=90).strip()
            print(f"   you > {q}\n   ovid> {text}", flush=True)
            hist.append((q, text))
    except Exception as e:
        print(f"   (preview skipped: {e})")
