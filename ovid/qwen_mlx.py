"""Qwen on Apple's MLX: the same chat as ovid.qwen.QwenChat, noticeably faster on a Mac (and lighter on memory).

    pip install mlx-lm

MLX cannot read a PEFT/LoRA adapter folder directly, so the adapter is merged into the base weights here (the same
arithmetic as peft's merge_and_unload: W + (B @ A) * alpha/r).  Training still uses PyTorch; this is only for chatting.
`merge_lora` is plain array math and is tested against peft on a tiny model.
"""
from __future__ import annotations

import json
from pathlib import Path

from .paths import CKPT
from .qwen import META, QwenChat, read_meta


def available() -> tuple[bool, str]:
    import sys
    if sys.platform != "darwin":
        return False, "MLX only runs on a Mac."
    try:
        import mlx.core  # noqa: F401
        import mlx_lm  # noqa: F401
    except Exception:
        return False, "MLX is not installed. Run: pip install mlx-lm"
    return True, ""


def lora_scale(cfg: dict) -> float:
    r = max(int(cfg.get("r", 16)), 1)
    alpha = float(cfg.get("lora_alpha", r))
    return alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r


def merge_lora(weights: dict, adapter: dict, scale: float, cast=lambda delta, like: delta, prefix: str = "base_model.model.") -> dict:
    """weights: {'model.layers.0.self_attn.q_proj.weight': W}; adapter: a PEFT state dict (lora_A / lora_B).
    -> only the weights that change, {name: W + B @ A * scale}.  Works for numpy, torch or mlx arrays."""
    out = {}
    for k, A in adapter.items():
        if not k.endswith(".lora_A.weight"):
            continue
        base = k[: -len(".lora_A.weight")]
        B = adapter.get(base + ".lora_B.weight")
        name = (base[len(prefix):] if base.startswith(prefix) else base) + ".weight"
        if B is None or name not in weights:
            continue
        W = weights[name]
        out[name] = W + cast((B @ A) * scale, W)
    return out


class QwenMLX(QwenChat):
    def __init__(self, spec: str, device=None):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm import load
        from transformers import AutoTokenizer
        d = CKPT / Path(spec).name
        self.adapter = d if (d / META).exists() else None
        meta = read_meta(d) if self.adapter else {}
        self.base = meta.get("base") or spec
        from .qwen_data import SYSTEM
        self.system = meta.get("system") or SYSTEM
        self.device = "mlx"
        self.precision = "mlx"
        self.tok = AutoTokenizer.from_pretrained(self.base)
        self.model, self._mtok = load(self.base)
        if self.adapter:
            f = self.adapter / "adapter_model.safetensors"
            cfg = json.loads((self.adapter / "adapter_config.json").read_text(encoding="utf8"))
            lora = mx.load(str(f))
            flat = dict(tree_flatten(self.model.parameters()))
            new = merge_lora(flat, lora, lora_scale(cfg), cast=lambda delta, like: delta.astype(like.dtype))
            if not new:
                raise RuntimeError("the adapter did not match this base model")
            self.model.load_weights(list(new.items()), strict=False)
            mx.eval(self.model.parameters())
        self.ctx = 3072
        end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.stop = [i for i in {end, self.tok.eos_token_id} if isinstance(i, int) and i >= 0]
        self.num_params = sum(v.size for _, v in tree_flatten(self.model.parameters()))

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _run(self, ids: list[int], max_new: int, temp: float, top_k: int, top_p: float, rep: float, on_text, cancelled) -> str:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler
        sampler = make_sampler(temp=temp if temp > 0.02 else 0.0, top_p=top_p if temp > 0.02 else 0.0, top_k=top_k if temp > 0.02 else 0)
        kw = {"logits_processors": make_logits_processors(repetition_penalty=rep, repetition_context_size=64)} if rep > 1.0 else {}
        out: list[int] = []
        for r in stream_generate(self.model, self._mtok, prompt=ids, max_tokens=max_new, sampler=sampler, **kw):
            t = int(r.token)
            if t in self.stop:
                break
            out.append(t)
            if on_text:
                text = self.tok.decode(out, skip_special_tokens=True)
                if not text.endswith("�"):
                    on_text(text)
            if cancelled():
                break
        return self.tok.decode(out, skip_special_tokens=True).strip()

    def generate(self, history, line, note, s, on_text=None, cancelled=lambda: False) -> str:
        from .qwen_data import system_extras
        ids = self.prompt_list(history, line, note, int(s["max_len"]), int(s["memory"]), system_extras(s))
        grounded = bool(note)
        temp = min(float(s["temperature"]), 0.35 if grounded else 0.6)
        return self._run(ids, int(s["max_len"]), temp, int(s["top_k"]), float(s["top_p"]),
                         1.0 if grounded else min(float(s["repetition"]), 1.05), on_text, cancelled)

    def complete(self, system: str, turns: list, s: dict, on_text=None, cancelled=lambda: False, max_new: int = 260, temp: float = 0.2, prefix: str = "") -> str:
        from .qwen_data import render
        msgs = [{"role": "system", "content": system}]
        for u, a in turns:
            msgs.append({"role": "user", "content": u})
            if a is not None:
                msgs.append({"role": "assistant", "content": a})
        out = self._run(self._ids(render(self.tok, msgs, True) + prefix), max_new, temp, 40, 0.9, 1.0, (lambda t: on_text(prefix + t)) if (on_text and prefix) else on_text, cancelled)
        return (prefix + out).strip()

    def title(self, question: str, answer: str) -> str:
        from .qwen_data import render
        msgs = [{"role": "system", "content": "You write short titles for conversations."},
                {"role": "user", "content": "Write a title of 2 to 5 words for this conversation. Reply with the title only: "
                 f"no quotes, no full stop.\n\nUser: {question[:300]}\nAnswer: {answer[:400]}"}]
        t = self._run(self._ids(render(self.tok, msgs, True)), 16, 0.0, 0, 0.0, 1.0, None, lambda: False)
        t = t.split("\n")[0].strip(" \"'“”*.#")
        return t if 0 < len(t.split()) <= 8 and len(t) <= 60 else ""
