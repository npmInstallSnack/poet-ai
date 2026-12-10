"""Qwen as a second Ovid: download a pretrained Qwen, fine-tune it with LoRA, chat with it.

    python -m ovid qwen download --base Qwen/Qwen2.5-1.5B-Instruct
    python -m ovid qwen train    --base Qwen/Qwen2.5-1.5B-Instruct --steps 400
    python -m ovid qwen chat     --model qwen2.5-1.5b-instruct-ovid
    python -m ovid qwen fuse     --model qwen2.5-1.5b-instruct-ovid      (a standalone folder, no adapter needed)

Needs:  pip install transformers peft        (plus the base model, downloaded once from Hugging Face)
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

from .paths import CKPT

BASES = [
    # id, label, billions of parameters, license, rough download in GB
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5 0.5B", 0.5, "Apache-2.0", 1.0),
    ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5 1.5B", 1.5, "Apache-2.0", 3.1),
    ("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5 3B", 3.1, "Qwen research license", 6.2),
]
META = "ovid_qwen.json"


def available() -> tuple[bool, str]:
    miss = [m for m in ("transformers", "peft") if importlib.util.find_spec(m) is None]
    return (not miss, "" if not miss else f"Qwen needs a couple of packages. Run:  pip install {' '.join(miss)}")


def hub_cache() -> Path:
    try:
        from huggingface_hub import constants
        return Path(constants.HF_HUB_CACHE)
    except Exception:
        return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def is_cached(base: str) -> bool:
    if Path(base).is_dir():
        return (Path(base) / "config.json").exists()
    snap = hub_cache() / ("models--" + base.replace("/", "--")) / "snapshots"
    return snap.is_dir() and any((d / "config.json").exists() for d in snap.iterdir())


def slug(base: str) -> str:
    return Path(base).name.lower().replace(" ", "-")


def adapters() -> list[Path]:
    return sorted(d for d in CKPT.glob("*") if d.is_dir() and (d / META).exists())


def read_meta(d: Path) -> dict:
    try:
        return json.loads((d / META).read_text(encoding="utf8"))
    except (OSError, json.JSONDecodeError):
        return {}


# ------------------------------------------------------------------------------------------------------------
def pick_dtype(device, precision: str = "auto"):
    import torch
    from .train import resolve_precision
    want = precision if precision != "auto" else ("bf16" if device.type in ("cuda", "mps") else "fp32")
    got = resolve_precision(device, want, say=lambda *a, **k: None)
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(got, torch.float32), got


def load_base(base: str, dtype):
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
    except TypeError:                                   # older transformers call it torch_dtype
        return AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)


class QwenChat:
    """A Qwen (optionally with an Ovid LoRA adapter merged in) that answers like the from-scratch chat model does:
    history -> prompt, library note in front of the question, streamed text out."""

    def __init__(self, spec: str, device):
        """spec = a fine-tune folder under checkpoints/, or a base model id/path (prompted only)."""
        import torch
        from transformers import AutoTokenizer
        d = CKPT / Path(spec).name
        self.adapter = d if (d / META).exists() else None
        meta = read_meta(d) if self.adapter else {}
        self.base = meta.get("base") or spec
        self.system = meta.get("system")                       # exactly what it was trained with
        from .qwen_data import SYSTEM
        self.system = self.system or SYSTEM
        self.device = device
        dtype, self.precision = pick_dtype(device, "auto")
        self.tok = AutoTokenizer.from_pretrained(self.base)
        model = load_base(self.base, dtype)
        if self.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(self.adapter)).merge_and_unload()
        self.model = model.to(device).eval()
        self.ctx = 3072
        end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.stop = [i for i in {end, self.tok.eos_token_id} if isinstance(i, int) and i >= 0]
        self.num_params = sum(p.numel() for p in self.model.parameters())

    def num_params_m(self) -> float:
        return self.num_params / 1e6

    def plain(self):
        """The same Qwen with no Ovid adapter (loaded once, on first use).  Deep think plans and writes with it, because the
        fine-tune only knows how to give short in-character replies.  `self` when there is no adapter to leave out."""
        if self.adapter is None:
            return self
        if getattr(self, "_plain", None) is None:
            self._plain = type(self)(self.base, self.device)
        return self._plain

    def prompt_list(self, history: list, line: str, note: str | None, max_new: int, memory: int, extra: str = "") -> list[int]:
        from .qwen_data import messages_for, render
        recent = list(history[-memory:]) if memory else []
        while True:
            turns = [(q, a, n) for q, a, n in recent] + [(line, None, note)]
            text = render(self.tok, messages_for(turns, self.system + extra, final_answer=False), generation_prompt=True)
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            if not recent or len(ids) + max_new <= self.ctx:
                return ids
            recent = recent[1:]

    def prompt_ids(self, history: list, line: str, note: str | None, max_new: int, memory: int, extra: str = ""):
        import torch
        return torch.tensor([self.prompt_list(history, line, note, max_new, memory, extra)])

    def complete(self, system: str, turns: list, s: dict, on_text=None, cancelled=lambda: False, max_new: int = 260, temp: float = 0.2, prefix: str = "") -> str:
        """A chat with ANY system prompt (the help bot uses this); turns = [(user, assistant|None), ...], low temperature."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        from transformers.generation.streamers import BaseStreamer
        from .qwen_data import render
        msgs = [{"role": "system", "content": system}]
        for u, a in turns:
            msgs.append({"role": "user", "content": u})
            if a is not None:
                msgs.append({"role": "assistant", "content": a})
        ids = self.tok(render(self.tok, msgs, True) + prefix, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        out_ids: list[int] = []
        tok = self.tok

        class Stream(BaseStreamer):
            first = True

            def put(self, value):
                if Stream.first:
                    Stream.first = False
                    return
                out_ids.extend(int(x) for x in value.reshape(-1).tolist())
                if on_text:
                    text = prefix + tok.decode(out_ids, skip_special_tokens=True)
                    if not text.endswith("�"):
                        on_text(text)

            def end(self):
                pass

        class Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return torch.full((input_ids.shape[0],), bool(cancelled()), dtype=torch.bool, device=input_ids.device)

        with torch.no_grad():
            sampling = dict(do_sample=True, temperature=temp, top_p=0.9, top_k=40) if temp > 0.02 else dict(do_sample=False)
            self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, **sampling,
                                eos_token_id=self.stop, pad_token_id=self.stop[0],
                                streamer=Stream(), stopping_criteria=StoppingCriteriaList([Cancel()]))
        return (prefix + tok.decode(out_ids, skip_special_tokens=True)).strip()

    def generate(self, history: list, line: str, note: str | None, s: dict, on_text=None, cancelled=lambda: False) -> str:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        from transformers.generation.streamers import BaseStreamer
        from .qwen_data import system_extras
        ids = self.prompt_ids(history, line, note, int(s["max_len"]), int(s["memory"]), system_extras(s)).to(self.device)
        n_prompt = ids.shape[1]
        grounded = bool(note)
        # A fluent pretrained model needs gentler sampling than the small one: a repetition penalty pushes it off the
        # right word (Latin and names suffer most) and a high temperature invents.  So cap both.
        temp = min(float(s["temperature"]), 0.35 if grounded else 0.6)
        out_ids: list[int] = []
        tok = self.tok

        class Stream(BaseStreamer):
            first = True

            def put(self, value):                               # the first call is the prompt itself
                if Stream.first:
                    Stream.first = False
                    return
                out_ids.extend(int(x) for x in value.reshape(-1).tolist())
                if on_text:
                    text = tok.decode(out_ids, skip_special_tokens=True)
                    if not text.endswith("�"):
                        on_text(text)

            def end(self):
                pass

        class Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return torch.full((input_ids.shape[0],), bool(cancelled()), dtype=torch.bool, device=input_ids.device)

        kw = dict(max_new_tokens=int(s["max_len"]), eos_token_id=self.stop, pad_token_id=self.stop[0],
                  streamer=Stream(), stopping_criteria=StoppingCriteriaList([Cancel()]),
                  repetition_penalty=1.0 if grounded else min(float(s["repetition"]), 1.05))
        if temp > 0.02:
            kw.update(do_sample=True, temperature=temp, top_k=int(s["top_k"]), top_p=float(s["top_p"]))
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
        return tok.decode(out_ids, skip_special_tokens=True).strip()


    def title(self, question: str, answer: str) -> str:
        """A 2-5 word title for a chat, or "" if the model did not produce a usable one."""
        import torch
        from .qwen_data import render
        msgs = [{"role": "system", "content": "You write short titles for conversations."},
                {"role": "user", "content": "Write a title of 2 to 5 words for this conversation. Reply with the title only: "
                 f"no quotes, no full stop.\n\nUser: {question[:300]}\nAnswer: {answer[:400]}"}]
        ids = self.tok(render(self.tok, msgs, True), add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=16, do_sample=False,
                                      eos_token_id=self.stop, pad_token_id=self.stop[0])
        t = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0].strip(" \"'“”*.#")
        return t if 0 < len(t.split()) <= 8 and len(t) <= 60 else ""


# ------------------------------------------------------------------------------------------------------------
def download(base: str) -> None:
    if Path(base).is_dir():
        print(f"{base} is a local folder, nothing to download.")
        return
    ok, why = available()
    if not ok:
        raise SystemExit(why)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import HfApi, snapshot_download
    total = 0
    try:
        info = HfApi().model_info(base, files_metadata=True)
        total = sum(f.size or 0 for f in info.siblings if f.rfilename.endswith((".safetensors", ".json", ".txt", ".model")))
    except Exception as e:
        print(f"(could not look up the size: {e})")
    print(f"downloading {base}" + (f"  (about {total / 1e9:.1f} GB)" if total else "") + " ...", flush=True)
    folder = hub_cache() / ("models--" + base.replace("/", "--"))
    done = threading.Event()

    def watch():
        last = 0
        while not done.wait(4):
            have = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) if folder.exists() else 0
            if have != last:
                print(f"  {have / 1e9:.2f} GB" + (f" of {total / 1e9:.1f} GB" if total else ""), flush=True)
                last = have

    threading.Thread(target=watch, daemon=True).start()
    try:
        path = snapshot_download(base, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"])
    finally:
        done.set()
    print(f"done: {path}")


def chat_main(argv: list[str]) -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m ovid qwen chat")
    ap.add_argument("--model", required=True, help="a fine-tune folder name in checkpoints/, or a base model id")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-len", type=int, default=220)
    ap.add_argument("--no-library", action="store_true")
    a = ap.parse_args(argv)
    ok, why = available()
    if not ok:
        raise SystemExit(why)
    from .train import pick_device
    dev = pick_device(a.device)
    print(f"loading {a.model} on {dev} ...")
    m = QwenChat(a.model, dev)
    lib = None
    if not a.no_library:
        try:
            from . import library
            lib = library.load()
        except Exception as e:
            print(f"(no library: {e})")
    s = {"temperature": a.temperature, "top_k": 40, "top_p": 0.95, "repetition": 1.1, "max_len": a.max_len, "memory": 6}
    history = []
    print("Ask Ovid something (empty line to quit).\n")
    while True:
        try:
            q = input("you  > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        hit = lib.retrieve(q) if lib else None
        note = hit.entry.note() if hit else None
        t0 = time.time()
        text = m.generate(history, q, note, s)
        print(f"ovid > {text}" + (f"\n[library: {hit.entry.head}]" if hit else "") + f"   ({time.time() - t0:.1f}s)\n")
        history.append((q, text, note))


def fuse_main(argv: list[str]) -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m ovid qwen fuse", description="merge the adapter into the base model and save a standalone folder")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    from .train import pick_device
    m = QwenChat(a.model, pick_device("cpu"))
    out = Path(a.out) if a.out else CKPT / (Path(a.model).name + "-merged")
    m.model.save_pretrained(out)
    m.tok.save_pretrained(out)
    print(f"saved {out}  (load it anywhere with transformers; it no longer needs the adapter)")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[2:] if argv is None else argv)
    sub, rest = (argv[0], argv[1:]) if argv else ("", [])
    if sub == "download":
        import argparse
        ap = argparse.ArgumentParser(prog="python -m ovid qwen download")
        ap.add_argument("--base", default=BASES[1][0])
        download(ap.parse_args(rest).base)
    elif sub == "train":
        from .qwen_train import main as m
        m(rest)
    elif sub == "chat":
        chat_main(rest)
    elif sub == "fuse":
        fuse_main(rest)
    else:
        print(__doc__)
