"""Talk to your Ovid in the terminal.

    python -m ovid chat                     # uses checkpoints/<preset>_sft.pt
    python -m ovid chat --ckpt checkpoints/small_sft.pt --temp 0.6
    python -m ovid sample --prompt "<|latin|>Tristia 4.10"   # raw completion from the pretrained model
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from . import ask
from . import tokenizer as T
from .paths import CKPT, PROCESSED
from .train import load_ckpt, pick_device

HELP = """commands:
  /help             this list
  /reset            forget the conversation
  /temp 0.7         sampling temperature (0 = always the most likely word; ~0.5-0.9 is nice)
  /topk 40          top-k sampling
  /len 200          maximum answer length in tokens
  /memory 6         how many earlier exchanges Ovid remembers (0 = each question stands alone)
  /library on|off   let Ovid look things up (poems with citations, myths, stats, your notes in data/library/)
  /why              what the library found for the last question, and how well it matched
  /find storm       search the library yourself (no model involved)
  /raw              toggle raw mode: your text is continued as-is (try:  <|latin|>Amores 1.1)
  /quit             leave (Vale!)"""

BANNER = r"""
  ___           _     _        ____ ____ _____
 / _ \__   __(_) __| |      / ___|  _ \_   _|
| | | \ \ / /| |/ _` |_____| |  _| |_) || |
| |_| |\ V / | | (_| |_____| |_| |  __/ | |
 \___/  \_/  |_|\__,_|      \____|_|    |_|
"""


def find_ckpt(path: str, preset: str) -> Path:
    if path:
        return Path(path)
    for name in (f"{preset}_sft.pt", f"{preset}_pretrain.pt"):
        if (CKPT / name).exists():
            return CKPT / name
    cands = sorted(CKPT.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise SystemExit("No checkpoint found in checkpoints/. Train first:  python -m ovid train --preset small")
    return cands[0]


class Streamer:
    """Print tokens as they arrive, holding back incomplete UTF-8 characters."""
    def __init__(self, tok):
        self.tok, self.ids, self.printed = tok, [], ""

    def __call__(self, i: int) -> None:
        self.ids.append(i)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return
        sys.stdout.write(text[len(self.printed):])
        sys.stdout.flush()
        self.printed = text


def chat_main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ovid chat")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--rep", type=float, default=1.1, help="repetition penalty")
    ap.add_argument("--len", type=int, default=200)
    ap.add_argument("--memory", type=int, default=6, help="earlier exchanges Ovid remembers")
    ap.add_argument("--once", default="", help="ask one question, print the answer, and exit")
    ap.add_argument("--no-library", action="store_true", help="do not look anything up")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    path = find_ckpt(args.ckpt, args.preset)
    model, ck = load_ckpt(path, device)
    model.eval()
    tok = T.load_tokenizer(PROCESSED / "tokenizer.json")
    stop = (T.END, T.EOS, T.USER)
    raw, history = False, []
    temp, top_k, mx, memory = args.temp, args.top_k, args.len, args.memory
    lib, last_hit = None, None
    if not args.no_library:
        try:
            from . import library
            lib = library.load()
        except Exception as ex:                                  # chat still works without a library
            print(f"(no library: {ex}; run `python -m ovid library build`)")

    def answer(prompt_text: str, grounded: bool = False) -> str:
        ids = torch.tensor([tok.encode(prompt_text).ids], device=device)
        st = Streamer(tok)
        # quoting a note means repeating its words: no repetition penalty, and a cooler temperature
        model.generate(ids, max_new_tokens=mx, temperature=min(temp, 0.35) if grounded else temp, top_k=top_k,
                       top_p=args.top_p, repetition_penalty=1.0 if grounded else args.rep, stop_ids=stop, on_token=st)
        return st.printed

    if args.once:
        prompt, hit = ask.make_prompt([], args.once, lib, tok, model.cfg.block_size, mx, 0)
        answer(prompt, grounded=bool(hit))
        print(f"\n(library: {hit.entry.head})" if hit else "")
        return

    print(BANNER)
    print(f"  {path.name} | stage: {ck.get('stage')} | step {ck.get('step')} | "
          f"{model.num_params() / 1e6:.1f}M params | device: {device}")
    if ck.get("stage") != "sft":
        print("  (this is the pre-trained model, not the chat model: use /raw, or run the sft stage)")
    print("  Salve! Ask Ovid anything.  /help for commands.\n")
    while True:
        try:
            line = input("you  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nVale!")
            return
        if not line:
            continue
        if line.startswith("/"):
            cmd, *rest = line.split(maxsplit=1)
            val = rest[0] if rest else ""
            try:
                if cmd in ("/quit", "/exit", "/q"):
                    print("Vale!")
                    return
                elif cmd == "/help":
                    print(HELP)
                elif cmd == "/reset":
                    history.clear(); print("(memory cleared)")
                elif cmd == "/temp":
                    temp = float(val); print(f"(temperature {temp})")
                elif cmd == "/topk":
                    top_k = int(val); print(f"(top-k {top_k})")
                elif cmd == "/len":
                    mx = int(val); print(f"(max length {mx})")
                elif cmd == "/memory":
                    memory = int(val); print(f"(memory {memory})")
                elif cmd == "/raw":
                    raw = not raw; print(f"(raw mode {'on' if raw else 'off'})")
                elif cmd == "/library":
                    if val.lower() in ("on", "off"):
                        if val.lower() == "off":
                            lib = None
                        else:
                            from . import library
                            lib = library.load()
                    print(f"(library {'on: ' + str(len(lib.entries)) + ' entries' if lib else 'off'})")
                elif cmd == "/why":
                    if last_hit is None:
                        print("(the library found nothing good enough for the last question, so Ovid answered from memory)")
                    else:
                        h = last_hit
                        print(f"(from the library: {h.entry.kind}, {h.entry.source or 'n/a'}\n score {h.score:.1f}, "
                              f"coverage {h.coverage:.2f}, matched words: {', '.join(h.matched)})\n{h.entry.note()}")
                elif cmd == "/find":
                    if lib is None:
                        print("(library is off)")
                    for h in (lib.search(val, k=3) if lib else []):
                        print(f"\n{'USED' if h.ok() else 'weak'} score {h.score:.1f} coverage {h.coverage:.2f}\n{h.entry.note()}")
                else:
                    print("unknown command; /help")
            except ValueError:
                print("that needs a number")
            continue
        if raw:
            sys.stdout.write("text > " + line)
            answer(line.replace("\\n", "\n"))
            print("\n")
            continue
        prompt, last_hit = ask.make_prompt(history, line, lib, tok, model.cfg.block_size, mx, memory)
        sys.stdout.write("ovid > ")
        sys.stdout.flush()
        a = answer(prompt, grounded=bool(last_hit))
        print("\n" if not last_hit else f"\n  [library: {last_hit.entry.head}]\n")
        history.append((line, a.strip(), last_hit.entry.note() if last_hit else None))


def sample_main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ovid sample")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--prompt", default="<|latin|>Tristia 4.10\n")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--count", type=int, default=1)
    args = ap.parse_args(argv)
    device = pick_device(args.device)
    path = Path(args.ckpt) if args.ckpt else (CKPT / f"{args.preset}_pretrain.pt")
    model, _ = load_ckpt(path, device)
    tok = T.load_tokenizer(PROCESSED / "tokenizer.json")
    for i in range(args.count):
        ids = torch.tensor([tok.encode(args.prompt.replace("\\n", "\n")).ids], device=device)
        out = model.generate(ids, max_new_tokens=args.n, temperature=args.temp, top_k=50, stop_ids=(T.EOS,))
        print(f"--- sample {i + 1} " + "-" * 50)
        print(args.prompt.replace("\\n", "\n") + tok.decode(out))


if __name__ == "__main__":
    chat_main()
