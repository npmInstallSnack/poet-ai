"""python -m ovid <command>"""
import sys

USAGE = """Ovid-GPT: a tiny GPT trained from scratch on Ovid.

  python -m ovid download [--gutenberg]   fetch Ovid (Latin + English), dictionaries, chat data
  python -m ovid prepare                  clean text, train tokenizer, encode everything
  python -m ovid train --preset small     pretrain, then chat fine-tune   (tiny | small | medium | large)
  python -m ovid retrain --preset medium  re-do ONLY the chat stage on an existing model (fast, keeps pre-training)
  python -m ovid library build|search|stats|eval   the library Ovid looks things up in (poems, notes, stats)
  python -m ovid qwen download|train|chat|fuse   a pretrained Qwen fine-tuned into Ovid with LoRA (pip install transformers peft)
  python -m ovid helper data|train        a short training run (minutes) for the in-app help bot
  python -m ovid profreader "text"        fix spelling as text streams in (or pipe text into it); no model needed
  python -m ovid ui                       the app: chat window, model picker, training dashboard, library (or: python ovid_app.py)
  python -m ovid chat                     talk to it in the terminal
  python -m ovid sample --prompt "<|latin|>Amores 1.1\\n"   raw text from the pretrained model
  python -m ovid all --preset small       download + prepare + train + chat
"""


def main() -> None:
    cmd, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "download":
        from .download import main as m
        raise SystemExit(m(rest))
    elif cmd == "prepare":
        from .prepare import main as m
        m(rest)
    elif cmd == "train":
        from .train import main as m
        m(rest)
    elif cmd == "retrain":
        from .retrain import main as m
        m(rest)
    elif cmd == "library":
        from .library import main as m
        m(rest)
    elif cmd == "qwen":
        from .qwen import main as m
        m(rest)
    elif cmd == "helper":
        from .helper_train import main as m
        m(rest)
    elif cmd == "profreader":
        from .profreader import main as m
        m(rest)
    elif cmd == "ui":
        from .ui import main as m
        m(rest)
    elif cmd == "chat":
        from .chat import chat_main as m
        m(rest)
    elif cmd == "sample":
        from .chat import sample_main as m
        m(rest)
    elif cmd == "all":
        from .download import main as dl
        from .prepare import main as prep
        from .train import main as tr
        from .chat import chat_main as ch
        if dl([]):
            raise SystemExit("download failed")
        prep([])
        tr(rest)
        preset = rest[rest.index("--preset") + 1] if "--preset" in rest else "small"
        ch(["--preset", preset])
    else:
        print(USAGE)


if __name__ == "__main__":
    main()
