"""One place for every directory the project reads or writes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"              # downloaded sources (gitignored)
PROCESSED = DATA / "processed"  # cleaned text, tokenizer, token bins (gitignored)
HANDWRITTEN = DATA / "handwritten"  # hand-written persona Q&A (committed)
EXTRA = DATA / "extra_texts"    # drop your own .txt files here (e.g. more translations)
CKPT = ROOT / "checkpoints"

for _d in (RAW, PROCESSED, HANDWRITTEN, EXTRA, CKPT):
    _d.mkdir(parents=True, exist_ok=True)
