"""Your own documents as part of the library: drop in a PDF, Word file, text or Markdown and Ovid can look things up in it.

The text is cut into small searchable pieces and written as a library note file, so everything else (retrieval,
citation cards, the Qwen grounding) works unchanged.  Nothing leaves your computer.
"""
from __future__ import annotations

import io
import json
import re
import time
import zipfile
from pathlib import Path

from ..library import LIBRARY_DIR

DOCS = LIBRARY_DIR / "docs"
INDEX = DOCS / "index.json"
MAX_BYTES = 40 * 1024 * 1024
MAX_CHUNKS = 6000
EXT = (".pdf", ".docx", ".txt", ".md", ".markdown")


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")
    return s[:40] or "document"


def extract(name: str, data: bytes) -> list[tuple[str, str]]:
    """-> [(where, text)] where `where` is 'p. 3' for pages or '' for flowing text."""
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("Reading PDFs needs one small package: pip install pypdf") from None
        r = PdfReader(io.BytesIO(data))
        if r.is_encrypted:
            try:
                r.decrypt("")
            except Exception:
                raise RuntimeError("That PDF is password-protected.") from None
        pages = [(f"p. {i + 1}", (p.extract_text() or "")) for i, p in enumerate(r.pages)]
        if not any(t.strip() for _, t in pages):
            raise RuntimeError("No text found: this PDF looks like scanned images (it would need OCR).")
        return pages
    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                xml = z.read("word/document.xml").decode("utf8", "replace")
        except Exception:
            raise RuntimeError("That does not look like a Word .docx file.") from None
        paras = re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)
        text = "\n".join("".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, flags=re.S)) for p in paras)
        text = re.sub(r"&amp;", "&", re.sub(r"&lt;", "<", re.sub(r"&gt;", ">", text)))
        return [("", text)]
    if ext in (".txt", ".md", ".markdown"):
        for enc in ("utf8", "utf-16", "latin-1"):
            try:
                return [("", data.decode(enc))]
            except UnicodeDecodeError:
                continue
    raise RuntimeError(f"I can read {', '.join(EXT)} files, not {ext or 'this'}.")


def chunks(text: str, size: int = 400) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text.replace("\r", ""))
    text = re.sub(r"-\n(?=[a-z])", "", text)                   # PDF hyphenation at line ends
    out = []
    for para in re.split(r"\n\s*\n|\n(?=[A-Z0-9#•-])", text):
        para = re.sub(r"\s+", " ", para).strip(" #")
        if len(para) < 25:
            continue
        sents = re.split(r"(?<=[.!?])\s+", para)
        cur = ""
        for s in sents:
            if cur and len(cur) + len(s) > size:
                out.append(cur)
                cur = s
            else:
                cur = f"{cur} {s}".strip()
        if cur:
            out.append(cur)
    return out


def _title(stem: str, piece: str) -> str:
    words = re.sub(r"[^\w' -]", " ", piece).split()[:8]
    return f"{stem}: {' '.join(words)}"


def _load_index() -> dict:
    try:
        return json.loads(INDEX.read_text(encoding="utf8"))
    except Exception:
        return {}


def list_docs() -> list[dict]:
    idx = _load_index()
    return sorted(({"id": k, **v} for k, v in idx.items() if (DOCS / f"{k}.txt").exists()), key=lambda d: -d["added"])


def add(name: str, data: bytes) -> dict:
    if len(data) > MAX_BYTES:
        raise RuntimeError("That file is bigger than 40 MB.")
    sections = extract(name, data)
    stem = Path(name).stem[:50]
    did = f"doc-{_slug(name)}"
    n = 1
    idx = _load_index()
    while did in idx and idx[did].get("name") != name:           # same name replaces, a different file with the same slug gets a number
        n += 1
        did = f"doc-{_slug(name)}-{n}"
    blocks, total = [], 0
    for where, text in sections:
        for piece in chunks(text):
            total += 1
            if total > MAX_CHUNKS:
                break
            src = f"{name}, {where}" if where else name
            blocks.append(f"title: {_title(stem, piece)}\nkind: note\ntags: {stem}\nsource: {src}\n\n{piece}")
        if total > MAX_CHUNKS:
            break
    if not blocks:
        raise RuntimeError("I could not find any text in that file.")
    DOCS.mkdir(parents=True, exist_ok=True)
    tmp = DOCS / f"{did}.txt.tmp"
    tmp.write_text("\n===\n".join(blocks) + "\n", encoding="utf8")
    tmp.replace(DOCS / f"{did}.txt")
    idx[did] = {"name": name, "chunks": len(blocks), "pages": len([s for s in sections if s[0]]) or None, "added": time.time(), "kb": round(len(data) / 1024)}
    INDEX.write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf8")
    return {"id": did, **idx[did]}


def remove(did: str) -> bool:
    did = Path(did).name
    idx = _load_index()
    f = DOCS / f"{did}.txt"
    ok = f.exists() or did in idx
    if f.exists():
        f.unlink()
    idx.pop(did, None)
    if DOCS.exists():
        INDEX.write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf8")
    return ok
