"""Download every source text / dictionary / dataset into data/raw.

Everything here is public domain or openly licensed (see SOURCES).  Files that already
exist are skipped, so it is safe to re-run.   `python -m ovid download`
"""
from __future__ import annotations

import json
import re
import ssl
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .paths import RAW

GH = "https://raw.githubusercontent.com"
PERSEUS_LAT = f"{GH}/PerseusDL/canonical-latinLit/master/data/phi0959"

# (name, url, license/credit)
SOURCES: list[tuple[str, str, str]] = []

# --- Ovid: Latin editions + English translations (Perseus Digital Library, CC BY-SA) ----------
_OVID_FILES = {
    "phi001": ["perseus-lat2", "perseus-eng2"],   # Amores
    "phi002": ["perseus-lat2", "perseus-eng2"],   # Heroides (Epistulae)
    "phi003": ["perseus-lat2", "perseus-eng2"],   # Medicamina faciei femineae
    "phi004": ["perseus-lat2", "perseus-eng2"],   # Ars Amatoria
    "phi005": ["perseus-lat2", "perseus-eng2"],   # Remedia Amoris
    "phi006": ["perseus-lat2", "perseus-eng3", "perseus-eng4"],  # Metamorphoses (More; Golding)
    "phi007": ["perseus-lat2"],                   # Fasti        (no English on Perseus)
    "phi008": ["perseus-lat2"],                   # Tristia      (no English on Perseus)
    "phi009": ["perseus-lat2"],                   # Ex Ponto     (no English on Perseus)
    "phi010": ["perseus-lat2"],                   # Ibis         (no English on Perseus)
}
for work, eds in _OVID_FILES.items():
    for ed in eds:
        SOURCES.append((f"ovid/{work}.{ed}.xml", f"{PERSEUS_LAT}/{work}/phi0959.{work}.{ed}.xml",
                        "Perseus Digital Library, CC BY-SA"))

# --- Dictionaries & reference works ---------------------------------------------------------
SOURCES += [
    ("dict/whitaker_DICTLINE.GEN", f"{GH}/mk270/whitakers-words/master/DICTLINE.GEN",
     "Whitaker's WORDS Latin-English dictionary (free for any use)"),
    ("dict/webster1913.json", f"{GH}/matthewreagan/WebstersEnglishDictionary/master/dictionary.json",
     "Webster's Unabridged Dictionary 1913 (public domain)"),
    ("ref/smith_biography_mythology.xml",
     f"{GH}/PerseusDL/canonical-pdlrefwk/master/data/viaf88890045/003/viaf88890045.003.perseus-eng1.xml",
     "Smith, Dict. of Greek & Roman Biography and Mythology (Perseus, CC BY-SA)"),
    ("ref/allen_greenough_grammar.xml",
     f"{GH}/PerseusDL/canonical-pdlrefwk/master/data/viaf39744457/001/viaf39744457.001.perseus-eng1.xml",
     "Allen & Greenough's New Latin Grammar (Perseus, CC BY-SA)"),
]

# --- General English + chat data (so a tiny model learns English and the chat format) --------
SOURCES += [
    ("chat/alpaca_data.json", f"{GH}/tatsu-lab/stanford_alpaca/main/alpaca_data.json",
     "Stanford Alpaca instruction data (CC BY-NC 4.0, research/hobby use)"),
    ("english/nltk_gutenberg.zip", f"{GH}/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip",
     "NLTK Gutenberg sample (Austen, KJV Bible, Milton, Shakespeare, ...; public domain)"),
]


def _ssl_context() -> ssl.SSLContext:
    """macOS Pythons from uv / python.org often can't find the system CA certificates
    (SSL: CERTIFICATE_VERIFY_FAILED). `certifi` ships its own bundle, so prefer that."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_CTX = _ssl_context()


def fetch(url: str, dest: Path, retries: int = 3) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ovid-gpt-hobby/0.1"})
            with urllib.request.urlopen(req, timeout=120, context=_CTX) as r, open(dest.with_suffix(dest.suffix + ".part"), "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            dest.with_suffix(dest.suffix + ".part").replace(dest)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"    attempt {attempt}/{retries} failed: {e}")
            if "CERTIFICATE_VERIFY_FAILED" in str(e):
                print("    -> certificate problem: run  pip install certifi  and try again "
                      "(or, with a python.org install, run 'Install Certificates.command').")
            time.sleep(2 * attempt)
    return False


# --- OPTIONAL: more English translations from Project Gutenberg (Tristia, Ex Ponto, Fasti, ...) ----
# Perseus has no English for Tristia / Ex Ponto / Fasti / Ibis. Gutenberg may; it is blocked in some
# sandboxes, so this is best-effort.  Ids are looked up through the Gutendex API at run time instead
# of being hard-coded.   `python -m ovid download --gutenberg`
def fetch_gutenberg_ovid() -> int:
    got = 0
    seen: set[int] = set()
    for query in ("ovid", "ovidius naso", "ovid tristia", "ovid fasti", "ovid heroides", "ovid metamorphoses"):
        url = "https://gutendex.com/books/?languages=en&search=" + urllib.parse.quote(query)
        try:
            with urllib.request.urlopen(url, timeout=60, context=_CTX) as r:
                data = json.load(r)
        except Exception as e:  # noqa: BLE001
            print(f"  gutendex query {query!r} failed: {e}")
            continue
        for book in data.get("results", []):
            if book["id"] in seen:
                continue
            authors = " ".join(a["name"] for a in book.get("authors", []))
            if "ovid" not in authors.lower():
                continue
            seen.add(book["id"])
            fmts = book.get("formats", {})
            txt = next((v for k, v in fmts.items() if k.startswith("text/plain")), None)
            if not txt:
                continue
            dest = RAW / "gutenberg" / f"{book['id']}.txt"
            if dest.exists():
                got += 1
                continue
            print(f"  gutenberg {book['id']}: {book['title'][:70]}")
            if fetch(txt, dest):
                got += 1
    return got


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    failed = []
    for name, url, lic in SOURCES:
        dest = RAW / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  ok (cached)  {name}")
            continue
        print(f"  downloading  {name}  [{lic}]")
        if not fetch(url, dest):
            failed.append(name)
    if "--gutenberg" in argv:
        print("Looking for extra English Ovid translations on Project Gutenberg ...")
        n = fetch_gutenberg_ovid()
        print(f"  {n} Gutenberg Ovid text(s) available")
    if failed:
        print("\nFAILED:", *failed, sep="\n  ")
        return 1
    print("\nAll sources downloaded to", RAW)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
