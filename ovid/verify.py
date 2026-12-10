"""Check the Latin an answer quotes against the Latin of Ovid in the library.

A language model will happily write a line that sounds like Latin and was never written by Ovid.  This module finds
runs of Latin words in an answer and looks them up (as overlapping word triples) in the real poems:

    verified    the words really occur in the poems; `source` says where
    partial     some of it does (a misremembered or stitched-together line)
    unverified  none of it does: treat it as invented

It never changes the answer.  The app shows the result next to it, so you can see what to trust.
"""
from __future__ import annotations

import re

from .library import Library, latinize

WORD = re.compile(r"[A-Za-zÀ-ÿĀ-ſ]+")


def _norm(w: str) -> str:
    return latinize(w.lower())


class QuoteChecker:
    def __init__(self, lib: Library):
        lat, eng = set(), set()
        self.grams: dict[tuple, str] = {}
        self.words: set[str] = set()
        for e in lib.entries:
            if e.kind == "poem_lat":
                ws = [_norm(w) for w in WORD.findall(e.body)]
                lat.update(ws)
                head = e.head.split(" (")[0]
                for i in range(len(ws) - 2):
                    self.grams.setdefault(tuple(ws[i:i + 3]), head)
            elif e.kind == "poem_eng":
                eng.update(w.lower() for w in WORD.findall(e.body))
        # a word is "Latin-looking" if the Latin poems use it and the English translations never do
        self.words = {w for w in lat if w not in eng and len(w) > 1}

    def _runs(self, text: str) -> list[list[tuple[str, int, int]]]:
        """Maximal stretches of Latin-looking words (one stray word allowed inside), each as (word, start, end)."""
        toks = [(m.group(), m.start(), m.end()) for m in WORD.finditer(text)]
        flags = [_norm(t[0]) in self.words for t in toks]
        runs, cur, gap = [], [], 0
        for tok, f in zip(toks, flags):
            if f:
                cur.append(tok)
                gap = 0
            elif cur and gap == 0 and len(tok[0]) <= 3:       # et / in / ad style joiners
                cur.append(tok)
                gap = 1
            else:
                if len(cur) >= 4:
                    runs.append(cur)
                cur, gap = [], 0
        if len(cur) >= 4:
            runs.append(cur)
        return [r[:-1] if not _norm(r[-1][0]) in self.words else r for r in runs]

    def check(self, text: str) -> list[dict]:
        out = []
        for run in self._runs(text):
            ws = [_norm(w[0]) for w in run]
            if len(ws) < 4:
                continue
            grams = [tuple(ws[i:i + 3]) for i in range(len(ws) - 2)]
            found = [self.grams[g] for g in grams if g in self.grams]
            cov = len(found) / len(grams)
            status = "verified" if cov >= 0.75 else "partial" if cov >= 0.3 else "unverified"
            src = max(set(found), key=found.count) if found else ""
            out.append({"text": text[run[0][1]:run[-1][2]], "status": status, "source": src, "coverage": round(cov, 2)})
        return out
