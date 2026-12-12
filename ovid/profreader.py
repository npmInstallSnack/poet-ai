"""Profreader: fixes spelling mistakes in text as it is generated, one finished word at a time.  No model, no training.

    python -m ovid profreader "Teh exile was definately hard"      ->  The exile was definitely hard
    some-command | python -m ovid profreader                         streams: each word is fixed as soon as it is finished

In the app it sits between the model and the page: every time the answer grows, the words that are finished get checked.  The word
still being typed is never touched, so a half-written word is not "corrected" into something else.

It is careful on purpose.  A wrong "fix" is worse than a typo, so it leaves alone:
  * anything in quotation marks, `code`, *italics*, links and code blocks (quotations must stay exactly as they are);
  * Capitalised words in the middle of a sentence (names: Daphne, Tomis, Tristia) and ALL CAPS;
  * words the notes, the question, the conversation or the library use (Latin, names, rare terms, Ovid's old English);
  * British spellings (colour, travelled) and old English (thee, hath, o'er);
  * a whole sentence in which many words are unknown (Latin, or another language);
  * any word with more than one plausible fix, unless one is clearly the likeliest.
Needs `pip install pyspellchecker` for a full English dictionary; without it, only words close to words the program has already
seen (the notes, the library) are fixed."""
from __future__ import annotations

import bisect
import re
import sys
from collections import OrderedDict

WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
# spans that must stay exactly as written (an unclosed one protects the rest of its line / block)
PROTECT = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*(?:`|$)|“[^”\n]*(?:”|$)|\"[^\"\n]*(?:\"|$)|"
                     r"(?<![\w*])\*(?![\s*])[^*\n]*?(?:(?<![\s*])\*(?![\w*])|$)|(?<![\w])_(?![\s_])[^_\n]*?(?:(?<![\s_])_(?![\w])|$)|"
                     r"https?://\S+|\[[^\]\n]*\]\([^)\n]*\)|<[^>\n]+>", re.M | re.S)
BOUNDARY = ".!?:\n"
ARCHAIC = set("""thee thou thy thine thyself hath hast doth dost didst wilt shalt wouldst couldst shouldst canst wast wert art ye
ere oft o'er e'er ne'er nay yea whence whither wherefore wherein whereof hither thither betwixt anon forsooth methinks alas lo
albeit whilst amongst amidst unto upon thence thereof therein hence behold prithee verily""".split())


COMMON = {"teh": "the", "wich": "which", "becuase": "because", "becasue": "because", "thier": "their", "recieve": "receive",
          "definately": "definitely", "definatly": "definitely", "seperate": "separate", "occured": "occurred", "untill": "until",
          "wierd": "weird", "freind": "friend", "beleive": "believe", "beleived": "believed", "adress": "address", "acheive": "achieve",
          "wether": "whether", "tommorow": "tomorrow", "begining": "beginning", "writting": "writing", "truely": "truly",
          "goverment": "government", "enviroment": "environment", "arguement": "argument", "judgement": "judgment", "peom": "poem",
          "poetyr": "poetry", "exhile": "exile", "banisment": "banishment", "emporer": "emperor", "emperer": "emperor"}


def _variants(w: str) -> list[str]:
    """British -> American spellings, so 'colour' and 'travelled' count as known."""
    out = []
    for a, b in (("our", "or"), ("ise", "ize"), ("isation", "ization"), ("yse", "yze"), ("re", "er"), ("ll", "l"), ("ae", "e"),
                 ("oe", "e"), ("ence", "ense"), ("ogue", "og"), ("mme", "m")):
        if a in w:
            out.append(w.replace(a, b))
    return out


class _English:
    """The full English dictionary (pyspellchecker), or None when it is not installed."""

    def __init__(self):
        from spellchecker import SpellChecker           # may raise ImportError
        self.sc = SpellChecker()
        self.freq = self.sc.word_frequency

    def __contains__(self, w: str) -> bool:
        return w in self.sc

    def candidates(self, w: str) -> list[tuple[str, float, int]]:
        """[(word, frequency, distance)] of dictionary words one (or, for long words, two) edits away."""
        d1 = self.sc.edit_distance_1(w)
        found = self.sc.known(d1)
        dist = 1
        if not found and len(w) >= 7:
            found, dist = self.sc.known(self.sc.edit_distance_2(w)), 2
        return [(c, float(self.freq[c]) or 1.0, dist) for c in found]


class Proofreader:
    def __init__(self, known=(), english=True):
        self.known: set[str] = {w.lower() for w in known}
        self.en = None
        if english:
            try:
                self.en = _English()
            except Exception:                           # pyspellchecker is not installed: stay modest
                self.en = None
        self.pairs: "OrderedDict[tuple[str, str], int]" = OrderedDict()
        self._cache: dict[tuple, str | None] = {}
        self._raw, self._cut = "", 0

    # -- knowledge ---------------------------------------------------------------------------------------------------
    def learn(self, text: str) -> "Proofreader":
        """Words in `text` are never 'corrected' (the notes, the question, the conversation ...)."""
        self.known |= {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]+(?:['’][A-Za-z]+)*", text or "")}
        self._cache.clear()
        return self

    def learn_words(self, words) -> "Proofreader":
        self.known |= {w.lower() for w in words}
        self._cache.clear()
        return self

    def is_known(self, w: str) -> bool:
        w = w.lower().replace("’", "'")
        base = re.sub(r"'(?:s|d|ll|re|ve|t|m)$", "", w)
        if w in self.known or base in self.known or w in ARCHAIC or base in ARCHAIC:
            return True
        if self.en is not None:
            if w in self.en or base in self.en:
                return True
            return any(v in self.en for v in _variants(base))
        return False

    # -- one word ----------------------------------------------------------------------------------------------------
    def best(self, w: str) -> str | None:
        """The fix for one unknown lowercase word, or None when there is no clear one."""
        key = ("w", w)
        if key in self._cache:
            return self._cache[key]
        out = self._best(w)
        self._cache[key] = out
        return out

    def _best(self, w: str) -> str | None:
        if w in COMMON:
            return COMMON[w]
        if len(w) < 3 or "'" in w or "’" in w:
            return None
        cands: list[tuple[str, float, int]] = []
        if self.en is not None:
            cands = self.en.candidates(w)
        near = [c for c in self.known if abs(len(c) - len(w)) <= 1 and c[0] == w[0] and _dist1(w, c)]
        cands += [(c, 1.0, 1) for c in near if all(c != x[0] for x in cands)]
        if not cands:
            return None
        if self.en is None and len(w) < 5:                # without a dictionary only fix longer words
            return None
        scored = []
        for c, f, d in cands:
            s = f
            if c in self.known:
                s *= 40
            if sorted(c) == sorted(w):                    # same letters, swapped: 'recieve', 'teh'
                s *= 6
            if c[0] == w[0]:
                s *= 3
            if d == 2:
                s *= 0.02
            scored.append((s, c, d))
        scored.sort(reverse=True)
        top = scored[0]
        if top[2] == 2 and (len(scored) > 1 or len(w) < 7):
            return None
        if len(scored) > 1 and top[0] < 3 * scored[1][0]:
            return None
        return top[1]

    # -- text --------------------------------------------------------------------------------------------------------
    def edits(self, text: str, final: bool = True) -> list[tuple[int, int, str]]:
        """[(start, end, replacement)] for the words in `text` that should be fixed.  With final=False a word that touches the
        end of the text may still be growing, so it is left alone."""
        spans = [(m.start(), m.end()) for m in PROTECT.finditer(text)]
        starts = [a for a, _ in spans]

        def inside(p: int) -> bool:
            i = bisect.bisect_right(starts, p) - 1
            return i >= 0 and spans[i][0] <= p < spans[i][1]

        words = []                                         # (start, end, sentence number)
        sent, last = 0, 0
        for m in WORD.finditer(text):
            if inside(m.start()):
                continue
            sent += sum(text.count(c, last, m.start()) for c in BOUNDARY)
            last = m.start()
            a, b = m.start(), m.end()
            if (a > 0 and text[a - 1].isalpha()) or (b < len(text) and text[b].isalpha()):
                continue                                   # part of a longer, non-ASCII word
            words.append((a, b, sent))
        per: dict[int, list[bool]] = {}
        for a, b, s in words:
            w = text[a:b]
            per.setdefault(s, []).append(w[0].isupper() or self.is_known(w))
        foreign = {s for s, v in per.items() if len(v) >= 4 and v.count(False) / len(v) > 0.34}      # Latin or another language
        out = []
        for a, b, s in words:
            w = text[a:b]
            if (not final and b == len(text)) or s in foreign or len(w) < 3 or w.isupper() or (not w.islower() and not w[0].isupper()):
                continue
            first = self._starts_sentence(text, a)
            if w[0].isupper() and not first:
                continue                                   # a name
            low = w.lower()
            if self.is_known(low):
                continue
            fix = self.best(low)
            if fix and fix != low:
                out.append((a, b, fix.capitalize() if w[0].isupper() else fix))
        return out

    @staticmethod
    def _starts_sentence(text: str, a: int) -> bool:
        pre = text[:a].rstrip(" \t*_#>-•")
        pre = re.sub(r"(^|\n)[ \t]*\d+[.)]$", r"\1", pre)              # a numbered list marker
        return not pre or pre[-1] in BOUNDARY

    def fix(self, text: str, final: bool = True) -> str:
        """`text` with its spelling mistakes fixed.  Call it on the growing text every time it grows, with final=False,
        and once more with final=True when it is complete."""
        ed = self.edits(text, final)
        for a, b, r in ed:
            k = (text[a:b], r)
            self.pairs[k] = self.pairs.get(k, 0) + 1 if final else self.pairs.get(k, 1)
        if not ed:
            return text
        out, pos = [], 0
        for a, b, r in ed:
            out += [text[pos:a], r]
            pos = b
        out.append(text[pos:])
        return "".join(out)

    def changes(self) -> list[str]:
        return [f"{a} → {b}" for (a, b) in self.pairs]

    # -- streaming a chunk at a time (command line) -------------------------------------------------------------------
    def feed(self, chunk: str) -> str:
        """Add a chunk of text; get back the corrected text for the words that are now finished."""
        self._raw += chunk
        cut = max(self._raw.rfind(c) for c in (" ", "\n", "\t"))
        # do not cut inside an open quotation, code span or code block
        while cut > self._cut and self._open(self._raw[:cut]):
            cut = max(self._raw.rfind(c, 0, cut) for c in (" ", "\n", "\t"))
        if cut <= self._cut:
            return ""
        done = self._raw[:cut + 1]
        out, pos = [], self._cut
        for a, b, r in self.edits(done, True):
            if a >= self._cut:
                out += [self._raw[pos:a], r]
                pos = b
                self.pairs[(self._raw[a:b], r)] = 1
        out.append(done[pos:])
        self._cut = len(done)
        return "".join(out)

    def flush(self) -> str:
        rest = self._raw[self._cut:]
        out, pos = [], self._cut
        for a, b, r in self.edits(self._raw, True):
            if a >= self._cut:
                out += [self._raw[pos:a], r]
                pos = b
                self.pairs[(self._raw[a:b], r)] = 1
        out.append(self._raw[pos:])
        self._raw, self._cut = "", 0
        return "".join(out) if rest else ""

    @staticmethod
    def _open(t: str) -> bool:
        return t.count("```") % 2 == 1 or t.count("`") % 2 == 1 or t.count('"') % 2 == 1 or t.count("“") != t.count("”") or t.count("*") % 2 == 1


def _dist1(a: str, b: str) -> bool:
    """Are the words one insertion, deletion, substitution or swap apart?"""
    if a == b:
        return False
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    if abs(len(a) - len(b)) != 1:
        return False
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))


def for_library(lib=None, *texts: str) -> Proofreader:
    """A proofreader that already knows the library's words and any extra text (the notes, the question, the chat so far)."""
    p = Proofreader()
    if lib is not None:
        try:
            p.learn_words(lib.vocabulary())
        except Exception:
            pass
    for t in texts:
        p.learn(t)
    return p


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[2:] if argv is None else argv)
    show = "--show" in argv
    argv = [a for a in argv if a != "--show"]
    p = Proofreader()
    if p.en is None:
        print("(for a full dictionary: pip install pyspellchecker)", file=sys.stderr)
    if argv:
        print(p.fix(" ".join(argv)))
    else:
        import os
        while True:
            data = os.read(0, 256)
            if not data:
                break
            sys.stdout.write(p.feed(data.decode("utf8", "replace")))
            sys.stdout.flush()
        sys.stdout.write(p.flush())
        sys.stdout.flush()
    if show and p.pairs:
        print("\nfixed: " + ", ".join(p.changes()), file=sys.stderr)
