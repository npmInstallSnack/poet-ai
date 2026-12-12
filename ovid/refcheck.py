"""Reference check: 'in Metamorphoses 15 Orpheus ...' is wrong (Orpheus is in books 10 and 11).

A small model gets book numbers wrong all the time.  This keeps a short table of which famous figures belong to which book of the
Metamorphoses and flags a sentence only when it names a figure AND a book number and the table says the figure is NOT in that
book.  A figure that is not in the table is never judged, so this can miss mistakes but should not invent them.

Note for the person who keeps the library: this table is built into the program as a checker.  It is not library content, and
nothing here is ever shown to the model or quoted as a source.  Edit BOOKS below to add or fix a figure."""
from __future__ import annotations

import re

# figure -> the books of the Metamorphoses where the figure's story is told (kept conservative: figures whose name is also an
# ordinary word, or who turn up in many books, are left out so a correct sentence is never struck)
BOOKS: dict[str, set[int]] = {
    "lycaon": {1}, "deucalion": {1}, "pyrrha": {1}, "daphne": {1}, "syrinx": {1}, "phaethon": {1, 2},
    "callisto": {2}, "coronis": {2}, "ocyrhoe": {2}, "battus": {2}, "aglauros": {2}, "europa": {2, 3},
    "cadmus": {3, 4}, "actaeon": {3}, "semele": {3, 4}, "tiresias": {3}, "narcissus": {3}, "pentheus": {3},
    "pyramus": {4}, "thisbe": {4}, "salmacis": {4}, "hermaphroditus": {4}, "minyads": {4}, "leucothoe": {4}, "clytie": {4},
    "andromeda": {4, 5}, "perseus": {4, 5, 6}, "medusa": {4, 5}, "ino": {3, 4},
    "proserpina": {5}, "persephone": {5}, "arethusa": {5}, "pierides": {5}, "phineus": {5}, "ceres": {5, 6, 8},
    "arachne": {6}, "niobe": {6}, "marsyas": {6, 11}, "philomela": {6}, "procne": {6}, "tereus": {6}, "orithyia": {6},
    "medea": {7}, "jason": {7}, "aeson": {7}, "procris": {7}, "cephalus": {6, 7},
    "daedalus": {8}, "icarus": {8}, "meleager": {8}, "philemon": {8}, "baucis": {8}, "erysichthon": {8}, "perdix": {8}, "althaea": {8},
    "minos": {7, 8, 9}, "scylla": {8, 13, 14}, "atalanta": {8, 10},
    "nessus": {9, 12}, "byblis": {9}, "caunus": {9}, "iphis": {9, 14}, "dryope": {9},
    "orpheus": {10, 11}, "eurydice": {10, 11}, "pygmalion": {10}, "myrrha": {10}, "adonis": {10}, "hippomenes": {10},
    "cyparissus": {10}, "hyacinthus": {10}, "ganymede": {10},
    "midas": {11}, "ceyx": {11}, "alcyone": {11}, "morpheus": {11}, "aesacus": {11},
    "caeneus": {12}, "periclymenus": {12}, "ajax": {12, 13},
    "hecuba": {13}, "polyxena": {13}, "polyphemus": {13, 14}, "acis": {13}, "memnon": {13}, "glaucus": {13, 14}, "circe": {13, 14},
    "picus": {14}, "pomona": {14}, "vertumnus": {14}, "anaxarete": {14}, "canens": {14}, "aeneas": {13, 14, 15},
    "pythagoras": {15}, "numa": {15}, "egeria": {15}, "aesculapius": {15}, "cipus": {15}, "hippolytus": {15},
}

_NUMS = re.compile(r"\b(\d{1,2})\b")
_SENT = re.compile(r"[^.!?\n]+[.!?]?")


def _sentences(text: str):
    for m in _SENT.finditer(text):
        yield m.start(), m.end(), m.group()


def audit(text: str) -> list[dict]:
    """-> [{"figure", "books", "cited", "span": (start, end), "why": "wrong book"}] for contradictions only."""
    out = []
    for a, b, sent in _sentences(text):
        if not re.search(r"\bMetamorphos|\bMet\.?\s*\d|of\s+the\s+Metamorphoses", sent, re.I):
            continue
        cited = set()
        for m in re.finditer(r"(?:Metamorphoses|Metamorphosis|Met\.?)\s*(?:book|bk\.?|,)?\s*((?:\d{1,2}(?:\s*(?:,|and|&|or|-|–)\s*)?)+)", sent, re.I):
            cited |= {int(n) for n in _NUMS.findall(m.group(1))}
        for m in re.finditer(r"\bbooks?\s+((?:\d{1,2}(?:\s*(?:,|and|&|or|-|–)\s*)?)+)\s+of\s+(?:the\s+)?Metamorphoses", sent, re.I):
            cited |= {int(n) for n in _NUMS.findall(m.group(1))}
        cited = {c for c in cited if 1 <= c <= 15}
        if not cited:
            continue
        low = sent.lower()
        for name, books in BOOKS.items():
            if re.search(rf"\b{name}\b", low) and not (books & cited):
                out.append({"figure": name.capitalize(), "books": sorted(books), "cited": sorted(cited), "span": (a, b), "why": "wrong book"})
                break
    return out


def scrub(text: str, problems: list[dict]) -> str:
    """The answer without the sentences that contradict the table."""
    if not problems:
        return text
    keep, pos = [], 0
    for a, b in sorted({p["span"] for p in problems}):
        keep.append(text[pos:a])
        pos = b
    keep.append(text[pos:])
    out = re.sub(r"[ \t]{2,}", " ", "".join(keep))
    out = re.sub(r"\n[ \t]+", "\n", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def describe(problems: list[dict]) -> list[str]:
    out = []
    for p in problems:
        bs = ", ".join(str(b) for b in p["books"])
        out.append(f"{p['figure']} is in Metamorphoses {bs}, not {', '.join(str(c) for c in p['cited'])}")
    return out
