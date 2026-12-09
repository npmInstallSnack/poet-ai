"""Build chat (question -> Ovid answer) examples for stage-2 fine-tuning.

Categories (each is a list of convo.Ex = one conversation of one or more (user, Ovid) turns):
  persona    the handwritten facts, answered conversationally     (convo.py, data/handwritten/persona.jsonl)
  threads    multi-turn skeletons: "Were you exiled?" -> "Why?"   (convo.py, data/handwritten/threads.json)
  dialogue   real conversations from Gutenberg novels             (convo.py)
  confused   gibberish / "Why?" with no context -> "I do not follow" (convo.py)
  offtopic   modern things, unknown topics -> "that never reached Tomis" (convo.py)
  recite     "Recite the opening of Tristia 1.3"  -> real lines from the Perseus Latin
  translate  "Translate this Latin ..."          -> aligned Perseus English
  latin_dict "What does 'amo' mean?"             -> Whitaker's Words
  myth       "Who was Hector?"                   -> Smith's Dictionary of Mythology (in Ovid's voice)
  english    "What does 'wrath' mean?"           -> Webster 1913
(`general_pairs`, the Alpaca slice of v1, is no longer used: it taught a modern-assistant voice.)
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter

from . import convo as V
from . import corpus as C
from .paths import HANDWRITTEN

_NAME = re.compile(r"\b[A-Z][a-z]{3,}\b")
_WORD = re.compile(r"\b[a-z]{4,}\b")


def persona_pairs(rng: random.Random) -> list[tuple[str, str]]:
    f = HANDWRITTEN / "persona.jsonl"
    out: list[tuple[str, str]] = []
    for line in f.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        for q in d["q"]:
            out.append((q, d["a"]))
            plain = q.lower().rstrip("?!. ")
            if plain != q:                      # also teach the lazy way people type
                out.append((plain, d["a"]))
    return out


def first_sentences(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    m = list(re.finditer(r"[.;!?](?=\s|$)", cut))
    return (cut[: m[-1].end()] if m and m[-1].end() > max_chars * 0.4 else cut.rsplit(" ", 1)[0] + " ...").strip()


def recite_pairs(ovid, rng: random.Random, n: int = 260) -> list[tuple[str, str]]:
    cands = []
    for work, d in ovid.items():
        for u in d["lat"]:
            if len(u.lines) >= 4 and u.group != ("",) and len(" ".join(u.lines[:4])) < 330:
                cands.append(u)
    rng.shuffle(cands)
    out = []
    qs = ["Recite the opening of {l}.", "Quote the first lines of {l}.", "Give me the first lines of {l}.",
          "How does {l} begin?"]
    for u in cands[:n]:
        lines = "\n".join(u.lines[:4])
        out.append((rng.choice(qs).format(l=u.label), f"The opening of {u.label} runs:\n{lines}"))
    return out


def translate_pairs(ovid, rng: random.Random) -> list[tuple[str, str]]:
    out = []
    for work, d in ovid.items():
        if work == "Heroides":              # English card boundaries are too loose to align
            continue
        for ed in ("eng", "eng_b"):
            if ed in d:
                for label, lat, eng in C.aligned_pairs(d["lat"], d[ed], max_lat=700, max_eng=1000):
                    q = rng.choice(["Translate this Latin into English:\n{x}", "What does this say in English?\n{x}",
                                    "Put this into English, please:\n{x}"]).format(x=lat)
                    out.append((q, eng))
    return out


def _meaning(m: str) -> str:
    return m.replace("|", "").strip(" ;")


def latin_dict_pairs(rng: random.Random, n_lookup: int = 2600, n_reverse: int = 900) -> list[tuple[str, str]]:
    entries = [e for e in C.load_whitaker() if e["lemma"] and e["freq"] in ("A", "B", "C")]
    rng.shuffle(entries)
    out = []
    for e in entries[:n_lookup]:
        head = e["lemma"].split(",")[0]
        q = rng.choice(["What does the Latin word '{w}' mean?", "Translate the Latin word '{w}'.",
                        "What is the meaning of {w} in Latin?", "{w} - what does it mean?"]).format(w=head)
        out.append((q, f"{head} is a Latin {e['pos']}: {_meaning(e['meaning'])}."))
    rev = []
    for e in entries:
        first = _meaning(e["meaning"]).split(";")[0].split(",")[0].strip()
        if e["freq"] in ("A", "B") and re.fullmatch(r"[a-z]{3,12}", first) and \
                (e["pos"] in ("verb", "adverb", "preposition", "conjunction") or e["pos"].startswith("noun")):
            rev.append((first, e))
    rng.shuffle(rev)
    for first, e in rev[:n_reverse]:
        head = e["lemma"].split(",")[0]
        q = rng.choice(["How do you say '{w}' in Latin?", "What is the Latin for '{w}'?", "Latin word for {w}?"]).format(w=first)
        out.append((q, f"One Latin word for {first} is {head} ({e['pos']}): {_meaning(e['meaning'])}."))
    return out


def ovid_vocab(ovid) -> tuple[Counter, Counter]:
    names, words = Counter(), Counter()
    for d in ovid.values():
        for ed in ("eng", "eng_b"):
            for u in d.get(ed, []):
                t = " ".join(u.lines)
                names.update(_NAME.findall(t))
                words.update(_WORD.findall(t))
    return names, words


_MYTHIC = re.compile(r"\b(son|daughter|father|mother|wife|husband|king|queen|nymph|gods?|goddess|heroe?s?|heroine|maiden|"
                     r"youth|brother|sister|legends?|traditions?|myth|Zeus|Apollo|Jupiter|surname|epithet|mountain|river)\b")
# entries about real (historical) people share names with mythical ones: leave those out
_HISTORICAL = re.compile(r"B\. ?C\.|A\. ?D\.|Olymp|consul|emperor|historian|orator|physician|praetor|tribune|sculptor|"
                         r"painter|philosopher|Athenian|Roman|Macedonia|Egypt\w* king|grammarian|rhetorician|general")


_VOICE = ["", "", "I know that name. ", "Ah, that one. ", "Of course. "]


def myth_pairs(ovid, rng: random.Random, n: int = 1500) -> list[tuple[str, str]]:
    """"Who was X?" for names that occur in Ovid's English; answer = Smith's entry, trimmed, in Ovid's voice."""
    names, _ = ovid_vocab(ovid)
    known = " ".join(q.lower() for d in V.load_persona() for q in d["q"])       # persona already covers these
    smith: dict[str, list[str]] = {}
    for head, body in C.load_smith():
        key = head.split(",")[0].split()[0].strip("'").capitalize() if head else ""
        if key and _MYTHIC.search(body[:260]) and not _HISTORICAL.search(body[:500]):   # skips essays and real people
            smith.setdefault(key, []).append(body)
    out = []
    for name, cnt in names.most_common():
        if cnt < 2 or name not in smith or re.search(rf"\b{name.lower()}\b", known):
            continue
        body = max(smith[name], key=len)                  # the fullest entry is usually the famous one
        if len(body) < 80 or not body[:1].islower() or body.startswith("i.e"):
            continue                                       # Smith's headword is stripped: "one of the great ..."
        q = rng.choice(["Who was {n}?", "Tell me about {n}.", "Who is {n}?", "What do you know of {n}?"]).format(n=name)
        out.append((q, rng.choice(_VOICE) + f"{name}, " + first_sentences(body, 380)))
        if len(out) >= n:
            break
    return out


def _first_sense(d: str) -> str:
    d = re.split(r"\s(?:2\.|\(b\)|Syn\.|--)\s", d, maxsplit=1)[0]
    d = re.sub(r"^\s*(?:\(?[a-z]\.\)?|1\.)\s+", "", d)
    d = re.sub(r"\bSee (?:the )?[A-Z][^.]*\.", "", d)
    return re.sub(r"\s+", " ", d).strip()


def english_dict_pairs(ovid, rng: random.Random, n: int = 900) -> list[tuple[str, str]]:
    _, words = ovid_vocab(ovid)
    web = dict(C.load_webster(max_def_chars=500))
    out = []
    for w, cnt in words.most_common(6000):
        if cnt >= 3 and w in web and not re.search(r"\[(?:Obs|R|Archaic)|Chaucer|Shak|Piers", web[w][:300]):
            q = rng.choice(["What does '{w}' mean?", "Define {w}.", "What is the meaning of the word {w}?"]).format(w=w)
            out.append((q, first_sentences(_first_sense(web[w]), 240)))
    rng.shuffle(out)
    return out[:n]


def general_pairs(rng: random.Random, n: int = 6000) -> list[tuple[str, str]]:
    ok = []
    for ex in C.load_alpaca():
        if ex.get("input"):
            continue
        q, a = ex["instruction"].strip(), ex["output"].strip()
        if 8 <= len(q) <= 200 and 20 <= len(a) <= 420:
            ok.append((q, a))
    rng.shuffle(ok)
    return ok[:n]


def _wrap(pairs: list[tuple[str, str]]) -> list[V.Ex]:
    return [V.Ex([(q, a)]) for q, a in pairs]


def build_all(ovid, seed: int = 1337) -> dict[str, list[V.Ex]]:
    rng = random.Random(seed)
    return {
        "persona": V.persona_examples(rng),
        "threads": V.thread_examples(rng),
        "dialogue": V.dialogue_examples(rng),
        "confused": V.confused_examples(rng),
        "offtopic": V.offtopic_examples(rng),
        "recite": _wrap(recite_pairs(ovid, rng)),
        "translate": _wrap(translate_pairs(ovid, rng)),
        "latin_dict": _wrap(latin_dict_pairs(rng)),
        "myth": _wrap(myth_pairs(ovid, rng)),
        "english": _wrap(english_dict_pairs(ovid, rng)),
    }
