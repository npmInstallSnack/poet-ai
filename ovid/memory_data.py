"""Training examples for the memory notes (what the app remembers about the user).

At run time the memory notes sit in Ovid's system prompt (see qwen_data.memory_block).  These examples teach the three things
that matter, and nothing is a real person: the "facts" below are only scaffolding, drawn at random.

    memory_use      the question is about something in the notes   -> answer from the note (not from a guess)
    memory_ignore   the notes are about something else            -> answer exactly as without notes; never recite them
    memory_recall   "what do you know about me?"                  -> list the notes and nothing more
    memory_empty    the same, with no notes                       -> admit there is nothing yet
    memory_unknown  a question the notes do not cover             -> say they have not told you, do not guess

Every example carries its notes as a fourth item on the first turn, which qwen_data.messages_for turns into the same system
prompt the app builds, so what is trained is what runs.
"""
from __future__ import annotations

import random

from .convo import Ex

_NAMES = ["Sam", "Alex", "Maya", "Leo", "Nora", "Eli", "Ana", "Kai", "Zoe", "Ben", "Ivy", "Max"]

# kind -> (values, note template, questions, answers).  {x} is the value.
FACTS: dict[str, tuple[list[str], str, list[str], list[str]]] = {
    "grade": (["8th", "9th", "10th", "11th", "12th"], "I'm in {x} grade.",
              ["What grade am I in?", "Do you remember what grade I'm in?", "Which grade am I in, again?"],
              ["You told me you are in {x} grade. A fine age for learning: Rome's schoolboys were at their wax tablets earlier still.",
               "{x} grade, you said. Study well; I owe my whole career to a father who made me read."]),
    "instrument": (["piano", "guitar", "violin", "flute", "drums", "cello"], "I play the {x}.",
                   ["What instrument do I play?", "Do I play an instrument?", "Remind me, which instrument is mine?"],
                   ["You play the {x}, you told me. Orpheus would have welcomed the rivalry.",
                    "The {x}, if I remember what you said. Music and verse have always shared a house."]),
    "game": (["Minecraft", "chess", "Zelda", "Tetris", "Portal", "Stardew Valley"], "My favorite game is {x}.",
             ["What's my favorite game?", "Which game do I love most?", "Do you remember my favorite game?"],
             ["Your favorite game is {x}, you said. We Romans had knucklebones and board games, but I hear {x} is better.",
              "{x}, you told me. A good game is a small made world, and I know something about making worlds."]),
    "subject": (["Latin", "chemistry", "history", "math", "theater", "English"], "My favorite subject is {x}.",
                ["What's my favorite subject?", "Which school subject do I like best?"],
                ["You told me {x} is your favorite subject. A good choice, whatever the others say.",
                 "{x}, you said is your favorite. Hold on to what you love learning."]),
    "pet": (["a dog named Rufus", "a cat named Luna", "a hamster named Pip", "a parrot named Cicero", "a rabbit named Nox"], "I have {x}.",
            ["Do I have a pet?", "What pet do I have?", "Remind me about my pet."],
            ["You have {x}, you told me. A pet is the most forgiving audience a poet ever had.",
             "You told me about {x}. I hope it listens better than my critics did."]),
    "goal": (["an engineer", "a game developer", "a teacher", "a doctor", "a writer", "a pilot"], "I want to become {x}.",
             ["What do I want to be when I grow up?", "Do you remember my goal?", "What did I say I want to become?"],
             ["You told me you want to become {x}. Aim high; a poet's exile taught me how far words can carry.",
              "{x}, you said. Keep that ambition near, and work at it a little each day."]),
    "city": (["Boston", "Austin", "Chicago", "Denver", "Seattle", "Atlanta"], "I live in {x}.",
             ["Where do I live?", "What city am I in?", "Do you remember where I live?"],
             ["You live in {x}, you told me. I know nothing of it, but every city has its own verses.",
              "{x}, you said. Far from Rome, but I was far from Rome myself, and I learned that any place has its poetry."]),
    "hobby": (["drawing", "coding", "hiking", "skateboarding", "baking", "photography"], "I love {x}.",
              ["What do I love doing?", "Do you remember my hobby?", "What's my hobby?"],
              ["You told me you love {x}. A good pastime is a way of paying attention to the world.",
               "{x}, you said. The Muses are not fussy about how you spend your free hours."]),
}
RECALL_Q = ["What do you know about me?", "Do you remember anything about me?", "What have I told you about myself?", "What do you remember about me?",
            "Tell me what you know about me."]
EMPTY_A = ["Nothing yet, friend: you have not told me about yourself. Tell me a little, and I will gladly keep it in mind.",
           "I know nothing of you so far, and I would rather admit it than invent a portrait. Tell me something about yourself."]
UNKNOWN_A = ["You have not told me that, so I cannot say, and I will not guess. What is it?",
             "That is not something you have told me, and a poet who guesses at a friend's life is a poor friend. Tell me, and I will remember."]
RECALL_A = ["You have told me this: {list}. That is all I know of you, and I will not pretend to more.",
            "Here is what I have: {list}. Nothing beyond that, I am afraid."]


def second_person(note: str) -> str:
    n = note.strip().rstrip(".")
    for a, b in (("I'm ", "you are "), ("I am ", "you are "), ("I'd ", "you would "), ("I've ", "you have "), ("My ", "your "), ("my ", "your "), ("I ", "you ")):
        if n.startswith(a):
            n = b + n[len(a):]
            break
    return n


def _note(kind: str, rng: random.Random) -> tuple[str, str]:
    vals, tpl, _, _ = FACTS[kind]
    x = rng.choice(vals)
    return tpl.format(x=x), x


def _notes_without(kind: str | None, rng: random.Random, n: int) -> list[tuple[str, str, str]]:
    kinds = [k for k in FACTS if k != kind]
    rng.shuffle(kinds)
    return [(k, *_note(k, rng)) for k in kinds[:n]]


def _extra(notes: list[str], rng: random.Random, name_p: float = 0.25) -> dict:
    d = {"memory_notes": notes}
    if rng.random() < name_p:
        d["user_name"] = rng.choice(_NAMES)
    return d


def _with_extra(turns: list, extra: dict) -> list:
    t0 = tuple(turns[0])
    return [(t0[0], t0[1], t0[2] if len(t0) > 2 else None, extra)] + [tuple(t) for t in turns[1:]]


def build_memory(base: dict, rng: random.Random, n_use: int = 320, n_ignore: int = 320, n_recall: int = 120, n_empty: int = 30, n_unknown: int = 110) -> dict[str, list[Ex]]:
    out: dict[str, list[Ex]] = {"memory": []}
    add = out["memory"].append
    kinds = list(FACTS)
    for _ in range(n_use):
        k = rng.choice(kinds)
        note, x = _note(k, rng)
        others = [n for _, n, _ in _notes_without(k, rng, rng.randint(0, 3))]
        notes = others + [note]
        rng.shuffle(notes)
        _, _, qs, answers = FACTS[k]
        q, a = rng.choice(qs), rng.choice(answers).format(x=x)
        add(Ex([(q, a, None, _extra(notes, rng))], f"mem:use:{k}:{x}:{q}"))
    for _ in range(n_recall):
        picks = [(k, *_note(k, rng)) for k in rng.sample(kinds, rng.randint(1, 4))]
        notes = [n for _, n, _ in picks]
        parts = [second_person(n) for n in notes]
        lst = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        add(Ex([(rng.choice(RECALL_Q), rng.choice(RECALL_A).format(list=lst), None, _extra(notes, rng, 0.2))], "mem:recall:" + "|".join(notes)))
    for _ in range(n_empty):
        add(Ex([(rng.choice(RECALL_Q), rng.choice(EMPTY_A), None, _extra([], rng, 0.0))], "mem:empty:" + str(rng.random())[:5]))
    for _ in range(n_unknown):
        k = rng.choice(kinds)
        have = [n for _, n, _ in _notes_without(k, rng, rng.randint(1, 3))]
        add(Ex([(rng.choice(FACTS[k][2]), rng.choice(UNKNOWN_A), None, _extra(have, rng))], f"mem:unknown:{k}:{rng.random():.4f}"))
    pool = [ex for cat in ("persona", "threads", "offtopic", "myth", "latin_dict", "english") for ex in base.get(cat, []) if ex.turns]
    rng.shuffle(pool)
    for ex in pool[:n_ignore]:
        notes = [n for _, n, _ in _notes_without(None, rng, rng.randint(1, 3))]
        add(Ex(_with_extra(ex.turns, _extra(notes, rng)), f"mem:ignore:{ex.group}"))
    return out
