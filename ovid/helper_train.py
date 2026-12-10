"""A short training program for the help bot.

    python -m ovid helper data              how many examples, and a few of them
    python -m ovid helper train             about 150 steps on Qwen2.5 0.5B; minutes on a Mac, a few GB of memory
    python -m ovid helper train --steps 300 --base Qwen/Qwen2.5-1.5B-Instruct

Why train it at all?  Without training the helper depends on the chat model (or on plain rules when none is loaded) and
carries a long prompt describing every feature.  A trained helper is its own small Qwen: it knows the tags, the Library tab,
the memory notes and the how-to answers from its weights, so it runs with a short prompt, needs no chat model loaded, and
writes the right tag the first time.

The examples are made from the app itself, so they cannot drift from it:
  settings    many phrasings of "make it dark", "text bigger", "call me Sam" ...; the answer is whatever the rules engine
              (helper_rules.plan) does with it, so the model learns the same behaviour the rules guarantee
  memory      "remember that I ...", "forget ...", "what do you know about me?"
  library     open a shelf, add a note, how the Library works (files, kinds, filter, documents, Ask like Ovid)
  howto       how the rest of the app works, in the words of helper.FEATURES
  chat        thanks, hello, what can you do; and the things it cannot do (train, delete chats) with where to click
Whatever is trained is saved as a LoRA adapter in checkpoints/ marked task "helper"; the app finds it by itself.
"""
from __future__ import annotations

import random
import re

from .ui import helper as H, helper_rules as R

WEIGHTS = {"settings": 0.46, "memory": 0.14, "library": 0.14, "howto": 0.20, "chat": 0.06}
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
NAMES = ["Sam", "Alex", "Maya", "Leo", "Nora", "Eli", "Ana", "Kai", "Zoe", "Ben", "Ivy", "Max", "Mia", "Theo"]
FILES = ["childhood", "exile", "career", "politics", "family", "travel", "my notes"]
KINDS = ["geo", "history", "meta", "latin", "helper", "fact", "opinion"]

# subject words for each on/off setting
TOGGLES = {
    "auto_title": ["automatic chat titles", "chat naming", "auto naming of chats"], "deep_think": ["deep think", "deep thinking mode", "deep think mode"],
    "atlas": ["the timeline and map", "the map", "the timeline"], "latin_click": ["clickable Latin words", "the Latin dictionary click"],
    "auto_speak": ["reading answers aloud", "read aloud", "text to speech"], "library": ["the library", "library lookups"],
    "use_memory": ["memory notes", "the memory notes about me"], "draw_me": ["'draw me' images", "automatic images"],
    "smart_title": ["Qwen-polished titles", "smart titles"],
}
ON_T = ["turn on {s}", "enable {s}", "please switch {s} on", "I want {s}", "can you turn {s} on?", "{s} on please", "start {s}"]
OFF_T = ["turn off {s}", "disable {s}", "please switch {s} off", "stop {s}", "I don't want {s}", "can you turn {s} off?", "{s} off please"]
FREE = ["make it dark", "switch to dark mode", "go dark please", "I want light mode", "make it light", "follow my computer's theme", "the text is too small", "make the text bigger",
        "text size a bit smaller", "set the text size to 120%", "zoom in", "zoom to 90%", "use a sans-serif font", "use the serif font", "reduce motion", "I get dizzy from the animations",
        "turn animations back on", "make answers shorter", "answers should be longer", "be more creative", "less random please", "read answers faster", "read slower",
        "more thinking rounds", "use fewer thinking rounds", "images at 768", "use the watercolor image style", "avoid people in my images", "use MLX for Qwen",
        "start a new chat", "show me the keyboard shortcuts", "hide the sidebar", "show the sidebar", "open the scansion lab", "take me to my images", "go to the train tab",
        "open voice settings", "open the personalize settings", "open settings", "show three notes per answer", "use one library note per answer"]
NAME_T = ["call me {n}", "my name is {n}", "please call me {n}", "you can call me {n}", "address me as {n}", "I'm called {n}"]
THANKS = [("thanks", "You're welcome! 😊"), ("thank you!", "Any time! 😊"), ("hello", "Hi! I can change settings, open tabs and explain the app. What would you like?"),
          ("hi", "Hello! Try \"make it dark\", \"remember that I love Minecraft\", or ask how the Library works."), ("what can you do?", "I can change settings (theme, text size, motion, deep think and more), open tabs and the Library shelves, save memory notes about you, and explain any feature. What would you like?"),
          ("who are you?", "I'm the help assistant built into this app. I change settings, open tabs and explain how things work.")]
CANT = [("delete all my chats", "I can't delete chats for you. Hover a chat in the sidebar and press the trash icon (there's an Undo). Settings, Data has the bigger options. [settings:data]"),
        ("train a model for me", "I can't start training myself, but the Train tab has the buttons. [view:train]"),
        ("start training", "I can't start a training run for you. Open the Train tab and press the button there. [view:train]"),
        ("download qwen", "I can't download models for you; the Train tab has a Download button for Qwen. [view:train]")]
FACTS = ["I'm in 9th grade", "my favorite game is Minecraft", "I play the piano", "I love Latin", "I want to be an engineer", "my dog is named Rufus", "I live in Boston", "I'm learning Unity",
         "my favorite subject is chemistry", "I like building robots", "I have a cat named Luna", "I'm on student council", "my favorite author is Randall Munroe", "I'm studying for a Latin test"]
HOWTO: list[tuple[list[str], str]] = [
    (["how do I add a note to the library?", "how can I write my own notes for Ovid?", "where do I add facts for Ovid to know?", "how do I make a library note?"],
     "Open the Library and press New note. Pick a file, a kind (any word, like geo or history) and write the text the way Ovid should say it. [new_note]"),
    (["what are the shelves in the library?", "what's on the left side of the library?", "how is the library organized?", "what do the library files mean?"],
     "The shelves are Everything, one for each note file in data/library (childhood.txt shows as Childhood), a chip for every kind you use, and the built-in Poems, Myths, Stats and Documents. [view:library]"),
    (["what kinds can I use in my notes?", "can I make up my own kind?", "what is a kind in the library?", "what does kind mean for a note?"],
     "A kind is any single word you like: fact, opinion, meta, helper, latin, geo, history... Type it in the Kind box, or write kind: geo in the file. Each kind becomes a filter chip in the Library."),
    (["how do I make a new library file?", "how do I organize notes by theme?", "can I have several note files?", "how do I add a file like childhood or exile?"],
     "In the Library, press the plus beside Your files and name it (Childhood, Exile, Politics). It becomes a .txt file in data/library, and you can pick it when you write a note. [view:library]"),
    (["how do I rename a library file?", "how do I delete a library file?", "can I rename my note files?"],
     "Hover the file under Your files in the Library and use the pencil to rename it or the trash to delete it. A deleted file is kept as .txt.deleted, so you can rename it back."),
    (["how do I search the library?", "how do I find a note?", "how do I filter library entries?", "can I search my notes?"],
     "Type words in the filter box at the top of the Library: every word must appear in a title, text, tag or source. Click a tag on an entry to filter by it, and pick a shelf on the left to narrow it. [view:library]"),
    (["how do I move a note to another file?", "can I change which file a note is in?"],
     "Press the pencil on the note, choose a different File, and Save. The note moves to that file."),
    (["how do I see which entry Ovid would quote?", "what is Ask like Ovid?", "can I test what the library finds?"],
     "In the Library press Ask like Ovid, type a question, and the entry Ovid would quote is highlighted; the others were close but not good enough. [view:library]"),
    (["how do I add my PDFs?", "can Ovid read my documents?", "how do I add a Word file or PDF?", "can I upload class handouts?"],
     "Open the Library and drop PDFs, Word or text files into the Your documents box at the bottom. Ovid can then look things up in them, and they stay on this computer. [view:library]"),
    (["how many library notes does Ovid see?", "what is notes per answer?", "can Ovid see more than one note?"],
     "A Qwen model sees up to three library notes with each question, best first. Change it in Settings, Chat, Notes per answer. [settings:chat]"),
    (["what are memory notes?", "what does remember do?", "how does Ovid know things about me?", "what is memory in settings?"],
     "Memory notes are short facts about you that Ovid reads to know you better. Tell me \"remember that ...\" or add them in Settings, Personalize, Memory notes. [settings:personal]"),
    (["how do I delete a memory note?", "how do I make you forget something?", "can I edit what you remember?"],
     "Say \"forget that ...\" and I'll delete it, or press the trash beside the note in Settings, Personalize, Memory notes. [settings:personal]"),
    (["how do I quote Ovid's answer?", "how do I reply to part of an answer?", "can I quote something he said?"],
     "Select text inside one of Ovid's answers and press the Quote button that pops up. Your next message carries it along, and Ovid reads it as \"You said ...\"."),
    (["what is deep think?", "how does deep think work?", "what does thinking rounds mean?"],
     "Deep think makes Ovid plan privately for a few rounds, then write a longer, more detailed answer. It needs a Qwen model. Turn it on in Settings, Chat, or start a message with /deep. [settings:chat]"),
    (["what is the scansion lab?", "how do I scan a line of Latin?", "can you mark long and short syllables?"],
     "The scansion lab marks the long and short syllables, feet and caesura of a hexameter or elegiac couplet. Open it from the Scan button on a Latin citation, or type /scan. [scan]"),
    (["what are the timeline and map?", "why is there a map under the answer?", "how does the timeline work?"],
     "When an answer mentions a date or place, a card shows them on Ovid's timeline and a map of his world. Click a point on the line or a pin to read about it. Turn it off in Settings, Chat. [settings:chat]"),
    (["how do I make an image?", "how do I draw a picture?", "can Ovid make images?"],
     "Type /image and a description, press the Image button, or say \"draw me ...\". The Images tab is your gallery, with search, favorites and folders. [view:images]"),
    (["how do I use the microphone?", "can I talk to Ovid?", "how do I dictate a question?"],
     "Press the microphone button next to the message box and speak; your words appear in the box. Settings, Voice has the options. [settings:voice]"),
    (["how do I rename a chat?", "how can I pin a chat?", "how do I delete a chat?"],
     "Double-click a chat's name in the sidebar to rename it, or hover it for the pencil, pin and trash buttons. A deleted chat can be undone from the message that appears."),
    (["what are the keyboard shortcuts?", "is there a shortcut for a new chat?"], "Press ? any time to see them all. [shortcuts]"),
    (["how do I click a Latin word?", "how do I look up a Latin word?"], "Click any Latin word in one of Ovid's answers and its dictionary entry opens. You can turn that off in Settings, Chat. [settings:chat]"),
    (["what can the helper change?", "what settings can you change?"], "Theme, text size, zoom, font, motion, your name, custom instructions, chat titles, creativity, answer length, deep think, the library, memory, voice, image style and size, and more. Just ask."),
    (["where are my settings?", "how do I open settings?"], "Settings has tabs: General, Personalize, Chat, Images, Voice, Data and Helper. Tell me which you want. [settings:general]"),
]


def _variants(q: str, rng: random.Random) -> str:
    q = rng.choice([q, q, q[0].upper() + q[1:], q.rstrip("?"), "hey, " + q, "quick question: " + q, "can you tell me: " + q.rstrip("?") + "?"])
    return q


def _state(rng: random.Random, memories: list | None = None) -> dict:
    s = {c["key"]: c.get("default") for c in H.CATALOG if c.get("key")}
    from .ui.store import DEFAULTS
    s = {k: DEFAULTS[k] for k in s if k in DEFAULTS}
    s.update(theme=rng.choice(["system", "light", "dark"]), text_size=rng.choice([1.0, 1.0, 0.9, 1.1, 1.2]), zoom=rng.choice([1.0, 1.0, 0.9, 1.2]), motion=rng.choice(["system", "full", "reduced"]),
             temperature=rng.choice([0.5, 0.7, 0.7, 0.9]), max_len=rng.choice([160, 220, 220, 300]), deep_think=rng.random() < 0.3, library=rng.random() < 0.8,
             use_memory=rng.random() < 0.85, rate=rng.choice([150, 175, 175, 200]), user_name=rng.choice(["", "", rng.choice(NAMES)]))
    s["_memories"] = memories if memories is not None else [{"id": f"m{i}", "text": t} for i, t in enumerate(rng.sample(FACTS, rng.choice([0, 0, 1, 2, 3])))]
    return s


def _add(out: dict, cat: str, user: str, reply: str, st: dict, group: str) -> None:
    out.setdefault(cat, []).append({"turns": [[user, reply, None, H.system_prompt(st, compact=True)]], "group": group})


def build_examples(seed: int = 1337, scale: float = 1.0, say=print) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {}
    kept = dropped = 0

    def rules(cat: str, user: str, expect: set[str] | None = None) -> None:
        nonlocal kept, dropped
        st = _state(rng)
        p = R.plan(user, st)
        got = {c[0] for c in p["changes"]}
        if (expect is not None and got != expect) or not (p["changes"] or p.get("answer")):
            dropped += 1                                   # the rules would not do this themselves: do not teach it
            return
        kept += 1
        _add(out, cat, user, H.offline_reply(user, st), st, f"{cat}:{user.lower()}")

    for _ in range(int(900 * scale)):
        tid = rng.choice(list(TOGGLES))
        subj = rng.choice(TOGGLES[tid])
        on = rng.random() < 0.5
        rules("settings", rng.choice(ON_T if on else OFF_T).format(s=subj), {tid})
    for u in FREE:
        for _ in range(int(7 * scale)):
            rules("settings", _variants(u, rng) if rng.random() < 0.5 else u)
    for _ in range(int(160 * scale)):
        n = rng.choice(NAMES)
        rules("settings", rng.choice(NAME_T).format(n=n), {"user_name"})
    for _ in range(int(240 * scale)):                       # memory: the rules decide, the model learns the same
        f = rng.choice(FACTS)
        verb = rng.choice(["remember that {f}", "please remember {f}", "keep in mind that {f}", "don't forget {f}", "make a note that {f}", "remember: {f}"])
        rules("memory", verb.format(f=f), {"remember"})
    for _ in range(int(90 * scale)):
        mems = [{"id": f"m{i}", "text": t} for i, t in enumerate(rng.sample(FACTS, rng.randint(1, 3)))]
        f = rng.choice(mems)["text"]
        st = _state(rng, mems)
        u = rng.choice(["forget that {f}", "please forget that {f}", "delete the note that says {f}", "forget everything you know about me", "clear your memory of me"]).format(f=f)
        p = R.plan(u, st)
        if p["changes"] or p.get("answer"):
            _add(out, "memory", u, H.offline_reply(u, st), st, f"memory:{u.lower()}")
    for u in ["what do you remember about me?", "what do you know about me?", "show me my memory notes", "what's in your memory?"]:
        for _ in range(int(30 * scale)):
            st = _state(rng)
            _add(out, "memory", u, H.offline_reply(u, st), st, f"memory:{u}:{len(st['_memories'])}:{rng.random():.3f}")
    for _ in range(int(220 * scale)):                       # library navigation
        name, kind = rng.choice(FILES), rng.choice(KINDS)
        st = _state(rng)
        if rng.random() < 0.5:
            u = rng.choice(["show me my {n} notes", "open the {n} shelf", "take me to the {n} file in the library", "browse {n} in the library"]).format(n=name)
            reply = f"Opening the {name.title()} shelf in the Library. [shelf:{name}]"
        elif rng.random() < 0.5:
            u = rng.choice(["show me all my {k} notes", "open the {k} kind in the library", "browse my {k} entries"]).format(k=kind)
            reply = f"Opening the {kind} shelf in the Library. [shelf:{kind}]"
        else:
            sh = rng.choice(["poems", "myths", "stats", "documents"])
            u = rng.choice(["open the {s} shelf in the library", "show me the {s} in the library", "browse the library {s}"]).format(s=sh)
            reply = f"Opening the {sh.title()} shelf in the Library. [shelf:{sh}]"
        _add(out, "library", u, reply, st, f"library:{u.lower()}")
    for u in ["add a new note to the library", "I want to write a new library note", "make a new note", "create a note in the library"]:
        for _ in range(int(14 * scale)):
            st = _state(rng)
            _add(out, "library", u, "Opening a new library note. [new_note]", st, f"library:{u}:{rng.random():.3f}")
    for qs, a in HOWTO:
        for q in qs:
            for _ in range(int(7 * scale)):
                st = _state(rng)
                _add(out, "howto", _variants(q, rng), a, st, f"howto:{q}")
    for q, a in THANKS + CANT:
        for _ in range(int(8 * scale)):
            st = _state(rng)
            _add(out, "chat", _variants(q, rng) if rng.random() < 0.4 else q, a, st, f"chat:{q}")
    say(f"helper examples: {sum(len(v) for v in out.values())} ({kept} from the rules, {dropped} phrasings skipped because the rules would not act on them)")
    return out


def main(argv: list[str] | None = None) -> None:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv.pop(0) if argv else "train"
    if cmd == "data":
        d = build_examples()
        for cat, ex in d.items():
            t = ex[0]["turns"][0]
            print(f"{cat:9s} {len(ex):5d}   e.g.  {t[0]!r} -> {t[1][:90]!r}")
        n = len(H.system_prompt(_state(random.Random(1)), compact=True))
        print(f"\nprompt: about {n // 4} tokens (compact); the full untrained prompt is about {len(H.system_prompt(_state(random.Random(1)))) // 4}")
    elif cmd == "train":
        from . import qwen_train
        defaults = {"--base": BASE, "--steps": "150", "--max-len": "1500", "--batch-size": "2", "--grad-accum": "4", "--eval-every": "50", "--log-every": "5", "--lr": "2e-4"}
        have = {a for a in argv if a.startswith("--")}
        args = [x for k, v in defaults.items() if k not in have for x in (k, v)]
        qwen_train.main(["--task", "helper", *args, *argv])
    else:
        raise SystemExit("usage: python -m ovid helper data | train [--steps N] [--base ID]")


if __name__ == "__main__":
    main()
