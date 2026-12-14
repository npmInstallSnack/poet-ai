"""The in-app help bot: knows every setting and feature, and can change settings by writing [id:value] tags.

A tag is validated and applied here (`apply`), so a confused model can never write anything outside the list below.
The page turns each tag into a small clickable chip.  Qwen answers when one is loaded; otherwise `offline_reply`
(plain rules) understands the common requests, so the helper always works.
"""
from __future__ import annotations

import re

TABS = ["general", "personal", "chat", "images", "voice", "data", "helper"]
VIEWS = {"chat": "chat", "images": "gallery", "gallery": "gallery", "train": "train", "training": "train", "library": "library"}
PRESET_IDS = ["fresco", "watercolor", "oil", "sketch", "marble", "photo", "none", "custom"]
_ON = {"on", "true", "yes", "1", "enable", "enabled", "show"}
_OFF = {"off", "false", "no", "0", "disable", "disabled", "hide"}

# type: toggle | choice | slider | text | nav | action.   tab/row say where the setting lives, so a chip can jump to it.
CATALOG: list[dict] = [
    {"id": "theme", "key": "theme", "type": "choice", "label": "Theme", "icon": "moon", "tab": "general", "row": "Theme",
     "choices": [["system", "System theme"], ["light", "Light mode"], ["dark", "Dark mode"]], "desc": "Light, dark, or follow the computer."},
    {"id": "text_size", "key": "text_size", "type": "slider", "label": "Text size", "icon": "type", "tab": "general", "row": "Text size",
     "min": 0.85, "max": 1.45, "step": 0.05, "fmt": "percent", "desc": "How big the chat text is (85% to 145%)."},
    {"id": "zoom", "key": "zoom", "type": "slider", "label": "Zoom", "icon": "search", "tab": "general", "row": "Interface zoom",
     "min": 0.8, "max": 1.5, "step": 0.05, "fmt": "percent", "desc": "Scales the whole app, not just the chat text (also Cmd/Ctrl + and -)."},
    {"id": "font", "key": "reading_font", "type": "choice", "label": "Reading font", "icon": "type", "tab": "general", "row": "Reading font",
     "choices": [["serif", "Serif font"], ["sans", "Sans-serif font"]], "desc": "The font Ovid's answers are set in."},
    {"id": "motion", "key": "motion", "type": "choice", "label": "Motion", "icon": "bolt", "tab": "general", "row": "Motion",
     "choices": [["system", "Motion: system"], ["full", "Full motion"], ["reduced", "Reduced motion"]], "desc": "Reduced turns off typing, fading and sliding animations."},
    {"id": "user_name", "key": "user_name", "type": "text", "label": "Your name", "icon": "user", "tab": "personal", "row": "What should Ovid call you?",
     "desc": "What Ovid calls you in greetings and conversation."},
    {"id": "instructions", "key": "custom_chat", "type": "text", "label": "Custom instructions", "icon": "note", "tab": "personal", "row": "Custom instructions",
     "desc": "Extra instructions layered on Ovid's persona (Qwen models follow them)."},
    {"id": "auto_title", "key": "auto_title", "type": "toggle", "label": "Auto chat titles", "icon": "pencil", "tab": "personal", "row": "Name chats automatically",
     "desc": "Name each chat from what it is about."},
    {"id": "smart_title", "key": "smart_title", "type": "toggle", "label": "Qwen-polished titles", "icon": "pencil", "tab": "personal", "row": "Let Qwen polish titles",
     "desc": "Let a Qwen model improve chat titles a moment after the answer."},
    {"id": "temperature", "key": "temperature", "type": "slider", "label": "Temperature", "icon": "sliders", "tab": "chat", "row": "Temperature",
     "min": 0, "max": 1.5, "step": 0.05, "fmt": "num", "desc": "Low: predictable. High: creative and wilder."},
    {"id": "top_k", "key": "top_k", "type": "slider", "label": "Top-k", "icon": "sliders", "tab": "chat", "row": "Top-k", "min": 1, "max": 200, "step": 1, "fmt": "int",
     "desc": "Only the k likeliest words are considered."},
    {"id": "top_p", "key": "top_p", "type": "slider", "label": "Top-p", "icon": "sliders", "tab": "chat", "row": "Top-p", "min": 0.1, "max": 1, "step": 0.01, "fmt": "num",
     "desc": "Nucleus sampling: only the likeliest words adding up to p."},
    {"id": "repetition", "key": "repetition", "type": "slider", "label": "Repetition penalty", "icon": "sliders", "tab": "chat", "row": "Repetition penalty",
     "min": 1, "max": 1.6, "step": 0.01, "fmt": "num", "desc": "Above 1 discourages loops."},
    {"id": "max_len", "key": "max_len", "type": "slider", "label": "Answer length", "icon": "sliders", "tab": "chat", "row": "Maximum answer length",
     "min": 40, "max": 500, "step": 10, "fmt": "int", "desc": "The longest an answer can be, in tokens."},
    {"id": "memory", "key": "memory", "type": "slider", "label": "Memory", "icon": "sliders", "tab": "chat", "row": "Memory", "min": 0, "max": 12, "step": 1, "fmt": "int",
     "desc": "How many earlier exchanges Ovid remembers."},
    {"id": "library", "key": "library", "type": "toggle", "label": "Use the library", "icon": "book", "tab": "chat", "row": "Use the library",
     "desc": "Let Ovid look things up in the poems, myths and your notes."},
    {"id": "library_look", "key": "library_look", "type": "toggle", "label": "Look through the library first", "icon": "book", "tab": "chat", "row": "Look first",
     "desc": "Qwen sees a list of library subjects that might fit the question and chooses what to read before answering (turn off and the app just hands it the best notes)."},
    {"id": "explain_quotes", "key": "explain_quotes", "type": "toggle", "label": "Explain quoted passages", "icon": "book", "tab": "chat", "row": "Explain quotes",
     "desc": "When an answer is just a pasted poem passage, add a short plain-English note on what it is about and how it fits the poem."},
    {"id": "proofread", "key": "proofread", "type": "toggle", "label": "Fix spelling as it writes", "icon": "check", "tab": "chat", "row": "Fix spelling",
     "desc": "The profreader corrects misspelled words in Qwen's answer as they appear. It leaves names, Latin, quotations and code alone."},
    {"id": "library_k", "key": "library_k", "type": "slider", "label": "Notes per answer", "icon": "book", "tab": "chat", "row": "Notes per answer", "min": 1, "max": 5, "step": 1, "fmt": "int",
     "desc": "How many library notes a Qwen model is shown with each question (the best one first)."},
    {"id": "deep_think", "key": "deep_think", "type": "toggle", "label": "Deep think", "icon": "brain", "tab": "chat", "row": "Deep think",
     "desc": "Ovid thinks in private for a few rounds, then writes a much longer, more detailed answer (Qwen only)."},
    {"id": "deep_base", "key": "deep_base", "type": "toggle", "label": "Plain Qwen for deep think", "icon": "brain", "tab": "chat", "row": "Plain Qwen for deep think",
     "desc": "Deep think plans and writes with the plain Qwen (no Ovid fine-tune), which follows instructions much better. Uses extra memory."},
    {"id": "deep_rounds", "key": "deep_rounds", "type": "slider", "label": "Thinking rounds", "icon": "sliders", "tab": "chat", "row": "Most thinking rounds", "min": 1, "max": 6, "step": 1, "fmt": "int",
     "desc": "The most rounds of thinking before Ovid answers. He stops sooner if his outline is already deep enough."},
    {"id": "atlas", "key": "atlas", "type": "toggle", "label": "Timeline and map", "icon": "map", "tab": "chat", "row": "Timeline and map",
     "desc": "Show a timeline and map under answers that mention a date or place."},
    {"id": "latin_click", "key": "latin_click", "type": "toggle", "label": "Click Latin words", "icon": "book", "tab": "chat", "row": "Click a Latin word",
     "desc": "Click a Latin word in an answer for its dictionary entry."},
    {"id": "auto_speak", "key": "auto_speak", "type": "toggle", "label": "Read answers aloud", "icon": "speaker", "tab": "voice", "row": "Read answers aloud",
     "desc": "Speak every new answer automatically."},
    {"id": "speech_speed", "key": "rate", "type": "slider", "label": "Speech speed", "icon": "speaker", "tab": "voice", "row": "Speed", "min": 90, "max": 300, "step": 5, "fmt": "int",
     "desc": "Words per minute when reading aloud."},
    {"id": "image_style", "key": "img_preset", "type": "choice", "label": "Image style", "icon": "image", "tab": "images", "row": "Image style",
     "choices": [["fresco", "Roman fresco"], ["watercolor", "Watercolor"], ["oil", "Oil painting"], ["sketch", "Ink sketch"], ["marble", "Marble relief"],
                 ["photo", "Photo"], ["none", "No style"], ["custom", "My own style"]], "desc": "The style added to every image prompt."},
    {"id": "image_extra", "key": "img_custom", "type": "text", "label": "Extra image style", "icon": "wand", "tab": "images", "row": "Extra style words",
     "desc": "Your own style words layered on top of the image style."},
    {"id": "image_avoid", "key": "img_negative", "type": "text", "label": "Images: avoid", "icon": "image", "tab": "images", "row": "Avoid",
     "desc": "Things to keep out of pictures."},
    {"id": "draw_me", "key": "img_auto", "type": "toggle", "label": "'Draw me...' makes images", "icon": "image", "tab": "images", "row": "“Draw me…” works",
     "desc": "Treat 'draw/paint/sketch ...' as an image request."},
    {"id": "image_size", "key": "img_size", "type": "choice", "label": "Image size", "icon": "image", "tab": "images", "row": "Size",
     "choices": [[256, "256 px"], [384, "384 px"], [512, "512 px"], [768, "768 px"], [1024, "1024 px"]], "desc": "Pixels per side; bigger is slower."},
    {"id": "qwen_engine", "key": "qwen_engine", "type": "choice", "label": "Qwen engine", "icon": "cpu", "tab": "general", "row": "Qwen engine",
     "choices": [["auto", "Qwen engine: auto"], ["torch", "Qwen on PyTorch"], ["mlx", "Qwen on MLX"]], "desc": "MLX is faster on a Mac (needs pip install mlx-lm)."},
    {"id": "device", "key": "device", "type": "choice", "label": "Device", "icon": "cpu", "tab": "general", "row": "Device",
     "choices": [["auto", "Device: auto"], ["mps", "Apple GPU"], ["cuda", "NVIDIA GPU"], ["cpu", "CPU"]], "desc": "Where models run; applies the next time a model loads."},
    # things the page does (no setting changes)
    {"id": "use_memory", "key": "use_memory", "type": "toggle", "label": "Use memory notes", "icon": "brain", "tab": "personal", "row": "Memory notes",
     "desc": "Let Ovid read the memory notes about you (turn off and he ignores them; the notes stay saved)."},
    # memory notes: short facts about the user, written by the helper
    {"id": "remember", "type": "memory", "label": "Remember", "icon": "brain", "tab": "personal", "row": "Memory notes",
     "desc": "Save a short note about the user (their words, e.g. [remember:I am in 9th grade and love Minecraft]). Only for lasting facts they shared or asked you to remember."},
    {"id": "forget", "type": "memory", "label": "Forget", "icon": "trash", "tab": "personal", "row": "Memory notes",
     "desc": "Delete memory notes: words from the note, or 'all'."},
    {"id": "view", "type": "nav", "label": "Go to", "icon": "chat", "choices": [["chat", "Chat"], ["images", "Images"], ["train", "Train"], ["library", "Library"]],
     "desc": "Switch tab: chat, images (gallery), train, library."},
    {"id": "settings", "type": "nav", "label": "Settings", "icon": "sliders", "choices": [[t, t.title()] for t in TABS], "desc": "Open a Settings tab."},
    {"id": "new_chat", "type": "action", "label": "New chat", "icon": "plus", "desc": "Start a new chat."},
    {"id": "sidebar", "type": "action", "label": "Sidebar", "icon": "sidebar", "choices": [["show", "Show sidebar"], ["hide", "Hide sidebar"]], "desc": "Show or hide the chat list."},
    {"id": "shelf", "type": "nav", "label": "Library shelf", "icon": "book", "desc": "Open the Library on a shelf: a note file (childhood, exile ...), a kind (geo, history ...), or poems, myths, stats, documents, all."},
    {"id": "new_note", "type": "action", "label": "New library note", "icon": "plus", "desc": "Open the Library's new-note form."},
    {"id": "shortcuts", "type": "action", "label": "Keyboard shortcuts", "icon": "kbd", "desc": "Show the shortcut list."},
    {"id": "scan", "type": "action", "label": "Scansion lab", "icon": "wave", "desc": "Open the scansion lab: mark long and short syllables in a Latin line."},
]
BY_ID = {c["id"]: c for c in CATALOG}

FEATURES = """\
- Chat: ask Ovid anything; his answers can show a citation card (the library entry he used) and green/amber/red chips that check any Latin he quotes against the real poems.
- Click any Latin word in an answer for its dictionary entry. Poems show Latin and English side by side.
- Scansion lab (the 'Scan' button on a Latin citation, or type /scan): marks long and short syllables, feet and caesura of a hexameter or elegiac couplet.
- Timeline and map: when an answer mentions a date or a place, a card shows those on Ovid's life timeline and a map of his world.
- Images: type /image <description>, press the Image button, or say 'draw me ...'. The Images tab is a gallery with search, favorites (heart), folders and a full-size viewer.
- Microphone button next to the message box: dictate a question.
- Library tab: everything Ovid can look up. The sidebar has shelves: Everything, one shelf per note file in data/library (childhood.txt shows as Childhood), a chip for every kind you use (fact, opinion, meta, geo, history ...), and the built-in Poems, Myths, Stats and Documents. Type words in the filter box to narrow the list, sort it, switch between list and grid, click an entry to read all of it, click a tag to filter by it.
- Library notes: the New note button (or the pencil on an entry) writes a note into a file you choose; any kind word works; Move a note by changing its file. The plus beside Your files makes a new file; rename or delete a file with the icons on hover (a deleted file is kept as .txt.deleted). The app keeps a .bak of a file before rewriting it. Notes can also be written straight into the .txt files in data/library.
- Ask like Ovid (button in the Library): type a question and see which entry Ovid would quote.
- Documents: add PDFs, Word or text files at the bottom of the Library; Ovid can look things up in them.
- Memory notes: short facts about you (Settings, Personalize, Memory notes). You or the helper can add and delete them; Ovid reads them to know you better. Say 'remember that ...' and the helper saves one.
- Train tab: train your own Ovid from scratch, or fine-tune Qwen (a larger pretrained model).
- Chats: double-click a chat to rename it, pin it, delete it (with Undo). Models can be given nicknames with the pencil in the model menu.
- Press ? for keyboard shortcuts."""

EXAMPLES = """\
User: make it dark
You: [theme:dark] Dark mode is on.
User: the text is too small
You: [text_size:1.2] Text size is now 120%.
User: call me Sam
You: [user_name:Sam] Done, I'll call you Sam.
User: stop naming my chats automatically
You: [auto_title:off] Auto chat titles are off.
User: take me to my pictures
You: [view:images] Here is your gallery.
User: remember that I'm in 9th grade
You: [remember:I'm in 9th grade] Noted, I'll remember that.
User: forget that I'm in 9th grade
You: [forget:9th grade] Forgotten.
User: show me my exile notes
You: [shelf:exile] Here is your Exile shelf.
User: how do I add a note to the library?
You: Open the Library and press New note: pick a file, a kind (any word, like geo or history) and write the text. [new_note]
User: how do I rename a chat?
You: Double-click the chat's name in the sidebar, or hover it and click the pencil.
"""


def system_prompt(settings: dict | None = None, compact: bool = False) -> str:
    """The helper's instructions.  `compact` is the short version used with a helper that was trained (python -m ovid helper train):
    the knowledge of the features and the examples live in its weights, so only the tags, the current settings and the rules are sent."""
    lines = []
    for c in CATALOG:
        if c["type"] == "toggle":
            vals = "on|off"
        elif c["type"] == "choice" or (c["type"] in ("nav", "action") and c.get("choices")):
            vals = "|".join(str(x[0]) for x in c["choices"])
        elif c["type"] == "slider":
            vals = f"a number {c['min']} to {c['max']}"
        elif c["type"] in ("text", "memory"):
            vals = "any text"
        elif c["id"] == "shelf":
            vals = "a note file like childhood, a kind like geo, or poems|myths|stats|documents|all"
        else:
            vals = "(no value)"
        what = c["label"] if compact else c["desc"]
        lines.append(f"[{c['id']}:{vals}]  {what}" if vals != "(no value)" else f"[{c['id']}]  {what}")
    if compact:
        return ("You are the help assistant inside the Ovid-GPT desktop app. Be friendly and brief (1 to 3 sentences). You change things by writing tags; "
                "the app performs them. Tags:\n" + "\n".join(lines) +
                (("\n\nCURRENT SETTINGS\n" + "\n".join(f"- {c['label']}: {settings.get(c['key'])}" for c in CATALOG if c.get("key") and c["type"] != "text" and c["key"] in settings)) if settings else "") +
                (("\n\nMEMORY NOTES\n" + "\n".join(f"- {m['text']}" for m in settings.get("_memories", [])[:30])) if settings and settings.get("_memories") else "") +
                "\n\nRULES\n- Write the tag first, then one short sentence. Without the tag nothing happens, so never say you did something you did not tag.\n"
                "- Only tag when the user wants the action; explain in words when they only ask how.\n- You cannot train models or delete chats; say where the button is.")
    return ("You are the help assistant inside the Ovid-GPT desktop app (a chat app where a small language model plays the Roman poet Ovid). "
            "You help the user with the app's settings and features. Be friendly, brief (1 to 3 sentences) and concrete.\n\n"
            "FEATURES\n" + FEATURES + "\n\nYOU CAN CHANGE THINGS by writing a tag in your reply. The app detects the tag and does it, then shows the user a chip. "
            "Only these tags exist; never invent others:\n" + "\n".join(lines) +
            (("\n\nCURRENT SETTINGS\n" + "\n".join(f"- {c['label']}: {settings.get(c['key'])}" for c in CATALOG if c.get("key") and c["type"] != "text" and c["key"] in settings)) if settings else "") +
            (("\n\nMEMORY NOTES SAVED ABOUT THE USER\n" + "\n".join(f"- {m['text']}" for m in settings.get("_memories", [])[:30])) if settings and settings.get("_memories") else "") +
            "\n\nRULES\n- Write the tag FIRST, then one short sentence. The tag is what actually changes the setting: without it nothing happens.\n- When the user asks you to change or open something, include the matching tag in the same message, once per change.\n"
            "- Only write a tag when the user wants that action. When they only ask how something works, explain in words and write no tag.\n"
            "- Never say you did something unless you wrote its tag. If no tag fits, say where to click instead.\n"
            "- You cannot train models or delete chats for them; tell them where the button is.\n"
            "- Write [remember:...] when the user asks you to remember something, or shares a lasting fact about themselves worth keeping (their grade, hobbies, goals); one short note in their own words. Never save passwords, addresses or anything sensitive. Say you saved it.\n"
            "- If a request is ambiguous, ask one short question.\n\nEXAMPLES\n" + EXAMPLES)


TAG = re.compile(r"\[([a-z_]+)(?::([^\[\]\n]{0,200}))?\]")


def strip_tags(text: str) -> str:
    return re.sub(r"\s{2,}", " ", TAG.sub(lambda m: "" if m.group(1) in BY_ID else m.group(0), text)).strip()


def parse_tags(text: str) -> list[dict]:
    return [{"id": m.group(1), "value": (m.group(2) or "").strip(), "raw": m.group(0)} for m in TAG.finditer(text) if m.group(1) in BY_ID]


def _num(v: str):
    v = v.strip().rstrip("%x")
    try:
        return float(v)
    except ValueError:
        m = re.search(r"-?\d+(?:\.\d+)?", v)
        return float(m.group()) if m else None


def display(c: dict, value) -> str:
    t = c["type"]
    if t == "toggle":
        return f"{c['label']}: {'on' if value else 'off'}"
    if t == "choice":
        for v, l in c["choices"]:
            if v == value:
                return l
        return f"{c['label']}: {value}"
    if t == "slider":
        fmt = c.get("fmt")
        s = f"{round(float(value) * 100)}%" if fmt == "percent" else str(int(round(float(value)))) if fmt == "int" else f"{float(value):.2f}".rstrip("0").rstrip(".")
        return f"{c['label']}: {s}"
    if t == "text":
        v = str(value)
        return f"{c['label']}: {v[:28] + '…' if len(v) > 28 else v}" if v else f"{c['label']}: cleared"
    if t == "memory":
        return str(value)[:60] if c["id"] == "remember" else str(value)
    if t in ("nav", "action") and c.get("choices"):
        for v, l in c["choices"]:
            if v == value:
                return {"nav": "Open " + l if c["id"] == "settings" else "Go to " + l}.get(t, l)
    return c["label"]


def apply(store, tag_id: str, value: str = "", current: dict | None = None) -> dict:
    """Validate and perform one tag.  Settings are written to `store`; navigation comes back as {"nav": ...} for the page."""
    c = BY_ID.get(tag_id)
    if not c:
        return {"ok": False, "error": f"I don't know a setting called {tag_id!r}."}
    value = (value or "").strip()
    if c["type"] == "memory":
        out = {"ok": True, "id": c["id"], "type": "memory", "label": c["label"], "icon": c["icon"], "tab": c["tab"], "row": c["row"]}
        if c["id"] == "remember":
            r = store.add_memory(value, "helper")
            if not r["ok"]:
                return {**out, "ok": False, "error": r["error"]}
            return {**out, "value": r["memory"]["text"], "display": ("Already remembered: " if r.get("duplicate") else "Remembered: ") + r["memory"]["text"][:60], "memories": store.memories()}
        r = store.forget_memory(value or "all")
        if not r["ok"]:
            return {**out, "ok": False, "error": "I couldn't find a memory note like that."}
        n = len(r["removed"])
        return {**out, "value": value, "display": f"Forgot {n} note{'s' if n != 1 else ''}", "memories": store.memories()}
    out = {"ok": True, "id": c["id"], "type": c["type"], "label": c["label"], "icon": c["icon"], "tab": c.get("tab"), "row": c.get("row")}
    t = c["type"]
    if t in ("nav", "action"):
        if c["id"] == "view":
            v = VIEWS.get(value.lower())
            if not v:
                return {**out, "ok": False, "error": f"There is no tab called {value!r}."}
            out.update(value=value.lower(), nav={"view": v}, display=display(c, "images" if v == "gallery" else v))
        elif c["id"] == "settings":
            v = value.lower() or "general"
            v = {"personalize": "personal", "personalise": "personal", "image": "images", "help": "helper"}.get(v, v)
            if v not in TABS:
                return {**out, "ok": False, "error": f"There is no settings tab called {value!r}."}
            out.update(value=v, nav={"settings": v}, display="Open " + {"personal": "Personalize"}.get(v, v.title()) + " settings", tab=v)
        elif c["id"] == "shelf":
            sh = resolve_shelf(value)
            if not sh:
                return {**out, "ok": False, "error": f"There is no shelf called {value!r} in your library."}
            out.update(value=value, nav={"library": sh[0]}, display="Library: " + sh[1])
        elif c["id"] == "sidebar":
            v = "hide" if value.lower() in ("hide", "off", "close", "collapse") else "show"
            out.update(value=v, nav={"sidebar": v}, display=display(c, v))
        else:
            out.update(value="", nav={c["id"]: True}, display=c["label"])
        return out
    key = c["key"]
    prev = store.settings().get(key)
    if t == "toggle":
        v = value.lower()
        if v in _ON:
            new = True
        elif v in _OFF:
            new = False
        elif v in ("", "toggle", "flip"):
            new = not bool(prev)
        else:
            return {**out, "ok": False, "error": f"{c['label']} is on or off, not {value!r}."}
    elif t == "choice":
        want = value.lower().strip()
        alias = {"dim": "dark", "night": "dark", "bright": "light", "auto": "system", "default": "system", "reduce": "reduced", "less": "reduced",
                 "none": "none", "roman": "fresco", "oil painting": "oil", "ink": "sketch", "serif font": "serif", "sans-serif": "sans", "sansserif": "sans"}
        want = alias.get(want, want) if c["id"] != "image_style" or want in ("none",) else {"roman": "fresco", "oil painting": "oil", "ink": "sketch", "ink sketch": "sketch"}.get(want, want)
        match = next((v for v, _ in c["choices"] if str(v).lower() == want), None)
        if match is None:
            return {**out, "ok": False, "error": f"{c['label']} can be: " + ", ".join(str(v) for v, _ in c["choices"]) + "."}
        new = match
    elif t == "slider":
        n = _num(value)
        if n is None:
            return {**out, "ok": False, "error": f"{c['label']} needs a number."}
        if c.get("fmt") == "percent" and n > 3:
            n /= 100                                   # "120" or "120%" -> 1.2
        if value.strip().startswith(("+", "-")) and prev is not None:
            n = float(prev) + n
        new = min(max(n, c["min"]), c["max"])
        step = c["step"]
        new = round(round(new / step) * step, 4)
        new = int(new) if c.get("fmt") == "int" else new
    else:                                              # text
        new = value[:1500 if c["id"] == "instructions" else 600 if c["id"] == "image_extra" else 80]
        new = re.sub(r"^[\"'“”]|[\"'“”]$", "", new).strip()
    store.set_settings({key: new})
    out.update(value=new, prev=prev, display=display(c, new), key=key)
    return out


def resolve_shelf(value: str) -> tuple[str, str] | None:
    """'exile' -> ('file:exile.txt', 'Exile'); 'geo' -> ('kind:geo', 'geo'); 'poems' -> ('poems', 'Poems'); 'all' -> ('all', 'Everything')."""
    from .. import library
    v = re.sub(r"[^a-z0-9 _-]+", "", (value or "").lower().replace(".txt", "")).strip()
    v = re.sub(r"^(?:the |my |a )", "", v)
    v = re.sub(r"\s+(?:shelf|file|notes?|kind|folder|library)$", "", v).strip()
    if v in ("", "all", "everything", "library", "home"):
        return "all", "Everything"
    for name in ("poems", "myths", "stats", "documents"):
        if v in (name, name[:-1]):
            return name, name.title()
    if v in ("poem", "poetry"):
        return "poems", "Poems"
    kinds = set()
    for f in sorted(library.LIBRARY_DIR.glob("*.txt")) if library.LIBRARY_DIR.exists() else []:
        if v in (f.stem.lower(), library.pretty_name(f.stem).lower(), re.sub(r"[_-]+", " ", f.stem.lower())):
            return f"file:{f.name}", library.pretty_name(f.stem)
        for meta, _, _ in library.parse_notes(f.read_text(encoding="utf8"), f.stem):
            kinds.add(library.clean_kind(meta.get("kind")))
    if v in kinds:
        return f"kind:{v}", v
    return None


# ---------------------------------------------------------------- the helper that needs no model
from . import helper_rules  # noqa: E402

_STOP = {"how", "the", "what", "can", "does", "you", "and", "for", "with", "this", "that", "app", "ovid", "do", "i", "my", "is", "are", "it", "to", "of", "in", "on", "me", "about", "tell", "explain", "where", "which", "why"}


def render_tags(changes: list) -> str:
    return " ".join(f"[{t}:{v}]" if v != "" else f"[{t}]" for t, v, _ in changes)


def best_matches(text: str, n: int = 3) -> list[tuple[int, str, dict | None]]:
    """The settings / features whose descriptions share the most words with `text` (for explanations and suggestions)."""
    words = set(re.findall(r"[a-z]{3,}", text.lower())) - _STOP
    docs = [(c["label"] + " " + c["desc"], c["desc"], c) for c in CATALOG] + [(ln, ln.lstrip("- "), None) for ln in FEATURES.splitlines()]
    scored = []
    for hay, ans, c in docs:
        sc = len(words & set(re.findall(r"[a-z]{3,}", hay.lower())))
        if sc:
            scored.append((sc, ans, c))
    scored.sort(key=lambda x: -x[0])
    return scored[:n]


def _where(c: dict | None) -> str:
    return f" You'll find it in Settings, {({'personal': 'Personalize'}).get(c['tab'], c['tab'].title())}. [settings:{c['tab']}]" if c and c.get("tab") else ""


def explain(text: str) -> str | None:
    m = best_matches(text, 1)
    if m and m[0][0] >= 1:
        _, ans, c = m[0]
        return ans + _where(c)
    return None


def offline_reply(text: str, settings: dict) -> str:
    """Rule-based answers, so the helper works with no model loaded (and so common requests never depend on one)."""
    p = helper_rules.plan(text, settings)
    if p["changes"]:
        return " ".join(m for _, _, m in p["changes"]) + " " + render_tags(p["changes"])
    if p.get("answer"):
        return p["answer"]
    if p["info"] or True:
        e = explain(text)
        if e:
            return e
    return ("I wasn't sure what you meant, so I haven't changed anything. I can change settings (try \"make it dark\", \"bigger text\", \"call me Sam\", "
            "\"reduce motion\") and explain any feature. For free-form answers, load a Qwen model from the model menu.")


_CLAIM = re.compile(r"\b(?:i(?:'ve| have|'ll| will|'m)?\s+(?:just\s+)?(?:turned|switched|set|changed|enabled|disabled|updated|made|increased|decreased|reduced|saved|opened|taken|moved|applied|done|adjusted|bumped|raised|lowered|turn(?:ed)? on|turn(?:ed)? off)|"
                    r"(?:it'?s|that'?s|this is|they'?re|that is)\s+(?:now\s+)?(?:on|off|enabled|disabled|changed|updated|done|set)|(?:is|are)\s+now\s+\w+|done[!.]|all set|there you go|got it[,!.]|will (?:now )?(?:call|be|use|show)|from now on|nice to meet you|i'll call you)", re.I)
_ACTION = re.compile(r"\b(?:turn|switch|set|change|make|enable|disable|call|use|show|hide|open|take|go|start|stop|increase|decrease|reduce|raise|lower|bump|toggle|put|add|remove|delete|clear|save|rename|name|read|speak|bigger|smaller|larger|longer|shorter|faster|slower)\b", re.I)


_JUNK = re.compile(r"pressed a key|as if explaining|say it slowly|i don'?t understand\b|as an ai\b|i cannot assist|i'm sorry, but", re.I)


def _off_topic(reply: str, user_text: str) -> bool:
    if _JUNK.search(reply):
        return True
    top = best_matches(user_text, 1)
    if not top or top[0][0] < 2:                           # nothing in the knowledge base to compare against
        return False
    toks = lambda t: {w for w in re.findall(r"[a-z]{4,}", t.lower())} - _STOP
    ref = toks(user_text) | toks(top[0][1]) | (toks(top[0][2]["label"]) if top[0][2] else set())
    return not (toks(reply) & ref)


def reconcile(reply: str, user_text: str, settings: dict) -> str:
    """Make a model's reply truthful.  A change is only real if its tag is valid.  If the reply claims to have done something
    (or the user clearly asked for an action) but carries no valid tag, the rules get the last word; failing that, say plainly that
    nothing changed instead of pretending."""
    tags = parse_tags(reply)
    if tags:
        return reply.strip()
    p = helper_rules.plan(user_text, settings)
    if p["changes"]:                                       # the rules understood a request the model fumbled
        return " ".join(m for _, _, m in p["changes"]) + " " + render_tags(p["changes"])
    if p.get("answer"):
        return p["answer"]
    claims = bool(_CLAIM.search(reply))
    asked = bool(_ACTION.search(user_text)) and not helper_rules.QUESTION.match(helper_rules._clean(user_text))
    if claims or asked:
        sents = [x for x in re.split(r"(?<=[.!?])\s+", reply.strip()) if x and not _CLAIM.search(x)]
        keep = " ".join(sents[:2]).strip()
        m = best_matches(user_text, 1)
        hint = explain(user_text) if m and m[0][0] >= 2 else ""
        return (keep + " " if keep else "") + "I haven't changed anything, though: I couldn't match that to a setting I can change myself." + (" " + hint if hint else "")
    if _off_topic(reply, user_text):                      # nonsense like "It looks like you pressed a key."
        e = explain(user_text)
        if e:
            return e
        return "I'm not sure about that one. I can change settings, open tabs and explain any feature: what would you like to do?"
    return reply.strip()
