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
    {"id": "deep_think", "key": "deep_think", "type": "toggle", "label": "Deep think", "icon": "brain", "tab": "chat", "row": "Deep think",
     "desc": "Ovid thinks in private for a few rounds, then writes a much longer, more detailed answer (Qwen only)."},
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
    {"id": "view", "type": "nav", "label": "Go to", "icon": "chat", "choices": [["chat", "Chat"], ["images", "Images"], ["train", "Train"], ["library", "Library"]],
     "desc": "Switch tab: chat, images (gallery), train, library."},
    {"id": "settings", "type": "nav", "label": "Settings", "icon": "sliders", "choices": [[t, t.title()] for t in TABS], "desc": "Open a Settings tab."},
    {"id": "new_chat", "type": "action", "label": "New chat", "icon": "plus", "desc": "Start a new chat."},
    {"id": "sidebar", "type": "action", "label": "Sidebar", "icon": "sidebar", "choices": [["show", "Show sidebar"], ["hide", "Hide sidebar"]], "desc": "Show or hide the chat list."},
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
- Library tab: write your own notes, and add PDFs, Word or text documents; Ovid can look things up in them.
- Train tab: train your own Ovid from scratch, or fine-tune Qwen (a larger pretrained model).
- Chats: double-click a chat to rename it, pin it, delete it (with Undo). Models can be given nicknames with the pencil in the model menu.
- Press ? for keyboard shortcuts."""

EXAMPLES = """\
User: make it dark
You: Dark mode on. [theme:dark]
User: the text is too small
You: Bumped the text size up. [text_size:1.2]
User: call me Sam
You: Nice to meet you, Sam. [user_name:Sam]
User: stop naming my chats automatically
You: Auto titles are off now. [auto_title:off]
User: take me to my pictures
You: Here is your gallery. [view:images]
User: how do I rename a chat?
You: Double-click the chat's name in the sidebar, or hover it and click the pencil.
"""


def system_prompt() -> str:
    lines = []
    for c in CATALOG:
        if c["type"] == "toggle":
            vals = "on|off"
        elif c["type"] == "choice" or (c["type"] in ("nav", "action") and c.get("choices")):
            vals = "|".join(str(x[0]) for x in c["choices"])
        elif c["type"] == "slider":
            vals = f"a number {c['min']} to {c['max']}"
        elif c["type"] == "text":
            vals = "any text"
        else:
            vals = "(no value)"
        lines.append(f"[{c['id']}:{vals}]  {c['desc']}" if vals != "(no value)" else f"[{c['id']}]  {c['desc']}")
    return ("You are the help assistant inside the Ovid-GPT desktop app (a chat app where a small language model plays the Roman poet Ovid). "
            "You help the user with the app's settings and features. Be friendly, brief (1 to 3 sentences) and concrete.\n\n"
            "FEATURES\n" + FEATURES + "\n\nYOU CAN CHANGE THINGS by writing a tag in your reply. The app detects the tag and does it, then shows the user a chip. "
            "Only these tags exist; never invent others:\n" + "\n".join(lines) +
            "\n\nRULES\n- When the user asks you to change or open something, include the matching tag in the same message, once per change.\n"
            "- Only write a tag when the user wants that action. When they only ask how something works, explain in words and write no tag.\n"
            "- Never say you did something unless you wrote its tag. If no tag fits, say where to click instead.\n"
            "- You cannot train models or delete chats for them; tell them where the button is.\n"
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


# ---------------------------------------------------------------- the helper that needs no model
_CHANGES = [
    (r"\b(dark|night)\b(?!.*\blight\b)", "theme", "dark", "Dark mode on."),
    (r"\b(light|bright)\b.*\b(mode|theme)\b|\b(mode|theme)\b.*\blight\b|\bwhite theme\b", "theme", "light", "Light mode on."),
    (r"\b(system|automatic)\b.*\b(theme|mode)\b|\b(theme|mode)\b.*\b(system|automatic)\b", "theme", "system", "The theme now follows your computer."),
    (r"\b(reduce|less|no|stop|disable|turn off)\b.*\b(motion|animations?|animating)\b|\b(motion|animations?)\b.*\b(off|reduce|less)\b", "motion", "reduced", "Reduced motion is on, so nothing slides or fades."),
    (r"\b(full|more|enable|turn on)\b.*\b(motion|animations?)\b", "motion", "full", "Full motion is back."),
    (r"\bsans\b", "font", "sans", "Switched to a sans-serif reading font."),
    (r"\bserif\b", "font", "serif", "Back to the serif reading font."),
]


def _toggle_intent(q: str, words: str, tid: str, on_msg: str, off_msg: str):
    if not re.search(words, q):
        return None
    if re.search(r"\b(off|disable|stop|hide|don'?t|do not|no more|without|turn off|remove)\b", q):
        return off_msg, [(tid, "off")]
    return on_msg, [(tid, "on")]


def offline_reply(text: str, settings: dict) -> str:
    """Rule-based answers for the common requests, so the helper works with no model loaded."""
    q = text.lower().strip()
    tags: list[tuple[str, str]] = []
    msgs: list[str] = []
    if m := re.search(r"\b(?:call me|my name is|i am called|i'm called|name me|refer to me as)\s+([A-Za-z][\w' -]{0,30}?)(?:[.!?,]|$| please)", text, re.I):
        n = m.group(1).strip().title()
        return f"Salve, {n}! I'll call you that. [user_name:{n}]"
    for pat, tid, val, msg in _CHANGES:
        if re.search(pat, q):
            tags.append((tid, val)); msgs.append(msg)
            break
    if m := re.search(r"(\d{2,3})\s*%", q):
        tid = "zoom" if "zoom" in q else "text_size"
        tags.append((tid, m.group(1))); msgs.append(f"Set to {m.group(1)}%.")
    elif re.search(r"\b(bigger|larger|increase|enlarge|too small|make .* big|zoom in)\b", q):
        tid = "zoom" if "zoom" in q or "whole" in q or "everything" in q or "interface" in q else "text_size"
        cur = float(settings.get(tid, 1.0))
        tags.append((tid, f"{min(cur + 0.1, 1.5):.2f}")); msgs.append("A bit bigger.")
    elif re.search(r"\b(smaller|decrease|shrink|reduce the (?:text|size)|too (?:big|large)|zoom out)\b", q):
        tid = "zoom" if "zoom" in q or "whole" in q or "everything" in q or "interface" in q else "text_size"
        cur = float(settings.get(tid, 1.0))
        tags.append((tid, f"{max(cur - 0.1, 0.8):.2f}")); msgs.append("A bit smaller.")
    for words, tid, on_msg, off_msg in [
        (r"\btitles?\b|\bnam(?:e|ing) (?:my |the |each )?chats?\b|\bauto[- ]?nam", "auto_title", "Chats will name themselves.", "Chats will keep the first-message title."),
        (r"\bdeep[- ]?(?:think|dive)\b|\bthink (?:deeply|harder|longer)\b", "deep_think", "Deep think is on: Ovid will plan before he answers.", "Deep think is off."),
        (r"\btimeline\b|\bmap\b|\batlas\b", "atlas", "The timeline and map will show up under answers that mention a date or place.", "No more timeline and map."),
        (r"\bread (?:answers )?aloud\b|\bauto[- ]?speak\b|\btext to speech\b", "auto_speak", "Answers will be read aloud.", "Answers won't be read aloud."),
        (r"\blibrary\b(?!.*\b(open|go|show|take)\b)", "library", "Ovid will look things up in the library.", "Ovid will answer without the library."),
        (r"\bclick(?:able)?\s+latin\b|\blatin (?:words|click)", "latin_click", "You can click Latin words for their meaning.", "Latin words are plain text now."),
        (r"\bdraw me\b", "draw_me", "'Draw me ...' will make pictures.", "'Draw me ...' will be treated as a normal message."),
    ]:
        r = _toggle_intent(q, words, tid, on_msg, off_msg)
        if r and not tags:
            msgs.append(r[0]); tags += r[1]
    if m := re.search(r"\btemperature\b.*?(\d(?:\.\d+)?)", q):
        tags.append(("temperature", m.group(1))); msgs.append("Temperature set.")
    elif re.search(r"\b(more creative|wilder|more random|higher temperature)\b", q):
        tags.append(("temperature", f"{min(float(settings.get('temperature', .7)) + .2, 1.5):.2f}")); msgs.append("A little more adventurous.")
    elif re.search(r"\b(more accurate|more careful|less random|lower temperature|more focused|less creative)\b", q):
        tags.append(("temperature", f"{max(float(settings.get('temperature', .7)) - .2, 0):.2f}")); msgs.append("A little more careful.")
    for sid, words in (("watercolor", r"water ?colou?r"), ("oil", r"\boil\b"), ("sketch", r"\bsketch|\bink\b"), ("marble", r"marble"), ("photo", r"\bphoto"), ("fresco", r"fresco|roman style")):
        if re.search(words, q) and re.search(r"\b(image|picture|style|art|draw|paint)", q):
            tags.append(("image_style", sid)); msgs.append("Image style changed."); break
    for words, view in ((r"\b(gallery|my images|my pictures|images tab|pictures)\b", "images"), (r"\b(train|training)\b", "train"), (r"\blibrary\b", "library"), (r"\bback to (?:the )?chat\b|\bgo to chat\b|\bchat tab\b", "chat")):
        if re.search(words, q) and re.search(r"\b(open|go|take|show|switch|bring|where)\b", q) and not tags:
            tags.append(("view", view)); msgs.append("Here you go."); break
    if re.search(r"\bnew chat\b|\bstart (?:a )?(?:new|fresh) (?:chat|conversation)\b", q) and not tags:
        tags.append(("new_chat", "")); msgs.append("Fresh page.")
    if re.search(r"\bshortcuts?\b|\bkeyboard\b|\bhotkeys?\b", q) and not tags:
        tags.append(("shortcuts", "")); msgs.append("Here are the keyboard shortcuts.")
    if re.search(r"\bscan(sion)?\b|\bmeter\b|\bhexameter\b", q) and re.search(r"\b(open|show|start|lab|tool)\b", q) and not tags:
        tags.append(("scan", "")); msgs.append("Opening the scansion lab.")
    if tags:
        return " ".join(msgs) + " " + " ".join(f"[{t}:{v}]" if v != "" else f"[{t}]" for t, v in tags)
    # a question: find the best matching feature or setting
    words = set(re.findall(r"[a-z]{3,}", q)) - {"how", "the", "what", "can", "does", "you", "and", "for", "with", "this", "that", "app", "ovid", "do", "i", "my"}
    best, score = None, 0
    docs = [(c["label"] + " " + c["desc"], c["desc"], c) for c in CATALOG] + [(ln, ln.lstrip("- "), None) for ln in FEATURES.splitlines()]
    for hay, ans, c in docs:
        h = set(re.findall(r"[a-z]{3,}", hay.lower()))
        s = len(words & h)
        if s > score:
            best, score = (ans, c), s
    if best and score >= 1:
        ans, c = best
        if c and c.get("tab"):
            return f"{ans} You'll find it in Settings, {({'personal': 'Personalize'}).get(c['tab'], c['tab'].title())}. [settings:{c['tab']}]"
        return ans
    return ("I can change settings for you (try \"make it dark\", \"bigger text\", \"call me Sam\", \"reduce motion\") and explain any feature. "
            "For free-form answers, load a Qwen model from the model menu and I'll use it.")
