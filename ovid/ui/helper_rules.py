"""Understands what the user wants from the helper bot, with no model.

`plan(text, settings)` returns what to DO ({"changes": [(tag_id, value, message)], "info": bool}).  The helper trusts
this before it trusts any language model: a small model is good at explaining, but it forgets tags, claims it did things
it did not, and calls "call me Sam" a nice introduction.  Every change here is a real tag that `helper.apply` performs, and
the message that goes with it is written from the actual before/after values, so the helper can never claim a change it
did not make."""
from __future__ import annotations

import re

OFF_WORDS = r"(?:off|disable[ds]?|stop|hide|hid|don'?t|do not|no more|without|remove|quit|cut out|never|kill|get rid of|turn(?:ed)? off|switch(?:ed)? off|shut(?: off| down)?|deactivate|no)"
ON_WORDS = r"(?:on|enable[ds]?|show|turn(?:ed)? on|switch(?:ed)? on|start|use|activate|allow|bring back|restore|please|want|with)"
POLITE = re.compile(r"^(?:hey|hi|hello|ok(?:ay)?|so|well|um+|please|pls|could you|can you|would you|will you|i(?:'d| would) like (?:you )?to|i want (?:you )?to|i need (?:you )?to|go ahead and|just|kindly)\b[\s,]*", re.I)
QUESTION = re.compile(r"^(?:how|what|why|where|which|when|who|is|are|does|do|did|explain|tell me|describe|show me how|what's|whats)\b", re.I)


def _clean(text: str) -> str:
    q = text.strip()
    for _ in range(4):
        n = POLITE.sub("", q).strip()
        if n == q:
            break
        q = n
    return q


def _words(q: str) -> str:
    return re.sub(r"[^a-z0-9%.+' -]", " ", q.lower())


def _has(q: str, pat: str) -> bool:
    return re.search(pat, q) is not None


def _onoff(q: str):
    """True / False / None for 'turn it on' / 'turn it off' / no verb at all."""
    off = re.search(r"\b" + OFF_WORDS + r"\b", q)
    if off and not re.search(r"\b(?:turn|switch|set)\b[^.]*\boff\b", q) and re.search(r"\b(?:turn|switch)(?:ed)? on\b|\benable[ds]?\b|\bshow\b", q) and not re.search(r"\b(?:don'?t|do not|stop|no more|without|never)\b", q):
        return True
    if off:
        return False
    if re.search(r"\b" + ON_WORDS + r"\b", q):
        return True
    return None


def _dir(q: str) -> int:
    up = r"\b(?:bigger|larger|large|big|increase|enlarge|up|more|higher|raise|longer|faster|extra|greater|grow|boost|too (?:small|short|slow|little|tiny|low)|can'?t read|hard to read)\b"
    down = r"\b(?:smaller|small|decrease|shrink|down|less|lower|reduce|shorter|slower|fewer|drop|cut|tone down|too (?:big|large|long|fast|much|high|huge)|tiny)\b"
    u, d = _has(q, up), _has(q, down)
    if re.search(r"\bzoom in\b", q):
        return 1
    if re.search(r"\bzoom out\b", q):
        return -1
    if "too small" in q or "too short" in q or "too slow" in q or "too tiny" in q:
        return 1
    if "too big" in q or "too large" in q or "too long" in q or "too fast" in q or "too huge" in q:
        return -1
    return 1 if u and not d else -1 if d and not u else 0


def _amount(q: str, base: float) -> float:
    if _has(q, r"\b(?:a lot|much|way|loads|hugely|significantly|really|very|so much|far)\b"):
        return base * 2.5
    if _has(q, r"\b(?:a bit|a little|slightly|tad|touch|just a|somewhat|barely|bit)\b"):
        return base * 0.5
    return base


def _pct(q: str):
    m = re.search(r"(\d{2,3}(?:\.\d+)?)\s*(?:%|percent)", q)
    return float(m.group(1)) / 100 if m else None


def _num(q: str):
    m = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.]*\s*(?:%|percent))", q)
    return float(m.group(1)) if m else None


def _name(text: str) -> str | None:
    pats = [r"\b(?:call me|calling me|name me|address me as|refer to me as|greet me as|know me as|i go by|i'?m called|i am called|my name(?: is|'s|s| to be)|name is|want (?:you )?to call me|want to be called|i'?d like to be called)\s+(?!to\b|a\b|the\b)([A-Za-z][\w.'’-]*(?:\s+[A-Za-z][\w.'’-]*){0,2})",
            r"^(?:i'?m|im|i am)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*[.!]?$"]
    for p in pats:
        m = re.search(p, text.strip(), re.I)
        if m:
            n = re.sub(r"\b(Dr|Mr|Mrs|Ms|Prof|St)\.", lambda k: k.group(1) + "\u2024", m.group(1), flags=re.I)
            n = re.split(r"\b(?:please|thanks|thank you|ok|okay|and|but|then|from now|now|instead)\b|[,.!?;](?:\s|$)", n, flags=re.I)[0].strip(" .,'’")
            n = re.sub(r"\s+", " ", n).replace("\u2024", ".")
            if n and len(n) <= 40 and not re.fullmatch(r"(?:sorry|confused|lost|stuck|fine|good|here|new|back|ready|done|tired|sure|not)", n, re.I):
                return " ".join(w[:1].upper() + w[1:] if w.islower() else w for w in n.split())
    return None


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def plan(text: str, st: dict) -> dict:
    raw = text.strip()
    q = _words(_clean(raw))
    info = bool(QUESTION.match(q)) and not _has(q, r"\bhow about\b") or raw.endswith("?") and not _has(q, r"^(?:can|could|would|will) you\b")
    out: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def add(tid: str, val: str, msg: str) -> None:
        if tid not in seen:
            seen.add(tid)
            out.append((tid, val, msg))

    # ---------------------------------------------------------------- your name
    if not info or _has(q, r"\bcall me\b|\baddress me\b|\brefer to me\b"):
        if _has(q, r"\b(?:stop calling me|don'?t call me|forget my name|clear my name|remove my name|no name|without my name)\b"):
            add("user_name", "", "Okay, I'll leave your name out.")
        elif (n := _name(_clean(raw))):
            add("user_name", n, f"Salve, {n}! I'll call you {n} from now on.")

    # ---------------------------------------------------------------- memory notes about the user
    mems = st.get("_memories") or []
    first_person = r"\b(?:i|i'm|im|i am|i've|ive|i'll|my|me|mine|we|our|i'd)\b"
    clean = _clean(raw)
    answer = None
    mr = re.match(r"^(?:and )?(?:please )?(?:remember|memori[sz]e|keep in mind|don'?t forget|do not forget|make a (?:mental )?note|note(?: down)?|write (?:it |this |that )?down|jot (?:it |this |that )?down|bear in mind)\b\s*(?:that|this|:|-|,)?\s*(.+)$", clean, re.I | re.S)
    if mr and "user_name" not in seen and not _has(q, r"\b(?:exchanges?|messages?|turns?|conversation|earlier|longer|shorter|how (?:much|many|long)|memory (?:slider|setting)|answers?)\b") and not clean.endswith("?"):
        fact = re.sub(r"\s+", " ", mr.group(1)).strip().strip(" .!").strip("\"“”")
        if len(fact) >= 3 and (re.search(first_person, fact, re.I) or re.match(r"(?:that|this)\b", mr.group(0), re.I) or len(fact.split()) >= 3):
            add("remember", fact[:220], "Got it, I'll remember that.")
    fr = re.match(r"^(?:and )?(?:please )?(?:forget|delete|remove|erase|wipe|clear|drop)\b\s*(?:the |that |this |my |your )?(?:memory )?(?:note |notes )?(?:that |about |saying |of )?(.*)$", clean, re.I | re.S)
    if fr and not info and "user_name" not in seen and not _has(q, r"\b(?:chat|chats|conversation|image|images|picture|file|library|model|checkpoint|history|screen|title|titles)\b") and (_has(q, r"\b(?:memory|memories|notes?|remember(?:ed)?|know about me|you know)\b") or re.search(first_person, fr.group(1) or "", re.I) or _has(q, r"^forget\b")):
        what = re.sub(r"\s+", " ", fr.group(1) or "").strip(" .!?")
        everything = _has(q, r"\b(?:everything|all (?:of )?(?:it|that|your|the)|all notes|all memory|all memories|your memory|my memory|memory notes|what you know)\b") or what.lower() in ("", "all", "everything")
        if everything:
            if mems:
                add("forget", "all", f"Done, I forgot all {len(mems)} note{'s' if len(mems) != 1 else ''}.")
            else:
                answer = "I don't have any memory notes about you yet, so there's nothing to forget."
        else:
            ws = [w for w in re.findall(r"[a-z0-9']{3,}", what.lower()) if w not in ("that", "about", "the", "and", "for", "you", "know", "memory", "note", "notes", "i'm", "i've")]
            hit = [m for m in mems if ws and sum(w in m["text"].lower() for w in ws) >= max(1, (len(ws) + 1) // 2)]
            if hit:
                add("forget", ws[0] if len(hit) == 1 and len(ws) == 1 else " ".join(ws), f"Forgotten: {hit[0]['text'][:60]}.")
            else:
                answer = "I couldn't find a memory note like that. Open Settings, Personalize, Memory notes to see them all."
    if (_has(q, r"\b(?:what|which|anything)\b.*\b(?:remember|know|saved|noted|memori[sz]ed|have)\b.*\b(?:about me|of me|on me)\b|\b(?:show|list|read|see|tell)\b.*\b(?:memory notes?|memories|what you know about me|what you remember)\b|\bwhat(?:'s| is) in (?:your )?memory\b|\bwhat do you (?:know|remember) about me\b")
            and not seen):
        answer = ("Here is what I have noted about you:\n" + "\n".join(f"- {m['text']}" for m in mems[:12]) + "\nYou can edit them in Settings, Personalize, Memory notes. [settings:personal]") if mems else \
                 "I haven't saved anything about you yet. Tell me to \"remember that ...\" and I will."

    # ---------------------------------------------------------------- the library
    if not seen and not info or (not seen and _has(q, r"\b(?:open|show|take|go|browse)\b")):
        if _has(q, r"\b(?:add|write|create|make|start|new)\b.*\b(?:library )?note\b|\bnew (?:library )?note\b") and _has(q, r"\b(?:library|note)\b") and not info:
            add("new_note", "", "Opening a new library note.")
        else:
            m = re.search(r"\b(?:open|show(?: me)?|take me to|go to|browse|see|look at|bring up|pull up|let me see)\b\s+(?:me )?(?:the |my |all (?:of )?(?:the |my )?)?(.{2,40}?)\s+(?:shelf|file|notes|entries|kind|folder)\b", clean, re.I) \
                or re.search(r"\b(?:library|shelf)\b.*?\b(?:on|for|at|called|named)\s+(?:the |my )?([a-z][a-z _-]{1,30})$", clean, re.I)
            if m:
                from . import helper as _h
                sh = _h.resolve_shelf(m.group(1))
                if sh:
                    add("shelf", m.group(1).strip(), f"Opening the {sh[1]} shelf in the Library.")
            if not seen and _has(q, r"\b(?:poems|myths|stats|statistics|documents)\b") and _has(q, r"\b(?:open|show|browse|go to|take me)\b") and _has(q, r"\blibrary\b|\bshelf\b"):
                w = next(n for n in ("poems", "myths", "stats", "documents") if _has(q, r"\b" + n[:4]))
                add("shelf", w, f"Opening the {w.title()} shelf in the Library.")

    # ---------------------------------------------------------------- theme
    if _has(q, r"\bdark\b|\bnight\b|\blight\b|\bbright\b|\bwhite\b|\b(?:theme|appearance|mode)\b|\bsystem\b") and not _has(q, r"\b(?:motion|animation)"):
        if not _has(q, r"\blight(?:er)?\s+(?:weight|touch)\b") and not info:
            if _has(q, r"\bsystem\b|\bautomatic(?:ally)?\b|\bfollow (?:my|the) (?:computer|mac|system|os)\b") and _has(q, r"\b(?:theme|mode|appearance|dark|light)\b"):
                add("theme", "system", "The theme now follows your computer.")
            elif _has(q, r"\bdark\b|\bnight\b") and not _has(q, r"\bnot dark\b|\bno dark\b|\b(?:turn|switch|go) (?:off|out of) dark\b|\bdark (?:mode )?off\b"):
                add("theme", "dark", "Dark mode on. 🌙")
            elif _has(q, r"\blight\b|\bbright\b|\bwhite\b|\bdark (?:mode )?off\b|\b(?:turn|switch|go) off (?:the )?dark\b|\bno dark\b"):
                add("theme", "light", "Light mode on. ☀️")

    # ---------------------------------------------------------------- motion
    if _has(q, r"\bmotion\b|\banimations?\b|\banimat(?:e|ing|ed)\b|\btransitions?\b|\bdizzy\b|\bmotion[- ]sick|\bnausea|\bmoving\b|\bfading\b|\bsliding\b|\bchoppy\b|\bjittery\b|\bflicker"):
        if _has(q, r"\bsystem\b|\bfollow\b") and _has(q, r"\bmotion\b"):
            add("motion", "system", "Motion now follows your computer's setting.")
        elif _has(q, r"\bdizzy\b|\bsick\b|\bnausea|\btoo much\b|\btoo many\b|\btoo fast\b|\bdistract|\bannoying\b|\bchoppy\b|\bjittery\b|\bflicker|\breduce\b|\bless\b|\bminimal\b|\bcalm\b|\bsimple\b|\bfewer\b|\bstop\b|\bno\b|\boff\b|\bdisable|\bdon'?t|\bwithout\b|\bkill\b|\bturn off\b|\bhate\b|\bremove\b") and not _has(q, r"\bno (?:reduce|less)\b"):
            add("motion", "reduced", "Reduced motion is on, so nothing slides or fades.")
        elif _has(q, r"\bfull\b|\bmore\b|\benable\b|\bturn on\b|\bback\b|\brestore\b|\bnormal\b|\bdefault\b|\bfancy\b|\bon\b"):
            add("motion", "full", "Full motion is back.")

    # ---------------------------------------------------------------- font
    if _has(q, r"\bsans\b|\bsans[- ]?serif\b|\bhelvetica\b|\bmodern font\b|\bclean font\b"):
        add("font", "sans", "Switched to a sans-serif reading font.")
    elif _has(q, r"\bserif\b|\bbook font\b|\btimes\b|\btraditional font\b"):
        add("font", "serif", "Back to the serif reading font.")

    # ---------------------------------------------------------------- text size / zoom
    sizeish = _has(q, r"\b(?:text|font|letters?|writing|words|type|print|reading|readable|read)\b") or _has(q, r"\bsize\b")
    zoomish = _has(q, r"\b(?:zoom|whole app|everything|interface|ui|buttons|the app|screen|layout|scale)\b")
    pct, d = _pct(q), _dir(q)
    if (sizeish or zoomish) and not _has(q, r"\bimage size\b|\bpicture size\b|\bresolution\b|\bpixels?\b|\bpx\b|\bspeech\b|\bspeed\b|\bspeak"):
        tid = "zoom" if zoomish else "text_size"
        cur = float(st.get(tid, 1.0))
        lo, hi = (0.8, 1.5) if tid == "zoom" else (0.85, 1.45)
        label = "Zoom" if tid == "zoom" else "Text size"
        if pct is not None and not info:
            new = min(max(pct, lo), hi)
            add(tid, f"{new:.2f}", f"{label} set to {round(new * 100)}%." + ("" if abs(new - pct) < 1e-6 else f" (That's as far as it goes: {round(lo * 100)}% to {round(hi * 100)}%.)"))
        elif d and not info and not _has(q, r"\b(?:what|which)\b"):
            new = min(max(cur + d * _amount(q, 0.1), lo), hi)
            new = round(round(new / 0.05) * 0.05, 2)
            if abs(new - cur) < 1e-6:
                add(tid, f"{cur:.2f}", f"{label} is already at its {'largest' if d > 0 else 'smallest'}, {round(cur * 100)}%.")
            else:
                add(tid, f"{new:.2f}", f"{label} is now {round(new * 100)}%.")
        elif _has(q, r"\b(?:reset|default|normal|original)\b") and not info:
            add(tid, "1.00", f"{label} back to 100%.")

    # ---------------------------------------------------------------- toggles
    toggles = [
        ("auto_title", r"\b(?:auto(?:matic(?:ally)?)?[- ]?(?:chat )?(?:titles?|nam\w+)|(?:chat|conversation) (?:titles?|names?)|nam(?:e|ing) (?:my |the |each |every )?(?:chats?|conversations?)|titles?)\b",
         "Chats will name themselves.", "Chats will keep the first-message title."),
        ("smart_title", r"\bpolish(?:ed)?\b.*\btitles?\b|\btitles?\b.*\bpolish|\bqwen[- ]polished\b|\bsmart titles?\b", "Qwen will polish chat titles.", "Titles won't be polished by Qwen."),
        ("deep_think", r"\bdeep[- ]?(?:think\w*|dive)\b|\bthink(?:ing)? (?:deeply|harder|longer|more|first|before)\b|\bplan(?:ning)? (?:first|before)\b|\bdetailed answers\b|\blong answers\b|\bin[- ]depth\b",
         "Deep think is on: Ovid will plan before he answers.", "Deep think is off."),
        ("atlas", r"\btimeline\b|\bmaps?\b|\batlas\b|\bdates and places\b", "The timeline and map will show under answers that mention a date or place.", "No more timeline and map."),
        ("latin_click", r"\bclick(?:able|ing)?\b.*\blatin\b|\blatin\b.*\bclick|\blatin (?:words|lookup|dictionary|definitions?)\b|\bdictionary\b", "You can click Latin words for their meaning.", "Latin words are plain text now."),
        ("auto_speak", r"\bread(?:ing)? (?:the )?(?:answers?|replies|everything|it|them|to me)? ?(?:aloud|out loud|out)\b|\bread(?:ing)? (?:answers?|replies|to me|them to me)\b|\bout loud\b|\baloud\b|\bauto[- ]?speak\b|\btext[- ]to[- ]speech\b|\bspeak(?:ing)? (?:the |every )?(?:answers?|replies)\b|\btalk(?:ing)? (?:to me|back)\b|\btts\b|\bvoice (?:replies|answers)\b|\bnarrat\w+\b", "Answers will be read aloud.", "Answers won't be read aloud."),
        ("library", r"\blibrary\b|\bmy notes\b|\blook(?:ing)? things up\b|\blook ?ups?\b|\bsources?\b|\bciting\b|\bcitations?\b|\bretriev\w+\b", "Ovid will look things up in the library.", "Ovid will answer without the library."),
        ("library_look", r"\b(?:look|search|browse|read)(?:ing)? (?:through |in )?(?:the )?library first\b|\blook first\b|\blibrary (?:lookup|look-?up) step\b", "Ovid will look through the library subjects first.", "Ovid will just be handed the best notes."),
        ("explain_quotes", r"\bexplain(?:ing)? (?:the )?(?:quot\w+|passages?|poems?|lines)\b|\bsay(?:ing)? what (?:a |the )?(?:passage|quote|poem|lines?) (?:is about|means)\b|\bwhat (?:the )?(?:passage|quote)s? (?:is|are) about\b|\bquote explanations?\b", "Ovid will say what a quoted passage is about.", "Ovid will just paste the passage."),
        ("proofread", r"\bprofreader\b|\bproof-?read(?:ing|er)?\b|\bspell(?:ing)?[- ]?(?:check(?:er|ing)?|fix(?:es|ing)?|correct\w*)\b|\bfix(?:ing)? (?:my |the )?spelling\b|\bautocorrect\b", "Ovid will fix spelling mistakes as it writes.", "Ovid will leave spelling exactly as the model wrote it."),
        ("use_memory", r"\bmemory notes?\b|\bwhat you know about me\b|\bpersonal memory\b|\buse (?:my |the )?memor(?:y|ies)\b|\bremember(?:ing)? (?:things )?about me\b", "Ovid will use the memory notes about you.", "Ovid will ignore the memory notes (they stay saved)."),
        ("draw_me", r"\bdraw me\b|\bdraw(?:ing)? (?:when i|if i)\b|\bauto(?:matic(?:ally)?)? images?\b|\bpaint me\b", "'Draw me ...' will make pictures.", "'Draw me ...' will be treated as a normal message."),
    ]
    for tid, pat, on_msg, off_msg in toggles:
        if tid in seen or not _has(q, pat) or ({"new_note", "shelf", "remember", "forget"} & seen):
            continue
        if tid == "library" and _has(q, r"\b(?:open|go to|take me|show me) (?:the |my )?library\b|\blibrary tab\b|\bwhere (?:is|'s) the library\b"):
            continue
        if tid == "auto_title" and _has(q, r"\brename\b|\bwhat\b.*\btitle\b"):
            continue
        if tid == "auto_speak" and _has(q, r"\bspeed\b|\bfaster\b|\bslower\b"):
            continue
        if info and not _has(q, r"\b(?:turn|switch|enable|disable)\b"):
            continue
        v = _onoff(q)
        if v is None and not info and re.match(r"(?:make (?:\w+ )?)?(?:read|speak|talk|show|add|use|think|plan|draw|click|name|title)\b", q):
            v = True                                              # a bare imperative: "read answers out loud"
        if v is None:
            continue
        cur = st.get(tid)
        if cur is not None and bool(cur) == v:
            add(tid, "on" if v else "off", f"That's already {'on' if v else 'off'}. 👍")
        else:
            add(tid, "on" if v else "off", on_msg if v else off_msg)

    # ---------------------------------------------------------------- sliders
    if not info or _has(q, r"\b(?:make|set|turn|change)\b"):
        if _has(q, r"\btemperature\b|\bcreativ\w*\b|\brandom(?:ness)?\b|\bwild(?:er)?\b|\badventurous\b|\bimaginative\b|\bfocus(?:ed)?\b|\bcareful\b|\baccura\w+\b|\bprecise\b|\bpredictable\b|\bsafer\b|\bconsistent\b|\bboring\b"):
            cur = float(st.get("temperature", 0.7)); n = _num(q)
            up = _has(q, r"\bmore (?:creative|random|wild|adventurous|imaginative)\b|\b(?:wilder|crazier|higher|creative|imaginative|adventurous)\b|\bless (?:boring|predictable|careful|focused)\b|\bmore creativity\b")
            down = _has(q, r"\bless (?:creative|random|wild|adventurous|imaginative)\b|\bmore (?:accurate|careful|focused|precise|predictable|consistent|serious)\b|\b(?:lower|calmer|safer|accurate|careful|focused|precise|predictable|consistent)\b|\bless creativity\b")
            if n is not None and _has(q, r"\btemperature\b|\bto\b|\bat\b"):
                new = min(max(n, 0), 1.5); add("temperature", f"{new:g}", f"Temperature set to {new:g}.")
            elif up != down:
                new = round(min(max(cur + (0.2 if up else -0.2) * (2 if _has(q, r"\ba lot\b|\bmuch\b|\bway\b") else 1), 0), 1.5), 2)
                add("temperature", f"{new:g}", f"Temperature is now {new:g}: " + ("more adventurous." if up else "more careful and predictable."))
        if _has(q, r"\b(?:answers?|repl(?:y|ies)|responses?|replies)\b.*\b(?:longer|shorter|long|short|brief|concise|detailed|length)\b|\b(?:longer|shorter|briefer|more detailed|more concise|less wordy|wordier)\b.*\b(?:answers?|repl(?:y|ies)|responses?)\b|\banswer length\b|\b(?:max(?:imum)?|answer|reply) length\b|\btoo (?:wordy|long|short|brief)\b|\bcut (?:it|them) short\b|\bbe (?:brief|concise)\b|\bmore words\b|\bfewer words\b|\bramble|\bwordy\b") and "max_len" not in seen:
            cur = int(st.get("max_len", 220)); n = _num(q); d2 = _dir(q) or (-1 if _has(q, r"\bbrief|concise|wordy|ramble|short") else 1 if _has(q, r"\bdetail|long") else 0)
            if _has(q, r"\bbrief|\bconcise|\bwordy\b|\bramble|\bshort\b|\bfewer\b|\bless wordy\b|\bcut\b"):
                d2 = -1
            if n is not None and n >= 40 and _has(q, r"\btokens?\b|\bto\b|\bat\b"):
                new = int(min(max(round(n / 10) * 10, 40), 500)); add("max_len", str(new), f"Answers can now be up to {new} tokens.")
            elif d2:
                new = int(min(max(round((cur + d2 * 60 * (2 if _has(q, r"\ba lot\b|\bmuch\b") else 1)) / 10) * 10, 40), 500))
                add("max_len", str(new), f"Answers can now be up to {new} tokens." if new != cur else f"That's already the {'longest' if d2 > 0 else 'shortest'} I can set ({cur} tokens).")
        if _has(q, r"\bmemory\b|\bremember(?:ing)?\b|\bforget(?:ting)?\b|\bearlier (?:messages|exchanges)\b|\bcontext\b|\bconversation history\b") and not _has(q, r"\bmy name\b|\bforget my\b|\bmemory notes?\b|\babout me\b") and not ({"remember", "forget"} & seen) and "memory" not in seen:
            cur = int(st.get("memory", 6)); n = _num(q); d2 = _dir(q) or (-1 if _has(q, r"\bforget\b") else 1 if _has(q, r"\bremember\b") else 0)
            if n is not None and _has(q, r"\bto\b|\bat\b|\bexchanges?\b|\bmessages?\b|\bturns?\b"):
                new = int(min(max(n, 0), 12)); add("memory", str(new), f"Ovid will remember the last {new} exchanges." if new else "Ovid won't remember earlier exchanges.")
            elif d2:
                new = int(min(max(cur + d2 * 2, 0), 12)); add("memory", str(new), f"Ovid will remember the last {new} exchanges." if new != cur else f"Memory is already at its {'maximum' if d2 > 0 else 'minimum'}.")
        if _has(q, r"\b(?:thinking|think|deep think)\b.*\brounds?\b|\brounds? of thinking\b|\bthinking rounds\b|\bmore rounds\b|\bfewer rounds\b|\bthink (?:more|longer|less)\b.*\brounds\b") and "deep_rounds" not in seen:
            cur = int(st.get("deep_rounds", 4)); n = _num(q); d2 = _dir(q)
            if n is not None and 1 <= n <= 8:
                new = int(min(max(n, 1), 6)); add("deep_rounds", str(new), f"Ovid will think for up to {new} rounds.")
            elif d2:
                new = int(min(max(cur + d2, 1), 6)); add("deep_rounds", str(new), f"Ovid will think for up to {new} rounds." if new != cur else f"Already at the {'maximum' if d2 > 0 else 'minimum'} of {cur} rounds.")
        if _has(q, r"\b(?:speech|speaking|talking|reading|voice|speak|talk)\b.*\b(?:speed|rate|faster|slower|fast|slow|quick)\b|\b(?:speed|rate)\b.*\b(?:speech|voice)\b|\b(?:speak|talk|read)\w* (?:faster|slower)\b") and "speech_speed" not in seen:
            cur = int(st.get("rate", 175)); n = _num(q); d2 = _dir(q)
            if n is not None and n >= 90:
                new = int(min(max(round(n / 5) * 5, 90), 300)); add("speech_speed", str(new), f"Speech speed set to {new} words per minute.")
            elif d2:
                new = int(min(max(cur + d2 * 25, 90), 300)); add("speech_speed", str(new), f"Speech speed is now {new} words per minute.")
        for tid, pat, lo_, hi_ in (("top_k", r"\btop[- ]?k\b", 1, 200), ("top_p", r"\btop[- ]?p\b|\bnucleus\b", 0.1, 1), ("repetition", r"\brepetition\b|\brepeat(?:ing|s)?\b|\bloops?\b|\brepeat(?:ed)? words\b", 1, 1.6)):
            if _has(q, pat) and tid not in seen:
                cur = float(st.get(tid, 1)); n = _num(q); d2 = _dir(q)
                if tid == "repetition" and n is None and not d2 and _has(q, r"\bstop\b|\bavoid\b|\bless\b|\bfewer\b|\bno\b"):
                    d2 = 1
                if n is not None and lo_ <= n <= hi_ * (1 if tid != "top_k" else 1):
                    add(tid, f"{n:g}", f"{tid.replace('_', '-').title()} set to {n:g}.")
                elif d2:
                    step = {"top_k": 10, "top_p": 0.05, "repetition": 0.05}[tid]
                    new = min(max(cur + d2 * step, lo_), hi_); new = int(new) if tid == "top_k" else round(new, 2)
                    add(tid, f"{new:g}", f"{tid.replace('_', '-').title()} is now {new:g}.")

    # ---------------------------------------------------------------- images, engines, devices
    if not info or _has(q, r"\b(?:use|switch|change|set|make)\b"):
        for sid, words in (("watercolor", r"water ?colou?rs?"), ("oil", r"\boil(?: paint\w*)?\b"), ("sketch", r"\bsketch\w*\b|\bink\b|\bpen\b"), ("marble", r"\bmarble\b|\brelief\b"), ("photo", r"\bphoto\w*\b|\brealistic\b"), ("fresco", r"\bfresco\w*\b|\broman style\b|\bpompeii\b")):
            if _has(q, words) and _has(q, r"\b(?:image|images|picture|pictures|style|art|draw|drawing|drawings|paint|painting|illustration)s?\b|\bstyle\b"):
                add("image_style", sid, f"Image style: {sid}."); break
        else:
            if _has(q, r"\b(?:no|without|remove|stop|turn off) (?:image )?style\b|\bplain images\b"):
                add("image_style", "none", "Images won't get a style.")
        if _has(q, r"\bimage size\b|\bpicture size\b|\bresolution\b|\bpixels?\b|\bpx\b|\b(?:bigger|larger|smaller|higher|lower) (?:images?|pictures?)\b|\b(?:images?|pictures?) (?:bigger|larger|smaller)\b") and "image_size" not in seen:
            n = _num(q)
            if n and n in (256, 384, 512, 768, 1024):
                add("image_size", str(int(n)), f"Images will be {int(n)} px.")
            elif _dir(q):
                sizes = [256, 384, 512, 768, 1024]; cur = int(st.get("img_size", 512)); i = min(max(sizes.index(cur) if cur in sizes else 2, 0), 4)
                j = min(max(i + _dir(q), 0), 4); add("image_size", str(sizes[j]), f"Images will be {sizes[j]} px." if j != i else f"Already at the {'largest' if _dir(q) > 0 else 'smallest'} size.")
        if _has(q, r"\bmlx\b|\bpytorch\b|\btorch\b|\bqwen engine\b|\bengine\b") and not info:
            eng = "mlx" if _has(q, r"\bmlx\b") else "torch" if _has(q, r"\bpytorch\b|\btorch\b") else "auto" if _has(q, r"\bauto\b") else None
            if eng:
                add("qwen_engine", eng, f"Qwen will use {'MLX' if eng == 'mlx' else 'PyTorch' if eng == 'torch' else 'whichever is available'} (applies next time it loads).")
        if _has(q, r"\bdevice\b|\bgpu\b|\bcuda\b|\bmps\b|\bnvidia\b|\bcpu\b|\bapple gpu\b|\bmetal\b") and not info and "image_size" not in seen:
            dv = "cpu" if _has(q, r"\bcpu\b") else "cuda" if _has(q, r"\bcuda\b|\bnvidia\b") else "mps" if _has(q, r"\bmps\b|\bapple gpu\b|\bmetal\b|\bgpu\b") else "auto" if _has(q, r"\bauto") else None
            if dv:
                add("device", dv, f"Device: {dv} (applies the next time a model loads).")

    # ---------------------------------------------------------------- free text settings
    m = re.search(r"\b(?:custom|my) instructions?\b\s*(?:to be|to|as|are|:|=)\s*(.+)$|\b(?:from now on|always)[, ]+(.{6,})$", _clean(raw), re.I | re.S)
    if m and not info and "user_name" not in seen:
        val = (m.group(1) or m.group(2)).strip().strip("\"“”")
        add("instructions", val, "Saved as your custom instructions. 📝")
    m = re.search(r"\b(?:avoid|no|without|never (?:draw|include|show))\s+(.{3,60}?)\s+(?:in|from)\s+(?:my |the )?(?:images?|pictures?|drawings?)\b", raw, re.I)
    if m and not info:
        add("image_avoid", m.group(1).strip(" ."), f"Images will avoid: {m.group(1).strip(' .')}.")
    m = re.search(r"\b(?:extra|my own|custom) (?:image )?style(?: words)?\s*(?:to|as|:|=)\s*(.+)$", raw, re.I)
    if m and not info:
        add("image_extra", m.group(1).strip(), "Extra image style saved.")

    # ---------------------------------------------------------------- places to go
    if not out:
        verb = _has(q, r"\b(?:open|go|take|show|switch|bring|jump|navigate|where|launch|get me|let me see|see|visit)\b")
        tabs = (("personal", r"\bpersonali[sz]e\b|\bpersonal\b|\bprofile\b"), ("voice", r"\bvoice\b|\bspeech settings\b|\bdictation\b|\bmic(?:rophone)? settings\b|\baudio\b"),
                ("images", r"\bimages? settings\b|\bimage options\b|\bpicture settings\b"), ("data", r"\bdata\b|\bstorage\b|\bexport\b|\bbackup\b|\bdelete (?:all|everything)\b|\bprivacy\b"),
                ("helper", r"\bhelper\b|\bhelp bot\b"), ("chat", r"\bchat settings\b|\bsampling\b|\bgeneration settings\b"), ("general", r"\bgeneral\b|\bappearance\b|\bgeneral settings\b"))
        if _has(q, r"\bsettings?\b|\bpreferences\b|\boptions\b") and (verb or not info):
            tab = next((t for t, p in tabs if _has(q, p)), "general")
            add("settings", tab, "Opening Settings." if tab == "general" and not _has(q, r"\bgeneral\b") else f"Opening the {'Personalize' if tab == 'personal' else tab.title()} settings.")
        elif verb or _has(q, r"\btab\b"):
            for words, view, label in ((r"\b(?:gallery|my images|my pictures|images? tab|pictures?|my art|my drawings)\b", "images", "your images"), (r"\b(?:train|training|fine[- ]?tun\w+)\b", "train", "the Train tab"),
                                       (r"\blibrary\b|\bmy documents\b|\bmy notes\b|\bpdfs?\b", "library", "the Library"), (r"\bback to (?:the )?chat\b|\bgo to chat\b|\bchat tab\b|\bmain screen\b|\bhome\b", "chat", "the chat")):
                if _has(q, words):
                    add("view", view, f"Taking you to {label}."); break
    if not any(t == "view" for t, *_ in out) and _has(q, r"\bnew chat\b|\bstart (?:a )?(?:new|fresh|clean) (?:chat|conversation)\b|\bfresh (?:chat|start|page)\b|\bnew conversation\b|\bclear (?:the )?(?:chat|screen)\b"):
        add("new_chat", "", "Fresh page. ✨")
    if _has(q, r"\bshortcuts?\b|\bhotkeys?\b|\bkeyboard (?:commands?|keys?)\b|\bkey ?bindings?\b") and (not info or _has(q, r"\bshow\b")):
        add("shortcuts", "", "Here are the keyboard shortcuts.")
    if _has(q, r"\bscan(?:sion)?\b|\bmeter\b|\bhexameter\b|\bpentameter\b|\bsyllables?\b|\bscansion lab\b") and _has(q, r"\b(?:open|show|start|launch|lab|tool|let me|use|run)\b") and not info:
        add("scan", "", "Opening the scansion lab.")
    if _has(q, r"\b(?:hide|close|collapse|show|open|expand)\b.*\bsidebar\b|\bsidebar\b.*\b(?:hide|close|collapse|show|open|expand)\b|\bchat list\b.*\b(?:hide|show)\b") and not info:
        hide = _has(q, r"\bhide\b|\bclose\b|\bcollapse\b")
        add("sidebar", "hide" if hide else "show", "Sidebar hidden." if hide else "Sidebar shown.")
    return {"changes": out, "info": info, "answer": answer}
