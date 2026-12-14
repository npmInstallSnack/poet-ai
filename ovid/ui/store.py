"""Everything the app remembers between runs lives in data/app/ (gitignored): chats, settings, training runs."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

from ..paths import DATA

APP = DATA / "app"
CHATS = APP / "chats"
RUNS = APP / "runs"
for _d in (APP, CHATS, RUNS):
    _d.mkdir(parents=True, exist_ok=True)

DEFAULTS = {
    "theme": "system",          # system | light | dark
    "model": "",                # checkpoint file name, e.g. medium_sft.pt
    "temperature": 0.7, "top_k": 40, "top_p": 0.95, "repetition": 1.1,
    "max_len": 220, "memory": 6, "library": True, "library_k": 3,      # library_k: how many notes a Qwen model is shown (best first)
    "deep_think": False, "deep_rounds": 4, "deep_base": True,                  # deep think: private multi-round planning, then a long answer
    "auto_speak": False, "voice": "", "rate": 175,
    "device": "auto", "sidebar": True,
    # images (optional): see ovid/ui/images.py
    "img_backend": "local", "img_model": "stabilityai/sd-turbo", "img_url": "", "img_key": "",
    "img_steps": 0, "img_guidance": -1.0, "img_size": 512, "img_negative": "",
    "img_auto": True,       # "draw me ..." in the chat box makes an image (/image always does)
    "img_preset": "fresco", "img_custom": "",         # picture style: a preset plus your own words on top
    # personal
    "user_name": "", "custom_chat": "",               # what Ovid calls you; extra instructions layered on the built-in ones
    "auto_title": True, "smart_title": True,          # name chats from their content (smart = let Qwen polish it)
    "model_names": {},                                # your own display names for models: {file: name}
    # look and feel
    "text_size": 1.0, "reading_font": "serif", "motion": "system",   # motion: system | full | reduced
    "zoom": 1.0,                                      # the whole interface, 0.8 to 1.5
    "atlas": True,                                    # show the timeline and map under answers that mention a date or place
    "latin_click": True,                              # click a Latin word for its dictionary entry
    "helper_trained": True,                           # use the trained helper (python -m ovid helper train) when one exists
    "library_look": True,                             # Qwen: see a list of relevant library subjects and choose what to read before answering
    "explain_quotes": True,                           # Qwen: under a pasted poem passage, add a plain-English line on what it is about (ovid/explain.py)
    "proofread": True,                                # Qwen: fix misspellings in the words as they stream in (ovid/profreader.py)
    "use_memory": True,                               # let Ovid read the memory notes (what you and the helper saved about you)
    "qwen_engine": "auto",                            # auto | torch | mlx
    "stt_model": "base",                              # tiny | base | small (offline speech-to-text, if you use the mic fallback)
}


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)      # someone may have deleted the folder while the app was open
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")
    os.replace(tmp, path)                       # atomic: a crash never leaves half a chat behind


class Store:
    def __init__(self, root: Path | None = None):
        self.root = root or APP
        self.chats = self.root / "chats"
        self.runs = self.root / "runs"
        for d in (self.root, self.chats, self.runs):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # memory notes: short facts about the user, written by the user or by the helper bot -------------------------
    MEMORY_MAX, MEMORY_LEN = 40, 220

    def memories(self) -> list[dict]:
        f = self.root / "memory.json"
        try:
            data = json.loads(f.read_text(encoding="utf8")) if f.exists() else []
        except json.JSONDecodeError:
            data = []
        return [m for m in data if isinstance(m, dict) and m.get("text")]

    def add_memory(self, text: str, source: str = "you") -> dict:
        text = re.sub(r"\s+", " ", str(text or "")).strip().strip("\"“”")[:self.MEMORY_LEN].strip()
        if len(text) < 3:
            return {"ok": False, "error": "There is nothing to remember in that."}
        with self._lock:
            mem = self.memories()
            for m in mem:
                if m["text"].lower().rstrip(".") == text.lower().rstrip("."):
                    return {"ok": True, "memory": m, "duplicate": True, "count": len(mem)}
            if len(mem) >= self.MEMORY_MAX:
                return {"ok": False, "error": f"Memory is full ({self.MEMORY_MAX} notes). Forget one first."}
            m = {"id": uuid.uuid4().hex[:8], "text": text, "source": source if source in ("you", "helper") else "you", "ts": time.time()}
            mem.append(m)
            _write(self.root / "memory.json", mem)
        return {"ok": True, "memory": m, "count": len(mem)}

    def forget_memory(self, what: str) -> dict:
        """`what` is a note id, "all", or words from the note.  -> the notes removed."""
        what = str(what or "").strip()
        with self._lock:
            mem = self.memories()
            if what.lower() in ("all", "everything", "*"):
                gone = mem
            else:
                words = [w for w in re.findall(r"[a-z0-9']{3,}", what.lower()) if w not in ("the", "that", "about", "and", "for", "you", "know", "memory", "note", "notes")]
                gone = [m for m in mem if m["id"] == what] or ([m for m in mem if words and all(w in m["text"].lower() for w in words)]
                                                              or [m for m in mem if words and sum(w in m["text"].lower() for w in words) >= max(1, (len(words) + 1) // 2)][:1])
            if gone:
                ids = {m["id"] for m in gone}
                _write(self.root / "memory.json", [m for m in mem if m["id"] not in ids])
        return {"ok": bool(gone), "removed": gone}

    # settings --------------------------------------------------------------------------
    def settings(self) -> dict:
        f = self.root / "settings.json"
        s = dict(DEFAULTS)
        if f.exists():
            try:
                s.update(json.loads(f.read_text(encoding="utf8")))
            except json.JSONDecodeError:
                pass
        return s

    def set_settings(self, patch: dict) -> dict:
        with self._lock:
            s = self.settings()
            for k, v in patch.items():
                if k in DEFAULTS:
                    s[k] = type(DEFAULTS[k])(v) if not isinstance(DEFAULTS[k], bool) else bool(v)
            _write(self.root / "settings.json", s)
            return s

    # chats -----------------------------------------------------------------------------
    def new_chat(self, model: str = "") -> dict:
        now = time.time()
        chat = {"id": uuid.uuid4().hex[:12], "title": "New chat", "created": now, "updated": now,
                "model": model, "messages": []}
        self.save_chat(chat)
        return chat

    def save_chat(self, chat: dict, touch: bool = True) -> None:
        if touch:                                    # touch=False: renaming or pinning must not reorder the sidebar
            chat["updated"] = time.time()
        with self._lock:
            _write(self.chats / f"{chat['id']}.json", chat)

    def get_chat(self, cid: str) -> dict | None:
        f = self.chats / f"{Path(cid).name}.json"
        if not f.exists():
            return None
        try:
            return json.loads(f.read_text(encoding="utf8"))
        except json.JSONDecodeError:
            return None

    def list_chats(self) -> list[dict]:
        out = []
        for f in self.chats.glob("*.json"):
            try:
                c = json.loads(f.read_text(encoding="utf8"))
            except json.JSONDecodeError:
                continue
            last = next((m["text"] for m in reversed(c.get("messages", [])) if m.get("text")), "")
            out.append({"id": c["id"], "title": c.get("title", "New chat"), "updated": c.get("updated", 0),
                        "created": c.get("created", 0), "preview": last[:90], "n": len(c.get("messages", [])),
                        "model": c.get("model", ""), "pinned": bool(c.get("pinned")),
                        "images": sum(len(m.get("images", [])) for m in c.get("messages", []))})
        return sorted(out, key=lambda c: -c["updated"])

    def delete_chat(self, cid: str) -> bool:
        f = self.chats / f"{Path(cid).name}.json"
        if f.exists():
            f.unlink()
            return True
        return False

    # training runs ---------------------------------------------------------------------
    def save_run(self, run: dict) -> None:
        with self._lock:
            _write(self.runs / f"{run['id']}.json", run)

    def get_run(self, rid: str) -> dict | None:
        f = self.runs / f"{Path(rid).name}.json"
        return json.loads(f.read_text(encoding="utf8")) if f.exists() else None

    def list_runs(self) -> list[dict]:
        out = []
        for f in self.runs.glob("*.json"):
            try:
                r = json.loads(f.read_text(encoding="utf8"))
            except json.JSONDecodeError:
                continue
            out.append({k: r.get(k) for k in ("id", "title", "kind", "status", "started", "ended", "preset",
                                              "final", "cmd")})
        return sorted(out, key=lambda r: -(r.get("started") or 0))

    def delete_run(self, rid: str) -> None:
        f = self.runs / f"{Path(rid).name}.json"
        if f.exists():
            f.unlink()
