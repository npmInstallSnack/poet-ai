"""The app's brain: everything the page can ask for.  Pure Python, no GUI toolkit, so it is easy to test.

Every public method of `Api` is callable from the page (`await api.send(...)`).  Names starting with `_` are private
and are never exposed.  The page learns about progress by polling `poll()` (generation) and `train_poll()` (training).
"""
from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

from .. import ask, atlas as _atlas, latin as _latin, scansion as _scan
from .. import qwen as Q
from .. import tokenizer as T
from ..model import GPT, GPTConfig, PRESETS
from ..paths import CKPT, PROCESSED, RAW, ROOT
from ..train import load_ckpt, pick_device
from .. import deepthink
from . import docs, helper, images, jobs, stt, titles
from .store import Store
from .tts import Speaker, clean_for_speech

DEMO = bool(os.environ.get("OVID_UI_DEMO"))
MASK = "••••••••"                                     # what the page sees instead of an API key
_NAME = re.compile(r"^(?P<preset>[a-z0-9]+)_(?P<stage>sft|pretrain)(?P<prev>_prev)?\.pt$")


class _Cancel(Exception):
    pass


class _Done(Exception):                      # leave the generation block early, nothing went wrong
    pass


def _params_m(cfg: dict) -> float:
    try:
        with torch.device("meta"):
            return GPT(GPTConfig(**cfg)).num_params() / 1e6
    except Exception:
        return 0.0


class Engine:
    """Loads checkpoints and generates text.  One generation at a time."""

    def __init__(self, store: Store):
        self.store = store
        self.model = self.tok = None
        self.name = ""
        self.stage = ""
        self.device = None
        self.lib = None
        self.lib_error = ""
        self._meta: dict[str, tuple[float, dict]] = {}
        self.gen: dict | None = None
        self._gid = 0
        self._cancel = False
        self._busy = threading.Lock()
        self._lib_lock = threading.Lock()
        self._checker = None
        self._checker_for = None

    # models ----------------------------------------------------------------------------
    def models(self) -> list[dict]:
        out = []
        for f in sorted(CKPT.glob("*.pt")):
            if f.name.endswith(".last.pt"):
                continue
            m = _NAME.match(f.name)
            mt = f.stat().st_mtime
            if f.name not in self._meta or self._meta[f.name][0] != mt:
                try:
                    try:
                        ck = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
                    except Exception:
                        ck = torch.load(f, map_location="cpu", weights_only=False)
                    info = {"config": ck.get("config", {}), "step": ck.get("step"), "val": ck.get("best_val"),
                            "stage": ck.get("stage")}
                    del ck
                except Exception as e:                     # a half-written or foreign file: show it, greyed out
                    info = {"error": str(e)[:120]}
                self._meta[f.name] = (mt, info)
            info = self._meta[f.name][1]
            stage = info.get("stage") or (m.group("stage") if m else "")
            kind = {"sft": "Chat model", "pretrain": "Base model (raw verse)"}.get(stage, "Checkpoint")
            if m and m.group("prev"):
                kind = "Previous chat model"
            cfg = info.get("config") or {}
            out.append({"file": f.name, "preset": m.group("preset") if m else f.stem, "stage": stage, "kind": kind,
                        "params_m": round(_params_m(cfg), 1) if cfg else 0, "context": cfg.get("block_size"),
                        "step": info.get("step"), "val": info.get("val"), "error": info.get("error"),
                        "size_mb": round(f.stat().st_size / 1e6, 1), "modified": mt, "loaded": f.name == self.name})
        for d in Q.adapters():
            if d.name.endswith(".training"):                      # still being written by a running job
                continue
            meta = Q.read_meta(d)
            if meta.get("task") == "helper":                      # the help bot's own model is not a chat model
                continue
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6
            out.append({"file": d.name, "label": d.name, "preset": Q.slug(meta.get("base", d.name)), "stage": "qwen",
                        "kind": "Previous Qwen fine-tune" if d.name.endswith("_prev") else "Qwen fine-tune",
                        "params_m": meta.get("params_total_m", 0), "context": None, "step": meta.get("steps"),
                        "val": meta.get("val"), "error": None, "size_mb": round(size, 1), "modified": d.stat().st_mtime,
                        "loaded": d.name == self.name, "base": meta.get("base"), "base_ready": Q.is_cached(meta.get("base", ""))})
        for bid, label, billions, _, _ in Q.BASES:
            if Q.is_cached(bid):
                out.append({"file": "base:" + bid, "label": label + " (prompted, not fine-tuned)", "preset": Q.slug(bid),
                            "stage": "qwen", "kind": "Qwen, prompted only", "params_m": billions * 1000, "context": None,
                            "step": None, "val": None, "error": None, "size_mb": 0, "modified": 0,
                            "loaded": "base:" + bid == self.name, "base": bid, "base_ready": True})
        names = self.store.settings().get("model_names") or {}
        for m in out:
            m["alias"] = names.get(m["file"], "")
        order = {"sft": 0, "qwen": 1, "pretrain": 2}
        return sorted(out, key=lambda m: (order.get(m["stage"], 3), m["file"]))

    def _load_qwen(self, name: str, device: str) -> dict:
        ok, why = Q.available()
        if not ok:
            return {"error": why}
        spec = name[5:] if name.startswith("base:") else Path(name).name
        base = spec if name.startswith("base:") else Q.read_meta(CKPT / spec).get("base", "")
        if not Q.is_cached(base):
            return {"error": f"The base model {base or '?'} is not downloaded. Train tab, Qwen, Download."}
        if not self._busy.acquire(blocking=False):
            return {"error": "Ovid is still answering; stop him first."}
        try:
            self.model = self.tok = None                              # free the old model before loading a big one
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            dev = pick_device(device)
            want = self.store.settings().get("qwen_engine", "auto")
            note, engine = "", "torch"
            if want in ("auto", "mlx"):
                from .. import qwen_mlx
                ok, why = qwen_mlx.available()
                if ok:
                    try:
                        self.model = qwen_mlx.QwenMLX(spec, dev)
                        engine, dev = "mlx", "mlx"
                    except Exception as e:                       # fall back to PyTorch rather than failing to load
                        self.model = None
                        note = f"MLX could not load it ({type(e).__name__}: {str(e)[:80]}); using PyTorch."
                elif want == "mlx":
                    note = why + " Using PyTorch."
            if self.model is None:
                self.model = Q.QwenChat(spec, dev)
            self.name, self.stage, self.device = name if name.startswith("base:") else spec, "qwen", dev
            return {"ok": True, "name": self.name, "stage": "qwen", "device": str(dev), "engine": engine, "note": note,
                    "params_m": round(self.model.num_params_m(), 1)}
        except Exception as e:
            return {"error": f"could not load {name}: {e}"}
        finally:
            self._busy.release()

    def load(self, name: str, device: str = "auto") -> dict:
        if name.startswith("base:") or (CKPT / Path(name).name).is_dir():
            return self._load_qwen(name, device)
        path = CKPT / Path(name).name
        if not path.exists():
            return {"error": f"{name} does not exist"}
        if not (PROCESSED / "tokenizer.json").exists():
            return {"error": "The tokenizer is missing. Open the Train tab and run Download, then Prepare."}
        if not self._busy.acquire(blocking=False):
            return {"error": "Ovid is still answering; stop him first."}
        try:
            dev = pick_device(device)
            self.model, ck = load_ckpt(path, dev)
            self.model.eval()
            self.tok = T.load_tokenizer(PROCESSED / "tokenizer.json")
            self.name, self.stage, self.device = path.name, ck.get("stage", ""), dev
            return {"ok": True, "name": self.name, "stage": self.stage, "device": str(dev),
                    "params_m": round(self.model.num_params() / 1e6, 1)}
        except Exception as e:
            return {"error": f"could not load {name}: {e}"}
        finally:
            self._busy.release()

    # library ---------------------------------------------------------------------------
    def library(self):
        with self._lib_lock:
            if self.lib is None:
                from .. import library
                try:
                    self.lib = library.load()
                    self.lib_error = ""
                except Exception as e:                      # no raw data yet: chat still works without a library
                    self.lib_error = str(e)
                    self.lib = None
            return self.lib

    def checker(self):
        """Looks up the Latin an answer quotes in the real poems (None when there is no library yet)."""
        lib = self.library()
        if lib is None:
            return None
        if self._checker is None or self._checker_for is not lib:
            from ..verify import QuoteChecker
            self._checker, self._checker_for = QuoteChecker(lib), lib
        return self._checker

    def _check(self, gen: dict) -> None:
        try:
            ck = self.checker()
            gen["checks"] = ck.check(gen["text"]) if ck and not gen["error"] else []
        except Exception:                                      # never let the safety net break a chat
            gen["checks"] = []
        try:
            from .. import grounding
            note = (gen.get("note") or {}).get("text")
            if note and gen.get("_ctx"):                           # what the explainer was told about the work (not a source, but not an invention)
                note = f"{note}\n{gen['_ctx']}"
            gen["facts"] = grounding.unsupported(gen["text"], note, gen.get("_q", ""), gen.get("_history", ())) if note and not gen["error"] else []
            if note and not gen["error"]:                          # quotations that are not in the notes, or are credited to the wrong person
                from .. import quotes
                gen["facts"] += quotes.describe(quotes.audit(gen["text"], note, gen.get("_q", ""), gen.get("_history", ())))
            if not gen["error"] and not gen.get("removed"):        # "Orpheus in Metamorphoses 15": a book that does not fit the story
                from .. import refcheck
                gen["facts"] += refcheck.describe(refcheck.audit(gen["text"]))
        except Exception:
            gen["facts"] = []

    def reset_library(self) -> None:
        with self._lib_lock:
            self.lib = None

    # generation ------------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return bool(self.gen and not self.gen["done"])

    def stop(self) -> None:
        self._cancel = True

    def start(self, chat_id: str, index: int, history: list, line: str, s: dict) -> dict:
        if self.model is None:
            return {"error": "No model is loaded. Pick one from the model menu (or train one in the Train tab)."}
        if self.busy:
            return {"error": "Ovid is still answering."}
        self._gid += 1
        self._cancel = False
        self.gen = {"gid": self._gid, "chat": chat_id, "i": index, "text": "", "done": False, "error": None,
                    "note": None, "stats": None, "stopped": False, "checks": [], "facts": [], "look": None, "_q": line, "_history": history}
        threading.Thread(target=self._work, args=(self.gen, history, line, s), daemon=True).start()
        return {"ok": True, "gid": self._gid}

    def _work(self, gen: dict, history: list, line: str, s: dict) -> None:
        t0 = time.time()
        ids: list[int] = []
        try:
            with self._busy:
                model, tok = self.model, self.tok
                raw = self.stage not in ("sft", "qwen")
                hit = None
                lib = self.library() if (s["library"] and not raw) else None
                if self.stage == "qwen":
                    prompt = ""
                    k = max(1, min(int(s.get("library_k", 3)), 5))
                    hits = []
                    if lib is not None and s.get("library_look", True) and hasattr(model, "complete"):
                        from .. import lookup
                        hits, gen["look"] = lookup.choose(model, lib, history, line, s, lambda: self._cancel, k)
                    elif lib is not None:
                        hits = lib.retrieve_many(ask.retrieval_query(history, line), k=k)
                    hit = hits[0] if hits else None
                elif raw:
                    prompt = line.replace("\\n", "\n")
                else:
                    prompt, hit = ask.make_prompt(history, line, lib, tok, model.cfg.block_size, s["max_len"],
                                                  s["memory"])
                if hit:
                    from ..library import join_notes
                    gen["note"] = {"head": hit.entry.head, "kind": hit.entry.kind, "source": hit.entry.source,
                                   "score": round(hit.score, 1), "coverage": round(hit.coverage, 2),
                                   "matched": hit.matched, "body": hit.entry.note(),
                                   "text": join_notes(hits) if self.stage == "qwen" else hit.entry.note(),
                                   "also": [{"head": h.entry.head, "kind": h.entry.kind, "source": h.entry.source, "body": h.entry.note()} for h in (hits[1:] if self.stage == "qwen" else [])]}
                grounded = bool(hit)
                proof = None
                if self.stage == "qwen" and s.get("proofread", True):          # fixes misspellings in the words as they stream in
                    try:
                        from .. import profreader
                        proof = profreader.for_library(lib, line, gen["note"]["text"] if hit else "", *[f"{q} {a}" for q, a, *_ in history[-6:]])
                        gen["_proof"] = proof
                    except Exception:
                        proof = None
                if self.stage == "qwen" and s.get("deep_think") and hasattr(model, "complete"):
                    note_text = gen["note"]["text"] if hit else None
                    if hit and lib is not None:                  # a long answer needs material: also fetch related entries (other sources, same names)
                        from ..library import join_notes
                        rel = lib.related(hits, n=4, question=line)
                        keep, used = [], len(note_text)
                        for r in rel:
                            n_txt = r.entry.note()
                            if used + len(n_txt) > 5200:
                                continue
                            keep.append(r); used += len(n_txt)
                        if keep:
                            note_text = join_notes(hits + keep)
                            gen["note"]["text"] = note_text
                            gen["note"]["also"] = gen["note"].get("also", []) + [{"head": r.entry.head, "kind": r.entry.kind, "source": r.entry.source, "body": r.entry.note(), "related": True} for r in keep]
                    deep_note = join_notes(hits + (keep if hit and lib is not None else []), labeled=True) if hit else None
                    if deep_note and s.get("explain_quotes", True):         # the 3B can't read Latin: give it a true English reading first
                        try:
                            from .. import explain
                            pn = explain.plain_notes(model, hits, s, lambda: self._cancel)
                        except Exception:
                            pn = ""
                        if pn:
                            deep_note += "\n\n---\n" + pn
                            gen["_ctx"] = (gen.get("_ctx") or "") + " " + pn
                    seen = {h.entry.id for h in hits + (keep if hit and lib is not None else [])}
                    text = deepthink.run(model, history, line, deep_note, s, gen, lambda: self._cancel, lib=lib, seen=seen)
                    read = gen.pop("_read", None) or []                 # entries it looked up itself while thinking
                    if read:
                        extra = [{"head": h.entry.head, "kind": h.entry.kind, "source": h.entry.source, "body": h.entry.note(), "related": True, "read": True} for h in read]
                        if gen["note"]:
                            gen["note"]["also"] = gen["note"].get("also", []) + extra
                        else:
                            f = read[0]
                            gen["note"] = {"head": f.entry.head, "kind": f.entry.kind, "source": f.entry.source, "score": round(f.score, 1),
                                           "coverage": round(f.coverage, 2), "matched": f.matched, "body": f.entry.note(), "text": "", "also": extra[1:]}
                    if gen.get("_deep_note") and gen["note"]:
                        gen["note"]["text"] = gen["_deep_note"]
                    gen["stopped"] = self._cancel
                    gen["text"] = text
                    ids.extend(model.tok(text, add_special_tokens=False)["input_ids"])
                    self._check(gen)
                    raise _Done()
                if self.stage == "qwen":
                    def on_text(t: str) -> None:
                        gen["text"] = proof.fix(t, final=False) if proof else t
                    text = model.generate(history, line, gen["note"]["text"] if hit else None, s, on_text, lambda: self._cancel)
                    gen["stopped"] = self._cancel
                    gen["text"] = proof.fix(text, final=True) if proof else text
                    if s.get("explain_quotes", True) and hits and not self._cancel:        # a pasted passage is a citation, not an answer: say what it is about
                        from .. import explain
                        text = explain.add_gist(model, hits, gen["text"], s, gen, lambda: self._cancel, proof, question=line)
                    gen["proofread"] = proof.changes() if proof else []
                    ids.extend(model.tok(text, add_special_tokens=False)["input_ids"])
                    self._check(gen)
                    raise _Done()

                def on_token(i: int) -> None:
                    if self._cancel:
                        raise _Cancel()
                    ids.append(i)
                    text = tok.decode(ids)
                    if not text.endswith("�"):
                        gen["text"] = text

                x = torch.tensor([tok.encode(prompt).ids], device=self.device)
                try:
                    model.generate(x, max_new_tokens=int(s["max_len"]),
                                   temperature=min(s["temperature"], 0.35) if grounded else s["temperature"],
                                   top_k=int(s["top_k"]), top_p=float(s["top_p"]),
                                   repetition_penalty=1.0 if grounded else float(s["repetition"]),
                                   stop_ids=(T.END, T.EOS, T.USER), on_token=on_token)
                except _Cancel:
                    gen["stopped"] = True
                gen["text"] = tok.decode(ids).strip()
                if not raw:
                    nm = (s.get("user_name") or "").strip()[:60]
                    if nm:                       # the small model cannot follow instructions, so greet by name by rule
                        gen["text"] = re.sub(r"^(Salve|Hello|Hi)(?=[!.])", lambda m: f"{m.group(1)}, {nm}", gen["text"], count=1)
                    self._check(gen)
        except _Done:
            pass
        except Exception as e:
            gen["error"] = f"{type(e).__name__}: {e}"
        dt = max(time.time() - t0, 1e-6)
        gen["stats"] = {"tokens": len(ids), "secs": round(dt, 2), "tps": round(len(ids) / dt, 1), "model": self.name}
        gen["done"] = True


class Api:
    """Public methods = what the page can call."""

    def __init__(self, store: Store | None = None):
        self._store = store or Store()
        self._engine = Engine(self._store)
        self._speaker = Speaker()
        self._img = images.ImageGen(self._store.root / "images")
        self._cols = images.Collections(self._store.root / "images")
        self._help: dict | None = None
        self._help_gid = 0
        self._help_cancel = False
        self._job: jobs.Job | None = None
        self._active = self._engine
        self._lock = threading.Lock()
        threading.Thread(target=self._warm, daemon=True).start()

    def _warm(self) -> None:
        s = self._store.settings()
        names = [m["file"] for m in self._engine.models()]
        if s["model"] in names:
            self._engine.load(s["model"], s["device"])
        elif names:                                          # first run: prefer a chat model
            chat = [m["file"] for m in self._engine.models() if m["stage"] == "sft"]
            self._engine.load((chat or names)[0], s["device"])
        if (RAW / "ovid").exists():
            self._engine.library()

    # ------------------------------------------------------------------ app state
    def state(self) -> dict:
        s = self._store.settings()
        return {"settings": self._pub(s), "models": self._engine.models(), "chats": self._store.list_chats(),
                "loaded": self._engine.name, "stage": self._engine.stage,
                "device": str(self._engine.device) if self._engine.device else str(pick_device(s["device"])),
                "native_tts": self._speaker.native, "demo": DEMO, "busy": self._engine.busy,
                "library": bool(self._engine.lib), "library_error": self._engine.lib_error,
                "platform": sys.platform, "data": self._data_status()}

    @staticmethod
    def _pub(s: dict) -> dict:
        return {**s, "img_key": MASK if s.get("img_key") else ""}

    def settings(self, patch: dict | None = None) -> dict:
        if patch:
            patch = {k: v for k, v in patch.items() if not (k == "img_key" and v == MASK)}
            return self._pub(self._store.set_settings(patch))
        return self._pub(self._store.settings())

    # ------------------------------------------------------------------ models
    def models(self) -> list[dict]:
        return self._engine.models()

    def load_model(self, name: str) -> dict:
        s = self._store.settings()
        r = self._engine.load(name, s["device"])
        if r.get("ok"):
            self._store.set_settings({"model": name})
        return r

    # ------------------------------------------------------------------ chats
    def chats(self) -> list[dict]:
        return self._store.list_chats()

    def chat(self, cid: str) -> dict | None:
        return self._store.get_chat(cid)

    def new_chat(self) -> dict:
        return self._store.new_chat(self._engine.name)

    def delete_chat(self, cid: str) -> bool:
        if self._engine.gen and self._engine.gen["chat"] == cid and self._engine.busy:
            self._engine.stop()
        c = self._store.get_chat(cid)
        for m in (c or {}).get("messages", []):
            for iid in m.get("images", []):
                self._img.delete(iid)
        return self._store.delete_chat(cid)

    def rename_chat(self, cid: str, title: str) -> bool:
        c = self._store.get_chat(cid)
        if not c:
            return False
        c["title"] = (title.strip() or "New chat")[:80]
        c["title_set"] = True
        self._store.save_chat(c, touch=False)
        return True

    def clear_chats(self) -> int:
        n = 0
        for c in self._store.list_chats():
            n += self._store.delete_chat(c["id"])
        return n

    @staticmethod
    def _quote(q) -> str:
        """The passage the user selected from an earlier answer: one tidy line, never long, no double quotes inside."""
        q = re.sub(r"\s+", " ", str(q or "")).strip().replace('"', "'").replace("\u201c", "'").replace("\u201d", "'")
        return (q[:600].rsplit(" ", 1)[0] + "…") if len(q) > 600 else q

    @staticmethod
    def _said(m: dict) -> str:
        """What the model reads for a user message: the quoted passage first (hidden from the user), then what they typed."""
        q = m.get("quote") or ""
        return f'You said "{q}". {m["text"]}' if q else m["text"]

    def send(self, cid: str, text: str, quote: str = "") -> dict:
        text = (text or "").strip()
        if not text:
            return {"error": "empty"}
        chat = self._store.get_chat(cid) or self._store.new_chat(self._engine.name)
        return self._ask(chat, chat["messages"], text, self._quote(quote))

    def edit(self, cid: str, index: int, text: str) -> dict:
        """Replace the user's message number `index` and everything after it, then answer again."""
        chat = self._store.get_chat(cid)
        text = (text or "").strip()
        if not chat or not text or not (0 <= index < len(chat["messages"])) or chat["messages"][index]["role"] != "user":
            return {"error": "cannot edit that message"}
        return self._ask(chat, chat["messages"][:index], text, chat["messages"][index].get("quote", ""))

    def regenerate(self, cid: str) -> dict:
        chat = self._store.get_chat(cid)
        if not chat or not chat["messages"]:
            return {"error": "nothing to regenerate"}
        msgs = chat["messages"]
        while msgs and msgs[-1]["role"] != "user":
            msgs = msgs[:-1]
        if not msgs:
            return {"error": "nothing to regenerate"}
        return self._ask(chat, msgs[:-1], msgs[-1]["text"], msgs[-1].get("quote", ""))

    def _ask(self, chat: dict, before: list, text: str, quote: str = "") -> dict:
        if self._engine.busy or self._img.busy:
            return {"error": "Ovid is still answering."}
        s = self._store.settings()
        s["memory_notes"] = [m["text"] for m in self._store.memories()] if s.get("use_memory", True) else []
        m = re.match(r"^/(?:deep|think)\b\s*", text, re.I)
        if m:                                                    # /deep <question>: deep think for this one message
            text, s = text[m.end():].strip(), {**s, "deep_think": True}
            if not text:
                return {"error": "Add a question after /deep."}
        if s.get("deep_think") and not images.parse_request(text, s["img_auto"]) and not (self._engine.stage == "qwen" and hasattr(self._engine.model, "complete")):
            if m:
                return {"error": "Deep think needs a Qwen model. Pick one from the model menu."}
            s = {**s, "deep_think": False}
        want = images.parse_request(text, s["img_auto"])
        if want is not None:
            now = time.time()
            msgs = list(before) + [{"role": "user", "text": text, "ts": now, **({"quote": quote} if quote else {})},
                                   {"role": "assistant", "text": "", "ts": now, "pending": True}]
            r = self._img.start(chat["id"], len(msgs) - 1, want, s, self._torch_device(s))
            if r.get("error"):
                return r
            self._active = self._img
            chat["messages"] = msgs
            self._store.save_chat(chat)
            return {"ok": True, "chat": chat, "gid": r["gid"]}
        self._active = self._engine
        history = []
        for u, a in zip(before[0::2], before[1::2]):
            if u["role"] == "user" and a["role"] == "assistant" and a.get("text") and not a.get("images"):
                history.append((self._said(u), a["text"], a.get("note_text")))
        now = time.time()
        msgs = list(before) + [{"role": "user", "text": text, "ts": now, **({"quote": quote} if quote else {})},
                               {"role": "assistant", "text": "", "ts": now, "pending": True}]
        chat["messages"], chat["model"] = msgs, self._engine.name
        r = self._engine.start(chat["id"], len(msgs) - 1, history, self._said(msgs[-2]), s)
        if r.get("error"):
            return r
        self._store.save_chat(chat)
        return {"ok": True, "chat": chat, "gid": r["gid"]}

    def stop(self) -> bool:
        self._engine.stop()
        self._img.stop()
        return True

    def _torch_device(self, s: dict):
        """A PyTorch device for image generation and the helper bot.  The MLX engine's device is the string "mlx", which
        PyTorch does not know."""
        d = self._engine.device
        return d if isinstance(d, torch.device) else pick_device(s.get("device", "auto"))

    def poll(self) -> dict:
        """Called by the page ~15x per second while Ovid is answering."""
        g = self._img.job if self._active is self._img else self._engine.gen
        if g is None:
            return {"gen": None, "speaking": self._speaker.speaking()}
        out = dict(g)
        if isinstance(out.get("text"), str):
            from ..tidy import tidy
            out["text"] = tidy(out["text"])
        if isinstance(g.get("thinking"), dict) and g["thinking"].get("active"):
            out["thinking"] = {**g["thinking"], "secs": round(time.time() - g["thinking"]["t0"], 1)}
        if g["done"] and not g.get("_saved"):
            g["_saved"] = True
            self._finish(g)
        return {"gen": {k: v for k, v in out.items() if not k.startswith("_")}, "speaking": self._speaker.speaking()}

    def _finish(self, g: dict) -> None:
        chat = self._store.get_chat(g["chat"])
        if not chat or g["i"] >= len(chat["messages"]):
            return
        m = chat["messages"][g["i"]]
        m.pop("pending", None)
        from ..tidy import tidy
        m["text"] = tidy(g["text"]) if not g["error"] else tidy(g["text"] or "")
        m["error"] = g["error"]
        m["stopped"] = g["stopped"]
        m["note"] = g["note"]
        m["note_text"] = g["note"]["text"] if g["note"] else None
        m["stats"] = g["stats"]
        m["checks"] = g.get("checks") or []
        m["facts"] = g.get("facts") or []
        m["removed"] = g.get("removed") or []
        m["proofread"] = g.get("proofread") or []
        m["look"] = g.get("look")
        if g.get("thinking"):
            m["thinking"] = {"rounds": g["thinking"]["rounds"], "max": g["thinking"]["max"], "via": g["thinking"].get("via", ""), "secs": g["thinking"].get("secs", 0)}
        if g.get("kind") == "image":
            m["images"], m["prompt"] = g["images"], g["prompt"]
            if g["error"] or g["stopped"] or not g["images"]:
                m["text"] = "" if g["stopped"] else m["text"]
        s = self._store.settings()
        smart_for = None
        if chat["title"] == "New chat" and not chat.get("title_set"):
            first = next((x["text"] for x in chat["messages"] if x["role"] == "user"), "")
            if s["auto_title"]:
                chat["title"] = titles.make_title(first, m["text"], (g["note"]["kind"], g["note"]["head"]) if g["note"] else None,
                                                  g.get("prompt") if g.get("kind") == "image" else None)
                chat["title_auto"] = True
                smart_for = (first, m["text"], chat["title"]) if s["smart_title"] and g.get("kind") != "image" else None
            else:
                chat["title"] = (first[:46] + ("…" if len(first) > 46 else "")) or "New chat"
        self._store.save_chat(chat)
        if smart_for and self._engine.stage == "qwen":
            threading.Thread(target=self._smart_title, args=(chat["id"], *smart_for), daemon=True).start()
        if self._store.settings()["auto_speak"] and m["text"] and not g["error"]:
            self.speak(m["text"])

    def _smart_title(self, cid: str, q: str, a: str, rule_title: str) -> None:
        """Let Qwen write a nicer title, unless you renamed the chat in the meantime."""
        try:
            with self._engine._busy:
                t = self._engine.model.title(q, a)
            c = self._store.get_chat(cid)
            if t and c and not c.get("title_set") and c["title"] == rule_title:
                c["title"] = t
                self._store.save_chat(c, touch=False)
        except Exception:
            pass

    # ------------------------------------------------------------------ names, pins
    def rename_model(self, file: str, name: str) -> dict:
        names = dict(self._store.settings().get("model_names") or {})
        name = (name or "").strip()[:60]
        if name:
            names[file] = name
        else:
            names.pop(file, None)
        self._store.set_settings({"model_names": names})
        return {"ok": True, "models": self._engine.models()}

    def pin_chat(self, cid: str, pinned: bool = True) -> bool:
        c = self._store.get_chat(cid)
        if not c:
            return False
        c["pinned"] = bool(pinned)
        self._store.save_chat(c, touch=False)
        return True

    def export_chat(self, cid: str) -> dict:
        c = self._store.get_chat(cid)
        if not c:
            return {"error": "no such chat"}
        lines = [f"# {c['title']}", ""]
        for m in c["messages"]:
            who = "**You**" if m["role"] == "user" else "**Ovid**"
            lines += [f"{who}: {m['text']}", ""]
            if m.get("images"):
                lines += [f"*[image: {m.get('prompt', '')}]*", ""]
            if m.get("note"):
                lines += [f"> library: {m['note']['head']}", ""]
        d = Path.home() / "Downloads"
        d = d if d.exists() else Path.home()
        safe = re.sub(r"[^A-Za-z0-9 _-]+", "", c["title"]).strip().replace(" ", "-") or "chat"
        path = d / f"ovid-{safe}.md"
        path.write_text("\n".join(lines), encoding="utf8")
        return {"path": str(path)}

    # ------------------------------------------------------------------ speak / copy
    def voices(self) -> list[dict]:
        return self._speaker.voices()

    def speak(self, text: str) -> dict:
        s = self._store.settings()
        return self._speaker.speak(text, s["voice"], s["rate"])

    def stop_speaking(self) -> bool:
        self._speaker.stop()
        return True

    def copy(self, text: str) -> bool:
        cmds = {"darwin": [["pbcopy"]], "win32": [["clip"]]}.get(sys.platform,
                                                               [["wl-copy"], ["xclip", "-selection", "clipboard"]])
        for c in cmds:
            if shutil.which(c[0]):
                subprocess.run(c, input=text.encode("utf8"), check=False)
                return True
        return False

    def reveal(self, what: str = "data") -> bool:
        target = {"data": ROOT / "data", "library": ROOT / "data" / "library", "checkpoints": CKPT,
                  "images": self._store.root / "images"}.get(what, ROOT)
        opener = {"darwin": "open", "win32": "explorer"}.get(sys.platform, "xdg-open")
        if shutil.which(opener):
            subprocess.Popen([opener, str(target)])
            return True
        return False

    # ------------------------------------------------------------------ images
    def image(self, iid: str, thumb: bool = False) -> str | None:
        return self._img.data_url(iid, bool(thumb))

    def gallery(self) -> list[dict]:
        """Every picture you have made, newest first, with the words that made it and the chat it lives in."""
        out = []
        info = self._cols.info()
        fav, place = set(info["fav"]), info["in"]
        for c in self._store.list_chats():
            full = self._store.get_chat(c["id"]) or {}
            for i, m in enumerate(full.get("messages", [])):
                for iid in m.get("images", []):
                    if self._img.path(iid):
                        out.append({"id": iid, "prompt": m.get("prompt", ""), "chat": c["id"], "chat_title": c["title"],
                                    "ts": m.get("ts") or c["updated"], "index": i, "fav": iid in fav, "folder": place.get(iid, "")})
        return sorted(out, key=lambda x: -x["ts"])

    def folders(self) -> dict:
        return self._cols.info()

    def image_fav(self, iid: str, on: bool) -> bool:
        return self._cols.favorite(Path(iid).name, bool(on))

    def image_move(self, iid: str, folder: str) -> str:
        return self._cols.move(Path(iid).name, folder)

    def folder_create(self, name: str) -> str:
        return self._cols.create(name)

    def folder_rename(self, old: str, new: str) -> bool:
        return self._cols.rename_folder(old, new)

    def folder_delete(self, name: str) -> bool:
        return self._cols.delete_folder(name)

    def image_delete(self, iid: str) -> dict:
        self._img.delete(iid)
        self._cols.forget(Path(iid).name)
        for c in self._store.list_chats():
            full = self._store.get_chat(c["id"]) or {}
            changed = False
            for m in full.get("messages", []):
                if iid in m.get("images", []):
                    m["images"] = [x for x in m["images"] if x != iid]
                    changed = True
            if changed:
                self._store.save_chat(full, touch=False)
        return {"ok": True}

    def image_save(self, iid: str) -> dict:
        p = self._img.path(iid)
        if not p:
            return {"error": "That image is gone."}
        d = Path.home() / "Downloads"
        d = d if d.exists() else Path.home()
        out = d / f"ovid-image-{iid}{p.suffix}"
        shutil.copyfile(p, out)
        return {"path": str(out)}

    def image_options(self) -> dict:
        return {"backends": [{"id": k, "label": v["label"], "model": v["model"], "url": v["url"]} for k, v in images.BACKENDS.items()],
                "local_models": [{"id": i, "label": l} for i, l in images.LOCAL_MODELS],
                "presets": [{"id": k, "label": v[0], "text": v[1]} for k, v in images.PRESETS.items()]}

    def image_test(self) -> dict:
        return self._img.test(self._store.settings())

    # ------------------------------------------------------------------ reading aids: Latin words, scansion, timeline and map
    def latin_word(self, word: str) -> dict:
        return _latin.lookup(word)

    def scan(self, text: str, meter: str = "auto", start_odd: bool = True) -> list[dict]:
        meter = meter if meter in ("auto", "hexameter", "pentameter", "elegiac") else "auto"
        return _scan.scan_text((text or "")[:4000], meter, bool(start_odd))

    def atlas(self, text: str, question: str = "") -> dict:
        return _atlas.atlas(text or "", question or "")

    # ------------------------------------------------------------------ your documents (PDF, Word, text) in the library
    def docs_list(self) -> list[dict]:
        return docs.list_docs()

    def docs_add(self, name: str, b64: str) -> dict:
        import base64
        try:
            d = docs.add(Path(name).name, base64.b64decode(b64.split(",")[-1]))
        except Exception as e:
            return {"error": str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"}
        self._engine.reset_library()
        return {"ok": True, "doc": d}

    def docs_remove(self, did: str) -> bool:
        ok = docs.remove(did)
        self._engine.reset_library()
        return ok

    # ------------------------------------------------------------------ microphone fallback
    def transcribe(self, b64: str, mime: str = "audio/webm") -> dict:
        import base64
        try:
            return stt.transcribe(base64.b64decode(b64.split(",")[-1]), mime, self._store.settings().get("stt_model", "base"))
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def speech_engines(self) -> list[str]:
        return stt.engines()

    def engine_info(self) -> dict:
        from .. import qwen_mlx
        ok, why = qwen_mlx.available()
        return {"mlx": ok, "mlx_why": why, "speech": stt.engines(), "dictionary": _latin.ready(), "engine": getattr(self._engine.model, "device", None) if self._engine.stage == "qwen" else None}

    # ------------------------------------------------------------------ memory notes (what Ovid knows about you)
    def memories(self) -> list[dict]:
        return self._store.memories()

    def memory_add(self, text: str) -> dict:
        r = self._store.add_memory(text, "you")
        return {**r, "memories": self._store.memories()}

    def memory_delete(self, mid: str) -> dict:
        r = self._store.forget_memory(mid)
        return {**r, "memories": self._store.memories()}

    def memory_clear(self) -> dict:
        r = self._store.forget_memory("all")
        return {**r, "memories": []}

    # ------------------------------------------------------------------ the help bot (Settings, Helper)
    def helper_catalog(self) -> list[dict]:
        keep = ("id", "type", "label", "icon", "tab", "row", "choices", "min", "max", "step", "fmt", "key")
        return [{k: c[k] for k in keep if k in c} for c in helper.CATALOG]

    @staticmethod
    def _helper_adapter() -> Path | None:
        """The newest trained helper under checkpoints/ whose base model is on this computer."""
        best = None
        for d in Q.adapters():
            meta = Q.read_meta(d)
            if meta.get("task") == "helper" and not d.name.endswith((".training", "_prev")) and Q.is_cached(meta.get("base", "")):
                if best is None or meta.get("trained_at", 0) > best[0]:
                    best = (meta.get("trained_at", 0), d)
        return best[1] if best else None

    def helper_info(self) -> dict:
        e = self._engine
        qwen = e.model is not None and e.stage == "qwen" and hasattr(e.model, "complete")
        ad = self._helper_adapter() if self._store.settings().get("helper_trained", True) and Q.available()[0] else None
        base = {"trained": ad.name if ad else "", "has_trained": bool(self._helper_adapter()), "use_trained": bool(self._store.settings().get("helper_trained", True)),
                "base": Q.BASES[0][0], "demo": DEMO}
        if ad:
            return {**base, "engine": "trained", "model": ad.name}
        return {**base, "engine": "qwen" if qwen else "offline", "model": e.name if qwen else ""}

    def helper_train(self, steps: int = 150, base: str = "", engine: str = "torch") -> dict:
        """Start the short helper training run (the same job runner as the Train tab; watch it there)."""
        return self.train_start({"mode": "helper", "steps": steps, "base": base or Q.BASES[0][0], "engine": engine})

    def helper_do(self, tag_id: str, value: str = "") -> dict:
        r = helper.apply(self._store, tag_id, "" if value is None else str(value))
        if r.get("ok") and r.get("key"):
            r["settings"] = self._pub(self._store.settings())
        return r

    def helper_send(self, turns: list, text: str) -> dict:
        text = (text or "").strip()[:1500]
        if not text:
            return {"error": "empty"}
        if self._help and not self._help["done"]:
            return {"error": "The helper is still typing."}
        self._help_gid += 1
        self._help_cancel = False
        job = {"gid": self._help_gid, "text": "", "done": False, "error": None, "engine": self.helper_info()["engine"]}
        self._help = job
        clean = [(str(u)[:1500], str(a)[:1500]) for u, a in (turns or [])[-6:] if u and a]
        threading.Thread(target=self._help_work, args=(job, clean, text), daemon=True).start()
        return {"ok": True, "gid": job["gid"], "engine": job["engine"]}

    def _help_work(self, job: dict, turns: list, text: str) -> None:
        s = self._store.settings()
        s["_memories"] = self._store.memories()
        try:
            e = self._engine
            plan = helper.helper_rules.plan(text, s)
            if plan["changes"] or plan.get("answer"):
                reply = helper.offline_reply(text, s)               # a clear request is handled by the rules: instant, and always real
            elif job["engine"] == "trained" and e._busy.acquire(blocking=False):
                try:
                    lm = self._helper_lm()
                    def on_text(t: str) -> None:
                        job["text"] = helper.strip_tags(t) if helper.parse_tags(t) else ""
                        job["streaming"] = True
                    raw = lm.complete(helper.system_prompt(s, compact=True), turns + [(text, None)], s, on_text, lambda: self._help_cancel)
                except Exception as ex:                             # the trained helper could not load: say so, then fall back to the rules
                    job["note"] = f"The trained helper could not load ({type(ex).__name__}); using the built-in rules."
                    raw = None
                finally:
                    e._busy.release()
                reply = helper.reconcile(raw, text, s) if raw else helper.offline_reply(text, s)
            elif job["engine"] == "qwen" and e._busy.acquire(blocking=False):
                try:
                    def on_text(t: str) -> None:
                        job["text"] = helper.strip_tags(t) if helper.parse_tags(t) else ""   # nothing is shown until it is checked
                        job["streaming"] = True
                    raw = e.model.complete(helper.system_prompt(s), turns + [(text, None)], s, on_text, lambda: self._help_cancel)
                finally:
                    e._busy.release()
                reply = helper.reconcile(raw, text, s)
            else:
                reply = helper.offline_reply(text, s)
            job["streaming"] = False
            for i in range(0, len(reply) + 1, 6):                   # a short typed-out feel, same polling path as Qwen
                if self._help_cancel:
                    break
                job["text"] = reply[:i]
                time.sleep(0.012)
            job["text"] = reply
        except Exception as ex:
            job["error"] = f"{type(ex).__name__}: {ex}"
        job["done"] = True

    def _helper_lm(self):
        ad = self._helper_adapter()
        if ad is None:
            raise RuntimeError("no trained helper")
        if getattr(self, "_hlm", None) is None or self._hlm_name != ad.name:
            from ..qwen import QwenChat
            from ..train import pick_device
            self._hlm = QwenChat(ad.name, self._torch_device(self._store.settings()))
            self._hlm_name = ad.name
        return self._hlm

    def helper_poll(self) -> dict | None:
        return dict(self._help) if self._help else None

    def helper_stop(self) -> bool:
        self._help_cancel = True
        return True

    # ------------------------------------------------------------------ library
    def lib_search(self, query: str) -> dict:
        lib = self._engine.library()
        if lib is None:
            return {"error": self._engine.lib_error or "The library is not built yet (Train tab, Data)."}
        hits = []
        for h in lib.search(query, k=6):
            hits.append({"id": h.entry.id, "kind": h.entry.kind, "head": h.entry.head, "source": h.entry.source,
                         "score": round(h.score, 1), "coverage": round(h.coverage, 2), "used": h.ok(),
                         "matched": h.matched, "body": h.entry.body})
        chosen = lib.retrieve(query)
        return {"hits": hits, "persona": lib.persona_like(query), "chosen": chosen.entry.id if chosen else None,
                "total": len(lib.entries)}

    # ---- your note files: data/library/*.txt, one file per theme (childhood.txt, exile.txt ...) ----
    DEFAULT_FILE = "my_notes.txt"

    @staticmethod
    def _file_path(name: str) -> Path:
        from .. import library
        stem = re.sub(r"[^a-z0-9_-]+", "-", Path(str(name or "")).stem.strip().lower()).strip("-_")[:40]
        return library.LIBRARY_DIR / f"{stem or 'my_notes'}.txt"

    @staticmethod
    def _tags(s: str) -> list[str]:
        return [t.strip() for t in (s or "").split(",") if t.strip()]

    def _read_file(self, f: Path) -> list[dict]:
        from .. import library
        out = []
        for i, (meta, body, _) in enumerate(library.parse_notes(f.read_text(encoding="utf8"), f.stem)):
            out.append({"idx": i, "title": meta.get("title", ""), "kind": library.clean_kind(meta.get("kind")),
                        "tags": meta.get("tags", ""), "source": meta.get("source", ""), "q": meta.get("q", ""), "text": body})
        return out

    def notes(self) -> list[dict]:
        from .. import library
        library.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
        out = [{"file": f.name, "name": library.pretty_name(f.stem), "editable": True, "entries": self._read_file(f)}
               for f in sorted(library.LIBRARY_DIR.glob("*.txt"))]
        if not any(f["file"] == self.DEFAULT_FILE for f in out):
            out.insert(0, {"file": self.DEFAULT_FILE, "name": "My Notes", "editable": True, "entries": []})
        return out

    def _write_file(self, name: str, entries: list[dict]) -> None:
        from .. import library
        blocks = []
        for e in entries:
            head = [f"title: {e['title'].strip()}", f"kind: {library.clean_kind(e.get('kind'))}"]
            for k in ("tags", "source", "q"):
                if (e.get(k) or "").strip():
                    head.append(f"{k}: {e[k].strip()}")
            blocks.append("\n".join(head) + "\n\n" + e["text"].strip())
        f = self._file_path(name)
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():                                                  # the app rewrites the file in its own format: keep your original
            f.with_suffix(".txt.bak").write_bytes(f.read_bytes())
        f.write_text("\n===\n".join(blocks) + ("\n" if blocks else ""), encoding="utf8")
        self._engine.reset_library()

    def _file_entries(self, name: str) -> list[dict]:
        f = self._file_path(name)
        return self._read_file(f) if f.exists() else []

    def note_save(self, note: dict) -> dict:
        if not (note.get("title") or "").strip() or not (note.get("text") or "").strip():
            return {"error": "A note needs a title and some text."}
        from .. import library
        target = self._file_path(note.get("file") or self.DEFAULT_FILE).name
        src = self._file_path(note.get("src") or target).name
        idx = note.get("idx")
        clean = {k: (note.get(k) or "").replace("\n===", "\n ==").strip() for k in ("title", "kind", "tags", "source", "q", "text")}
        clean["kind"] = library.clean_kind(clean["kind"])
        clean["title"] = clean["title"].replace("\n", " ")
        old = self._file_entries(src)
        if idx is not None and 0 <= idx < len(old) and src == target:
            old[idx] = clean
            self._write_file(target, old)
        else:
            if idx is not None and 0 <= idx < len(old):                     # moved to another file
                del old[idx]
                self._write_file(src, old)
            mine = self._file_entries(target)
            mine.append(clean)
            self._write_file(target, mine)
        return {"ok": True, "notes": self.notes()}

    def note_delete(self, idx: int, file: str = "") -> dict:
        name = self._file_path(file or self.DEFAULT_FILE).name
        mine = self._file_entries(name)
        if 0 <= idx < len(mine):
            del mine[idx]
            self._write_file(name, mine)
        return {"ok": True, "notes": self.notes()}

    def file_create(self, name: str) -> dict:
        f = self._file_path(name)
        if not re.search(r"[A-Za-z0-9]", str(name or "")):
            return {"error": "Give the file a name, like Childhood."}
        if f.exists():
            return {"error": f"{f.name} already exists."}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("", encoding="utf8")
        return {"ok": True, "file": f.name, "notes": self.notes()}

    def file_rename(self, file: str, name: str) -> dict:
        f, g = self._file_path(file), self._file_path(name)
        if not f.exists():
            return {"error": "That file is gone."}
        if g.exists() and g != f:
            return {"error": f"{g.name} already exists."}
        f.rename(g)
        self._engine.reset_library()
        return {"ok": True, "file": g.name, "notes": self.notes()}

    def file_delete(self, file: str) -> dict:
        f = self._file_path(file)
        if f.exists():
            f.rename(f.with_suffix(".txt.deleted"))                         # recoverable: rename it back to .txt
            self._engine.reset_library()
        return {"ok": True, "notes": self.notes()}

    # ---- browsing ----
    _SHELF_BUILTIN = {"poems": ("poem_lat", "poem_eng", "poem_pair"), "myths": ("myth",), "stats": ("stat",)}

    def lib_shelves(self) -> dict:
        """What is on the shelves: your files, your kinds, the built-in sets."""
        from .. import library
        files, kinds = [], {}
        for f in self.notes():
            for e in f["entries"]:
                kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
            files.append({"file": f["file"], "name": f["name"], "count": len(f["entries"])})
        lib = self._engine.library()
        built = {"poems": 0, "myths": 0, "stats": 0, "documents": 0}
        if lib is not None:
            for e in lib.entries:
                if e.kind in self._SHELF_BUILTIN["poems"]:
                    built["poems"] += 1
                elif e.kind == "myth":
                    built["myths"] += 1
                elif e.kind == "stat":
                    built["stats"] += 1
                elif e.group == "Documents":
                    built["documents"] += 1
                    kinds[e.kind] = kinds.get(e.kind, 0) + 1
        mine = sum(f["count"] for f in files)
        return {"files": files, "kinds": [{"kind": k, "count": n} for k, n in sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))],
                "built": built, "mine": mine, "total": mine + sum(built.values()), "indexed": lib is not None and len(lib.entries),
                "error": None if lib is not None else self._engine.lib_error}

    def lib_browse(self, shelf: str = "all", q: str = "", sort: str = "file", offset: int = 0, limit: int = 30) -> dict:
        """Every entry you can open in the library, filtered by shelf ("all", "file:exile.txt", "kind:geo", "poems", "myths",
        "stats", "documents") and by words (all of them must appear), paged."""
        from .. import library
        shelf, sort = str(shelf or "all"), str(sort or "file")
        words = re.findall(r"[^\s]+", str(q or "").lower())
        offset, limit = max(0, int(offset or 0)), max(1, min(int(limit or 30), 100))
        want_mine = shelf in ("all",) or shelf.startswith(("file:", "kind:"))
        items = []
        if want_mine:
            for f in self.notes():
                if shelf.startswith("file:") and f["file"] != shelf[5:]:
                    continue
                for e in f["entries"]:
                    if shelf.startswith("kind:") and e["kind"] != shelf[5:]:
                        continue
                    items.append({"key": f"{f['file']}:{e['idx']}", "file": f["file"], "group": f["name"], "editable": True, "idx": e["idx"],
                                  "title": e["title"], "kind": e["kind"], "tags": self._tags(e["tags"]), "source": e["source"],
                                  "q": [x.strip() for x in e["q"].split("|") if x.strip()], "text": e["text"]})
        lib = self._engine.library() if (shelf in ("all", "poems", "myths", "stats", "documents") or shelf.startswith("kind:")) else None
        if lib is not None:
            seen = set()
            for e in lib.entries:
                if e.kind not in library.BUILTIN_KINDS and e.group != "Documents":
                    continue
                if e.group == "Documents":
                    if shelf not in ("all", "documents") and shelf != f"kind:{e.kind}":
                        continue
                    k = e.id.rsplit(":", 1)[0]                                   # a note's chunks become one entry again
                    if k in seen:
                        for it in reversed(items):
                            if it["key"] == k:
                                it["text"] += " " + e.text
                                break
                        continue
                    seen.add(k)
                    items.append({"key": k, "file": "", "group": "Documents", "editable": False, "title": e.title, "kind": e.kind, "tags": e.tags,
                                  "source": e.source, "q": e.q, "text": e.text})
                    continue
                name = "poems" if e.kind.startswith("poem") else e.kind + "s"
                if shelf not in ("all", name):
                    continue
                items.append({"key": e.id, "file": "", "group": {"poems": "Poems", "myths": "Myths", "stats": "Stats"}[name], "editable": False,
                              "title": e.head, "kind": e.kind, "tags": e.tags, "source": e.source, "q": [], "text": e.body})
        if words:
            def hay(it):
                return " ".join([it["title"], it["text"], " ".join(it["tags"]), it["source"], it["group"], it["kind"]]).lower()
            items = [it for it in items if all(w in hay(it) for w in words)]
        if sort == "az":
            items.sort(key=lambda it: it["title"].lower())
        elif sort == "kind":
            items.sort(key=lambda it: (it["kind"], it["title"].lower()))
        elif sort == "long":
            items.sort(key=lambda it: -len(it["text"]))
        total = len(items)
        page = [{**it, "text": it["text"] if len(it["text"]) <= 900 else it["text"][:900].rsplit(" ", 1)[0] + "…", "more": len(it["text"]) > 900}
                for it in items[offset:offset + limit]]
        return {"items": page, "total": total, "offset": offset, "words": words}

    # ------------------------------------------------------------------ training
    def _data_status(self) -> dict:
        from .. import library
        raw = (RAW / "ovid").exists() and any((RAW / "ovid").glob("*.xml"))
        prepared = (PROCESSED / "tokenizer.json").exists() and (PROCESSED / "meta.json").exists()
        return {"downloaded": raw, "prepared": prepared, "library": library.INDEX_FILE.exists(),
                "checkpoints": [m["file"] for m in self._engine.models()]}

    def train_options(self) -> dict:
        presets = []
        for name, p in PRESETS.items():
            presets.append({"name": name, "params_m": round(_params_m({"vocab_size": 4096, **p}), 1),
                            "layers": p["n_layer"], "heads": p["n_head"], "width": p["n_embd"], "context": p["block_size"]})
        devs = ["auto", "cpu"]
        if torch.backends.mps.is_available():
            devs.insert(1, "mps")
        if torch.cuda.is_available():
            devs.insert(1, "cuda")
        ok, why = Q.available()
        qwen = {"installed": ok, "why": why,
                "bases": [{"id": i, "label": l, "billions": b, "license": lic, "gb": gb, "cached": Q.is_cached(i)}
                          for i, l, b, lic, gb in Q.BASES],
                "adapters": [d.name for d in Q.adapters() if not d.name.endswith(".training")],
                "data_ready": (RAW / "ovid").exists() and any((RAW / "ovid").glob("*.xml"))}
        return {"presets": presets, "devices": devs, "data": self._data_status(), "demo": DEMO, "qwen": qwen,
                "current_device": str(pick_device("auto"))}

    @staticmethod
    def _num(p: dict, key: str, default, kind=float, lo=None, hi=None):
        try:
            v = kind(p.get(key, default))
        except (TypeError, ValueError):
            v = default
        if lo is not None:
            v = max(lo, v)
        if hi is not None:
            v = min(hi, v)
        return v

    def _build(self, p: dict) -> tuple[list[list[str]], str, str]:
        """-> (commands, title, error)"""
        n = self._num
        mode = p.get("mode", "chat")
        if mode == "download":
            return [jobs.python_cmd("download")], "Download data", ""
        if mode == "prepare":
            return [jobs.python_cmd("prepare")], "Prepare data", ""
        if mode == "library":
            return [jobs.python_cmd("library", "build")], "Build library", ""
        if mode in ("qwen_download", "qwen_train"):
            return self._build_qwen(p, mode)
        if mode == "helper":
            base = str(p.get("base") or Q.BASES[0][0]).strip()
            if not base or base.startswith("-") or len(base) > 200:
                return [], "", "choose a base model"
            ok, why = Q.available()
            if DEMO:
                return [[sys.executable, "-c", "print('demo: pretending to train the helper')"]], "Train the helper", ""
            if not ok:
                return [], "", why
            if not Q.is_cached(base):
                return [], "", f"{Path(base).name} is not downloaded yet. Train tab, Qwen, Download (the 0.5B is the small one)."
            eng = "mlx" if p.get("engine") == "mlx" else "torch"
            if eng == "mlx":
                from .. import qwen_mlx
                mok, mwhy = qwen_mlx.available()
                if not mok:
                    return [], "", mwhy
            return [jobs.python_cmd("helper", "train", "--base", base, "--steps", str(n(p, "steps", 150, int, 20, 5000)), "--engine", eng)], "Train the helper", ""
        preset = p.get("preset", "small")
        if preset not in PRESETS:
            return [], "", f"unknown preset {preset}"
        device = p.get("device", "auto")
        precision = p.get("precision", "auto")
        if device not in ("auto", "cpu", "mps", "cuda") or precision not in ("auto", "fp32", "bf16", "fp16"):
            return [], "", "bad device or precision"
        common = ["--device", device, "--precision", precision, "--batch-size", str(n(p, "batch_size", 32, int, 1, 512)),
                  "--grad-accum", str(n(p, "grad_accum", 1, int, 1, 64)), "--lr", str(n(p, "lr", 1e-3, float, 1e-6, 1)),
                  "--warmup", str(n(p, "warmup", 0.03, float, 0, 0.5)), "--log-every", str(n(p, "log_every", 50, int, 1, 5000)),
                  "--seed", str(n(p, "seed", 1337, int, 0, 10**9))]
        if n(p, "block_size", 0, int, 0, 4096):
            common += ["--block-size", str(n(p, "block_size", 0, int, 0, 4096))]
        if n(p, "max_minutes", 0, float, 0, 10**5):
            common += ["--max-minutes", str(n(p, "max_minutes", 0, float, 0, 10**5))]
        if n(p, "replicas", 1, int, 1, 8) > 1:
            common += ["--replicas", str(n(p, "replicas", 1, int, 1, 8)), "--sync-every", str(n(p, "sync_every", 50, int, 1, 5000))]
            if p.get("avg_params_only"):
                common += ["--avg-params-only"]
        pre_steps, sft_steps = n(p, "pretrain_steps", 6000, int, 1, 10**7), n(p, "sft_steps", 2500, int, 1, 10**7)
        cmds: list[list[str]] = []
        title = ""
        if mode in ("pretrain", "both"):
            if not (PROCESSED / "meta.json").exists() and not DEMO:
                return [], "", "The data is not prepared yet. Run Download and Prepare first."
            c = jobs.python_cmd("train", "--preset", preset, "--stage", "pretrain", "--steps", str(pre_steps),
                                "--eval-every", str(n(p, "eval_every", 500, int, 1, 10**6)), *common)
            if p.get("resume"):
                c.append("--resume")
            cmds.append(c)
            title = f"Pretrain {preset}"
        if mode in ("chat", "both"):
            if mode == "chat" and not (CKPT / f"{preset}_pretrain.pt").exists() and not DEMO:
                return [], "", f"No pre-trained {preset} model yet. Use 'Pretrain' (or 'Pretrain + chat') first."
            c = jobs.python_cmd("retrain", "--preset", preset, "--steps", str(sft_steps), "--no-demo",
                                "--eval-every", str(n(p, "eval_every_chat", 250, int, 1, 10**6)), *common)
            if p.get("from_sft"):
                c.append("--from-sft")
            if p.get("skip_prepare"):
                c.append("--skip-prepare")
            if not p.get("library", True):
                c.append("--no-library")
            else:
                c += ["--library-holdout", str(n(p, "library_holdout", 0.1, float, 0, 0.5))]
            if n(p, "sft_holdout", 0.0, float, 0, 0.5) > 0:
                c += ["--holdout", str(n(p, "sft_holdout", 0.0, float, 0, 0.5))]
            cmds.append(c)
            title = f"Chat fine-tune {preset}" if mode == "chat" else f"Pretrain + chat {preset}"
        if not cmds:
            return [], "", f"unknown mode {mode}"
        if DEMO:
            cmds = [[sys.executable, "-u", str(Path(__file__).with_name("fake_train.py")), "300",
                     "pretrain" if "--stage" in c else "sft"] for c in cmds]
        return cmds, title, ""

    def _build_qwen(self, p: dict, mode: str) -> tuple[list[list[str]], str, str]:
        n = self._num
        base = str(p.get("base") or Q.BASES[1][0]).strip()
        if not base or base.startswith("-") or len(base) > 200:
            return [], "", "choose a base model"
        label = next((l for i, l, *_ in Q.BASES if i == base), Path(base).name)
        ok, why = Q.available()
        if not ok and not DEMO:
            return [], "", why
        if mode == "qwen_download":
            if DEMO:
                return [[sys.executable, "-c", "print('demo: pretending to download a model')"]], f"Download {label}", ""
            return [jobs.python_cmd("qwen", "download", "--base", base)], f"Download {label}", ""
        if not Q.is_cached(base) and not DEMO:
            return [], "", f"{label} is not downloaded yet. Press Download first."
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(p.get("name") or "")).strip("-.")[:60]
        c = jobs.python_cmd("qwen", "train", "--base", base, "--steps", str(n(p, "steps", 400, int, 1, 10**6)),
                            "--lr", str(n(p, "lr", 2e-4, float, 1e-7, 1)), "--warmup", str(n(p, "warmup", 0.05, float, 0, 0.5)),
                            "--batch-size", str(n(p, "batch_size", 2, int, 1, 64)), "--grad-accum", str(n(p, "grad_accum", 8, int, 1, 256)),
                            "--max-len", str(n(p, "max_len", 640, int, 64, 8192)), "--rank", str(n(p, "rank", 16, int, 1, 512)),
                            "--alpha", str(n(p, "alpha", 32, float, 0.1, 2048)), "--dropout", str(n(p, "dropout", 0.05, float, 0, 0.5)),
                            "--eval-every", str(n(p, "eval_every", 50, int, 1, 10**6)), "--patience", str(n(p, "patience", 3, int, 0, 100)), "--log-every", str(n(p, "log_every", 10, int, 1, 10**4)),
                            "--val-frac", str(n(p, "val_frac", 0.05, float, 0.01, 0.4)), "--seed", str(n(p, "seed", 1337, int, 0, 10**9)))
        dev, prec = p.get("device", "auto"), p.get("precision", "auto")
        if dev not in ("auto", "cpu", "mps", "cuda") or prec not in ("auto", "bf16", "fp32"):
            return [], "", "bad device or precision"
        eng = "mlx" if p.get("engine") == "mlx" else "torch"
        if eng == "mlx" and not DEMO:
            from .. import qwen_mlx
            mok, mwhy = qwen_mlx.available()
            if not mok:
                return [], "", mwhy + " Or pick the PyTorch engine."
        c += ["--engine", eng, "--device", dev, "--precision", prec, "--targets", "attention" if p.get("targets") == "attention" else "all"]
        if name:
            c += ["--name", name]
        if n(p, "max_minutes", 0, float, 0, 10**5):
            c += ["--max-minutes", str(n(p, "max_minutes", 0, float, 0, 10**5))]
        if p.get("grad_checkpoint"):
            c.append("--grad-checkpoint")
        if not p.get("library", True):
            c.append("--no-library")
        else:
            c += ["--library-holdout", str(n(p, "library_holdout", 0.1, float, 0, 0.5))]
        if p.get("dialogue"):
            c.append("--dialogue")
        if n(p, "max_repeats", 4.0, float, 0, 1000) != 4.0:
            c += ["--max-repeats", str(n(p, "max_repeats", 4.0, float, 0, 1000))]
        if p.get("rebuild_data"):
            c.append("--rebuild-data")
        if p.get("from_adapter"):
            src = Path(str(p["from_adapter"])).name
            if not (CKPT / src).is_dir():
                return [], "", f"no fine-tune called {src} to continue from"
            c += ["--from-adapter", src]
        if DEMO:
            c = [sys.executable, "-u", str(Path(__file__).with_name("fake_train.py")), "300", "sft"]
        return [c], f"Fine-tune {label}", ""

    def train_preview(self, p: dict) -> dict:
        cmds, title, err = self._build(p)
        if err:
            return {"error": err}
        shown = [" ".join(["python", "-m", "ovid"] + c[4:]) if not DEMO else " ".join(c) for c in cmds]
        return {"title": title, "commands": shown}

    def train_start(self, p: dict) -> dict:
        with self._lock:
            if self._job and self._job.status == "running":
                return {"error": "A job is already running. Stop it first."}
            cmds, title, err = self._build(p)
            if err:
                return {"error": err}
            job = jobs.Job(p.get("mode", "chat"), title, cmds)
            job.preset = "qwen" if str(p.get("mode", "")).startswith("qwen") else "helper" if p.get("mode") == "helper" else p.get("preset", "")
            self._job = job.start()
            threading.Thread(target=self._watch, args=(job,), daemon=True).start()
            return {"id": job.id}

    def _watch(self, job: jobs.Job) -> None:
        job._thread.join()
        self._store.save_run(job.summary())
        self._engine._meta.clear()                                # new checkpoints: re-read their headers

    def train_poll(self, jid: str = "", points: int = 0, evals: int = 0, lines: int = 0) -> dict | None:
        j = self._job
        if j is None or (jid and j.id != jid):
            return None
        return j.snapshot(points, evals, lines)

    def train_stop(self) -> bool:
        if self._job and self._job.status == "running":
            self._job.stop()
            return True
        return False

    def train_runs(self) -> list[dict]:
        return self._store.list_runs()

    def train_run(self, rid: str) -> dict | None:
        return self._store.get_run(rid)

    def train_delete_run(self, rid: str) -> bool:
        self._store.delete_run(rid)
        return True
