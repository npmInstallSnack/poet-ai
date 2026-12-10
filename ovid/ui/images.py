"""Optional image generation for the app.  Four interchangeable backends, all off until you pick one in Settings:

    local         diffusers on this computer (Stable Diffusion / SDXL-Turbo / FLUX).  Nothing leaves your machine.
    a1111         an AUTOMATIC1111 / Forge server (usually http://127.0.0.1:7860, started with --api).  Local too.
    huggingface   Hugging Face's hosted inference API (needs a free token).         Your prompt goes over the internet.
    openai        any OpenAI-compatible /images/generations endpoint (Together, etc.).  Your prompt goes over the internet.

Only the standard library is needed for the three server backends; `local` needs `pip install diffusers transformers
accelerate safetensors` (and downloads the model once, 2 GB and up).
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

STYLE = "ancient Roman fresco, Pompeian wall painting, warm earth pigments, classical composition"
PRESETS = {
    "fresco": ("Roman fresco", STYLE),
    "watercolor": ("Watercolor", "soft watercolor painting, loose washes, visible paper texture"),
    "oil": ("Oil painting", "classical oil painting, rich colour, dramatic chiaroscuro light"),
    "sketch": ("Pencil sketch", "fine pencil sketch, crosshatching, on aged parchment"),
    "marble": ("Marble sculpture", "white marble sculpture, classical, museum lighting"),
    "photo": ("Photograph", "photorealistic, natural light, sharp detail"),
    "none": ("No style", ""),
    "custom": ("Only my own words", ""),
}

LOCAL_MODELS = [
    ("stabilityai/sd-turbo", "SD-Turbo · about 2 GB · quick, fine on an 8 GB Mac"),
    ("stabilityai/sdxl-turbo", "SDXL-Turbo · about 7 GB · nicer, wants 16 GB+"),
    ("black-forest-labs/FLUX.1-schnell", "FLUX.1 schnell · about 24 GB · best, wants 32 GB+"),
]
BACKENDS = {
    "local": {"label": "On this computer (diffusers)", "model": "stabilityai/sd-turbo", "url": ""},
    "a1111": {"label": "AUTOMATIC1111 / Forge server", "model": "", "url": "http://127.0.0.1:7860"},
    "huggingface": {"label": "Hugging Face API", "model": "stabilityai/stable-diffusion-xl-base-1.0", "url": ""},
    "openai": {"label": "OpenAI-compatible API", "model": "black-forest-labs/FLUX.1-schnell-Free",
               "url": "https://api.together.xyz/v1"},
}
CAPTIONS = [
    "Here is my attempt, in the manner of a Pompeian wall: “{p}”.",
    "I am a poet, not a painter, but the machine tried: “{p}”.",
    "Behold! Painted, so to speak: “{p}”.",
    "The Muses lent a brush. Here is “{p}”.",
]

_CMD = re.compile(r"^\s*/(?:image|imagine|draw|img)\b\s*(.*)$", re.I | re.S)
_NATURAL = re.compile(
    r"^\s*(?:please\s+)?(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
    r"(?:(?:draw|paint|sketch|illustrate|depict)\s+(?:me\s+)?(?P<a>.{3,})"
    r"|(?:generate|create|make|show)\s+(?:me\s+)?(?:an?\s+)?(?:image|picture|photo|illustration|painting|drawing|"
    r"portrait|sketch|fresco)\s+(?:of|showing|with)\s+(?P<b>.{3,}))\s*$", re.I | re.S)


def parse_request(text: str, auto: bool = True) -> str | None:
    """None = an ordinary question.  A string = an image request (empty string: '/image' with nothing after it)."""
    if m := _CMD.match(text or ""):
        return m.group(1).strip()
    if auto and (m := _NATURAL.match(text or "")):
        return (m.group("a") or m.group("b")).strip().rstrip("?.! ")
    return None


class _Cancel(Exception):
    pass


def _sniff(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return ""


def _post(url: str, payload: dict, headers: dict | None = None, timeout: float = 900) -> tuple[bytes, str]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        body = e.read()[:300].decode("utf8", "replace")
        if e.code in (401, 403):
            raise RuntimeError("The server rejected the key (check it in Settings → Images).") from None
        raise RuntimeError(f"The image server said {e.code}: {body}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach {url.split('/')[2]}: {e.reason}. Is it running?") from None


def _get(url: str, headers: dict | None = None, timeout: float = 15) -> bytes:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


class ImageGen:
    """One image at a time.  `job` has the same shape as the text engine's `gen`, so the page treats both alike."""

    def __init__(self, folder: Path):
        self.dir = folder
        self.dir.mkdir(parents=True, exist_ok=True)
        self.job: dict | None = None
        self._gid = 0
        self._cancel = False
        self._pipe = None
        self._pipe_key = None

    @property
    def busy(self) -> bool:
        return bool(self.job and not self.job["done"])

    def stop(self) -> None:
        self._cancel = True

    def path(self, iid: str) -> Path | None:
        if not re.fullmatch(r"[0-9a-f]{12}", iid or ""):
            return None
        return next(iter(self.dir.glob(iid + ".*")), None)

    def thumb(self, iid: str) -> Path | None:
        """A small JPEG for the gallery grid (needs Pillow, which diffusers installs; without it the full image is used)."""
        p = self.path(iid)
        if not p:
            return None
        t = self.dir / "thumbs" / f"{iid}.jpg"
        if t.exists():
            return t
        try:
            from PIL import Image
            t.parent.mkdir(exist_ok=True)
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((360, 360))
                im.save(t, "JPEG", quality=82)
            return t
        except Exception:
            return p

    def data_url(self, iid: str, thumb: bool = False) -> str | None:
        p = self.thumb(iid) if thumb else self.path(iid)
        if not p:
            return None
        mime = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}.get(p.suffix[1:], "image/png")
        return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()

    def delete(self, iid: str) -> None:
        p = self.path(iid)
        if p:
            p.unlink(missing_ok=True)
            (self.dir / "thumbs" / f"{iid}.jpg").unlink(missing_ok=True)

    @staticmethod
    def full_prompt(prompt: str, s: dict) -> str:
        """Your words, then the chosen style, then your own extra style instructions layered on top."""
        style = PRESETS.get(s.get("img_preset", "fresco"), PRESETS["fresco"])[1]
        extra = (s.get("img_custom") or "").strip()[:600]
        return ", ".join(p for p in (prompt, style, extra) if p)

    def start(self, chat_id: str, index: int, prompt: str, s: dict, device=None) -> dict:
        if self.busy:
            return {"error": "Still painting the last image."}
        if not prompt.strip():
            return {"error": "Tell me what to draw, e.g. “/image Daedalus and Icarus at sunrise”."}
        self._gid += 1
        self._cancel = False
        caption = random.choice(CAPTIONS).format(p=prompt.strip()[:160])
        self.job = {"gid": self._gid, "chat": chat_id, "i": index, "text": caption, "done": False, "error": None,
                    "note": None, "stats": None, "stopped": False, "kind": "image", "prompt": prompt.strip(),
                    "progress": None, "status": "Starting…", "images": [], "t": time.time()}
        threading.Thread(target=self._work, args=(self.job, s, device), daemon=True).start()
        return {"ok": True, "gid": self._gid}

    # -------------------------------------------------------------------------------------------------
    def _work(self, job: dict, s: dict, device) -> None:
        t0 = time.time()
        try:
            data = self.make(self.full_prompt(job["prompt"], s), s, device, job)
            if self._cancel:
                job["stopped"] = True
            else:
                ext = _sniff(data)
                if not ext:
                    raise RuntimeError("The server did not send back an image.")
                iid = uuid.uuid4().hex[:12]
                self.dir.mkdir(parents=True, exist_ok=True)
                (self.dir / f"{iid}.{ext}").write_bytes(data)
                job["images"] = [iid]
        except _Cancel:
            job["stopped"] = True
        except Exception as e:
            job["error"] = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"
        job["stats"] = {"secs": round(time.time() - t0, 1), "backend": s.get("img_backend"), "model": s.get("img_model")}
        job["progress"], job["status"], job["done"] = None, "", True

    def make(self, prompt: str, s: dict, device, job: dict | None = None) -> bytes:
        job = job if job is not None else {}
        be = s.get("img_backend", "local")
        size = int(s.get("img_size", 512))
        steps, guide = int(s.get("img_steps", 0)), float(s.get("img_guidance", -1))
        neg = s.get("img_negative", "")
        key = s.get("img_key") or os.environ.get("OVID_IMAGE_KEY", "")
        model = s.get("img_model") or BACKENDS.get(be, {}).get("model", "")
        job["status"] = "Painting…"
        if be == "local":
            return self._local(prompt, model, size, steps, guide, neg, device, job)
        if be == "a1111":
            url = (s.get("img_url") or BACKENDS["a1111"]["url"]).rstrip("/") + "/sdapi/v1/txt2img"
            body = {"prompt": prompt, "negative_prompt": neg, "width": size, "height": size,
                    "steps": steps or 20, "cfg_scale": guide if guide >= 0 else 7}
            raw, _ = _post(url, body)
            return base64.b64decode(json.loads(raw)["images"][0].split(",")[-1])
        if be == "huggingface":
            if not key:
                raise RuntimeError("The Hugging Face backend needs a token (Settings → Images).")
            params = {"width": size, "height": size}
            if neg:
                params["negative_prompt"] = neg
            if steps:
                params["num_inference_steps"] = steps
            if guide >= 0:
                params["guidance_scale"] = guide
            raw, ctype = _post(f"https://router.huggingface.co/hf-inference/models/{model}",
                               {"inputs": prompt, "parameters": params}, {"Authorization": f"Bearer {key}", "Accept": "image/png"})
            if "json" in ctype:
                raise RuntimeError(f"Hugging Face said: {raw[:200].decode('utf8', 'replace')}")
            return raw
        if be == "openai":
            base = (s.get("img_url") or BACKENDS["openai"]["url"]).rstrip("/")
            if not key and "127.0.0.1" not in base and "localhost" not in base:
                raise RuntimeError("This backend needs an API key (Settings → Images).")
            raw, _ = _post(base + "/images/generations", {"model": model, "prompt": prompt, "n": 1,
                                                          "size": f"{size}x{size}", "response_format": "b64_json"},
                           {"Authorization": f"Bearer {key}"} if key else {})
            d = json.loads(raw)["data"][0]
            return base64.b64decode(d["b64_json"]) if d.get("b64_json") else _get(d["url"], timeout=120)
        raise RuntimeError(f"Unknown image backend: {be}")

    def _local(self, prompt, model, size, steps, guide, neg, device, job) -> bytes:
        if importlib.util.find_spec("diffusers") is None:
            raise RuntimeError("Local images need a few packages. Run:  pip install diffusers transformers accelerate safetensors")
        import torch
        from diffusers import AutoPipelineForText2Image
        dev = str(device or "cpu")
        low = model.lower()
        if (model, dev) != self._pipe_key:
            self._pipe = None
            job["status"] = "Loading the image model (the first time it downloads, which takes a while)…"
            dtype = torch.float32 if dev == "cpu" else (torch.bfloat16 if "flux" in low else torch.float16)
            pipe = AutoPipelineForText2Image.from_pretrained(model, torch_dtype=dtype)
            pipe.to(dev)
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
            self._pipe, self._pipe_key = pipe, (model, dev)
            job["status"] = "Painting…"
        fast = "turbo" in low or "schnell" in low
        steps = steps or (4 if fast else 25)
        guide = guide if guide >= 0 else (0.0 if fast else 7.0)

        def on_step(pipe, i, t, kw):
            if self._cancel:
                raise _Cancel()
            job["progress"] = (i + 1) / steps
            return kw

        kw = dict(prompt=prompt, num_inference_steps=steps, guidance_scale=guide, width=size, height=size,
                  generator=torch.Generator("cpu").manual_seed(random.randrange(2 ** 31)), callback_on_step_end=on_step)
        if neg and guide > 1 and "flux" not in low:
            kw["negative_prompt"] = neg
        img = self._pipe(**kw).images[0]
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()

    # -------------------------------------------------------------------------------------------------
    def test(self, s: dict) -> dict:
        be = s.get("img_backend", "local")
        key = s.get("img_key") or os.environ.get("OVID_IMAGE_KEY", "")
        if be == "local":
            if importlib.util.find_spec("diffusers") is None:
                return {"ok": False, "message": "diffusers is not installed. Run: pip install diffusers transformers accelerate safetensors"}
            return {"ok": True, "message": f"Ready. “{s.get('img_model')}” downloads the first time you draw."}
        if be == "a1111":
            url = (s.get("img_url") or BACKENDS["a1111"]["url"]).rstrip("/")
            try:
                n = len(json.loads(_get(url + "/sdapi/v1/sd-models")))
                return {"ok": True, "message": f"Connected. The server has {n} model(s)."}
            except Exception as e:
                return {"ok": False, "message": f"Could not reach {url}/sdapi (start the server with --api). {e}"}
        if be in ("huggingface", "openai"):
            if not key and be == "huggingface":
                return {"ok": False, "message": "Add your token first."}
            return {"ok": True, "message": "Settings look complete. The first image will show whether the key works."}
        return {"ok": False, "message": "Unknown backend."}


class Collections:
    """Favorites and folders for the gallery: {"fav": [ids], "folders": [names, in order], "in": {image id: folder name}}."""

    def __init__(self, folder: Path):
        self.f = folder / "collections.json"

    def _load(self) -> dict:
        try:
            d = json.loads(self.f.read_text(encoding="utf8"))
        except Exception:
            d = {}
        return {"fav": list(d.get("fav", [])), "folders": list(d.get("folders", [])), "in": dict(d.get("in", {}))}

    def _save(self, d: dict) -> None:
        self.f.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.f.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf8")
        tmp.replace(self.f)

    def info(self) -> dict:
        d = self._load()
        counts = {n: sum(1 for v in d["in"].values() if v == n) for n in d["folders"]}
        return {"fav": d["fav"], "folders": [{"name": n, "count": counts[n]} for n in d["folders"]], "in": d["in"]}

    def favorite(self, iid: str, on: bool) -> bool:
        d = self._load()
        d["fav"] = [x for x in d["fav"] if x != iid] + ([iid] if on else [])
        self._save(d)
        return on

    def move(self, iid: str, folder: str) -> str:
        folder = re.sub(r"\s+", " ", (folder or "").strip())[:40]
        d = self._load()
        if folder:
            if folder not in d["folders"]:
                d["folders"].append(folder)
            d["in"][iid] = folder
        else:
            d["in"].pop(iid, None)
        self._save(d)
        return folder

    def create(self, name: str) -> str:
        name = re.sub(r"\s+", " ", (name or "").strip())[:40]
        d = self._load()
        if name and name not in d["folders"]:
            d["folders"].append(name)
            self._save(d)
        return name

    def rename_folder(self, old: str, new: str) -> bool:
        new = re.sub(r"\s+", " ", (new or "").strip())[:40]
        d = self._load()
        if old not in d["folders"] or not new or (new in d["folders"] and new != old):
            return False
        d["folders"] = [new if n == old else n for n in d["folders"]]
        d["in"] = {k: (new if v == old else v) for k, v in d["in"].items()}
        self._save(d)
        return True

    def delete_folder(self, name: str) -> bool:
        d = self._load()
        if name not in d["folders"]:
            return False
        d["folders"] = [n for n in d["folders"] if n != name]
        d["in"] = {k: v for k, v in d["in"].items() if v != name}          # the pictures stay, just unfiled
        self._save(d)
        return True

    def forget(self, iid: str) -> None:
        d = self._load()
        d["fav"] = [x for x in d["fav"] if x != iid]
        d["in"].pop(iid, None)
        self._save(d)
