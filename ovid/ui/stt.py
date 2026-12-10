"""Speech to text for the microphone button.

The page tries the browser's own speech recognition first.  Where that is missing (a native macOS window often has
none) it records audio and sends it here, and this transcribes it on your computer with whichever of these is installed:
faster-whisper (any computer), mlx-whisper (Apple silicon, fastest on a Mac) or openai-whisper.  First use downloads the
model once.  Nothing is sent anywhere.
"""
from __future__ import annotations

import os
import tempfile

_cache: dict = {}
MLX_MODELS = {"tiny": "mlx-community/whisper-tiny-mlx", "base": "mlx-community/whisper-base-mlx", "small": "mlx-community/whisper-small-mlx"}


def engines() -> list[str]:
    out = []
    for mod, name in (("mlx_whisper", "mlx-whisper"), ("faster_whisper", "faster-whisper"), ("whisper", "openai-whisper")):
        try:
            __import__(mod)
            out.append(name)
        except Exception:
            pass
    return out


def transcribe(audio: bytes, mime: str = "audio/webm", size: str = "base") -> dict:
    have = engines()
    if not have:
        return {"error": "No speech-to-text installed. For a Mac: pip install mlx-whisper   (anywhere else: pip install faster-whisper)"}
    if not audio or len(audio) < 800:
        return {"error": "That recording was empty."}
    ext = ".mp4" if "mp4" in mime else ".ogg" if "ogg" in mime else ".wav" if "wav" in mime else ".webm"
    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(audio)
        try:
            if "mlx-whisper" in have:
                import mlx_whisper
                text = mlx_whisper.transcribe(path, path_or_hf_repo=MLX_MODELS.get(size, MLX_MODELS["base"]))["text"]
            elif "faster-whisper" in have:
                from faster_whisper import WhisperModel
                m = _cache.get(size) or _cache.setdefault(size, WhisperModel(size, device="auto", compute_type="int8"))
                segs, _ = m.transcribe(path, vad_filter=True)
                text = " ".join(s.text.strip() for s in segs)
            else:
                import whisper
                m = _cache.get(size) or _cache.setdefault(size, whisper.load_model(size))
                text = m.transcribe(path)["text"]
        except Exception as e:
            return {"error": f"Transcription failed: {type(e).__name__}: {e}"}
        text = " ".join((text or "").split())
        return {"text": text} if text else {"error": "I did not hear anything."}
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
