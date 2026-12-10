"""Speak aloud.  On macOS this uses the built-in `say` (good voices, no install); elsewhere the page falls back to the
browser's speechSynthesis."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import threading


def clean_for_speech(text: str) -> str:
    text = re.sub(r"\[library:[^\]]*\]", "", text)
    text = re.sub(r"[*_`#>]+", "", text)
    return re.sub(r"\n{2,}", ". ", text.replace("\r", "")).replace("\n", ", ").strip()


class Speaker:
    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self.native = sys.platform == "darwin" and shutil.which("say") is not None
        self._voices: list[dict] | None = None

    def voices(self) -> list[dict]:
        if not self.native:
            return []
        if self._voices is None:
            out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
            vs = []
            for line in out.splitlines():
                m = re.match(r"^(.+?)\s{2,}([a-z]{2}[_-][A-Za-z]{2,})\s+#\s*(.*)$", line.strip())
                if m:
                    vs.append({"name": m.group(1).strip(), "lang": m.group(2), "sample": m.group(3)})
            self._voices = vs
        return self._voices

    def speak(self, text: str, voice: str = "", rate: int = 175) -> dict:
        text = clean_for_speech(text)
        if not text:
            return {"engine": "none"}
        if not self.native:
            return {"engine": "browser", "text": text}
        self.stop()
        cmd = ["say", "-r", str(int(rate))]
        if voice:
            cmd += ["-v", voice]
        with self._lock:
            self._proc = subprocess.Popen(cmd + ["--", text])
        return {"engine": "system"}

    def stop(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()
            self._proc = None

    def speaking(self) -> bool:
        with self._lock:
            return bool(self._proc and self._proc.poll() is None)
