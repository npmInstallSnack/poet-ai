"""Run training (and data preparation) as a child process and turn its printed log into numbers for the UI.

The app never imports the trainer: it launches `python -m ovid train ...` exactly like you would in a terminal, so the
UI and the command line always behave the same, and closing the app window cannot corrupt a half-finished tensor.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque

from ..paths import ROOT

STEP = re.compile(r"step\s+(\d+)/(\d+) \| loss ([\d.]+|nan|inf) \| lr ([\d.e+-]+) \| ([\d.]+)s/step \| ([\d.]+)k tok/s.*?\| ([\d.]+) min")
VAL = re.compile(r">> val mix ([\d.]+)")
FINAL = re.compile(r"final val mix ([\d.]+)")
STAGE = re.compile(r"=== stage: (\w+)\s+preset: (\w+)\s+device: (\w+)\s+precision: (\w+)")
PARAMS = re.compile(r"params ([\d.]+) M \| block (\d+) \| batch ([\dx ]+)")


class Job:
    """One or more commands run one after the other (e.g. pretrain, then chat fine-tune)."""

    def __init__(self, kind: str, title: str, cmds: list[list[str]], env_extra: dict | None = None):
        self.id = uuid.uuid4().hex[:10]
        self.kind, self.title, self.cmds = kind, title, cmds
        self.env_extra = env_extra or {}
        self.status = "running"                 # running | done | failed | stopped
        self.started = time.time()
        self.ended: float | None = None
        self.log: deque[str] = deque(maxlen=4000)
        self.log_n = 0                          # total lines ever, so the UI can ask for "lines after N"
        self.points: list[dict] = []
        self.evals: list[dict] = []
        self.stage = ""
        self.preset = ""
        self.device = ""
        self.precision = ""
        self.info = ""
        self.step = self.total = 0
        self.loss = self.lr = self.tps = self.minutes = self.sec_step = None
        self.cmd_index = 0
        self.last_val: float | None = None
        self.final: dict = {}
        self._procs: list[subprocess.Popen] = []
        self._stop = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "Job":
        self._thread.start()
        return self

    # ------------------------------------------------------------------------------------
    def _line(self, line: str) -> None:
        line = line.rstrip("\n")
        with self._lock:
            self.log.append(line)
            self.log_n += 1
        if m := STAGE.search(line):
            self.stage, self.preset, self.device, self.precision = m.groups()
            self.step = self.total = 0
        elif m := PARAMS.search(line):
            self.info = f"{m.group(1)} M parameters, context {m.group(2)}, batch {m.group(3).strip()}"
        elif m := STEP.search(line):
            step, total = int(m.group(1)), int(m.group(2))
            try:
                loss = float(m.group(3))
            except ValueError:
                loss = None
            with self._lock:
                self.step, self.total = step, total
                self.loss, self.lr = loss, float(m.group(4))
                self.sec_step, self.tps, self.minutes = float(m.group(5)), float(m.group(6)) * 1000.0, float(m.group(7))   # the log says "1.2k tok/s"
                self.points.append({"stage": self.stage, "step": step, "total": total, "loss": loss,
                                    "lr": self.lr, "tps": self.tps, "min": self.minutes})
        elif m := VAL.search(line):
            self.last_val = float(m.group(1))
            with self._lock:
                self.evals.append({"stage": self.stage, "step": self.step, "val": self.last_val})
        elif m := FINAL.search(line):
            self.final = {"val": float(m.group(1)), "stage": self.stage, "step": self.step}

    def _run(self) -> None:
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **self.env_extra)
        ok = True
        for i, cmd in enumerate(self.cmds):
            if self._stop:
                break
            self.cmd_index = i
            self._line(f"$ {' '.join(cmd)}")
            try:
                p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, errors="replace")
            except OSError as e:
                self._line(f"could not start: {e}")
                ok = False
                break
            self._procs.append(p)
            for line in p.stdout:
                self._line(line)
            p.wait()
            if p.returncode != 0 and not self._stop:
                self._line(f"[exit code {p.returncode}]")
                ok = False
                break
        self.ended = time.time()
        self.status = "stopped" if self._stop else ("done" if ok else "failed")
        if self.loss is not None and not self.final:
            self.final = {"val": self.last_val, "stage": self.stage, "step": self.step}
        self.final["loss"] = self.loss

    def stop(self) -> None:
        self._stop = True
        for p in self._procs:
            if p.poll() is None:
                p.terminate()

    # ------------------------------------------------------------------------------------
    def snapshot(self, point_cursor: int = 0, eval_cursor: int = 0, log_cursor: int = 0) -> dict:
        with self._lock:
            lines_new = self.log_n - log_cursor
            lines = list(self.log)[-lines_new:] if lines_new > 0 else []
            eta = None
            if self.sec_step and self.total and self.status == "running":
                eta = max(0.0, (self.total - self.step) * self.sec_step / 60)
            return {
                "id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
                "stage": self.stage, "preset": self.preset, "device": self.device, "precision": self.precision,
                "info": self.info, "step": self.step, "total": self.total, "loss": self.loss, "lr": self.lr,
                "tps": self.tps, "minutes": self.minutes, "eta": eta, "val": self.last_val,
                "started": self.started, "ended": self.ended, "cmd_index": self.cmd_index, "n_cmds": len(self.cmds),
                "points": self.points[point_cursor:], "n_points": len(self.points),
                "evals": self.evals[eval_cursor:], "n_evals": len(self.evals),
                "lines": lines, "n_lines": self.log_n, "final": self.final,
            }

    def summary(self, max_points: int = 600) -> dict:
        pts = self.points
        if len(pts) > max_points:
            stride = len(pts) / max_points
            pts = [pts[int(i * stride)] for i in range(max_points)] + [pts[-1]]
        return {"id": self.id, "title": self.title, "kind": self.kind, "status": self.status,
                "started": self.started, "ended": self.ended, "preset": self.preset, "final": self.final,
                "points": pts, "evals": self.evals, "log": list(self.log)[-300:],
                "cmd": " && ".join(" ".join(c) for c in self.cmds)}


def python_cmd(*args: str) -> list[str]:
    return [sys.executable, "-u", "-m", "ovid", *args]
