"""
Optional AI reader: BharatGen Patram 1.5 (7.8B document vision-language model,
Apache 2.0), stored in models/patram/Patram1.5-7B.

Patram runs in its own Python environment (.venv-patram, made by
install_patram.bat) because its model code needs older transformers/torch
than the app. The app starts patram/worker.py there once and keeps it running;
pages and crops are passed as PNG files in a temporary folder. If Patram is not
installed, or fails, the app carries on exactly as without it.

Where Patram is used is chosen per task in the settings (see OCRSettings,
patram_*): whole handwritten pages, whole poor-quality pages, whole clean
printed pages, ruled-table cells, doubtful lines, borderless tables and
formulas. Each one can be switched on or off on its own.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .paths import MODELS, ROOT, USER

PATRAM_DIR = MODELS / "patram"
DEFAULT = "Patram1.5-7B"
WORKER = ROOT / "patram" / "worker.py"
LOG = USER / "patram.log"

PROMPTS = {
    "text": ("Convert this document page to Markdown. Transcribe every word exactly as written, in reading "
             "order, including handwritten text, numbers, units and symbols. Use # for headings, HTML <table> "
             "markup for tables (keep empty cells empty, use rowspan/colspan for merged cells) and LaTeX "
             "between $$ and $$ for equations. Do not summarise, translate, correct spelling or add anything. "
             "Write [illegible] for text that cannot be read."),
    "line": ("Transcribe the text in this image exactly as written, including numbers, units and symbols. "
             "Output only the text, on one line, with no explanation. If there is no readable text, output "
             "nothing."),
    "formula": ("Write the mathematical or chemical expression in this image as LaTeX. Output only the LaTeX, "
                "without $ signs or explanation."),
    "table": ("Convert the table in this image to an HTML <table>. Transcribe every cell exactly as written, "
              "keep empty cells empty and use rowspan/colspan for merged cells. Output only the HTML."),
}


def venv_python() -> Optional[Path]:
    env = os.environ.get("PATRAM_PYTHON")
    if env and Path(env).exists():
        return Path(env)
    for p in (ROOT / ".venv-patram" / "Scripts" / "python.exe", ROOT / ".venv-patram" / "bin" / "python"):
        if p.exists():
            return p
    return None


def model_dir(name: str = DEFAULT) -> Path:
    return PATRAM_DIR / name


def status(name: str = DEFAULT) -> str:
    """'' when Patram can be used, otherwise the reason it cannot."""
    d = model_dir(name)
    if not ((d / "config.json").exists() and any(d.glob("*.safetensors"))):
        return f"Patram model not found in {d} (see README: Patram setup)"
    if venv_python() is None:
        return "Patram environment .venv-patram is not installed (run install_patram.bat)"
    if not WORKER.exists():
        return f"{WORKER} is missing"
    return ""


def available(name: str = DEFAULT) -> bool:
    return status(name) == ""


class PatramError(RuntimeError):
    pass


class PatramReader:
    """Same interface as vlm.PageReader (read(img, task, max_new_tokens) -> text),
    plus read_crop() for lines / cells and confidences from the token probabilities."""

    name = "Patram"

    def __init__(self, device: str = "auto", max_side: int = 1600, precision: str = "auto",
                 model: str = DEFAULT, load_timeout: float = 1800) -> None:
        py = venv_python()
        if py is None or status(model):
            raise PatramError(status(model) or "Patram environment missing")
        self.max_side = max_side
        self.tmp = Path(tempfile.mkdtemp(prefix="patram_"))
        self._n = 0
        self._log = open(LOG, "a", encoding="utf-8", errors="replace")
        self._log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} starting Patram ====\n")
        self._log.flush()
        env = dict(os.environ)
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        for k in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(k, None)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        self.proc = subprocess.Popen([str(py), "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self._log, cwd=str(ROOT / "patram"), env=env, text=True,
                                     encoding="utf-8", bufsize=1, creationflags=flags)
        self._q: "queue.Queue[str]" = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self._get(120)  # ready
        info = self._call({"cmd": "load", "model": str(model_dir(model)), "device": device,
                           "precision": precision}, load_timeout)
        self.device = info.get("device", "cpu")
        self.precision = info.get("precision", "")
        self.last: dict = {}

    # ---------------------------------------------------------------- protocol
    def _pump(self) -> None:
        for line in self.proc.stdout:  # type: ignore[union-attr]
            self._q.put(line)
        self._q.put("")

    def _get(self, timeout: float) -> dict:
        try:
            line = self._q.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise PatramError(f"Patram did not answer within {timeout:.0f} s")
        if not line:
            raise PatramError(f"Patram stopped (see {LOG})")
        return json.loads(line)

    def _call(self, req: dict, timeout: float) -> dict:
        if self.proc.poll() is not None:
            raise PatramError(f"Patram is not running (see {LOG})")
        self.proc.stdin.write(json.dumps(req) + "\n")  # type: ignore[union-attr]
        self.proc.stdin.flush()  # type: ignore[union-attr]
        r = self._get(timeout)
        if not r.get("ok"):
            raise PatramError(r.get("error", "Patram failed"))
        return r

    def _image(self, img: np.ndarray) -> str:
        self._n += 1
        p = self.tmp / f"img{self._n % 8}.png"
        ok, enc = cv2.imencode(".png", img)
        enc.tofile(str(p))
        return str(p)

    # ------------------------------------------------------------------ reading
    def read(self, img_bgr: np.ndarray, task: str = "text", max_new_tokens: int = 4096) -> str:
        prompt = PROMPTS.get(task, task)
        timeout = 120 + max_new_tokens * 1.5  # generous: CPU offload can be slow
        r = self._call({"cmd": "read", "image": self._image(img_bgr), "prompt": prompt,
                        "max_new_tokens": max_new_tokens, "max_side": self.max_side}, timeout)
        self.last = r
        from .vlm import _strip_loop

        return _strip_loop(r.get("text", "").strip())

    def read_crop(self, crop: np.ndarray, task: str = "line", max_new_tokens: int = 96) -> tuple[str, float]:
        """A line, word or table cell: padded with white and enlarged so small print
        is legible to the model. Returns (text, confidence 0..1)."""
        h, w = crop.shape[:2]
        if h < 48:
            f = 48 / max(h, 1)
            crop = cv2.resize(crop, (max(1, int(w * f)), 48), interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        text = self.read(crop, task, max_new_tokens)
        text = text.replace("\n", " ").strip()
        if text.lower().strip("[]. ") in ("illegible", "none", "empty", "no text", "no readable text"):
            text = ""
        return text, float(self.last.get("conf", 0.0))

    def line_confidences(self) -> dict[str, float]:
        """Confidence of every output line of the last read, keyed by its plain text."""
        from .vlm import _plain

        out: dict[str, float] = {}
        for t, c in self.last.get("line_conf", []) or []:
            out[_plain(t)] = float(c)
        return out

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write('{"cmd": "quit"}\n')  # type: ignore[union-attr]
                    self.proc.stdin.flush()  # type: ignore[union-attr]
                    self.proc.wait(10)
                except Exception:
                    self.proc.kill()
        finally:
            try:
                self._log.close()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
