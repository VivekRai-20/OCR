"""
Patram worker: runs BharatGen Patram 1.5 (7.8B document vision-language model)
in its own Python environment (.venv-patram), separate from the app, because
Patram's model code needs transformers 4.57 / torch 2.10 while the app uses
newer versions.

The app starts this script once and talks to it over stdin/stdout, one JSON
object per line:

  -> {"cmd": "load", "model": "<folder>", "device": "auto|cuda|cpu", "precision": "auto|bf16|int8|nf4"}
  <- {"ok": true, "device": "cuda", "precision": "int8", "vram_gb": 16.0, "seconds": 41.2}
  -> {"cmd": "read", "image": "<png path>", "prompt": "...", "max_new_tokens": 4096, "max_side": 1600}
  <- {"ok": true, "text": "...", "conf": 0.97, "line_conf": [["line text", 0.98], ...], "seconds": 12.3}
  -> {"cmd": "quit"}

Everything is offline: the model is loaded from a local folder only.
Run "python worker.py --selftest <model folder> <image>" to check an installation.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# A small pure-Python torchvision stand-in (see shim/torchvision): the real one has a
# native extension that Windows Application Control can block.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shim"))

# stdout carries the protocol only; libraries print to stderr
_OUT = sys.stdout
sys.stdout = sys.stderr

# Keep the vision tower, projector and output head in bf16 when quantising:
# reading small print depends on them and they are a small part of the model.
SKIP_QUANT = ["vision", "visual", "siglip", "projector", "mm_proj", "multi_modal", "connector", "lm_head"]

STATE: dict = {}


def send(obj: dict) -> None:
    _OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _OUT.flush()


def _vram_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1024 ** 3


def load(model_dir: str, device: str = "auto", precision: str = "auto") -> dict:
    if os.environ.get("PATRAM_FAKE"):  # plumbing tests without the model
        STATE.update(fake=True, device="cpu", precision="fake")
        return {"ok": True, "device": "cpu", "precision": "fake", "vram_gb": 0, "seconds": 0}
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    vram = _vram_gb() if device == "cuda" else 0.0
    if device == "cuda" and vram < 7.5:
        raise RuntimeError(f"this PC's GPU ({torch.cuda.get_device_name(0)}, {vram:.0f} GB) is too small for Patram: "
                           "it needs 8 GB or more (16 GB recommended)")
    if device == "cpu":
        import psutil

        ram = psutil.virtual_memory().total / 1024 ** 3
        if ram < 24:
            raise RuntimeError(f"no usable GPU and only {ram:.0f} GB RAM: Patram needs a GPU with 8 GB+ "
                               "or at least 24 GB RAM to run on the CPU")
        precision = "bf16"
    elif precision == "auto":
        # bf16 weights are ~15.6 GB; they fit with room to work only on >= 20 GB cards.
        # 8-bit is close to bf16 in accuracy and needs ~9 GB.
        if vram >= 20:
            precision = "bf16"
        else:
            try:
                import bitsandbytes  # noqa: F401

                precision = "int8"
            except Exception:
                precision = "bf16"  # bf16 with the part that does not fit kept in RAM

    kw: dict = dict(trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16)
    if device == "cpu":
        kw["device_map"] = "cpu"
    elif precision in ("int8", "nf4"):
        from transformers import BitsAndBytesConfig

        if precision == "int8":
            q = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=SKIP_QUANT)
        else:
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=SKIP_QUANT)
        kw["quantization_config"] = q
        kw["device_map"] = {"": 0}
    else:  # bf16 on the GPU; layers that do not fit stay in RAM (exact, slower)
        kw["device_map"] = "auto"
        kw["max_memory"] = {0: f"{max(1.0, vram - 2.5):.1f}GiB", "cpu": "200GiB"}

    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(model_dir, **kw).eval()
    STATE.update(processor=processor, model=model, device=device, precision=precision)
    return {"ok": True, "device": device, "precision": precision, "vram_gb": round(vram, 1),
            "seconds": round(time.time() - t0, 1)}


class _ProbRecorder:
    """Logits processor that records the probability of the greedy token at every
    step (cheap: no full score tensors are kept)."""

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.probs: list[float] = []

    def __call__(self, input_ids, scores):
        import torch

        p = torch.softmax(scores[0].float(), dim=-1)
        v, i = torch.max(p, dim=-1)
        self.ids.append(int(i))
        self.probs.append(float(v))
        return scores


def _inputs(image, prompt: str):
    import torch

    proc, model = STATE["processor"], STATE["model"]
    msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    try:
        inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                          return_tensors="pt")
        if "pixel_values" not in inputs:
            raise ValueError("chat template did not add the image")
    except Exception:
        tmsgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(tmsgs, add_generation_prompt=True, tokenize=False)
        inputs = proc(text=[text], images=[image], return_tensors="pt")
    dev = next(model.parameters()).device if STATE["device"] == "cpu" else torch.device("cuda:0")
    out = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            v = v.to(dev)
            if v.is_floating_point():
                v = v.to(torch.bfloat16)
        out[k] = v
    return out


def read(image_path: str, prompt: str, max_new_tokens: int = 4096, max_side: int = 1600) -> dict:
    if STATE.get("fake"):  # tests: echo a canned answer chosen by the prompt
        from pathlib import Path

        fake = json.loads(Path(os.environ["PATRAM_FAKE"]).read_text(encoding="utf-8"))
        key = next((k for k in fake if k in prompt), "default")
        text = fake.get(key, "")
        return {"ok": True, "text": text, "conf": 0.9, "line_conf": [[l, 0.9] for l in text.splitlines() if l.strip()],
                "tokens": 1, "seconds": 0.01}
    import torch
    from PIL import Image
    from transformers import LogitsProcessorList

    t0 = time.time()
    proc, model = STATE["processor"], STATE["model"]
    img = Image.open(image_path).convert("RGB")
    if max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    inputs = _inputs(img, prompt)
    rec = _ProbRecorder()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             logits_processor=LogitsProcessorList([rec]))
    n_in = inputs["input_ids"].shape[1]
    gen = out[0][n_in:]
    tok = getattr(proc, "tokenizer", proc)
    text = tok.decode(gen, skip_special_tokens=True).strip()
    line_conf = _line_conf(tok, rec)
    probs = [p for p in rec.probs if p > 0]
    conf = math.exp(sum(math.log(p) for p in probs) / len(probs)) if probs else 0.0
    del inputs, out
    if STATE["device"] == "cuda":
        torch.cuda.empty_cache()
    return {"ok": True, "text": text, "conf": round(conf, 4), "line_conf": line_conf,
            "tokens": len(rec.ids), "seconds": round(time.time() - t0, 2)}


def _line_conf(tok, rec: _ProbRecorder) -> list:
    """[(line text, geometric-mean token probability)] for every output line."""
    special = set(getattr(tok, "all_special_ids", []) or [])
    lines, cur_ids, cur_lp = [], [], []

    def close():
        if cur_ids:
            t = tok.decode(cur_ids, skip_special_tokens=True).strip()
            if t:
                lines.append([t, round(math.exp(sum(cur_lp) / len(cur_lp)), 4)])

    for i, p in zip(rec.ids, rec.probs):
        if i in special:
            continue
        piece = tok.decode([i], skip_special_tokens=True)
        if "\n" in piece:
            close()
            cur_ids, cur_lp = [], []
            continue
        cur_ids.append(i)
        cur_lp.append(math.log(max(p, 1e-9)))
    close()
    return lines


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        model_dir, image = sys.argv[2], sys.argv[3]
        print(json.dumps(load(model_dir, "auto", sys.argv[4] if len(sys.argv) > 4 else "auto")), file=sys.stderr)
        r = read(image, "Convert this document page to Markdown. Transcribe every word exactly as written.", 1024)
        print(r["text"], file=sys.stderr)
        print(f"\nconfidence {r['conf']:.3f}, {r['tokens']} tokens in {r['seconds']} s", file=sys.stderr)
        return
    send({"ok": True, "ready": True, "pid": os.getpid()})
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            cmd = req.get("cmd")
            if cmd == "quit":
                send({"ok": True})
                break
            if cmd == "load":
                send(load(req["model"], req.get("device", "auto"), req.get("precision", "auto")))
            elif cmd == "read":
                send(read(req["image"], req["prompt"], int(req.get("max_new_tokens", 4096)),
                          int(req.get("max_side", 1600))))
            elif cmd == "ping":
                send({"ok": True})
            else:
                send({"ok": False, "error": f"unknown command {cmd}"})
        except Exception as e:  # report, keep serving
            err = f"{type(e).__name__}: {e}"
            if "out of memory" in str(e).lower():
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass
            send({"ok": False, "error": err, "trace": traceback.format_exc()[-2000:]})


if __name__ == "__main__":
    main()
