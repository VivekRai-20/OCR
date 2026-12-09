"""Download everything Patram needs, on a PC WITH internet. Copy the OCR folder
(or just models/patram, models/preprocess and wheels/patram) to the offline PC
afterwards, then run install_patram.bat there.

    python tools/fetch_patram.py --token hf_xxx          # model + wheels + UVDoc
    python tools/fetch_patram.py --token hf_xxx --model-only
    python tools/fetch_patram.py --wheels-only

The model repository is gated: sign in at huggingface.co, open
https://huggingface.co/bharatgenai/Patram1.5-7B, accept the conditions (access
is immediate), and create a read token under Settings > Access Tokens.
About 16 GB for the model and about 3.5 GB for the wheels.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "bharatgenai/Patram1.5-7B"
MODEL_DIR = ROOT / "models" / "patram" / "Patram1.5-7B"
WHEELS = ROOT / "wheels" / "patram"
REQS = ROOT / "patram" / "requirements-patram.txt"
UVDOC_REPO, UVDOC_FILE = "monkt/paddleocr-onnx", "preprocessing/doc-unwarping/UVDoc.onnx"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"


def fetch_model(token: str | None) -> None:
    from huggingface_hub import snapshot_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO} to {MODEL_DIR} (about 16 GB) ...")
    try:
        snapshot_download(REPO, local_dir=str(MODEL_DIR), token=token or None)
    except Exception as e:
        msg = str(e)
        if "401" in msg or "403" in msg or "gated" in msg.lower() or "restricted" in msg.lower():
            sys.exit("Access refused by Hugging Face. Check that you accepted the conditions on\n"
                     f"https://huggingface.co/{REPO} with the same account, and that the token is a READ token.")
        raise
    print("Model done.")


def fetch_uvdoc() -> None:
    from huggingface_hub import hf_hub_download

    dest = ROOT / "models" / "preprocess"
    dest.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(UVDOC_REPO, UVDOC_FILE, local_dir=str(dest / "_dl"))
    Path(p).replace(dest / "UVDoc.onnx")
    print("UVDoc (page flattening) model:", dest / "UVDoc.onnx")


def fetch_wheels(python_version: str = "312") -> None:
    WHEELS.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pip", "download", "-r", str(REQS), "-d", str(WHEELS),
           "--only-binary=:all:", "--platform", "win_amd64", "--python-version", python_version,
           "--implementation", "cp", "--extra-index-url", TORCH_INDEX]
    print(" ".join(cmd))
    subprocess.check_call(cmd)
    print("Wheels in", WHEELS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", help="Hugging Face read token (the model is gated)")
    ap.add_argument("--model-only", action="store_true")
    ap.add_argument("--wheels-only", action="store_true")
    ap.add_argument("--no-uvdoc", action="store_true")
    a = ap.parse_args()
    if not a.wheels_only:
        fetch_model(a.token)
        if not a.no_uvdoc:
            try:
                fetch_uvdoc()
            except Exception as e:
                print("UVDoc download failed (optional):", e)
    if not a.model_only:
        fetch_wheels()


if __name__ == "__main__":
    main()
