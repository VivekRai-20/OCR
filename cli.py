"""Command-line / batch OCR (same engine as the GUI).

    python cli.py input.pdf -o output/ -f docx xlsx pdf txt
    python cli.py scans_folder -o output/ --mode handwritten
    python cli.py photo.jpg --enhance on --patram hand poor cells
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocrapp.engine import OCREngine  # noqa: E402
from ocrapp.exporters import EXPORTERS, export  # noqa: E402
from ocrapp.imaging import SUPPORTED  # noqa: E402
from ocrapp.settings import OCRSettings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline OCR")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", default="output")
    ap.add_argument("-f", "--formats", nargs="+", default=["txt", "json"], choices=sorted(EXPORTERS))
    ap.add_argument("--mode", choices=["auto", "printed", "handwritten", "formula"])
    ap.add_argument("--no-layout", action="store_true")
    ap.add_argument("--no-orient", action="store_true")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--enhance", choices=["off", "auto", "on"], help="scan cleanup (default: settings)")
    ap.add_argument("--dewarp", action="store_true", help="flatten curled pages (UVDoc model)")
    ap.add_argument("--patram", nargs="*", metavar="TASK",
                    help="use Patram for these tasks: hand poor clean cells lines tables formulas "
                         "(no TASK = the tasks ticked in the settings); --no-patram switches it off")
    ap.add_argument("--no-patram", action="store_true")
    ap.add_argument("--patram-precision", choices=["auto", "bf16", "int8", "nf4"])
    a = ap.parse_args()

    s = OCRSettings.load()
    if a.mode:
        s.mode = a.mode
    if a.no_layout:
        s.layout = False
    if a.no_orient:
        s.auto_orient = False
    if a.no_deskew:
        s.deskew = False
    if a.enhance:
        s.enhance = a.enhance
    if a.dewarp:
        s.dewarp = True
    if a.no_patram:
        s.use_patram = False
    elif a.patram is not None:
        s.use_patram = True
        if a.patram:
            tasks = {"hand": "patram_hand_pages", "poor": "patram_poor_pages", "clean": "patram_clean_pages",
                     "cells": "patram_cells", "lines": "patram_lines", "tables": "patram_tables",
                     "formulas": "patram_formulas"}
            bad = [t for t in a.patram if t not in tasks]
            if bad:
                ap.error(f"unknown Patram task(s): {bad}; choose from {sorted(tasks)}")
            for t, attr in tasks.items():
                setattr(s, attr, t in a.patram)
    if a.patram_precision:
        s.patram_precision = a.patram_precision
    eng = OCREngine(s)
    files: list[Path] = []
    for i in a.inputs:
        p = Path(i)
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED) if p.is_dir() else [p]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        doc = eng.process_file(str(f), progress=lambda m, x: print(f"\r{f.name}: {m:<50}", end="", flush=True))
        print()
        for fmt in a.formats:
            dest = out / f"{f.stem}.{EXPORTERS[fmt][1]}"
            export(doc, fmt, dest)
            print("  ->", dest)
        for p in doc.pages:
            for n in p.notes:
                print(f"  page {p.index + 1}: {n}")
    eng.close()


if __name__ == "__main__":
    main()
