"""The benchmark the eval scripts read, and the fixed DEV / TEST split of its units.

The benchmark itself is NOT in this repository: its drawings are third-party (see "Data and licences" in the README).
Any labelled set in this layout works:

  <bench>/tasks.json    {"jobs": [job, ...], "images": {file: {"source": str, "w": int, "h": int}}}
      job = {"job": str, "source": drawing-set key (for example "fpc", "pid"),
             "label":   {"file": image name, "instances": [{"box": [x0, y0, x1, y1], "cls": type key}, ...]},
             "classes": [{"cls": type key, "name": str, "examples": [box, box, box]}],   boxes on the label image
             "search":  [{"file": image name, "instances": [... every labelled instance, of any type ...]}]}
  <bench>/images/*.png  grayscale, black ink on white

Where things are (environment variables, with their defaults):
  DVS_BENCH      the benchmark folder                           eval/bench
  DVS_UNITS      units.json written by sam_many.py              eval/runs/units.json
  DVS_SAM_PREDS  SAM 3's boxes written by sam_many.py           eval/runs/sam_preds.json

A UNIT = one labelled image with every symbol type asked on it, and its searched images (sam_many.derive_units).
Split (fixed before any result was read): within each drawing set, units sorted by name, even positions = DEV (every
choice is made there), odd positions = TEST (reported once).
Does not check: that the files exist (the script that reads them stops with the missing path).
"""

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = Path(os.environ.get("DVS_BENCH", HERE / "bench")).expanduser()
UNITS = Path(os.environ.get("DVS_UNITS", HERE / "runs/units.json")).expanduser()
SAM_PREDS = Path(os.environ.get("DVS_SAM_PREDS", HERE / "runs/sam_preds.json")).expanduser()


def units():
    return {u["unit"]: u for u in json.loads(UNITS.read_text())["units"]}


def split():
    """-> {unit: "dev" | "test"}: within each drawing set, units by name, even positions dev, odd test."""
    out, by = {}, {}
    for u in units().values():
        by.setdefault(u["source"], []).append(u["unit"])
    for src, us in by.items():
        for i, k in enumerate(sorted(us)):
            out[k] = "dev" if i % 2 == 0 else "test"
    return out
