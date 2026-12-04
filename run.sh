#!/bin/bash
# Drawing visual search: start the local server.   usage: bash run.sh   then open http://127.0.0.1:8860/
# Flow: add sheets -> box one thing on one of them -> SAM 3 searches every sheet (boxes scoring 0.30+) -> every box is
# compared with your box by the pair network -> check screen (grouped, closest first: tick / untick) -> marked-up
# sheets and counts are saved under app/work/exports/.
# Code: app/engine.py (search), app/review.py (grouping, plots, export), app/looks.py (pair network), app/server.py,
# app/index.html.
# Local only (127.0.0.1). Needs weights/sam3.pt (see the README) and the poppler tools pdftoppm and pdfinfo for PDFs.
# PYTHON=<path> picks the interpreter (default: python3 on the PATH, for example the one of your virtual environment).
# The computer must stay awake while a search runs; on macOS caffeinate does that.
# Do not run it together with another job on the same GPU: they would compete for its memory.
set -euo pipefail
cd "$(dirname "$0")/app"
export PYTORCH_ENABLE_MPS_FALLBACK=1
PY="${PYTHON:-python3}"
command -v pdftoppm >/dev/null || echo "warning: pdftoppm not found (install poppler): PDF sheets will not open, images will" >&2
if command -v caffeinate >/dev/null; then
  exec caffeinate -i "$PY" -B server.py
fi
exec "$PY" -B server.py
