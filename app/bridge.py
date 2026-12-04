"""Drawing visual search, the link from this computer to the search on a rented GPU (remote_gpu.py, deployed on Modal).

Run by engine.py as a child process, with the Python named in DVS_REMOTE_PYTHON (it needs the `modal` package and a
logged-in Modal account; the app's own Python does not need either).

usage: bridge.py ping                 -> one JSON line: the GPU and how long its model took to load (starts a container)
       bridge.py run <task dir>       -> reads <task dir>/tasks.json + the PNGs it names; calls the deployed Searcher on all
                                         tasks in parallel; prints one JSON line per finished task, then {"end": true}
A task = the strip, the example boxes on it, keep, half, and a few page pieces (see remote_gpu.py). Nothing else leaves
this computer. Errors are printed as {"error": "..."} and the exit code is 1.
"""

import json
import sys
from pathlib import Path

import modal


def say(d):
    print(json.dumps(d), flush=True)


try:
    S = modal.Cls.from_name("drawing-visual-search", "Searcher")()
    if sys.argv[1] == "ping":
        say(S.ping.remote())
    elif sys.argv[1] == "run":
        d = Path(sys.argv[2])
        spec = json.loads((d / "tasks.json").read_text())
        strip = (d / spec["strip"]).read_bytes()
        tasks = [{"strip": strip, "sboxes": spec["sboxes"], "keep": spec["keep"], "half": spec["half"],
                  "pages": [{"i": p["i"], "png": (d / p["file"]).read_bytes()} for p in t]} for t in spec["tasks"]]
        for r in S.run.map(tasks, order_outputs=False):
            say(r)
        say({"end": True})
    else:
        raise SystemExit("ping or run")
except Exception as e:
    say({"error": f"{type(e).__name__}: {str(e)[:400]}"})
    sys.exit(1)
