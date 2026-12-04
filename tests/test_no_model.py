"""Everything the app does WITHOUT SAM 3, on the public sample sheet: no checkpoint needed, nothing downloaded.

usage: python tests/test_no_model.py
       (needs pdftoppm / pdfinfo, and from requirements.txt only numpy, opencv-python, scipy, pillow and torch)

1. starts the server on a free local port, with a temporary work folder;
2. checks that a request with a foreign Host header is refused;
3. opens examples/ACP-STDEL101_lighting_plan.pdf through /api/open and asks /api/estimate for one boxed example;
4. builds a review from MADE-UP boxes (a grid of boxes on the sheet, plus the example's own box; not SAM's) with the
   pair network, reads it back through /api/review, saves judgements, and writes a take-off export.
It never calls /api/search, so SAM 3 is not loaded. Prints what each step returned and PASS or the failed check.
Does not check: the search, the page in a browser, or whether anything "found" is right (the boxes are made up).
"""

import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = tempfile.mkdtemp(prefix="dvs_test_")
os.environ["DVS_WORK"] = TMP
sys.path.insert(0, str(ROOT / "app"))
import server as SV  # noqa: E402

E, RV = SV.E, SV.RV
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    PORT = s.getsockname()[1]
SV.PORT, SV.OK_HOSTS = PORT, {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
URL = f"http://127.0.0.1:{PORT}"
srv = ThreadingHTTPServer(("127.0.0.1", PORT), SV.H)
threading.Thread(target=srv.serve_forever, daemon=True).start()


def call(path, body=None, headers=None):
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


fails = []


def check(what, ok):
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        fails.append(what)


try:
    with urllib.request.urlopen(URL + "/", timeout=30) as r:
        check("the page is served", r.status == 200 and b"<canvas" in r.read())
    try:
        call("/api/weights", headers={"Host": "evil.example:8860"})
        check("a foreign Host header is refused", False)
    except urllib.error.HTTPError as e:
        check("a foreign Host header is refused", e.code == 403)
    w = call("/api/weights")
    print("      checkpoints the server sees:", [(x["key"], "present" if x["ok"] else "absent") for x in w])
    check("the two checkpoint choices are listed", [x["key"] for x in w] == ["original", "tuned"])

    m = call("/api/open", {"path": str(ROOT / "examples/ACP-STDEL101_lighting_plan.pdf"), "page": 1})
    print(f"      sheet rendered: {m['w']} x {m['h']} px at {m['dpi']} dpi")
    check("the sample PDF opens", m["w"] > 2000 and m["h"] > 1000 and m["pages"] == 1)
    sid = m["sheet"]
    pick = {"sheet": sid, "cx": m["w"] * 0.5, "cy": m["h"] * 0.3, "w": 60.0, "h": 60.0, "angle": 0.0}
    est = call("/api/estimate", {"targets": [sid], "examples": [pick], "scale": "auto", "where": "local"})
    print(f"      estimate for one 60 px example: {est['pages']} search pages, about {est['seconds']} s on an Apple M4")
    check("the estimate counts search pages", est["pages"] > 0 and est["scale"] == 1.0)

    # made-up boxes: the example's own place, and a grid over the sheet (some on ink, some on paper)
    raw = [[pick["cx"] - 30, pick["cy"] - 30, pick["cx"] + 30, pick["cy"] + 30, 0.9, 0, 0]]
    for gy in range(1, 6):
        for gx in range(1, 9):
            x, y = m["w"] * gx / 9, m["h"] * gy / 6
            raw.append([x - 30, y - 30, x + 30, y + 30, 0.5, 0, 0])
    jid = "0123456789"
    E.put(E.WORK / "jobs" / f"{jid}.json", json.dumps({"req": {"examples": [pick]}, "scale": 1.0, "keep": 0.3, "targets": [sid],
                                                         "cancelled": False, "boxes": raw}))
    RV.build(E, jid, raw, [pick], [sid], 0.3)
    rev = call(f"/api/review?id={jid}")
    own = max(it[6] for it in rev["items"] if abs(it[1] - raw[0][0]) < 1 and abs(it[2] - raw[0][1]) < 1)
    print(f"      review: {rev['n']} boxes in {len(rev['clusters'])} groups; bands " + ", ".join(f"{b['name']} {b['n']}" for b in rev["bands"]))
    print(f"      the example's own box looks {own:.3f} like the example (pair network {rev['model']})")
    check("the review holds every made-up box", rev["n"] == len(raw) and sum(b["n"] for b in rev["bands"]) == rev["n"])
    check("the example's own box is the one that looks most like the example", own == max(it[6] for it in rev["items"]))
    check("the picture of the cut-outs exists", (E.WORK / "jobs" / f"{jid}_atlas.png").stat().st_size > 0)
    dec = [1 if it[6] >= 0.98 else -1 for it in rev["items"]]
    check("judgements are saved", call("/api/decisions", {"id": jid, "dec": dec}) == {"ok": True}
          and call(f"/api/review?id={jid}")["dec"] == dec)
    marks = [[0, *it[1:5], "found"] for it, d in zip(rev["items"], dec) if d > 0]
    out = call("/api/export_takeoff", {"sheets": [sid], "items": [{"name": "made-up item", "color": [255, 229, 102], "marks": marks}]})
    files = sorted(p.name for p in Path(out["folder"]).iterdir())
    print("      export:", ", ".join(files))
    check("the take-off export is written", {"all_sheets.pdf", "quantities.csv", "marks.csv", "takeoff.json"} <= set(files))
    qty = (Path(out["folder"]) / "quantities.csv").read_text().splitlines()
    check("quantities.csv counts the kept marks", qty[1].split(",")[1] == str(len(marks)))
finally:
    srv.shutdown()
    shutil.rmtree(TMP, ignore_errors=True)
print("PASS" if not fails else "FAILED: " + "; ".join(fails))
sys.exit(1 if fails else 0)
