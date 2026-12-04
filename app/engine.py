"""Drawing visual search, engine: render a sheet, build SAM 3 search pages from boxed examples, run the search.

How a search is asked: the boxed example crops are pasted in a strip on top of a 1,008 px page, a piece of the sheet
goes below, SAM 3 is asked "find more like this box" once per example, and every box whose centre lies under the strip
and scores at least req["keep"] is kept. This is the page layout of the benchmark runs (eval/sam_many.py), with these
deliberate differences:
  * the examples may come from a sheet other than the one searched (each keeps its own sheet);
  * the whole sheet may be shrunk first (scale S) so fewer pages are needed; boxes are returned in the sheet's own pixels;
  * an optional search region limits the pages (and the boxes kept);
  * pages are read densest-first and the boxes are published page by page, so the browser shows them as they come;
  * MANY sheets can be searched in one go (req["targets"]); every box carries the index of its sheet;
  * only the feature level the detector reads is computed (the SAM 2 neck and the two high-resolution levels are for
    masks, which are not used): on the public test pages the boxes were IDENTICAL and the search about 4% faster;
  * optional 16-bit floats (req["half"]): about 25% faster, SAM scores moved by up to 0.01 on the public test pages;
  * a page is skipped as blank only when under 0.05% of it is darker than 250 (an older rule, "0.2% darker than 128",
    skipped pages holding only faint or thin grey lines: see FINDINGS.md).
READ-ONCE (req["once"], off unless asked): the backbone reads plain pages of a sheet (no strip) once and the page
readings are kept under work/feats (2.6 MB a page); the example is read on one page of its own (the strip above the
densest piece of the first sheet), its prompt tokens are kept, and the question is asked on the stored readings. A later
search on the same sheets costs only the questions (about 4 times faster). It is NOT the benchmark's method: on public
sheets it found the same symbols but SAM returned about 6 times more wrong boxes; the look network (review.py) puts
those in the far-off bands.
WHERE (req["where"]): "local" = everything on this computer (weights are local files, no network call). "remote" = the
page step (backbone + questions) runs on a rented cloud GPU (remote_gpu.py, reached through bridge.py; not with
read-once): this computer cuts the pages and sends the strip and the page pieces (gray PNG), boxes come back;
rendering, the review and everything saved stay here. The pieces of every searched sheet leave this computer.
WEIGHTS: no SAM 3 checkpoint is part of this repository. The official `sam3.pt` goes in ../weights/ (the README says
how to get it); an optional checkpoint of your own in the same format goes in ../weights/sam3_tuned.pt. The environment
variable DVS_WEIGHTS names another folder.
Does not check: anything about right or wrong (there is no answer key here: the person looks).
"""

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)
PAGE, FLOOR, KEEP, GAP, MARGIN = 1008, 0.05, 0.10, 8, 10
KEEP_DEFAULT = 0.30                                       # boxes kept from a search: SAM score at least this (req["keep"])
INK_LEVEL, INK_SHARE = 250, 0.0005                        # a page is blank when under this share of it is darker than INK_LEVEL
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = Path(os.environ.get("DVS_WORK", HERE / "work")).expanduser()   # everything the app writes; DVS_WORK moves it
for d in ("sheets", "uploads", "jobs", "exports", "feats"):
    (WORK / d).mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR = Path(os.environ.get("DVS_WEIGHTS", ROOT / "weights")).expanduser()
WEIGHTS = {
    "original": ("SAM 3 (official checkpoint)", WEIGHTS_DIR / "sam3.pt"),
    "tuned": ("Your own fine-tuned SAM 3 (optional)", WEIGHTS_DIR / "sam3_tuned.pt"),
}
DEFAULT_WEIGHTS = "original"
REMOTE_PER_TASK = 8                                       # page pieces per remote call (a call = one batch of work for one GPU)
REMOTE_SEC_PAGE, REMOTE_COLD = 0.3, 30                    # 19 Nov 2026, one L40S, 32-bit: 48 pages in 17 s end to end; cold start about 26 s


def remote_python():
    """The Python that runs bridge.py (it needs the `modal` client and a logged-in account): the path in the environment
    variable DVS_REMOTE_PYTHON, or None when the remote search is not set up."""
    p = os.environ.get("DVS_REMOTE_PYTHON")
    return Path(p).expanduser() if p and Path(p).expanduser().exists() else None


def device_name():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MAX_SIDE = 9000                                           # a rendered PDF page is at most this long, in pixels


def put(path, text):
    """Write a file in one step (the page may read it while a search is still writing: never a half-written file)."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# ------------------------------------------------------------------ sheets
def _sid(*parts):
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def pdf_info(path):
    out = subprocess.run(["pdfinfo", "-f", "1", "-l", "9999", str(path)], capture_output=True, text=True, timeout=60).stdout
    pages = re.search(r"Pages:\s+(\d+)", out)
    sizes = {int(m.group(1)): (float(m.group(2)), float(m.group(3))) for m in re.finditer(r"Page\s+(\d+)\s+size:\s+([\d.]+) x ([\d.]+) pts", out)}
    if not pages:
        raise ValueError("not a readable PDF")
    return int(pages.group(1)), sizes


def open_sheet(path, page=1):
    """Render (or load) one page / image as a grayscale PNG under work/sheets. -> meta dict."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError(f"no such file: {p}")
    st = p.stat()
    sid = _sid(p.resolve(), st.st_mtime_ns, st.st_size, page)
    png, meta_f = WORK / "sheets" / f"{sid}.png", WORK / "sheets" / f"{sid}.json"
    if png.exists() and meta_f.exists() and (WORK / "sheets" / f"{sid}_t.jpg").exists():
        return json.loads(meta_f.read_text())
    n_pages, dpi = 1, None
    if p.suffix.lower() == ".pdf":
        n_pages, sizes = pdf_info(p)
        if not 1 <= page <= n_pages:
            raise ValueError(f"page {page} is not in this PDF (1 to {n_pages})")
        w_pt, h_pt = sizes.get(page, (2384.0, 1684.0))
        dpi = max(30, min(300, int(MAX_SIDE / (max(w_pt, h_pt) / 72))))
        stem = str(WORK / "sheets" / sid)
        r = subprocess.run(["pdftoppm", "-r", str(dpi), "-f", str(page), "-l", str(page), "-gray", "-png", "-singlefile",
                            "-thinlinemode", "solid", str(p), stem], capture_output=True, text=True, timeout=900)
        if r.returncode or not png.exists():
            raise ValueError("could not render this page: " + (r.stderr or "")[:200])
    elif p.suffix.lower() in IMG_EXT:
        os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2 ** 40))
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise ValueError("could not read this image")
        cv2.imwrite(str(png), im)
    else:
        raise ValueError("a PDF or an image file (png, jpg, tif) is needed")
    im = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    f = 360 / max(im.shape)
    cv2.imwrite(str(WORK / "sheets" / f"{sid}_t.jpg"), cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im, [cv2.IMWRITE_JPEG_QUALITY, 82])
    meta = {"sheet": sid, "name": p.name, "path": str(p), "page": page, "pages": n_pages, "dpi": dpi, "w": int(im.shape[1]), "h": int(im.shape[0])}
    meta_f.write_text(json.dumps(meta))
    return meta


def sheet_meta(sid):
    f = WORK / "sheets" / f"{sid}.json"
    if not f.exists() or not re.fullmatch(r"[0-9a-f]{12}", sid):
        raise ValueError("unknown sheet")
    return json.loads(f.read_text())


_cache, _cache_lock = {}, threading.Lock()


def gray(sid, S=1.0):
    """The sheet as gray uint8, shrunk by S (cached, at most 6 kept)."""
    key = (sid, round(S, 4))
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    im = cv2.imread(str(WORK / "sheets" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
    if S != 1.0:
        im = cv2.resize(im, None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
    with _cache_lock:
        if len(_cache) >= 6:
            _cache.pop(next(iter(_cache)))
        _cache[key] = im
    return im


# ------------------------------------------------------------------ search pages (the kernel's rules, on gray images)
def build_strip(crops):
    """crops: list of (gray image, box in that image). -> strip (gray), the box of each crop on the strip."""
    patches = []
    for img, b in crops:
        h, w = img.shape
        x0, y0 = max(0, int(b[0]) - MARGIN), max(0, int(b[1]) - MARGIN)
        x1, y1 = min(w, int(b[2]) + MARGIN), min(h, int(b[3]) + MARGIN)
        p = img[y0:y1, x0:x1]
        if p.shape[1] + 2 * GAP > PAGE or p.size == 0:
            return None, None
        patches.append((p, [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0]))
    rows, row, used = [], [], GAP
    for p in patches:
        if row and used + p[0].shape[1] + GAP > PAGE:
            rows.append(row)
            row, used = [], GAP
        row.append(p)
        used += p[0].shape[1] + GAP
    rows.append(row)
    heights = [max(p[0].shape[0] for p in r) for r in rows]
    sh = sum(heights) + GAP * (len(rows) + 1)
    strip = np.full((sh, PAGE), 255, np.uint8)
    out, y = [], GAP
    for r, hm in zip(rows, heights):
        x = GAP
        for p, pb in r:
            strip[y:y + p.shape[0], x:x + p.shape[1]] = p
            out.append([x + pb[0], y + pb[1], x + pb[2], y + pb[3]])
            x += p.shape[1] + GAP
        y += hm + GAP
    return strip, out


def starts(n, size, step):
    if n <= size:
        return [0]
    return [*range(0, n - size, step), n - size]


def layout(shape, sh, big):
    h, w = shape[:2]
    chp = PAGE - sh
    ov = int(big * 1.25 + 24)
    if chp - ov < 200:
        ov = chp - 200
    if ov < 0.6 * big or PAGE - ov < 200 or chp < 260:
        return None
    return [(x0, y0) for y0 in starts(h, chp, chp - ov) for x0 in starts(w, PAGE, PAGE - ov)], PAGE, chp


def auto_scale(longest):
    """1.0 for a symbol up to 90 px on the sheet, else shrink so its longer side is about 80 px."""
    return 1.0 if longest <= 90 else round(80.0 / longest, 2)


def norm_example(e):
    """An example as centre, size and angle (degrees, clockwise on the screen). Accepts {box:[x0,y0,x1,y1]} too (angle 0)."""
    if "cx" in e:
        d = {"sheet": e["sheet"], "cx": float(e["cx"]), "cy": float(e["cy"]), "w": float(e["w"]), "h": float(e["h"]), "angle": float(e.get("angle", 0))}
    else:
        b = [float(v) for v in e["box"]]
        d = {"sheet": e["sheet"], "cx": (b[0] + b[2]) / 2, "cy": (b[1] + b[3]) / 2, "w": b[2] - b[0], "h": b[3] - b[1], "angle": float(e.get("angle", 0))}
    if not (d["w"] > 0 and d["h"] > 0):
        raise ValueError("an example box has no size")
    return d


def example_patch(e, S):
    """(gray image, box on it) for one example at scale S. An upright box is the sheet with the box scaled, exactly as before.
    A rotated box is cut out and turned upright (the symbol as it would be drawn straight), so its box is as tight as drawn."""
    img = gray(e["sheet"], S)
    cx, cy, w, h = e["cx"] * S, e["cy"] * S, e["w"] * S, e["h"] * S
    a = ((e["angle"] + 180) % 360) - 180
    if abs(a) < 0.05:
        return img, [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    pw, ph = int(np.ceil(w)) + 2 * MARGIN + 2, int(np.ceil(h)) + 2 * MARGIN + 2
    M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)                # turns the sheet counter-clockwise by a: undoes a clockwise tilt
    M[0, 2] += pw / 2 - cx
    M[1, 2] += ph / 2 - cy
    patch = cv2.warpAffine(img, M, (pw, ph), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return patch, [pw / 2 - w / 2, ph / 2 - h / 2, pw / 2 + w / 2, ph / 2 + h / 2]


def geometry(req):
    """What a search needs from the examples alone: scale, strip, the box of each example on the strip. Raises ValueError."""
    ex = [norm_example(e) for e in req["examples"]]
    if not ex:
        raise ValueError("box at least one example symbol first")
    longest = max(max(e["w"], e["h"]) for e in ex)
    S = auto_scale(longest) if req.get("scale") in (None, "auto") else float(req["scale"])
    if S < 0.1 and req.get("scale") in (None, "auto"):
        raise ValueError(f"an example box is very large ({round(longest)} px): box ONE symbol tightly, not a whole area")
    if not 0.1 <= S <= 1.0:
        raise ValueError("the sheet size must be between 10% and 100%")
    crops = []
    for e in ex:
        sm = sheet_meta(e["sheet"])
        if not (0 <= e["cx"] <= sm["w"] and 0 <= e["cy"] <= sm["h"]):
            raise ValueError("an example box lies outside its plan")
        if min(e["w"], e["h"]) * S < 6:
            raise ValueError("an example is too small to search with (under 6 px at this scale)")
        crops.append(example_patch(e, S))
    strip, sboxes = build_strip(crops)
    if strip is None:
        raise ValueError("an example is too wide for the search page: choose a smaller scale")
    big = max(max(b[2] - b[0], b[3] - b[1]) for _, b in crops)
    if strip.shape[0] >= PAGE - 260 or layout((PAGE, PAGE), strip.shape[0], big) is None:
        raise ValueError("the examples do not fit on one search page (too big or too many): choose a smaller scale or fewer examples")
    return {"S": S, "strip": strip, "sboxes": sboxes, "sh": strip.shape[0], "big": big, "longest_px": longest * S, "cw": PAGE, "ch": PAGE - strip.shape[0]}


def sheet_pages(sid, geo, region=None):
    """The search pages of one sheet, densest first: [(share of ink, x0, y0)] in the shrunk sheet's pixels; blank pages left out."""
    plan = gray(sid, geo["S"])
    origins, cw, ch = layout(plan.shape, geo["sh"], geo["big"])
    rs = [v * geo["S"] for v in region] if region else None
    pages = []
    for x0, y0 in origins:
        if rs and not (x0 < rs[2] and x0 + cw > rs[0] and y0 < rs[3] and y0 + ch > rs[1]):
            continue
        ink = float((plan[y0:y0 + ch, x0:x0 + cw] < INK_LEVEL).mean())
        if ink >= INK_SHARE:
            pages.append((ink, x0, y0))
    pages.sort(key=lambda p: -p[0])
    return pages


OV_READ = int(90 * 1.25 + 24)                             # read-once: a page overlap that suits any pick (at most 90 px long at the search size)


def plain_origins(shape):
    h, w = shape[:2]
    return [(x0, y0) for y0 in starts(h, PAGE, PAGE - OV_READ) for x0 in starts(w, PAGE, PAGE - OV_READ)]


def plain_pages(sid, S):
    """Read-once pages of one sheet: 1,008 px squares of the plan alone, densest first; blank pages left out."""
    plan = gray(sid, S)
    pages = []
    for x0, y0 in plain_origins(plan.shape):
        ink = float((plan[y0:y0 + PAGE, x0:x0 + PAGE] < INK_LEVEL).mean())
        if ink >= INK_SHARE:
            pages.append((ink, x0, y0))
    pages.sort(key=lambda p: -p[0])
    return pages


def feat_files(sid, S, wk, half):
    stem = WORK / "feats" / f"{sid}_{int(round(S * 1000))}_{wk}_{16 if half else 32}"
    return Path(str(stem) + ".npy"), Path(str(stem) + ".json")


def targets_of(req):
    t = req.get("targets") or ([req["target"]] if req.get("target") else [])
    if not t:
        raise ValueError("add at least one sheet to search")
    for sid in t:
        sheet_meta(sid)
    return t


def prepare(req):
    """The geometry of a search on ONE sheet (kept for the test scripts): scale, strip, pages."""
    g = geometry(req)
    target = targets_of(req)[0]
    reg = req.get("region")
    return {**g, "plan": gray(target, g["S"]), "pages": sheet_pages(target, g, reg), "region": [v * g["S"] for v in reg] if reg else None,
            "target": sheet_meta(target)}


SEC_PAGE = {False: 3.4, True: 2.5}                        # backbone + neck, measured on an Apple M4 laptop (MPS): 32-bit, 16-bit
SEC_ASK = {False: 0.96, True: 0.75}                       # one question (one example) on one page


def estimate(req):
    """Pages and time before a search, from the sheets' sizes only (no picture is loaded): blank pages are not yet known."""
    g = geometry(req)
    half, once, wk = bool(req.get("half", True)), bool(req.get("once", False)), req.get("weights", DEFAULT_WEIGHTS)
    if req.get("where") == "remote":
        n = sum(len(layout((int(sheet_meta(s)["h"] * g["S"]), int(sheet_meta(s)["w"] * g["S"])), g["sh"], g["big"])[0]) for s in targets_of(req))
        return {"scale": g["S"], "pages": n, "sheets": len(targets_of(req)), "once": False, "stored_sheets": 0, "where": "remote",
                "seconds": round(REMOTE_COLD + n * REMOTE_SEC_PAGE * len(req["examples"]) / 4), "strip": g["sh"], "example_px": round(g["longest_px"])}
    n = unread = stored = 0
    for sid in targets_of(req):
        m = sheet_meta(sid)
        shape = (int(m["h"] * g["S"]), int(m["w"] * g["S"]))
        k = len(plain_origins(shape)) if once else len(layout(shape, g["sh"], g["big"])[0])
        n += k
        if once and all(f.exists() for f in feat_files(sid, g["S"], wk, half)):
            stored += 1
        else:
            unread += k
    if once and g["big"] > 90:
        raise ValueError("read-once needs the pick to be at most 90 px at the search size: use the Automatic sheet size")
    return {"scale": g["S"], "pages": n, "sheets": len(targets_of(req)), "once": once, "stored_sheets": stored,
            "seconds": round(unread * SEC_PAGE[half] + n * SEC_ASK[half] * len(req["examples"])), "strip": g["sh"], "example_px": round(g["longest_px"])}


# ------------------------------------------------------------------ the model and the jobs
class Job:
    def __init__(self, jid, req):
        self.id, self.req = jid, req
        self.status, self.msg, self.error = "queued", "", None
        self.done = self.total = 0
        self.boxes = []                                   # [x0, y0, x1, y1, score, example index, sheet index], in each sheet's own pixels
        self.cancel = False
        self.t_start = self.t_pages = self.t_end = None
        self.scale = None
        self.weights = req.get("weights", DEFAULT_WEIGHTS)
        self.half = bool(req.get("half", True))
        self.keep = float(req.get("keep", KEEP_DEFAULT))
        self.once = bool(req.get("once", False))
        self.where = "remote" if req.get("where") == "remote" else "local"
        self.proc = None
        self.targets = targets_of(req)
        self.sheets = [{"sheet": sid, "total": None, "done": 0, "n": 0} for sid in self.targets]
        self.review_sheets = 0                            # how many finished sheets the saved review holds (review.py); grows during the search
        self.t_review = 0.0

    def view(self, since=0):
        eta = None
        if self.status == "running" and self.done and self.t_pages:
            eta = round((time.time() - self.t_pages) / self.done * (self.total - self.done))
        return {"id": self.id, "status": self.status, "msg": self.msg, "error": self.error, "done": self.done, "total": self.total,
                "eta": eta, "elapsed": round((self.t_end or time.time()) - self.t_pages) if self.t_pages else None, "scale": self.scale,
                "n": len(self.boxes), "since": since, "boxes": self.boxes[since:since + 20000], "weights": self.weights, "half": self.half,
                "keep": self.keep, "once": self.once, "where": self.where, "sheets": self.sheets, "review_sheets": self.review_sheets, "n_sheets": len(self.targets)}


class Engine:
    def __init__(self):
        self.predictor = self.loaded = None
        self.jobs, self.lock = {}, threading.Lock()
        self.running = None

    def busy(self):
        return self.running is not None and self.running.status in ("queued", "loading", "running", "reviewing")

    def start(self, req):
        if self.busy():
            raise ValueError("a search is still running: wait for it or cancel it")
        wk = req.get("weights", DEFAULT_WEIGHTS)
        if req.get("where") == "remote":                  # the remote GPU uses the checkpoint uploaded to its own volume
            if req.get("once"):
                raise ValueError("read-once is not available on the rented GPU: untick it in Settings, or run on this computer")
            if remote_python() is None:
                raise ValueError("the rented-GPU search is not set up (DVS_REMOTE_PYTHON, see the README): run on this computer")
        elif wk not in WEIGHTS:
            raise ValueError("unknown model choice")
        elif not WEIGHTS[wk][1].exists():
            raise ValueError(f"the SAM 3 checkpoint {WEIGHTS[wk][1].name} is not in the weights folder (see the README)")
        geometry(req)                                     # fail fast, with the plain message
        targets_of(req)
        if not 0.05 <= float(req.get("keep", KEEP_DEFAULT)) <= 0.95:
            raise ValueError("the SAM score to keep must be between 0.05 and 0.95")
        job = Job(hashlib.sha1(f"{time.time()}{os.getpid()}".encode()).hexdigest()[:10], req)
        self.jobs[job.id] = job
        self.running = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def warm(self):
        """Start a remote GPU container in the background (about 30 s), so the next search does not wait for it."""
        py = remote_python()
        if py:
            subprocess.Popen([str(py), "-I", str(HERE / "bridge.py"), "ping"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _remote(self, job, g, plans):
        """The page step on the rented GPU: every page piece of every sheet is sent, boxes come back as GPUs finish their calls."""
        import shutil
        import tempfile

        S = g["S"]
        d = Path(tempfile.mkdtemp(prefix="remote_", dir=WORK / "jobs"))
        try:
            cv2.imwrite(str(d / "strip.png"), g["strip"])
            where = []                                                    # page number -> (sheet index, x0, y0)
            for si, sid in enumerate(job.targets):
                plan = gray(sid, S)
                for _, x0, y0 in plans[si]:
                    cv2.imwrite(str(d / f"p{len(where)}.png"), plan[y0:y0 + g["ch"], x0:x0 + g["cw"]])
                    where.append((si, int(x0), int(y0)))
            if not where:
                return
            n = REMOTE_PER_TASK
            tasks = [[{"i": i, "file": f"p{i}.png"} for i in range(k, min(k + n, len(where)))] for k in range(0, len(where), n)]
            sboxes = [[float(v) for v in b] for b in g["sboxes"]]
            put(d / "tasks.json", json.dumps({"strip": "strip.png", "sboxes": sboxes, "keep": job.keep, "half": job.half, "tasks": tasks}))
            job.msg = "sending the pages to the rented GPU"
            job.proc = subprocess.Popen([str(remote_python()), "-I", str(HERE / "bridge.py"), "run", str(d)], stdout=subprocess.PIPE, text=True)
            ended = False
            for line in job.proc.stdout:
                r = json.loads(line)
                if "error" in r:
                    raise RuntimeError("rented GPU: " + r["error"])
                if r.get("end"):
                    ended = True
                    break
                job.msg = f"on the rented GPU ({r.get('gpu', 'GPU')})"
                for pg in r["pages"]:
                    si, x0, y0 = where[pg["i"]]
                    for b in pg["boxes"]:
                        job.boxes.append([round((b[0] + x0) / S, 1), round((b[1] + y0) / S, 1), round((b[2] + x0) / S, 1),
                                          round((b[3] + y0) / S, 1), round(float(b[4]), 3), int(b[5]), si])
                        job.sheets[si]["n"] += 1
                    job.done += 1
                    job.sheets[si]["done"] += 1
                if job.cancel:
                    break
            if job.cancel:
                job.proc.kill()
            elif not ended:
                raise RuntimeError("the link to the rented GPU stopped before the search was finished")
            job.proc.wait()
            job.msg = ""
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def _load(self, wk, half=True):
        if self.loaded == (wk, half) and self.predictor is not None:
            return
        import torch
        import torchvision  # noqa: F401
        import ultralytics.models.sam.build_sam3 as B
        from ultralytics.models.sam import SAM3SemanticPredictor

        device = device_name()
        B.torch_load = lambda f, *x, **k: torch.load(f, map_location="cpu", weights_only=True)
        self.predictor = None
        ov = {"conf": FLOOR, "task": "segment", "mode": "predict", "model": str(WEIGHTS[wk][1]), "save": False, "verbose": False,
              "device": device, "imgsz": PAGE}
        if half and device != "cpu":
            ov["quantize"] = 16                           # 16-bit floats for the whole model
        pr = SAM3SemanticPredictor(overrides=ov)
        pr.setup_model()
        pr.model._run_segmentation_heads = lambda **k: None   # masks are not used: skip the mask head
        vb = pr.model.backbone.vision_backbone
        self.level = len(vb.convs) - 1 - pr.model.backbone.scalp   # the neck level the detector reads (stride 14)
        if pr.model.num_feature_levels != 1:
            raise RuntimeError("this SAM 3 build reads more than one feature level: the lean path does not apply")
        self.predictor, self.loaded = pr, (wk, half)

    def _features(self, page):
        """Backbone features of one search page (gray uint8, PAGE x PAGE): only the level the detector reads."""
        import torch

        pr = self.predictor
        vb = pr.model.backbone.vision_backbone
        im = torch.from_numpy(page).to(pr.device)[None, None].float().expand(-1, 3, -1, -1)
        im = (im - pr.mean) / pr.std
        im = im.half() if pr.model.fp16 else im.float()
        feat = vb.convs[self.level](vb.trunk(im)[-1])
        return self._as_out(feat)

    def _as_out(self, feat):
        pos = self.predictor.model.backbone.vision_backbone.position_encoding(feat).to(feat.dtype)
        return {"vision_features": feat, "vision_pos_enc": [pos], "backbone_fpn": [feat], "sam2_backbone_out": None}

    def _boxes(self, out):
        import torch
        import torchvision

        obj = out["pred_logits"].float().sigmoid().reshape(-1)
        pres = float(out["presence_logit_dec"].float().sigmoid().reshape(-1)[0])
        score = obj * pres
        b = out["pred_boxes"].float().reshape(-1, 4)
        xy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) * PAGE
        k = torch.nonzero(score > FLOOR).reshape(-1)
        k = k[torchvision.ops.nms(xy[k], score[k], self.predictor.args.iou)]
        return xy[k].cpu().numpy(), score[k].cpu().numpy()

    def _tokens(self, feats, sbox):
        """READ-ONCE: the prompt tokens of one example box, read on the page whose features are given (forward_grounding's first half)."""
        import torch
        from ultralytics.models.sam.modules.sam import SAM2Model

        pr = self.predictor
        m = pr.model
        if m.names != ["visual"]:
            m.set_classes(text=["visual"])
        _, img_feats, img_pos, sizes = SAM2Model._prepare_backbone_features(m, feats, batch=1)
        ids = torch.arange(1, device=pr.device, dtype=torch.long)
        txt, txt_mask = m.text_embeddings["language_features"][:, ids], m.text_embeddings["language_mask"][ids]
        bb, lab = pr._prepare_geometric_prompts((PAGE, PAGE), [sbox], [1])
        gp = pr._get_dummy_prompt(1)
        gp.append_boxes(bb[[0]], lab[[0]])
        geo, geo_mask = m._encode_prompt(img_feats, img_pos, sizes, gp)
        return torch.cat([txt, geo], 0), torch.cat([txt_mask, geo_mask], 1)

    def _detect(self, feats, prompt, prompt_mask):
        """READ-ONCE: ask stored prompt tokens on a page's features (forward_grounding's second half, masks skipped)."""
        from ultralytics.models.sam.modules.sam import SAM2Model

        m = self.predictor.model
        bo, img_feats, img_pos, sizes = SAM2Model._prepare_backbone_features(m, feats, batch=1)
        enc = m._run_encoder(img_feats, img_pos, sizes, prompt, prompt_mask)
        out, _ = m._run_decoder(memory=enc["encoder_hidden_states"], pos_embed=enc["pos_embed"], src_mask=enc["padding_mask"],
                                out={"backbone_out": bo}, prompt=prompt, prompt_mask=prompt_mask, encoder_out=enc)
        return self._boxes(out)

    def _ask(self, feats, sbox):
        import torch
        import torchvision

        pr = self.predictor
        with torch.inference_mode():
            prompts = pr._prepare_geometric_prompts((PAGE, PAGE), [sbox], [1])
            return self._boxes(pr._inference_features(feats, *prompts))

    def _search_once(self, job, si, sid, S, plan, pages, tokens):
        """READ-ONCE, one sheet: take the stored page readings (or read the pages now and store them), ask every example."""
        import torch

        pr = self.predictor
        npy, meta = feat_files(sid, S, job.weights, job.half)
        tiles = [[int(x0), int(y0)] for _, x0, y0 in pages]
        store = None
        if npy.exists() and meta.exists() and json.loads(meta.read_text()).get("tiles") == tiles:
            store = np.load(npy, mmap_mode="r")
        fresh = [] if store is None else None
        dtype = torch.float16 if pr.model.fp16 else torch.float32
        for i, (x0, y0) in enumerate(tiles):
            if job.cancel:
                return
            with torch.inference_mode():
                if store is None:
                    page = np.full((PAGE, PAGE), 255, np.uint8)
                    piece = plan[y0:y0 + PAGE, x0:x0 + PAGE]
                    page[:piece.shape[0], :piece.shape[1]] = piece
                    feats = self._features(page)
                    fresh.append(feats["vision_features"][0].to(torch.float16).cpu().numpy())
                else:
                    feats = self._as_out(torch.from_numpy(np.array(store[i:i + 1])).to(pr.device, dtype))
                for q, tk in enumerate(tokens):
                    xy, sc = self._detect(feats, *tk)
                    keep = sc >= job.keep
                    for b, s_ in zip(xy[keep] + np.array([x0, y0, x0, y0]), sc[keep]):
                        job.boxes.append([round(float(v) / S, 1) for v in b] + [round(float(s_), 3), q, si])
                        job.sheets[si]["n"] += 1
            job.done += 1
            job.sheets[si]["done"] += 1
        if fresh:                                                        # the whole sheet was read: keep the readings for the next search
            np.save(npy, np.stack(fresh))
            meta.write_text(json.dumps({"tiles": tiles, "sheet": sid, "scale": S}))

    def _run(self, job):
        import torch

        try:
            if job.where == "remote":
                job.status, job.msg = "loading", "preparing the pages for the rented GPU"
            else:
                job.status, job.msg = "loading", "loading the model (first time takes a minute)"
                self._load(job.weights, job.half)
            g = geometry(job.req)
            job.scale, job.t_start = g["S"], time.time()
            S, sh, strip = g["S"], g["sh"], g["strip"]
            job.msg = "looking for blank pages"
            if job.once and g["big"] > 90:
                raise ValueError("read-once needs the pick to be at most 90 px at the search size: use the Automatic sheet size")
            plans = []
            for si, sid in enumerate(job.targets):                       # every sheet's pages first, so the total is known
                if job.cancel:
                    break
                plans.append(plain_pages(sid, S) if job.once else sheet_pages(sid, g))
                job.sheets[si]["total"] = len(plans[-1])
                job.total += len(plans[-1])
            job.status, job.msg, job.t_pages = "running", "", time.time()
            import review as RV
            import sys as _sys
            me = _sys.modules[__name__]

            def save(cancelled=False):
                put(WORK / "jobs" / f"{job.id}.json", json.dumps({"req": job.req, "scale": job.scale, "keep": job.keep, "targets": job.targets,
                                                                     "cancelled": cancelled, "boxes": job.boxes}))
            save()
            if job.where == "remote":
                self._remote(job, g, plans)
            tokens = []
            if job.where == "local" and job.once and any(plans):                                  # the examples are read once, above the densest piece of the first sheet
                s0 = next(i for i, pl in enumerate(plans) if pl)
                first = sheet_pages(job.targets[s0], g)
                plan0 = gray(job.targets[s0], S)
                x0, y0 = (first[0][1], first[0][2]) if first else (0, 0)
                piece = plan0[y0:y0 + g["ch"], x0:x0 + g["cw"]]
                page = np.full((PAGE, PAGE), 255, np.uint8)
                page[:sh] = strip
                page[sh:sh + piece.shape[0], :piece.shape[1]] = piece
                with torch.inference_mode():
                    f0 = self._features(page)
                    tokens = [self._tokens(f0, sb) for sb in g["sboxes"]]
            for si, sid in enumerate([] if job.where == "remote" else job.targets):
                if job.cancel:
                    break
                plan = gray(sid, S)
                if job.once:
                    self._search_once(job, si, sid, S, plan, plans[si], tokens)
                for _, x0, y0 in ([] if job.once else plans[si]):
                    if job.cancel:
                        break
                    piece = plan[y0:y0 + g["ch"], x0:x0 + g["cw"]]
                    page = np.full((PAGE, PAGE), 255, np.uint8)
                    page[:sh] = strip
                    page[sh:sh + piece.shape[0], :piece.shape[1]] = piece
                    with torch.inference_mode():
                        feats = self._features(page)
                    for q, sb in enumerate(g["sboxes"]):
                        xy, sc = self._ask(feats, sb)
                        cy = (xy[:, 1] + xy[:, 3]) / 2
                        keep = (cy >= sh) & (sc >= job.keep)
                        xy, sc = xy[keep], sc[keep]
                        xy = (xy - np.array([0, sh, 0, sh])) + np.array([x0, y0, x0, y0])
                        for b, s_ in zip(xy, sc):
                            job.boxes.append([round(float(v) / S, 1) for v in b] + [round(float(s_), 3), q, si])
                            job.sheets[si]["n"] += 1
                    job.done += 1
                    job.sheets[si]["done"] += 1
                # a finished sheet can be judged while the others are searched (at most one rebuild every 20 s)
                if not job.cancel and si + 1 < len(job.targets) and time.time() - job.t_review > 20:
                    save()
                    RV.build(me, job.id, job.boxes, job.req["examples"], job.targets, job.keep, done=range(si + 1))
                    job.review_sheets, job.t_review = si + 1, time.time()
            job.t_end = time.time()
            save(job.cancel)
            done = [i for i, s_ in enumerate(job.sheets) if s_["total"] is not None and s_["done"] >= s_["total"]]
            if not done:
                job.status, job.msg = "cancelled", "stopped before a sheet was finished"
                return
            job.status, job.msg = "reviewing", "comparing what was found with your pick"
            RV.build(me, job.id, job.boxes, job.req["examples"], job.targets, job.keep, done=done)
            job.review_sheets = len(done)
            job.status = "cancelled" if job.cancel else "done"
            job.msg = f"stopped early: {len(done)} of {len(job.targets)} sheets were searched" if job.cancel else ""
        except Exception as e:  # report the cause in the page instead of dying silently
            import traceback
            traceback.print_exc()
            job.status, job.error = "error", f"{type(e).__name__}: {str(e)[:300]}"


ENGINE = Engine()
