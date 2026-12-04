"""Build the training crops for the pair network from labelled public sets (never a benchmark drawing).

usage: build_cache.py <source> [--max-images N]
The datasets are NOT in this repository. Download each from its own page (links and licences in the README) under one
folder, DVS_DATA (default: pairnet/data), laid out as this script reads them:
  pool      a CAD-block pool in the benchmark's format (eval/bench.py): DVS_POOL/tasks.json + images/. The pool used
            for the shipped weights (253 block types from 51 public CAD files, group = CAD file) was made by reading
            the block inserts of DWG files with a tool that is not part of this repository.                    [U]
  sesyd_el  SESYD electrical diagrams: sesyd_electrical/files/*/*/*.xml + .tiff (21 types, synthetic)          [U]
  sesyd_fp  SESYD floor plans: sesyd_floorplans/files/*/*/*.xml + .tiff (16 types, synthetic)                  [U]
  cghd      hand-drawn circuits: cghd/files/cghd_hf/drafter_*/annotations/*.xml + images/; group = drafter     [U]
  fpc       FloorPlanCAD TRAIN splits: floorplancad/files/train-00|train-01/*.png, plus pairnet/data/
            fpc_train-00.json and fpc_train-01.json = {"crops": {crop name: [{"sid": semantic id, "box": [x0, y0,
            x1, y1]}]}} (the instances of every crop, read from the SVGs with a reader that is not part of this
            repository); group = source drawing. The benchmark uses the TEST split.                            [S]
  dpid      Dataset-P&ID sheets 6..499: digitize_pid/files/image_2/image_2/<n>.jpg and digitize_pid/labels/
            json_omkar334_derived/annotations/<n>.json (a JSON copy of the labels). The benchmark uses 0..5.   [S]
[U] = in both weight files; [S] = only in pn_S.pt. Class names are namespaced, so a block name of one CAD file never
meets another file's.
Per image: a context crop (pn_lib.context_crop) of every labelled instance; JUNK crops (boxes sized like that
image's symbols, on ink, overlapping no labelled box: IoU < 0.1) and PARTIAL crops (a symbol's box shifted by
45-70% of its size) as "not this symbol" material. Classes marked SKIP (text, dots, unknown) are never a positive;
their boxes still count as occupied when junk is drawn (CGHD text boxes become junk crops on purpose).
Writes cache/<source>.npz: crops (N x 96 x 96 uint8), cls (int, -1 junk, -2 partial), group, w, h, image index, and
the class / group name lists. Prints counts; stops if a source yields no positive instance.
Does not check: that the datasets labelled every symbol (an unlabelled one can become a junk crop).
"""

import glob
import json
import multiprocessing as mp
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pn_lib as P  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
WEB = Path(os.environ.get("DVS_DATA", HERE / "data")).expanduser()        # the datasets, one folder each (see the docstring)
POOL = Path(os.environ.get("DVS_POOL", HERE / "data/pool")).expanduser()  # the CAD-block pool, in the benchmark's format
CAP = {"pool": 10 ** 9, "sesyd_el": 25000, "sesyd_fp": 25000, "cghd": 40000, "fpc": 60000, "dpid": 50000}
PER_IMAGE = {"pool": 400, "sesyd_el": 60, "sesyd_fp": 60, "cghd": 40, "fpc": 60, "dpid": 120}
FPC_SYMBOLS = {3, 4, 5, 6, *range(9, 33)}   # the benchmark's FloorPlanCAD symbol ids (no walls, railings, parking)
CGHD_SKIP = {"text", "junction", "crossover", "terminal", "explanatory", "unknown", "__background__"}


def items(source, max_images):
    """-> list of dicts {path, inv, group, inst: [(box, cls or None)]}"""
    out = []
    if source == "pool":
        t = json.loads((POOL / "tasks.json").read_text())
        seen = {}
        for j in t["jobs"]:
            for im in [j["label"]] + j["search"]:
                seen.setdefault(im["file"], (j["file_id"], im["instances"]))
        for f, (fid, inst) in sorted(seen.items()):
            out.append({"path": str(POOL / "images" / f), "inv": False, "group": f"pool:{fid}",
                        "inst": [(i["box"], f"pool:{fid}:{i['cls']}") for i in inst]})
    elif source in ("sesyd_el", "sesyd_fp"):
        base = WEB / ("sesyd_electrical" if source == "sesyd_el" else "sesyd_floorplans") / "files"
        for xf in sorted(glob.glob(str(base / "*" / "*" / "*.xml"))):
            if "models" in xf:
                continue
            tif = xf[:-4] + ".tiff"
            if not Path(tif).exists():
                continue
            s = Path(xf).read_text()
            inst = []
            for m in re.finditer(r'label="([^"]+)" x0="([-0-9.]+)" y0="([-0-9.]+)" x1="([-0-9.]+)" y1="([-0-9.]+)"', s):
                lab = m.group(1)
                inst.append(([float(m.group(k)) for k in (2, 3, 4, 5)], None if lab == "unspecified" else f"{source}:{lab}"))
            out.append({"path": tif, "inv": False, "group": f"{source}:{Path(xf).parent.name}", "inst": inst})
    elif source == "cghd":
        for xf in sorted(glob.glob(str(WEB / "cghd/files/cghd_hf/drafter_*/annotations/*.xml"))):
            d = Path(xf).parent.parent
            root = ET.parse(xf).getroot()
            fn = root.findtext("filename")
            img = d / "images" / fn
            if not img.exists():
                continue
            inst = []
            for o in root.iter("object"):
                nm = o.findtext("name")
                bb = o.find("bndbox")
                box = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                inst.append((box, None if nm in CGHD_SKIP else f"cghd:{d.name}:{nm}"))
            out.append({"path": str(img), "inv": False, "group": f"cghd:{d.name}", "inst": inst})
    elif source == "fpc":
        for split in ("train-00", "train-01"):
            crops = json.loads((HERE / "data" / f"fpc_{split}.json").read_text())["crops"]
            for c, inst in sorted(crops.items()):
                d = c.split("-")[0]
                out.append({"path": str(WEB / "floorplancad/files" / split / f"{c}.png"), "inv": True,
                            "group": f"fpc:{split}:{d}",
                            "inst": [(i["box"], f"fpc:{split}:{d}:{i['sid']}" if i["sid"] in FPC_SYMBOLS
                                      and max(i["box"][2] - i["box"][0], i["box"][3] - i["box"][1]) <= 300 else None)
                                     for i in inst]})
    elif source == "dpid":
        for n in range(6, 500):
            j = WEB / f"digitize_pid/labels/json_omkar334_derived/annotations/{n}.json"
            im = WEB / f"digitize_pid/files/image_2/image_2/{n}.jpg"
            if not (j.exists() and im.exists()):
                continue
            d = json.loads(j.read_text())
            out.append({"path": str(im), "inv": False, "group": "dpid",
                        "inst": [(o["bbox"], f"dpid:{o['class_id']}") for o in d["objects"] if o["category"] == "symbol"]})
    else:
        sys.exit(__doc__)
    if not out:
        sys.exit(f"{source}: no image found: that is a failure, not a result")
    rng = np.random.default_rng(0)
    if max_images and len(out) > max_images:
        out = [out[i] for i in sorted(rng.choice(len(out), max_images, replace=False))]
    return out


def iou_many(b, bs):
    if not len(bs):
        return np.zeros(0)
    w = np.minimum(b[2], bs[:, 2]) - np.maximum(b[0], bs[:, 0])
    h = np.minimum(b[3], bs[:, 3]) - np.maximum(b[1], bs[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1]) - inter + 1e-9)


def work(args):
    it, per_image, seed = args
    rng = np.random.default_rng(seed)
    g = np.asarray(Image.open(it["path"]).convert("L"))
    H, W = g.shape
    ink = (g > 128) if it["inv"] else (g < np.median(g) - 25)
    allb = np.array([b for b, _ in it["inst"]], float).reshape(-1, 4)
    pos = [(b, c) for b, c in it["inst"] if c is not None and b[2] - b[0] >= 4 and b[3] - b[1] >= 4]
    if len(pos) > per_image:
        pos = [pos[i] for i in rng.choice(len(pos), per_image, replace=False)]
    crops, cls, ws, hs = [], [], [], []
    for b, c in pos:
        crops.append(P.context_crop(g, b, it["inv"]))
        cls.append(c)
        ws.append(b[2] - b[0])
        hs.append(b[3] - b[1])
    sizes = [(b[2] - b[0], b[3] - b[1]) for b, _ in it["inst"] if b[2] - b[0] >= 4 and b[3] - b[1] >= 4] or [(40, 40)]
    n_junk, tries = 0, 0
    while n_junk < max(len(pos), 4) and tries < 40 * max(len(pos), 4):
        tries += 1
        w, h = sizes[rng.integers(len(sizes))]
        f = rng.uniform(0.7, 1.4)
        w, h = (h, w) if rng.random() < 0.5 else (w, h)
        w, h = max(6, w * f), max(6, h * f)
        if w >= W or h >= H:
            continue
        x0, y0 = rng.uniform(0, W - w), rng.uniform(0, H - h)
        b = np.array([x0, y0, x0 + w, y0 + h])
        if (iou_many(b, allb) >= 0.1).any():
            continue
        if ink[int(y0):int(y0 + h), int(x0):int(x0 + w)].mean() < 0.02:
            continue
        crops.append(P.context_crop(g, b, it["inv"]))
        cls.append(-1)
        ws.append(w)
        hs.append(h)
        n_junk += 1
    for b, _ in pos[: max(1, len(pos) // 3)]:
        w, h = b[2] - b[0], b[3] - b[1]
        ang = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(0.45, 0.7)
        bb = [b[0] + np.cos(ang) * d * w, b[1] + np.sin(ang) * d * h, b[2] + np.cos(ang) * d * w, b[3] + np.sin(ang) * d * h]
        crops.append(P.context_crop(g, bb, it["inv"]))
        cls.append(-2)
        ws.append(w)
        hs.append(h)
    return it["group"], crops, cls, ws, hs


def main():
    source = sys.argv[1]
    max_images = int(sys.argv[sys.argv.index("--max-images") + 1]) if "--max-images" in sys.argv else None
    its = items(source, max_images)
    print(f"{source}: {len(its)} images", flush=True)
    (HERE / "cache").mkdir(exist_ok=True)
    crops, cls, grp, ws, hs, imi = [], [], [], [], [], []
    n_pos = 0
    with mp.get_context("spawn").Pool(9) as pool:
        for k, (group, c, cl, w, h) in enumerate(pool.imap(work, [(it, PER_IMAGE[source], i) for i, it in enumerate(its)], chunksize=4)):
            crops += c
            cls += cl
            grp += [group] * len(c)
            ws += w
            hs += h
            imi += [k] * len(c)
            n_pos += sum(1 for x in cl if isinstance(x, str))
            if n_pos >= CAP[source]:
                print(f"cap {CAP[source]} positives reached after {k + 1} images", flush=True)
                pool.terminate()
                break
    names = sorted({x for x in cls if isinstance(x, str)})
    if not names:
        sys.exit(f"{source}: no positive instance: that is a failure, not a result")
    cid = {n: i for i, n in enumerate(names)}
    groups = sorted(set(grp))
    gid = {n: i for i, n in enumerate(groups)}
    cl = np.array([cid[x] if isinstance(x, str) else x for x in cls], np.int32)
    np.savez_compressed(HERE / "cache" / f"{source}.npz", crops=np.stack(crops), cls=cl, group=np.array([gid[x] for x in grp], np.int32),
                        w=np.array(ws, np.float32), h=np.array(hs, np.float32), image=np.array(imi, np.int32),
                        names=np.array(names), groups=np.array(groups))
    per = np.bincount(cl[cl >= 0])
    print(f"{source}: {len(cl):,} crops = {int((cl >= 0).sum()):,} symbols in {len(names)} classes "
          f"(median {int(np.median(per))} per class), {int((cl == -1).sum()):,} junk, {int((cl == -2).sum()):,} partial, "
          f"{len(groups)} groups", flush=True)


if __name__ == "__main__":
    main()
