"""Run SAM 3 on a "box one, find the rest" benchmark: EVERY symbol type of a labelled sheet asked at once, each answer
carrying its name. This produced the SAM 3 boxes behind FINDINGS.md and the README tables.

usage: sam_many.py <bench dir> <out dir> --weights weights/sam3.pt [--device cuda|mps|cpu] [--arms all1,all3]
                   [--sources fpc,pid] [--only unit,unit] [--search N] [--max-pages N] [--prompt-k N] [--strip-readout]
       sam_many.py <bench dir> <out dir> --dry       no model, no torch: units, strips, pages and a time estimate only

The benchmark layout is described in bench.py. HEAVY: the published run read 11,161 pages on two Tesla T4 GPUs
(about 9.5 GPU-session hours with the floor-plan re-run); try --only and --max-pages first.

How SAM 3 is asked: it answers one "concept" per question. So "many at once" = one page (example strip on top,
a tile of the searched sheet below), read by the model's image part ONCE, then one question per symbol type, each
pointing at that type's example box(es) in the strip. The name of a returned box is the question it answers.
Boxes of different types that land on the same spot are NOT resolved here: every box >= 0.1 is kept and the
offline scorer decides (best label wins).

Units: one per labelled image of the benchmark. Asked = every symbol type that is labelled on that image and fits
(longest side MIN_SIDE..MAX_SIDE px). Searched = the unit's other images (never the labelled one).
Arms (each has its own strip, so its own pages):
  all1    every type at once, ONE example each
  alone1  ONE type per strip, one example: the single-symbol baseline, on a sample only (cost = pages x types)
  all3    every type at once, up to THREE examples each (one question per type, all its boxes)
  all5    every type at once, up to FIVE examples each; on the sets named in SEARCH_CAP the first searched image only
If a strip does not leave room for the drawing, the types (sorted small to large) are split in halves until
each strip fits; the group of a type is recorded.
--prompt-k N       box only the first N examples of a type as the question (the strip still shows all the arm's crops)
--strip-readout    also keep, per question, the best score of a box on each example crop in the strip (how a question
                   scores the other types' examples)
Blank pages: a page is skipped only when under 0.05% of its pixels are darker than 250. (The first runs used "under
0.2% darker than 128", which skipped floor plans drawn in faint lines: see FINDINGS.md.)
Writes <out dir>/units.json and, unless --dry, <out dir>/sam_preds.json (records {arm, unit, source, cls, image, boxes}).
Does not check: anything about accuracy (no answer key is read here).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ALL_ARMS = [("all1", 1, False), ("alone1", 1, True), ("all3", 3, False), ("all5", 5, False)]
ap = argparse.ArgumentParser(usage="see the top of this file")
ap.add_argument("bench")
ap.add_argument("out")
ap.add_argument("--weights")
ap.add_argument("--device", default="cpu")
ap.add_argument("--arms", default="all1,all3")
ap.add_argument("--sources", default="")
ap.add_argument("--only", default="")
ap.add_argument("--search", type=int)
ap.add_argument("--max-pages", type=int)
ap.add_argument("--prompt-k", type=int)
ap.add_argument("--strip-readout", action="store_true")
ap.add_argument("--dry", action="store_true")
A = ap.parse_args()
DRY, MAX_PAGES, SEARCH, PROMPT_K, STRIP = A.dry, A.max_pages, A.search, A.prompt_k, A.strip_readout

Image.MAX_IMAGE_PIXELS = None
PAGE, FLOOR, KEEP, GAP, MARGIN, NMS_IOU = 1008, 0.05, 0.1, 8, 10, 0.5
MIN_SIDE, MAX_SIDE = 10, 300
INK_LEVEL, INK_SHARE = 250, 0.0005                       # a page is blank when under 0.05% of it is darker than 250
ONLY_SOURCES = tuple(s for s in A.sources.split(",") if s)   # empty = every drawing set
SEARCH_CAP = {"all5": {"fnde": 1, "pid": 1}}             # arm -> source -> searched images per unit (cost)
ARMS = ALL_ARMS if DRY else [a for a in ALL_ARMS if a[0] in A.arms.split(",")]
ALONE_FPC_UNITS, ALONE_PID_EVERY = 10, 3
SEC_PAGE, SEC_QUESTION = 2.2, 0.36                       # one Tesla T4, fitted on the first run's log: for the estimate only

bench = Path(A.bench)
tasks_f, img_dir, work = bench / "tasks.json", bench / "images", Path(A.out)
work.mkdir(parents=True, exist_ok=True)
if not ARMS:
    sys.exit("no arm selected: that is a failure, not a result")

predictor = None
if not DRY:
    if not A.weights or not Path(A.weights).is_file():
        sys.exit("--weights <sam3.pt> is needed (the README says how to get the file)")
    import torch
    import ultralytics.models.sam.build_sam3 as B
    from ultralytics.models.sam import SAM3SemanticPredictor

    B.torch_load = lambda f, *x, **k: torch.load(f, map_location="cpu", weights_only=True)
    predictor = SAM3SemanticPredictor(overrides={"conf": FLOOR, "task": "segment", "mode": "predict",
                                                 "model": str(A.weights), "save": False, "verbose": False,
                                                 "device": A.device, "imgsz": PAGE})
    DEV_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(A.device)
    print("model on", DEV_NAME, flush=True)


def gray3(path):
    g = np.asarray(Image.open(path).convert("L"))
    return np.ascontiguousarray(np.stack([g, g, g], axis=-1))


# ---------------------------------------------------------------- the units: one per labelled image
def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def order(boxes, h):
    band = h / 30
    return sorted(boxes, key=lambda b: (int(((b[1] + b[3]) / 2) // band), b[0]))


def pick5(boxes, h):
    """Up to five examples in reading order: first, middle, last (the benchmark's own three), then the quarters."""
    o = order(boxes, h)
    n, out = len(o), []
    for i in (0, n // 2, n - 1, n // 4, (3 * n) // 4):
        if o[i] not in out:
            out.append(o[i])
    return out


def derive_units(tasks):
    images, groups, old_ex = tasks["images"], {}, {}
    for j in tasks["jobs"]:
        key = (j["source"], j["label"]["file"])
        u = groups.setdefault(key, {"source": j["source"], "label": j["label"]["file"],
                                    "inst": j["label"]["instances"], "search": {}})
        for s in j["search"]:
            u["search"].setdefault(s["file"], s["instances"])
        for c in j["classes"]:
            old_ex[(key, c["cls"])] = c["examples"]
    units, differ = [], 0
    for key, u in sorted(groups.items()):
        h = images[u["label"]]["h"]
        by = {}
        for i in u["inst"]:
            by.setdefault(i["cls"], []).append(i["box"])
        classes, left_out = [], []
        for cls, boxes in by.items():
            ex = pick5(boxes, h)
            if key + (cls,) in {(k[0], k[1], c) for k, c in old_ex} and ex[:3] != old_ex[(key, cls)][:3]:
                differ += 1
            big, small = max(side(b) for b in ex), min(side(b) for b in ex)
            if big > MAX_SIDE or small < MIN_SIDE:
                left_out.append({"cls": cls, "side": round(big), "n": len(boxes)})
                continue
            classes.append({"cls": cls, "examples": ex, "n_label": len(boxes), "side": big})
        classes.sort(key=lambda c: (c["side"], c["cls"]))            # small to large: halves hold like sizes
        on_search = {i["cls"] for inst in u["search"].values() for i in inst}
        units.append({"unit": f"{u['source']}_{Path(u['label']).stem}", "source": u["source"], "label": u["label"],
                      "classes": classes, "left_out": left_out, "search": sorted(u["search"]),
                      "n_asked_on_search": sum(c["cls"] in on_search for c in classes),
                      "draw": images[u["label"]]["source"].split("/")[-1].split("-")[0]})
    if differ:
        sys.exit(f"{differ} classes: the first three examples differ from the benchmark's own example boxes: not comparable")
    # FloorPlanCAD: several labelled crops can come from one drawing; keep one per drawing (most types asked)
    best = {}
    for u in units:
        if u["source"] == "fpc":
            k = (len(u["classes"]), u["n_asked_on_search"], u["unit"])
            if u["draw"] not in best or k > best[u["draw"]][0]:
                best[u["draw"]] = (k, u["unit"])
    keep = {v[1] for v in best.values()}
    return [u for u in units if u["source"] != "fpc" or u["unit"] in keep]


def alone_plan(units):
    """The single-symbol baseline costs pages x types, so it runs on a sample: {unit: (search files, class keys)}."""
    plan = {}
    by_src = {}
    for u in units:
        by_src.setdefault(u["source"], []).append(u)
    for u in by_src.get("planta", []):
        plan[u["unit"]] = (u["search"], [c["cls"] for c in u["classes"]])
    for src, every in (("fnde", 1), ("pid", ALONE_PID_EVERY)):
        us = sorted(by_src.get(src, []), key=lambda u: (-len(u["classes"]), u["unit"]))
        if us:
            plan[us[0]["unit"]] = (us[0]["search"][:1], [c["cls"] for c in us[0]["classes"]][::every])
    fpc = sorted(by_src.get("fpc", []), key=lambda u: (-u["n_asked_on_search"], u["unit"]))
    for u in fpc[:ALONE_FPC_UNITS]:
        plan[u["unit"]] = (u["search"], [c["cls"] for c in u["classes"]])
    return plan


# ---------------------------------------------------------------- pages
def build_strip(plan, examples):
    h, w = plan.shape[:2]
    patches = []
    for b in examples:
        x0, y0 = max(0, int(b[0]) - MARGIN), max(0, int(b[1]) - MARGIN)
        x1, y1 = min(w, int(b[2]) + MARGIN), min(h, int(b[3]) + MARGIN)
        if x1 - x0 + 2 * GAP > PAGE:
            return None, None
        patches.append((plan[y0:y1, x0:x1], [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0]))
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
    strip = np.full((sh, PAGE, 3), 255, np.uint8)
    boxes, y = [], GAP
    for r, hm in zip(rows, heights):
        x = GAP
        for p, pb in r:
            strip[y:y + p.shape[0], x:x + p.shape[1]] = p
            boxes.append([x + pb[0], y + pb[1], x + pb[2], y + pb[3]])
            x += p.shape[1] + GAP
        y += hm + GAP
    return strip, boxes


def starts(n, size, step):
    if n <= size:
        return [0]
    return [*range(0, n - size, step), n - size]


def layout(shape, strip, sboxes):
    h, w = shape[:2]
    sh = strip.shape[0]
    ch = PAGE - sh
    big = max(max(b[2] - b[0], b[3] - b[1]) for b in sboxes)
    overlap = int(big * 1.25 + 24)
    if ch - overlap < 200:
        overlap = ch - 200
    if overlap < 0.6 * big or PAGE - overlap < 200 or ch < 260:
        return None
    return [(x0, y0) for y0 in starts(h, ch, ch - overlap) for x0 in starts(w, PAGE, PAGE - overlap)]


def nms(b, s, thr=NMS_IOU):
    if len(b) == 0:
        return []
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    order_ = np.argsort(-s, kind="stable")
    keep = []
    while order_.size:
        i = int(order_[0])
        keep.append(i)
        rest = order_[1:]
        ix = np.clip(np.minimum(b[i, 2], b[rest, 2]) - np.maximum(b[i, 0], b[rest, 0]), 0, None)
        iy = np.clip(np.minimum(b[i, 3], b[rest, 3]) - np.maximum(b[i, 1], b[rest, 1]), 0, None)
        inter = ix * iy
        union = area[i] + area[rest] - inter
        iou = np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)
        order_ = rest[iou < thr]
    return keep


STRIP_ROWS = []                                          # (question index, example index, score, page number)


def strip_table(n_q, n_e, pages):
    """Mean over the pages of, per question and example crop, the best score of a box on that crop (0 if none)."""
    best = np.zeros((max(pages, 1), n_q, n_e))
    for qi, j, v, pg in STRIP_ROWS:
        best[pg - 1, qi, j] = max(best[pg - 1, qi, j], v)
    return np.round(best.mean(axis=0), 3).tolist(), np.round(best.std(axis=0), 3).tolist()


def read(plan, strip, sboxes, questions, origins):
    """-> ({question: [[x0, y0, x1, y1, score]]}, pages read). Without a model (dry) only the pages are counted."""
    sh = strip.shape[0]
    ch = PAGE - sh
    got = {q: ([], []) for q in questions}
    pages = 0
    sb = np.array(sboxes, float)
    STRIP_ROWS.clear()
    for x0, y0 in origins:
        piece = plan[y0:y0 + ch, x0:x0 + PAGE]
        if (piece[..., 0] < INK_LEVEL).mean() < INK_SHARE:
            continue
        if MAX_PAGES is not None and pages >= MAX_PAGES:
            break
        pages += 1
        if predictor is None:
            continue
        page = np.full((PAGE, PAGE, 3), 255, np.uint8)
        page[:sh] = strip
        page[sh:sh + piece.shape[0], :piece.shape[1]] = piece
        predictor.set_image(np.ascontiguousarray(page))
        for qi, (q, pos) in enumerate(questions.items()):
            r = predictor(bboxes=[sboxes[i] for i in pos], labels=[1] * len(pos))[0]
            xy = r.boxes.xyxy.cpu().numpy().reshape(-1, 4)
            sc = r.boxes.conf.cpu().numpy().reshape(-1)
            if STRIP:
                for b, v in zip(xy, sc):
                    if (b[1] + b[3]) / 2 < sh:
                        w = np.clip(np.minimum(b[2], sb[:, 2]) - np.maximum(b[0], sb[:, 0]), 0, None)
                        h = np.clip(np.minimum(b[3], sb[:, 3]) - np.maximum(b[1], sb[:, 1]), 0, None)
                        io = w * h / ((b[2] - b[0]) * (b[3] - b[1]) + (sb[:, 2] - sb[:, 0]) * (sb[:, 3] - sb[:, 1]) - w * h)
                        j = int(np.argmax(io))
                        if io[j] >= 0.5:
                            STRIP_ROWS.append((qi, j, float(v), pages))
            keep = (((xy[:, 1] + xy[:, 3]) / 2) >= sh) & (sc >= KEEP)
            got[q][0].append(xy[keep] - np.array([-x0, sh - y0, -x0, sh - y0]))
            got[q][1].append(sc[keep])
        predictor.reset_image()
    out = {}
    for q, (bs, ss) in got.items():
        if bs and sum(len(x) for x in bs):
            b, s = np.concatenate(bs), np.concatenate(ss)
            out[q] = [[*(round(float(v), 1) for v in b[i]), round(float(s[i]), 3)] for i in nms(b, s)]
        else:
            out[q] = []
    return out, pages


def run_group(arm, k, unit, classes, files, label_plan, results, plans):
    """One strip for these classes; halves if it does not fit. -> (pages, seconds by the T4 estimate)."""
    ex, where = [], {}
    for c in classes:
        mine = c["examples"][:k]
        where[c["cls"]] = list(range(len(ex), len(ex) + len(mine)))
        ex += mine
    strip, sboxes = build_strip(label_plan, ex)
    fits = strip is not None and strip.shape[0] < PAGE - 260 and layout(label_plan.shape, strip, sboxes) is not None
    if not fits:
        if len(classes) == 1:
            results["skipped"].append({"arm": arm, "unit": unit["unit"], "cls": classes[0]["cls"],
                                       "why": "does not fit the page"})
            return 0, 0.0
        half = len(classes) // 2
        a = run_group(arm, k, unit, classes[:half], files, label_plan, results, plans)
        b = run_group(arm, k, unit, classes[half:], files, label_plan, results, plans)
        return a[0] + b[0], a[1] + b[1]
    gid = f"{unit['unit']}|{arm}|{classes[0]['cls']}"
    results["groups"].append({"arm": arm, "unit": unit["unit"], "group": gid, "classes": [c["cls"] for c in classes],
                              "examples": {c["cls"]: len(where[c["cls"]]) for c in classes},
                              "strip_h": int(strip.shape[0])})
    pages = 0
    for f in files:
        plan = plans(f)
        origins = layout(plan.shape, strip, sboxes)
        if origins is None:
            results["skipped"].append({"arm": arm, "unit": unit["unit"], "image": f, "group": gid, "why": "layout"})
            continue
        ask = {c: v[:PROMPT_K] for c, v in where.items()}
        preds, n = read(plan, strip, sboxes, ask, origins)
        pages += n
        if STRIP and predictor is not None:
            mean, std = strip_table(len(where), len(sboxes), n)
            owner = [c for c in where for _ in where[c]]
            results.setdefault("strip", []).append({"arm": arm, "unit": unit["unit"], "group": gid, "image": f, "pages": n,
                                                    "questions": list(where), "prompted": ask, "owner": owner,
                                                    "mean": mean, "std": std})
        if predictor is not None:
            for cls, p in preds.items():
                results["preds"].append({"arm": arm, "unit": unit["unit"], "source": unit["source"], "cls": cls,
                                         "image": f, "group": gid, "boxes": p})
    return pages, pages * (SEC_PAGE + SEC_QUESTION * len(classes))


def run_unit(arm, k, alone, unit, results, alone_sel):
    cache = {}

    def plans(f):
        if f not in cache:
            cache.clear()                                            # one searched image in memory at a time
            cache[f] = gray3(img_dir / f)
        return cache[f]

    label_plan = gray3(img_dir / unit["label"])
    if not alone:
        cap = SEARCH or SEARCH_CAP.get(arm, {}).get(unit["source"])
        return run_group(arm, k, unit, unit["classes"], unit["search"][:cap], label_plan, results, plans)
    files, keys = alone_sel[unit["unit"]]
    pages, secs = 0, 0.0
    for c in unit["classes"]:
        if c["cls"] in keys:
            a = run_group(arm, k, unit, [c], files, label_plan, results, plans)
            pages, secs = pages + a[0], secs + a[1]
    return pages, secs


def work_list(units, alone_sel):
    return [(arm, k, alone, u) for arm, k, alone in ARMS for u in units if not alone or u["unit"] in alone_sel]


def estimate(units, alone_sel):
    """Pages and T4 seconds of every (arm, unit), with no model."""
    out = {}
    for arm, k, alone, u in work_list(units, alone_sel):
        r = {"skipped": [], "groups": [], "preds": []}
        pages, secs = run_unit(arm, k, alone, u, r, alone_sel)
        out[(arm, u["unit"])] = {"pages": pages, "secs": secs, "groups": len(r["groups"]), "skipped": len(r["skipped"]),
                                 "sizes": [len(g["classes"]) for g in r["groups"]]}
    return out


tasks = json.loads(tasks_f.read_text())
units = [u for u in derive_units(tasks) if not ONLY_SOURCES or u["source"] in ONLY_SOURCES]
if A.only:
    units = [u for u in units if u["unit"] in A.only.split(",")]
alone_sel = alone_plan(units)
if not units or min(len(u["classes"]) for u in units) < 1:
    sys.exit("no unit, or a unit with no symbol type to ask: that is a failure, not a result")
plan_out = {"units": units, "alone": {k: list(v) for k, v in alone_sel.items()}}

if DRY:
    est = estimate(units, alone_sel)
    by_src = {}
    for u in units:
        by_src.setdefault(u["source"], []).append(u)
    for src, us in by_src.items():
        n = [len(u["classes"]) for u in us]
        print(f"{src}: {len(us)} labelled images, types asked per image min {min(n)} / median {sorted(n)[len(n) // 2]} / "
              f"max {max(n)}, total {sum(n)}; searched images {sum(len(u['search']) for u in us)}; "
              f"left out for size {sum(len(u['left_out']) for u in us)}")
    print()
    for arm, k, alone in ARMS:
        for src, us in by_src.items():
            rows = [est[(arm, u["unit"])] for u in us if (arm, u["unit"]) in est]
            if rows:
                sizes = sorted(s for r in rows for s in r["sizes"])
                print(f"{arm:7s} {src:7s} units {len(rows):3d}  strips {sum(r['groups'] for r in rows):4d}  types per strip "
                      f"{sizes[0]}-{sizes[-1]} (median {sizes[len(sizes) // 2]})  pages {sum(r['pages'] for r in rows):6d}  "
                      f"T4 hours {sum(r['secs'] for r in rows) / 3600:5.2f}  skipped {sum(r['skipped'] for r in rows)}")
        tot = [v for (a, _), v in est.items() if a == arm]
        print(f"{arm:7s} TOTAL   pages {sum(r['pages'] for r in tot):6d}  T4 hours {sum(r['secs'] for r in tot) / 3600:5.2f}\n")
    print(f"all arms: T4 hours {sum(v['secs'] for v in est.values()) / 3600:.2f}")
    (work / "units.json").write_text(json.dumps({**plan_out, "est": {f"{a}|{u}": v for (a, u), v in est.items()}}))
else:
    results = {"device": DEV_NAME, "preds": [], "skipped": [], "groups": [], "done": [], "pages": 0}
    for arm, k, alone, u in work_list(units, alone_sel):
        t0 = time.time()
        pages, _ = run_unit(arm, k, alone, u, results, alone_sel)
        results["pages"] += pages
        results["done"].append(f"{arm}|{u['unit']}")
        print(f"{arm} {u['unit']} {len(u['classes'])} types, {pages} pages, {time.time() - t0:.0f}s", flush=True)
        (work / "sam_preds.json").write_text(json.dumps(results))      # saved after every unit
    (work / "units.json").write_text(json.dumps(plan_out))
    print("records", len(results["preds"]), "boxes", sum(len(r["boxes"]) for r in results["preds"]),
          "skipped", len(results["skipped"]))
