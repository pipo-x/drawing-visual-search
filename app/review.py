"""Drawing visual search, review: sort what SAM found (on every sheet) by how much it looks like the pick, in clusters; plot the result.

After a search: the boxes of every sheet are merged (per sheet, overlapping boxes: the best SAM score stays), and the pair
network (looks.py, on this computer) gives each one LOOK = the probability that it shows the same symbol as the pick (the
best over the examples picked; 8 poses tried). SAM's score is not used for the order.
  bands     fixed steps of LOOK, closest first (BANDS below)
  clusters  inside a band, found symbols that look like EACH OTHER (average-linkage on 1 - probability, cut at
            CLUSTER_SIM) form a cluster when at least 2; the rest of the band is one "others" cluster. A band with more
            than MAX_MUTUAL boxes is not split (too many pairs): it is one cluster in LOOK order.
  atlas     one picture holding a small cut-out of every found symbol (and of the picks), for the grid in the browser
  plots     every sheet with its boxes drawn by the person's judgement (kept / removed / not decided); export writes the
            plots, one PDF of all sheets, and the boxes as CSV and JSON under work/exports/<search id>/
Does not check: whether a cluster is right (the person decides). LOOK is the network's own probability; the "about N in
100 were right" hints come from public test drawings (eval/review_bands.py), not from the sheets opened here.
"""

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

import looks as FAM

BANDS = [("Almost identical", 0.995), ("Very close", 0.98), ("Close", 0.90), ("A bit off", 0.50), ("Far off", 0.0)]
CLUSTER_SIM = 0.80
MAX_MUTUAL = 1500
THUMB, COLS = 72, 40
MERGE_IOU = 0.5
GREEN, RED, AMBER = (74, 163, 23), (12, 65, 194), (0, 161, 237)        # BGR: kept, removed, not decided


def iou_many(b, bs):
    w = np.minimum(b[2], bs[:, 2]) - np.maximum(b[0], bs[:, 0])
    h = np.minimum(b[3], bs[:, 3]) - np.maximum(b[1], bs[:, 1])
    i = np.clip(w, 0, None) * np.clip(h, 0, None)
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1]) - i + 1e-9)


def merge(boxes, thr=MERGE_IOU):
    """boxes: n x 7 (x0, y0, x1, y1, SAM score, example, sheet). Per sheet, drop a box overlapping a better one. -> m x 7"""
    out = []
    for s in np.unique(boxes[:, 6]):
        b = boxes[boxes[:, 6] == s]
        order = np.argsort(-b[:, 4], kind="stable")
        while order.size:
            i = order[0]
            out.append(b[i])
            r = order[1:]
            order = r[iou_many(b[i, :4], b[r, :4]) <= thr]
    return np.array(out).reshape(-1, 7)


def band_of(look):
    for k, (_, lo) in enumerate(BANDS):
        if look >= lo:
            return k
    return len(BANDS) - 1


def cluster_bands(L, emb, look):
    """look: LOOK of the first len(look) embedded crops. -> band index per crop, clusters [{band, pooled, items, n, look_*}]
    in reading order: bands closest first; inside a band the look-alike clusters (closest first), then the "others"."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    bands = np.array([band_of(v) for v in look])
    clusters = []
    for k in range(len(BANDS)):
        idx = np.flatnonzero(bands == k)
        if not len(idx):
            continue
        idx = idx[np.argsort(-look[idx], kind="stable")]
        groups, rest = [], idx
        if 2 <= len(idx) <= MAX_MUTUAL:
            p = L.pairs(emb, idx, idx)
            d = np.clip(1.0 - p, 0.0, 1.0)
            np.fill_diagonal(d, 0.0)
            lab = fcluster(linkage(squareform(d, checks=False), method="average"), t=1 - CLUSTER_SIM, criterion="distance")
            groups = [idx[lab == f] for f in np.unique(lab) if (lab == f).sum() >= 2]
            taken = set(int(i) for g in groups for i in g)
            rest = np.array([i for i in idx if int(i) not in taken], int)
        groups.sort(key=lambda g: -float(look[g].mean()))
        for g in groups:
            clusters.append({"band": k, "pooled": False, "items": [int(i) for i in g]})
        if len(rest):
            clusters.append({"band": k, "pooled": True, "items": [int(i) for i in rest]})
    for c, cl in enumerate(clusters):
        v = look[cl["items"]]
        cl.update({"id": c, "n": len(v), "look_mean": round(float(v.mean()), 4), "look_min": round(float(v.min()), 4), "look_max": round(float(v.max()), 4)})
    return bands, clusters


def thumb(img, box, size=THUMB, ctx=1.35):
    """Square cut-out around the box (ctx x its longest side), paper where it leaves the sheet, resized to size."""
    s = max(box[2] - box[0], box[3] - box[1], 8.0) * ctx
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    a, b, n = int(round(cx - s / 2)), int(round(cy - s / 2)), max(int(round(s)), 4)
    H, W = img.shape
    win = np.full((n, n), 255, np.uint8)
    ya, xa, yb, xb = max(b, 0), max(a, 0), min(b + n, H), min(a + n, W)
    if yb > ya and xb > xa:
        win[ya - b:yb - b, xa - a:xb - a] = img[ya:yb, xa:xb]
    return cv2.resize(win, (size, size), interpolation=cv2.INTER_AREA if n > size else cv2.INTER_LINEAR)


def build(E, job_id, raw, examples, sheets, keep, done=None):
    """raw: list of [x0, y0, x1, y1, score, example, sheet index]; sheets: list of sheet ids; done: indexes of the sheets
    whose search has finished (default: all) - only their boxes enter. -> the review (dict), saved."""
    done = list(range(len(sheets))) if done is None else sorted(done)
    L = FAM.LOOKS
    t0 = time.time()
    b = np.array(raw, float).reshape(-1, 7)
    b = b[(b[:, 4] >= keep) & np.isin(b[:, 6], done)]
    n_raw = len(b)
    b = merge(b)
    n = len(b)
    exs = [E.norm_example(e) for e in examples]
    if not n:
        rev = {"job": job_id, "n": 0, "n_raw": n_raw, "items": [], "clusters": [], "bands": [], "n_ex": len(exs), "keep": keep, "targets": list(sheets), "sheets_done": done}
        E.put(E.WORK / "jobs" / f"{job_id}_review.json", json.dumps(rev))
        return rev
    with L.lock:
        L._load()
        P = L.P
        ctx = np.zeros((n + len(exs), P.CTX, P.CTX), np.uint8)
        cols = COLS if n + len(exs) <= 4000 else int(np.ceil(np.sqrt(n + len(exs))))      # many boxes: a square picture, not a very tall one
        atlas = np.full((int(np.ceil((n + len(exs)) / cols)) * THUMB, cols * THUMB), 255, np.uint8)

        def put(i, t):
            atlas[(i // cols) * THUMB:(i // cols + 1) * THUMB, (i % cols) * THUMB:(i % cols + 1) * THUMB] = t

        for s in np.unique(b[:, 6]).astype(int):                     # one sheet in memory at a time
            img = E.gray(sheets[s], 1.0)
            for i in np.flatnonzero(b[:, 6] == s):
                ctx[i] = P.context_crop(img, b[i, :4])
                put(i, thumb(img, b[i, :4]))
        for k, e in enumerate(exs):
            ctx[n + k] = L.example_ctx(E, e)
            put(n + k, cv2.resize(255 - ctx[n + k][12:84, 12:84], (THUMB, THUMB)))   # the network's own view of the pick
        wh = np.concatenate([np.stack([b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1), np.array([[e["w"], e["h"]] for e in exs], float).reshape(-1, 2)])
        t1 = time.time()
        emb = L.embed(ctx, wh)
        look_all = L.pairs(emb, np.arange(n), np.arange(n, n + len(exs)))      # n x n_ex
        look = look_all.max(1)
        which = look_all.argmax(1)
        bands, clusters = cluster_bands(L, emb, look)
        t2 = time.time()
    tmp = E.WORK / "jobs" / f"{job_id}_atlas.tmp.png"
    cv2.imwrite(str(tmp), atlas)
    tmp.replace(E.WORK / "jobs" / f"{job_id}_atlas.png")
    hi = [1.0] + [lo for _, lo in BANDS[:-1]]
    rev = {"job": job_id, "n": n, "n_raw": n_raw, "n_ex": len(exs), "keep": keep, "model": FAM.MODEL.name, "targets": list(sheets), "sheets_done": done,
           "items": [[int(r[6]), round(float(r[0]), 1), round(float(r[1]), 1), round(float(r[2]), 1), round(float(r[3]), 1),
                      round(float(r[4]), 3), round(float(look[i]), 4), int(bands[i]), int(which[i])] for i, r in enumerate(b)],
           "clusters": clusters,
           "bands": [{"name": nm, "lo": lo, "hi": hi[k], "n": int((bands == k).sum())} for k, (nm, lo) in enumerate(BANDS)],
           "atlas": {"cell": THUMB, "cols": cols},
           "seconds": {"cutouts": round(t1 - t0, 1), "compare": round(t2 - t1, 1)}}
    E.put(E.WORK / "jobs" / f"{job_id}_review.json", json.dumps(rev))
    return rev


def load(E, job_id):
    f = E.WORK / "jobs" / f"{job_id}_review.json"
    if not f.exists():
        raise ValueError("this search has no review yet")
    return json.loads(f.read_text())


def key(it):
    """A found box, named by its sheet and corners: a judgement stays with its box when the review is rebuilt."""
    return f"{it[0]}:{it[1]}:{it[2]}:{it[3]}:{it[4]}"


def _dec_file(E, job_id):
    f = E.WORK / "jobs" / f"{job_id}_dec.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    return d if isinstance(d, dict) else {}


def decisions(E, job_id, rev):
    d = _dec_file(E, job_id)
    return [int(d.get(key(it), 0)) for it in rev["items"]]


def save_decisions(E, job_id, rev, dec):
    if len(dec) != len(rev["items"]) or not all(v in (-1, 0, 1) for v in dec):
        raise ValueError("the judgements do not match this search")
    d = _dec_file(E, job_id)
    for it, v in zip(rev["items"], dec):
        if v:
            d[key(it)] = int(v)
        else:
            d.pop(key(it), None)
    E.put(E.WORK / "jobs" / f"{job_id}_dec.json", json.dumps(d))


def counts(rev, dec, n_sheets):
    out = [{"kept": 0, "removed": 0, "open": 0} for _ in range(n_sheets)]
    for it, d in zip(rev["items"], dec):
        out[it[0]]["kept" if d > 0 else "removed" if d < 0 else "open"] += 1
    return out


def plot(E, sid, items, dec, max_side=None, removed=True, title=None):
    """The sheet with its boxes by judgement. items: this sheet's [x0, y0, x1, y1]; dec: their judgements. -> BGR image"""
    img = E.gray(sid, 1.0)
    f = 1.0
    if max_side and max(img.shape) > max_side:
        f = max_side / max(img.shape)
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    lw = max(2, int(round(max(out.shape[:2]) / 900)))
    for want in (-1, 0, 1):                                         # kept boxes drawn last, on top
        if want < 0 and not removed:
            continue
        for b, d in zip(items, dec):
            if d != want:
                continue
            p0, p1 = (int(round(b[0] * f)) - lw, int(round(b[1] * f)) - lw), (int(round(b[2] * f)) + lw, int(round(b[3] * f)) + lw)
            cv2.rectangle(out, p0, p1, GREEN if d > 0 else RED if d < 0 else AMBER, lw + 1 if d > 0 else max(1, lw - 1), cv2.LINE_AA)
    if title:
        h = max(28, int(out.shape[1] / 60))
        bar = np.full((int(h * 1.7), out.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, title, (int(h * 0.5), int(h * 1.2)), cv2.FONT_HERSHEY_SIMPLEX, h / 32, (20, 20, 19), max(1, h // 14), cv2.LINE_AA)
        out = np.vstack([bar, out])
    return out


def export(E, job_id, sheets, metas, dec):
    """Write the plots, one PDF, and the boxes. -> {"folder", "files"}"""
    from PIL import Image
    rev = load(E, job_id)
    save_decisions(E, job_id, rev, dec)
    out = E.WORK / "exports" / job_id
    out.mkdir(parents=True, exist_ok=True)
    cnt = counts(rev, dec, len(sheets))
    word = {1: "keep", -1: "remove", 0: "not decided"}
    rows, pages, files = [], [], []
    for s, (sid, m) in enumerate(zip(sheets, metas)):
        ids = [i for i, it in enumerate(rev["items"]) if it[0] == s]
        boxes, d = [rev["items"][i][1:5] for i in ids], [dec[i] for i in ids]
        label = m["name"] + (f" p{m['page']}" if m.get("pages", 1) > 1 else "")
        title = f"{label}   kept {cnt[s]['kept']}   removed {cnt[s]['removed']}   not decided {cnt[s]['open']}"
        stem = f"{s + 1:02d}_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(m["name"]).stem)[:60] + (f"_p{m['page']}" if m.get("pages", 1) > 1 else "")
        big = plot(E, sid, boxes, d, max_side=7000, title=title)
        cv2.imwrite(str(out / f"{stem}.jpg"), big, [cv2.IMWRITE_JPEG_QUALITY, 90])
        files.append(f"{stem}.jpg")
        small = big if max(big.shape[:2]) <= 3600 else cv2.resize(big, None, fx=3600 / max(big.shape[:2]), fy=3600 / max(big.shape[:2]), interpolation=cv2.INTER_AREA)
        pages.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        for i in ids:
            it = rev["items"][i]
            rows.append({"sheet": label, "file": m.get("path", ""), "page": m.get("page", 1), "x0": it[1], "y0": it[2], "x1": it[3], "y1": it[4],
                         "judgement": word[dec[i]], "looks_like_pick": it[6], "closeness": rev["bands"][it[7]]["name"], "sam_score": it[5]})
    if not rows and not pages:
        raise ValueError("nothing to export")
    pages[0].save(str(out / "all_sheets.pdf"), "PDF", save_all=True, append_images=pages[1:], resolution=150.0)
    with open(out / "boxes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["sheet"])
        w.writeheader()
        w.writerows(rows)
    (out / "boxes.json").write_text(json.dumps({"search": job_id, "keep_sam_score": rev["keep"], "model": rev.get("model"),
                                                "sheets": [{"sheet": m["name"], "page": m.get("page", 1), "width": m["w"], "height": m["h"], **c} for m, c in zip(metas, cnt)],
                                                "boxes": rows}, indent=1))
    with open(out / "counts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sheet", "page", "kept", "removed", "not decided"])
        for m, c in zip(metas, cnt):
            w.writerow([m["name"], m.get("page", 1), c["kept"], c["removed"], c["open"]])
    return {"folder": str(out), "files": ["all_sheets.pdf", "boxes.csv", "boxes.json", "counts.csv"] + files}


def export_takeoff(E, out_id, sheets, metas, items):
    """The takeoff as files. sheets: sheet ids; items: [{"name", "color": [r, g, b], "marks": [[sheet index, x0, y0, x1, y1,
    "found" | "hand"], ...]}]. Every counted symbol is highlighted in its item's colour (the paper takes the colour, the
    ink stays black, like a highlighter). Writes work/exports/<out_id>/: one picture per sheet with a legend, all_sheets.pdf,
    quantities.csv (items x sheets), marks.csv, takeoff.json. -> {"id", "folder", "files"}
    Does not check: that the counts are right (they are the person's)."""
    from PIL import Image
    out = E.WORK / "exports" / out_id
    out.mkdir(parents=True, exist_ok=True)
    labels = [m["name"] + (f" p{m['page']}" if m.get("pages", 1) > 1 else "") for m in metas]
    qty = [[0] * len(sheets) for _ in items]
    rows, pages, files = [], [], []
    for s, (sid, m) in enumerate(zip(sheets, metas)):
        img = E.gray(sid, 1.0)
        f = min(1.0, 7000 / max(img.shape))
        if f < 1:
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        pic = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        H, W = pic.shape[:2]
        lw = max(1, int(round(max(H, W) / 2600)))
        legend = []
        for k, it in enumerate(items):
            bgr = np.array(it["color"][::-1], np.uint8)
            dark = tuple(int(v * 0.55) for v in bgr)
            n = 0
            for mk in it["marks"]:
                if mk[0] != s:
                    continue
                n += 1
                x0, y0, x1, y1 = [v * f for v in mk[1:5]]
                pad = 0.14 * max(x1 - x0, y1 - y0)
                a, b, c, d = max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(W, int(x1 + pad) + 1), min(H, int(y1 + pad) + 1)
                pic[b:d, a:c] = np.minimum(pic[b:d, a:c], bgr)
                cv2.rectangle(pic, (a, b), (c - 1, d - 1), dark, lw, cv2.LINE_AA)
                rows.append({"item": it["name"], "sheet": labels[s], "file": m.get("path", ""), "page": m.get("page", 1),
                             "x0": round(mk[1], 1), "y0": round(mk[2], 1), "x1": round(mk[3], 1), "y1": round(mk[4], 1),
                             "how": "added by hand" if len(mk) > 5 and mk[5] == "hand" else "found and checked"})
            qty[k][s] = n
            if n:
                legend.append((it["name"], n, bgr))
        h = max(30, int(W / 62))
        bar = np.full((int(h * 1.9), W, 3), 255, np.uint8)
        x = int(h * 0.5)
        fs, th = h / 34, max(1, h // 15)
        cv2.putText(bar, labels[s], (x, int(h * 1.25)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), th + 1, cv2.LINE_AA)
        x += cv2.getTextSize(labels[s], cv2.FONT_HERSHEY_SIMPLEX, fs, th + 1)[0][0] + int(h * 1.2)
        for name, n, bgr in legend:
            text = f"{name}: {n}"
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0]
            if x + tw + h > W:
                break
            cv2.rectangle(bar, (x - int(h * 0.25), int(h * 0.42)), (x + tw + int(h * 0.25), int(h * 1.5)), tuple(int(v) for v in bgr), -1)
            cv2.putText(bar, text, (x, int(h * 1.25)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), th, cv2.LINE_AA)
            x += tw + int(h * 1.1)
        pic = np.vstack([bar, pic])
        stem = f"{s + 1:02d}_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(m["name"]).stem)[:60] + (f"_p{m['page']}" if m.get("pages", 1) > 1 else "")
        cv2.imwrite(str(out / f"{stem}.jpg"), pic, [cv2.IMWRITE_JPEG_QUALITY, 90])
        files.append(f"{stem}.jpg")
        small = pic if max(pic.shape[:2]) <= 3600 else cv2.resize(pic, None, fx=3600 / max(pic.shape[:2]), fy=3600 / max(pic.shape[:2]), interpolation=cv2.INTER_AREA)
        pages.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    if not pages:
        raise ValueError("nothing to export: add drawings first")
    pages[0].save(str(out / "all_sheets.pdf"), "PDF", save_all=True, append_images=pages[1:], resolution=150.0)
    with open(out / "quantities.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Item", "Total"] + labels)
        for it, q in zip(items, qty):
            w.writerow([it["name"], sum(q)] + q)
    with open(out / "marks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", "sheet", "file", "page", "x0", "y0", "x1", "y1", "how"])
        w.writeheader()
        w.writerows(rows)
    E.put(out / "takeoff.json", json.dumps({"sheets": [{"sheet": lb, "file": m.get("path", ""), "page": m.get("page", 1), "width": m["w"], "height": m["h"]} for lb, m in zip(labels, metas)],
                                           "items": [{"name": it["name"], "total": sum(q), "per_sheet": q} for it, q in zip(items, qty)], "marks": rows}, indent=1))
    return {"id": out_id, "folder": str(out), "files": ["all_sheets.pdf", "quantities.csv", "marks.csv", "takeoff.json"] + files}
