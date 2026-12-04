"""What do the app's review bands and clusters hold, on the benchmark's DEV half? This gave the page its hints.

usage: review_bands.py [--per-set N] [--keep 0.30] [--from <file> --method <name>]
With --from: the items and their boxes come from a file of your own instead of SAM's benchmark run:
[{"unit", "image", "cls", "boxes": {<method name>: [[x0, y0, x1, y1, score], ...]}}].

Item = (read, symbol type) with at least one symbol to find: the boxes SAM 3 returned for that type's question (the
many-symbols run of sam_many.py, one example, original SAM 3; NOT the app's single-example page, so the mix of boxes
is noisier than the app's), kept at SAM score >= --keep and merged at IoU 0.5 as the app does. LOOK = the pair
network's probability against the type's first example; bands and clusters = review.cluster_bands (the app's own
code). A box is RIGHT if it is the best-overlapping box on a symbol of that type (score_multi's hit rule); a second
box on a symbol, or a box on anything else, is wrong.
Printed per drawing set and pooled:
  per band      boxes, right boxes, share right (the page's hint), share of all symbols to find that sit in the band
  ways to judge F1 of: keeping every box (SAM alone at --keep); "keep down to band k, remove the rest" for each k;
                a PERFECT reviewer of clusters (keeps a cluster when most of it is right; one click per cluster kept,
                nothing else touched) with the number of clusters shown and kept
Does not check: a real person; any sheet outside the benchmark; a fine-tuned SAM's boxes.
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "app"))
import bench as R  # noqa: E402
import looks as F  # noqa: E402
import review as RV  # noqa: E402
import score_multi as S  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
IMG = R.BENCH / "images"


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def f1(found, wrong, n):
    p, r = found / max(found + wrong, 1), found / max(n, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def main():
    per_set, keep = int(arg("--per-set", 40)), float(arg("--keep", 0.30))
    L = F.LOOKS
    L._load()
    P = L.P
    units = R.units()
    tasks = json.loads((R.BENCH / "tasks.json").read_text())
    inst_of = {s["file"]: s["instances"] for j in tasks["jobs"] for s in j["search"]}
    sp = R.split()
    sam = {}
    for r in json.loads(R.SAM_PREDS.read_text())["preds"]:
        if r["arm"] == "all1":
            sam[(r["unit"], r["image"], r["cls"])] = r["boxes"]
    cand = defaultdict(list)
    for unit, u in sorted(units.items()):
        if sp[unit] != "dev":
            continue
        for image in u["search"]:
            for c in u["classes"]:
                if any(i["cls"] == c["cls"] for i in inst_of[image]) and (unit, image, c["cls"]) in sam:
                    cand[u["source"]].append((unit, image, c))
    picked = []
    src_file = arg("--from", None)
    if src_file:
        method = arg("--method", "strip")
        for it in json.loads(Path(src_file).read_text()):
            if method not in it["boxes"]:                        # e.g. SMALL does not apply to every item
                continue
            c = next(x for x in units[it["unit"]]["classes"] if x["cls"] == it["cls"])
            sam[(it["unit"], it["image"], it["cls"])] = it["boxes"][method]
            picked.append((it["unit"], it["image"], c))
        print(f"{len(picked)} items from {src_file}, method {method} | SAM score kept >=", keep, flush=True)
    else:
        for src, lst in sorted(cand.items()):
            idx = np.unique(np.linspace(0, len(lst) - 1, min(per_set, len(lst))).round().astype(int))
            picked += [lst[i] for i in idx]
        print("items per set:", {s: min(per_set, len(v)) for s, v in sorted(cand.items())}, "| SAM score kept >=", keep, flush=True)
    if not picked:
        sys.exit("no item selected: that is a failure, not a result")
    T = defaultdict(lambda: defaultdict(float))
    cache, t0 = {}, time.time()

    def gray(f):
        if f not in cache:
            if len(cache) > 3:
                cache.clear()
            cache[f] = np.asarray(Image.open(IMG / f).convert("L"))
        return cache[f]

    NB = len(RV.BANDS)
    for n_done, (unit, image, c) in enumerate(picked, 1):
        u = units[unit]
        truth = np.array([i["box"] for i in inst_of[image] if i["cls"] == c["cls"]], float).reshape(-1, 4)
        raw = np.array(sam[(unit, image, c["cls"])], float).reshape(-1, 5)
        raw = raw[raw[:, 4] >= keep]
        b7 = np.concatenate([raw, np.zeros((len(raw), 2))], 1)
        boxes = RV.merge(b7)[:, :5] if len(raw) else raw
        n = len(boxes)
        for key in (u["source"], "ALL"):
            T[key]["items"] += 1
            T[key]["truth"] += len(truth)
            T[key]["boxes"] += n
        if not n:
            continue
        right = np.zeros(n, bool)
        for t in truth:
            h = np.flatnonzero([S.hits(x, t[None])[0] for x in boxes[:, :4]])
            if len(h):
                right[h[np.argmax(S.iou_many(t, boxes[h, :4]))]] = True
        ex = c["examples"][0]
        g, lab = gray(image), gray(u["label"])
        ctx = np.stack([P.context_crop(g, x) for x in boxes[:, :4]] + [P.context_crop(lab, ex)])
        wh = np.concatenate([np.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], 1), [[ex[2] - ex[0], ex[3] - ex[1]]]])
        emb = L.embed(ctx, wh)
        look = L.pairs(emb, np.arange(n), [n])[:, 0]
        bands, clusters = RV.cluster_bands(L, emb, look)
        for key in (u["source"], "ALL"):
            t_ = T[key]
            t_["all:found"] += right.sum()
            t_["all:wrong"] += n - right.sum()
            for k in range(NB):
                m = bands == k
                t_[f"band{k}:boxes"] += m.sum()
                t_[f"band{k}:right"] += (m & right).sum()
                down = bands <= k
                t_[f"down{k}:found"] += (down & right).sum()
                t_[f"down{k}:wrong"] += (down & ~right).sum()
            t_["cl:shown"] += len(clusters)
            for cl in clusters:
                r_ = right[cl["items"]]
                if r_.mean() > 0.5:
                    t_["cl:kept"] += 1
                    t_["cl:found"] += r_.sum()
                    t_["cl:wrong"] += len(r_) - r_.sum()
                t_["cl:agree"] += (r_ == (r_.mean() > 0.5)).sum()
        if n_done % 25 == 0:
            print(f"  {n_done}/{len(picked)} items, {(time.time() - t0) / 60:.1f} min", flush=True)
    for key in ["ALL"] + sorted(k for k in T if k != "ALL"):
        t_ = T[key]
        nt = t_["truth"]
        print(f"\n{key}: {int(t_['items'])} items, {int(nt)} symbols to find, {int(t_['boxes'])} boxes at SAM >= {keep} "
              f"({t_['all:found'] / max(nt, 1):.0%} of the symbols have a box)")
        print(f"  {'band':18s} {'boxes':>6s} {'right':>6s} {'share right':>12s} {'of all symbols':>15s}")
        for k, (name, lo) in enumerate(RV.BANDS):
            bx, rt = t_[f"band{k}:boxes"], t_[f"band{k}:right"]
            print(f"  {name:18s} {int(bx):6d} {int(rt):6d} {rt / max(bx, 1):12.0%} {rt / max(nt, 1):15.0%}")
        print(f"  {'way to judge':44s} {'F1':>5s} {'prec':>5s} {'recall':>6s} {'wrong':>6s}")
        ff, pp, rr = f1(t_["all:found"], t_["all:wrong"], nt)
        print(f"  {'keep every box (SAM alone)':44s} {ff:5.2f} {pp:5.0%} {rr:6.0%} {int(t_['all:wrong']):6d}")
        for k in range(NB - 1):
            ff, pp, rr = f1(t_[f"down{k}:found"], t_[f"down{k}:wrong"], nt)
            nm = f'keep down to "{RV.BANDS[k][0]}", remove the rest'
            print(f"  {nm:44s} {ff:5.2f} {pp:5.0%} {rr:6.0%} {int(t_[f'down{k}:wrong']):6d}")
        ff, pp, rr = f1(t_["cl:found"], t_["cl:wrong"], nt)
        print(f"  {'perfect reviewer of clusters':44s} {ff:5.2f} {pp:5.0%} {rr:6.0%} {int(t_['cl:wrong']):6d}   "
              f"clusters shown {t_['cl:shown'] / t_['items']:.1f} per item, kept {t_['cl:kept'] / t_['items']:.1f}; "
              f"boxes agreeing with their cluster {t_['cl:agree'] / max(t_['boxes'], 1):.0%}")


if __name__ == "__main__":
    main()
