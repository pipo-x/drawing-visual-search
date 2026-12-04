"""Score SAM 3 asked for many symbol types at once: every box carries a label, and the label has to be right.

usage: score_multi.py <bench dir> <units.json> <out.json> <preds.json> [<preds.json> ...]
       score_multi.py --selftest

A READ = one searched image of one labelled image ("unit") in one arm (all1, alone1, all3, all5). Its boxes are
the answers to every question asked on it, each box labelled with the symbol type it was the answer for.
Two ways of putting the answers together:
  separate  every type's boxes are taken as they are
  merged    "best label wins": boxes are taken best score first, and a box is dropped when it overlaps (IoU >=
            MERGE_IOU) an already kept box of ANOTHER type. One spot, one label.
What happens to each kept box (boxes best first, one instance takes one box; hit rule = hits() below):
  right      it hits a not yet taken instance of its own type
  second     it hits only taken instances of its own type
  mislabel   it hits no instance of its own type but one of another type (asked or not): right spot, wrong name
  nothing    it hits no labelled instance
found = right; wrong = second + mislabel + nothing. Truth = the instances, on the searched image, of the types
asked in that read. Types not asked (not on the labelled image, or too big for the strip) cannot be found and
are not in the truth; a box on one is a mislabel.
A box's outcome depends only on boxes with a higher score, so one pass gives the result at every cut-off.
Writes per (arm, way): pooled, per source and per symbol type counts at each cut-off, the mislabel pairs, and the
like-for-like comparisons (same reads and types in both arms).
Does not check: instances the datasets did not label (a box on one counts as "nothing"); whether two labelled
types are in truth the same drawn symbol.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CUTS = [round(0.1 + 0.05 * i, 2) for i in range(17)]     # 0.10 .. 0.90
MERGE_IOU = 0.5
KINDS = ("right", "second", "mislabel", "nothing")


def iou_many(b, bs):
    w = np.minimum(b[2], bs[:, 2]) - np.maximum(b[0], bs[:, 0])
    h = np.minimum(b[3], bs[:, 3]) - np.maximum(b[1], bs[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    union = (b[2] - b[0]) * (b[3] - b[1]) + (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1]) - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def hits(p, ts):
    """Which instances (rows of ts) the box p hits: the box centre lies in the instance box widened by 15%, or the
    instance centre lies in the box, or IoU >= 0.3."""
    pc = ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2)
    tcx, tcy = (ts[:, 0] + ts[:, 2]) / 2, (ts[:, 1] + ts[:, 3]) / 2
    gw, gh = 0.15 * (ts[:, 2] - ts[:, 0]), 0.15 * (ts[:, 3] - ts[:, 1])
    a = (ts[:, 0] - gw <= pc[0]) & (pc[0] <= ts[:, 2] + gw) & (ts[:, 1] - gh <= pc[1]) & (pc[1] <= ts[:, 3] + gh)
    b = (p[0] <= tcx) & (tcx <= p[2]) & (p[1] <= tcy) & (tcy <= p[3])
    return a | b | (iou_many(p, ts) >= 0.3)


def merge(boxes, labels, thr=MERGE_IOU):
    """Best label wins. boxes: n x 5 (x0, y0, x1, y1, score) sorted best first. -> indices kept."""
    alive = np.ones(len(boxes), bool)
    keep = []
    for i in range(len(boxes)):
        if not alive[i]:
            continue
        keep.append(i)
        rest = np.arange(i + 1, len(boxes))
        rest = rest[alive[rest]]
        if rest.size:
            clash = (iou_many(boxes[i], boxes[rest]) >= thr) & (labels[rest] != labels[i])
            alive[rest[clash]] = False
    return keep


def outcomes(boxes, labels, truth, tcls):
    """boxes sorted best first. -> [(kind, other type or None)] per box."""
    taken = np.zeros(len(truth), bool)
    out = []
    for p, lab in zip(boxes, labels):
        if not len(truth):
            out.append(("nothing", None))
            continue
        h = hits(p, truth)
        own = h & (tcls == lab)
        free = own & ~taken
        if free.any():
            idx = np.flatnonzero(free)
            taken[idx[np.argmax(iou_many(p, truth[idx]))]] = True
            out.append(("right", None))
        elif own.any():
            out.append(("second", None))
        elif h.any():
            idx = np.flatnonzero(h)
            out.append(("mislabel", str(tcls[idx[np.argmax(iou_many(p, truth[idx]))]])))
        else:
            out.append(("nothing", None))
    return out


def score_read(per_cls, inst):
    """per_cls: {type: [[x0, y0, x1, y1, score]]} = the answers of one read; inst: [{"box", "cls"}] of the image.
    -> {way: [(type, score, kind, other)]}, {type: instances}"""
    truth = np.array([i["box"] for i in inst], float).reshape(-1, 4)
    tcls = np.array([i["cls"] for i in inst], object)
    rows = [(*b, c) for c, bs in per_cls.items() for b in bs]
    rows.sort(key=lambda r: (-r[4], r[5], r[0], r[1]))
    boxes = np.array([r[:5] for r in rows], float).reshape(-1, 5)
    labels = np.array([r[5] for r in rows], object)
    res = {}
    for way in ("separate", "merged"):
        idx = list(range(len(rows))) if way == "separate" else merge(boxes, labels)
        oc = outcomes(boxes[idx], labels[idx], truth, tcls)
        res[way] = [(str(labels[i]), float(boxes[i, 4]), k, o) for i, (k, o) in zip(idx, oc)]
    n_truth = {c: int((tcls == c).sum()) for c in per_cls}
    return res, n_truth


def tally(rows, truth):
    """rows: [(score, kind)] -> {cut: {found, truth, second, mislabel, nothing}}"""
    out = {}
    for c in CUTS:
        t = {k: 0 for k in KINDS}
        for s, k in rows:
            if s >= c:
                t[k] += 1
        out[str(c)] = {"found": t["right"], "truth": truth, "second": t["second"], "mislabel": t["mislabel"],
                       "nothing": t["nothing"]}
    return out


def prf(t):
    wrong = t["second"] + t["mislabel"] + t["nothing"]
    p = t["found"] / (t["found"] + wrong) if t["found"] + wrong else 0.0
    r = t["found"] / t["truth"] if t["truth"] else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def selftest():
    inst = [{"box": [10, 10, 30, 30], "cls": "a"}, {"box": [100, 10, 120, 30], "cls": "a"},
            {"box": [200, 10, 230, 40], "cls": "b"}, {"box": [300, 10, 330, 40], "cls": "c"}]
    key = {"a": [[10, 10, 30, 30, 0.9], [100, 10, 120, 30, 0.8]], "b": [[200, 10, 230, 40, 0.7]]}
    res, n = score_read(key, inst)
    ok = [all(k == "right" for _, _, k, _ in res[w]) and len(res[w]) == 3 for w in res] == [True, True] and n == {"a": 2, "b": 1}
    swap = {"a": [[200, 10, 230, 40, 0.7]], "b": [[10, 10, 30, 30, 0.9], [100, 10, 120, 30, 0.8]]}
    res, _ = score_read(swap, inst)
    ok &= all(k == "mislabel" for _, _, k, _ in res["merged"]) and sorted(o for _, _, _, o in res["merged"]) == ["a", "a", "b"]
    # a look-alike box of "b" on an "a" instance, weaker than a's own box: separate keeps it, merged drops it
    look = {"a": [[10, 10, 30, 30, 0.9]], "b": [[11, 11, 31, 31, 0.6], [200, 10, 230, 40, 0.5]]}
    res, _ = score_read(look, inst)
    ok &= [k for _, _, k, _ in res["separate"]] == ["right", "mislabel", "right"]
    ok &= [k for _, _, k, _ in res["merged"]] == ["right", "right"]
    # ... and stronger than a's own box: the wrong label wins the spot, the right box is lost
    steal = {"a": [[10, 10, 30, 30, 0.5]], "b": [[11, 11, 31, 31, 0.6]]}
    res, _ = score_read(steal, inst)
    ok &= [(lab, k) for lab, _, k, _ in res["merged"]] == [("b", "mislabel")]
    ok &= sorted((lab, k) for lab, _, k, _ in res["separate"]) == [("a", "right"), ("b", "mislabel")]
    # a second box on a found instance, a box on nothing, a box on a type that was not asked ("c")
    more = {"a": [[10, 10, 30, 30, 0.9], [12, 14, 34, 36, 0.4], [500, 500, 520, 520, 0.3], [300, 10, 330, 40, 0.2]]}
    res, _ = score_read(more, inst)
    ok &= [(k, o) for _, _, k, o in res["merged"]] == [("right", None), ("second", None), ("nothing", None), ("mislabel", "c")]
    t = tally([(s, k) for _, s, k, _ in res["merged"]], 2)
    ok &= t["0.1"] == {"found": 1, "truth": 2, "second": 1, "mislabel": 1, "nothing": 1} and t["0.5"]["second"] == 0
    ok &= score_read({"a": []}, inst)[0]["merged"] == []
    print("selftest", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


def main():
    bench, units_f, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    tasks = json.loads((bench / "tasks.json").read_text())
    units = {u["unit"]: u for u in json.loads(units_f.read_text())["units"]}
    inst_of = {}
    for j in tasks["jobs"]:
        for s in j["search"]:
            inst_of[s["file"]] = s["instances"]
    preds, skipped, done, planned, pages = [], [], [], [], 0
    for f in sys.argv[4:]:
        r = json.loads(Path(f).read_text())
        preds += r["preds"]
        skipped += r["skipped"]
        done += r["done"]
        planned += r.get("planned", r["done"])
        pages += r["pages"]
    if not preds:
        sys.exit("no predictions in the files: that is a failure, not a result")
    reads = defaultdict(dict)
    for r in preds:
        if r["cls"] in reads[(r["arm"], r["unit"], r["image"])]:
            sys.exit(f"two records for {r['arm']} {r['unit']} {r['image']} {r['cls']}")
        reads[(r["arm"], r["unit"], r["image"])][r["cls"]] = r["boxes"]
    # per (arm, way): rows per (unit, image, type) so that like-for-like sets can be cut afterwards
    cell = defaultdict(lambda: {"rows": [], "truth": 0})
    pairs = defaultdict(lambda: defaultdict(list))
    for (arm, unit, image), per_cls in sorted(reads.items()):
        if image not in units[unit]["search"]:
            sys.exit(f"{image} is not a searched image of {unit}")
        res, n_truth = score_read(per_cls, inst_of[image])
        for way, rows in res.items():
            for c in per_cls:
                cell[(arm, way, unit, image, c)]["truth"] = n_truth[c]
            for lab, s, k, o in rows:
                cell[(arm, way, unit, image, lab)]["rows"].append((s, k))
                if k == "mislabel":
                    pairs[(arm, way)][(units[unit]["source"], o, lab)].append(s)
    src = {u: units[u]["source"] for u in units}
    arms = sorted({k[0] for k in cell})

    def pooled(keys):
        rows, truth = [], 0
        for k in keys:
            rows += cell[k]["rows"]
            truth += cell[k]["truth"]
        return tally(rows, truth)

    result = {"cuts": CUTS, "merge_iou": MERGE_IOU, "pages": pages, "done": len(done), "planned": len(set(planned)),
              "skipped": skipped, "arms": {}, "compare": {}, "types": {}, "pairs": {}}
    for arm in arms:
        for way in ("separate", "merged"):
            keys = [k for k in cell if k[0] == arm and k[1] == way]
            by_src, by_type = defaultdict(list), defaultdict(list)
            for k in keys:
                by_src[src[k[2]]].append(k)
                by_type[(src[k[2]], k[4])].append(k)
            result["arms"][f"{arm}|{way}"] = {
                "reads": len({k[2:4] for k in keys}), "units": len({k[2] for k in keys}), "types": len(by_type),
                "pooled": pooled(keys), "by_source": {s: pooled(v) for s, v in sorted(by_src.items())},
                "types_by_source": {s: len({t for t in by_type if t[0] == s}) for s in by_src}}
            result["types"][f"{arm}|{way}"] = {f"{s}|{c}": pooled(v) for (s, c), v in sorted(by_type.items())}
            result["pairs"][f"{arm}|{way}"] = [{"source": s, "true": t, "said": l, "scores": sorted(v, reverse=True)}
                                                for (s, t, l), v in sorted(pairs[(arm, way)].items())]
    # like for like: the (unit, image, type) triples present in both arms
    for a, b in (("all1", "alone1"), ("all1", "all3"), ("all1", "all5"), ("all3", "all5")):
        ka = {k[2:] for k in cell if k[0] == a and k[1] == "merged"}
        kb = {k[2:] for k in cell if k[0] == b and k[1] == "merged"}
        common = sorted(ka & kb)
        if not common:
            continue
        entry = {"triples": len(common), "reads": len({k[:2] for k in common}), "types": len({(src[k[0]], k[2]) for k in common})}
        for arm in (a, b):
            for way in ("separate", "merged"):
                keys = [(arm, way, *k) for k in common]
                by_src = defaultdict(list)
                for k in keys:
                    by_src[src[k[2]]].append(k)
                entry[f"{arm}|{way}"] = {"pooled": pooled(keys), "by_source": {s: pooled(v) for s, v in sorted(by_src.items())}}
        result["compare"][f"{a}~{b}"] = entry
    out.write_text(json.dumps(result))
    print(f"{len(reads)} reads from {len(set(done))} of {len(set(planned))} planned (arm, labelled image) pairs, "
          f"{pages} pages, skipped {len(skipped)} -> {out}")
    for key, a in result["arms"].items():
        best = max(CUTS, key=lambda c: prf(a["pooled"][str(c)])[2])
        line = []
        for c in (0.3, 0.5, best):
            t = a["pooled"][str(c)]
            p, r, f1 = prf(t)
            line.append(f"cut {c:.2f}: found {t['found']}/{t['truth']} ({r:.0%}), wrong {t['second'] + t['mislabel'] + t['nothing']}"
                        f" (mislabel {t['mislabel']}), F1 {f1:.2f}")
        print(f"{key:16s} reads {a['reads']:3d} types {a['types']:3d} | " + " | ".join(line))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
