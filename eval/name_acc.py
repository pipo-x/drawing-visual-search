"""How often does the pair network give a real symbol the RIGHT name? (Comparable to SAM's "right name first".)

usage: name_acc.py <preds.probs.json> [<preds.probs.json> ...] [--half dev|test|all]

For every labelled instance of an asked type on a read: the spots that hit it (score_multi's hit rule); the spot
with the highest IoU is "its" spot. Counted: covered (some spot hits it), right name first (the network's best type
for that spot is the true type), right name in top 3, and the median number of types with probability >= 0.5 there.
Per drawing set and pooled. The split (dev / test) is bench.split()'s (units by name, even = dev).
Does not check: wrong boxes elsewhere (see eval_halves.py for precision).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as R  # noqa: E402
import score_multi as S  # noqa: E402

half = sys.argv[sys.argv.index("--half") + 1] if "--half" in sys.argv else "all"
files = [a for a in sys.argv[1:] if a.endswith(".json")]
tasks = json.loads((R.BENCH / "tasks.json").read_text())
inst_of = {s["file"]: s["instances"] for j in tasks["jobs"] for s in j["search"]}
us, sp = R.units(), R.split()
for f in files:
    d = json.loads(Path(f).read_text())
    agg = defaultdict(lambda: defaultdict(int))
    above = defaultdict(list)
    for key, v in d.items():
        unit, image = key.split("|")
        if half != "all" and sp[unit] != half:
            continue
        src = us[unit]["source"]
        types = v["types"]
        spots = np.array(v["spots"], float).reshape(-1, 5)[:, :4]          # x0, y0, x1, y1 (5th = SAM score)
        pr = np.array(v["probs"], float).reshape(len(spots), len(types))
        for inst in inst_of[image]:
            if inst["cls"] not in types:
                continue
            t = np.array(inst["box"], float)
            for k in (src, "ALL"):
                agg[k]["n"] += 1
            if not len(spots):
                continue
            h = np.array([S.hits(s, t[None])[0] for s in spots])
            if not h.any():
                continue
            idx = np.flatnonzero(h)
            j = idx[np.argmax(S.iou_many(t, spots[idx]))]
            order = np.argsort(-pr[j])
            ti = types.index(inst["cls"])
            for k in (src, "ALL"):
                agg[k]["covered"] += 1
                agg[k]["first"] += int(order[0] == ti)
                agg[k]["top3"] += int(ti in order[:3])
                above[k].append(int((pr[j] >= 0.5).sum()))
    print(f"\n{Path(f).name} ({half})")
    print("  set        symbols  covered  right name first  in top 3  names >= 0.5 (median)")
    for k in ["ALL"] + sorted(x for x in agg if x != "ALL"):
        a = agg[k]
        n = max(a["n"], 1)
        print(f"  {k:8s} {a['n']:9d} {a['covered'] / n:8.0%} {a['first'] / n:17.0%} {a['top3'] / n:9.0%} "
              f"{int(np.median(above[k])) if above[k] else 0:8d}")
