"""For every real symbol: did SAM 3 box it, and where does the RIGHT name rank among the names offered for it?

usage: label_rank.py <bench dir> <units.json> <out.json> <arm> <preds.json> [<preds.json> ...]

Per read (one searched image, every type asked on it) and per labelled instance of an asked type t:
  offers = for each question q, the best score of a q box that hits the instance (hit rule = score_multi's)
  boxed by any  some question boxed it (score >= FLOOR)
  boxed by own  question t boxed it
  rank          position of question t among the offers, best score first (1 = the right name has the top score)
Printed per source: share boxed by any / by its own question, share with rank 1, <= 2, <= 3, and how many names are
offered per boxed symbol (median). FLOOR = 0.1 (everything the run kept) and 0.3.
Does not check: boxes on nothing (see score_multi.py for wrong boxes); ties count in favour of the right name.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import score_multi as S  # noqa: E402

FLOORS = (0.1, 0.3)


def main():
    bench, units_f, out, arm = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    tasks = json.loads((bench / "tasks.json").read_text())
    units = {u["unit"]: u for u in json.loads(units_f.read_text())["units"]}
    inst_of = {s["file"]: s["instances"] for j in tasks["jobs"] for s in j["search"]}
    reads = defaultdict(dict)
    for f in sys.argv[5:]:
        for r in json.loads(Path(f).read_text())["preds"]:
            if r["arm"] == arm:
                reads[(r["unit"], r["image"])][r["cls"]] = r["boxes"]
    if not reads:
        sys.exit(f"no read of arm {arm}: that is a failure, not a result")
    agg = defaultdict(lambda: defaultdict(lambda: {"n": 0, "any": 0, "own": 0, "r1": 0, "r2": 0, "r3": 0, "offers": []}))
    per_type = defaultdict(lambda: defaultdict(lambda: {"n": 0, "own": 0, "r1": 0, "r3": 0, "beaten_by": defaultdict(int)}))
    for (unit, image), per_cls in sorted(reads.items()):
        src = units[unit]["source"]
        inst = [i for i in inst_of[image] if i["cls"] in per_cls]
        if not inst:
            continue
        truth = np.array([i["box"] for i in inst], float).reshape(-1, 4)
        best = {q: np.zeros(len(inst)) for q in per_cls}                 # question -> best score on each instance
        for q, boxes in per_cls.items():
            for b in boxes:
                h = S.hits(np.array(b[:4], float), truth)
                best[q][h] = np.maximum(best[q][h], b[4])
        qs = list(per_cls)
        m = np.stack([best[q] for q in qs])                               # questions x instances
        for k, i in enumerate(inst):
            own = float(best[i["cls"]][k])
            for fl in FLOORS:
                col = np.where(m[:, k] >= fl, m[:, k], 0.0)
                o = own if own >= fl else 0.0
                rank = int((col > o).sum()) + 1 if o else None
                for key in (src, "ALL"):
                    a = agg[fl][key]
                    a["n"] += 1
                    a["any"] += bool((col > 0).any())
                    a["own"] += bool(o)
                    if rank:
                        a["r1"] += rank == 1
                        a["r2"] += rank <= 2
                        a["r3"] += rank <= 3
                    if (col > 0).any():
                        a["offers"].append(int((col > 0).sum()))
                if fl == FLOORS[0]:
                    t = per_type[src][i["cls"]]
                    t["n"] += 1
                    t["own"] += bool(o)
                    t["r1"] += rank == 1
                    t["r3"] += bool(rank) and rank <= 3
                    if rank and rank > 1:
                        t["beaten_by"][qs[int(np.argmax(col))]] += 1
    res = {"arm": arm, "reads": len(reads), "floors": {}, "types": {}}
    for fl in FLOORS:
        print(f"\narm {arm}, boxes with score >= {fl}  ({len(reads)} reads)")
        print("  source   symbols  boxed by any  by own question  right name is top  in top 2  in top 3  names offered (median)")
        res["floors"][str(fl)] = {}
        for key in ["ALL"] + sorted(k for k in agg[fl] if k != "ALL"):
            a = agg[fl][key]
            med = sorted(a["offers"])[len(a["offers"]) // 2] if a["offers"] else 0
            res["floors"][str(fl)][key] = {**{k: a[k] for k in ("n", "any", "own", "r1", "r2", "r3")}, "offers_median": med}
            print(f"  {key:7s} {a['n']:8d}  {a['any'] / a['n']:11.0%}  {a['own'] / a['n']:14.0%}  {a['r1'] / a['n']:16.0%}  "
                  f"{a['r2'] / a['n']:8.0%}  {a['r3'] / a['n']:8.0%}  {med:6d}")
    for src, types in per_type.items():
        res["types"][src] = {c: {**{k: t[k] for k in ("n", "own", "r1", "r3")},
                                 "beaten_by": dict(sorted(t["beaten_by"].items(), key=lambda kv: -kv[1])[:3])}
                             for c, t in types.items()}
    out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
