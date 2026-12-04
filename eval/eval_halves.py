"""Score SAM 3 alone and SAM 3 + pair network on the same reads: DEV half for choices, TEST half for the report.

usage: eval_halves.py dev  <out.json> <preds.json> [<preds.json> ...]
       eval_halves.py test <out.json> <dev out.json> <preds.json> [<preds.json> ...]
       (FINE_TOP=1 in the environment adds cut-offs near 1: the pair network's probabilities crowd there, and the
        published pair-network rows were chosen with it)

Every preds file holds records {arm, unit, source, cls, image, boxes} (score_multi format); arms are scored apart.
SAM 3's runs: pass sam_many.py's sam_preds.json; only its arms in SAM_ARMS are used. Pair-network arms start with
"pn_" (infer_bench.py). Arms starting with "tm_" / "mp_" belong to a comparison method whose code is not here.
Per arm and way ("separate" = boxes as output, "merged" = best label per spot, score_multi.merge) and cut-off:
found (right place and right name), truth, wrong = second + mislabel + nothing, precision, recall, F1 pooled over
all symbols; and the average F1 over symbol types (each type of each unit counted once; types with nothing to find
are left out of the average). Scoring and hit rule = score_multi.py.
dev:  for each arm, the way and cut-off with the best pooled F1 on DEV are chosen and written to <out.json>
      (one choice for all sets, and one per drawing set: "at_by_set").
test: each arm is scored on TEST at its DEV choice only (no choice is made on TEST).
Does not check: real copies the datasets did not label (they count as wrong boxes).
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as RM  # noqa: E402
import score_multi as S  # noqa: E402

SAM_ARMS = ("all1", "all3")
S.CUTS = [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.925, 0.95, 0.975, 1.0]   # finer at the top
if os.environ.get("FINE_TOP"):   # the pair network's probabilities crowd near 1 (the SAM-alone rows were chosen without it)
    S.CUTS = sorted(set(S.CUTS[:-1] + [0.98, 0.985, 0.99, 0.993, 0.996, 0.998, 0.999, 0.9995, 1.0]))
SETS = ("fpc", "fnde", "planta", "pid")


def load(files, half):
    sp = RM.split()
    reads = defaultdict(lambda: defaultdict(dict))                       # arm -> (unit, image) -> {cls: boxes}
    for f in files:
        for r in json.loads(Path(f).read_text())["preds"]:
            if r["arm"].startswith(("tm_", "mp_", "pn_")) or r["arm"] in SAM_ARMS:
                if sp[r["unit"]] == half:
                    reads[r["arm"]][(r["unit"], r["image"])][r["cls"]] = r["boxes"]
    if not reads:
        sys.exit("no record selected: that is a failure, not a result")
    return reads


def score_arm(per_read, inst_of, src_of):
    """-> {way: {"rows": {(unit, image, cls): [(score, kind)]}, "truth": {(unit, image, cls): n}}}"""
    out = {w: {"rows": defaultdict(list), "truth": {}} for w in ("separate", "merged")}
    for (unit, image), per_cls in per_read.items():
        res, n_truth = S.score_read(per_cls, inst_of[image])
        for way, rows in res.items():
            for c in per_cls:
                out[way]["truth"][(unit, image, c)] = n_truth[c]
            for lab, s, k, _ in rows:
                out[way]["rows"][(unit, image, lab)].append((s, k))
    return out


def summary(sc, src_of, cut):
    """Pooled and per-set counts at one cut-off, and the average F1 over symbol types."""
    pooled = defaultdict(lambda: {"found": 0, "truth": 0, "second": 0, "mislabel": 0, "nothing": 0})
    per_type = defaultdict(lambda: {"found": 0, "truth": 0, "second": 0, "mislabel": 0, "nothing": 0})
    keys = set(sc["truth"]) | set(sc["rows"])
    for k in keys:
        unit, image, c = k
        t = sc["truth"].get(k, 0)
        cnt = {"found": 0, "second": 0, "mislabel": 0, "nothing": 0}
        for s, kind in sc["rows"].get(k, ()):
            if s >= cut:
                cnt["found" if kind == "right" else kind] += 1
        for key in ("ALL", src_of[unit]):
            p = pooled[key]
            p["truth"] += t
            for a, v in cnt.items():
                p[a] += v
        ty = per_type[(unit, c)]
        ty["truth"] += t
        for a, v in cnt.items():
            ty[a] += v
    f1s = defaultdict(list)
    for (unit, c), t in per_type.items():
        if t["truth"]:
            f1s["ALL"].append(S.prf(t)[2])
            f1s[src_of[unit]].append(S.prf(t)[2])
    out = {}
    for key, p in pooled.items():
        pr, rc, f1 = S.prf(p)
        out[key] = {**p, "wrong": p["second"] + p["mislabel"] + p["nothing"], "precision": pr, "recall": rc, "f1": f1,
                    "type_f1": sum(f1s[key]) / len(f1s[key]) if f1s[key] else 0.0, "types": len(f1s[key])}
    return out


def summary_by_set(sc_ways, src_of, choice_set):
    """Each drawing set at its own (way, cut); pooled ALL = the sum of the sets. -> same shape as summary()."""
    out, f1s = {}, []
    tot = {"found": 0, "truth": 0, "second": 0, "mislabel": 0, "nothing": 0}
    for src, ch in choice_set.items():
        sc = sc_ways[ch["way"]]
        part = {"rows": {k: v for k, v in sc["rows"].items() if src_of[k[0]] == src},
                "truth": {k: v for k, v in sc["truth"].items() if src_of[k[0]] == src}}
        sm = summary(part, src_of, ch["cut"])
        if src in sm:
            out[src] = {**sm[src], "way": ch["way"], "cut": ch["cut"]}
            for a in tot:
                tot[a] += sm[src][a]
            f1s += [sm[src]["type_f1"]] * sm[src]["types"]
    pr, rc, f1 = S.prf(tot)
    out["ALL"] = {**tot, "wrong": tot["second"] + tot["mislabel"] + tot["nothing"], "precision": pr, "recall": rc, "f1": f1,
                  "type_f1": sum(f1s) / len(f1s) if f1s else 0.0, "types": len(f1s)}
    return out


def main():
    half = sys.argv[1]
    out = Path(sys.argv[2])
    choice = json.loads(Path(sys.argv[3]).read_text())["choice"] if half == "test" else None
    files = sys.argv[4:] if half == "test" else sys.argv[3:]
    tasks = json.loads((RM.BENCH / "tasks.json").read_text())
    inst_of = {s["file"]: s["instances"] for j in tasks["jobs"] for s in j["search"]}
    src_of = {k: u["source"] for k, u in RM.units().items()}
    reads = load(files, half)
    result = {"half": half, "arms": {}, "choice": {}}
    for arm, per_read in sorted(reads.items()):
        sc = score_arm(per_read, inst_of, src_of)
        table = {(w, c): summary(sc[w], src_of, c) for w in sc for c in S.CUTS}
        if half == "dev":
            best = max(table, key=lambda wc: table[wc]["ALL"]["f1"])
            per_set = {src: dict(zip(("way", "cut"), max((wc for wc in table if src in table[wc]),
                                                          key=lambda wc: table[wc][src]["f1"])))
                       for src in SETS if any(src in v for v in table.values())}
            result["choice"][arm] = {"way": best[0], "cut": best[1], "by_set": per_set}
        else:
            if arm not in choice:
                sys.exit(f"{arm} has no DEV choice: run dev first")
            best = (choice[arm]["way"], choice[arm]["cut"])
        result["arms"][arm] = {"way": best[0], "cut": best[1], "reads": len(per_read),
                               "at": summary(sc[best[0]], src_of, best[1]),
                               "curve": {str(c): table[(best[0], c)]["ALL"] for c in S.CUTS},
                               "at_by_set": summary_by_set(sc, src_of, (result["choice"][arm] if half == "dev" else choice[arm])["by_set"])}
        a = result["arms"][arm]["at"]["ALL"]
        print(f"{arm:34s} {half} reads {len(per_read):3d} | {best[0]:8s} cut {best[1]:.2f} | found {a['found']:5d}/{a['truth']:<5d} "
              f"{a['recall']:4.0%}  wrong {a['wrong']:6d} (ml {a['mislabel']:5d})  prec {a['precision']:4.0%}  F1 {a['f1']:.3f}  "
              f"type-avg F1 {a['type_f1']:.3f} | cut per set: F1 {result['arms'][arm]['at_by_set']['ALL']['f1']:.3f} "
              f"type-avg {result['arms'][arm]['at_by_set']['ALL']['type_f1']:.3f}", flush=True)
    if half == "dev":
        result["choice"] = result["choice"]
    out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
