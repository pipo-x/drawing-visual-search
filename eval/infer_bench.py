"""Name SAM 3's boxes with the pair network, on the many-symbols benchmark (same reads as SAM's one-example run).

usage: infer_bench.py <model.pt> <arm name> <examples per type: 1 | 3> <out preds.json> [--device mps]

Per read (labelled sheet + one searched sheet):
  candidates  every box SAM 3 returned at score >= 0.1 for ANY asked type (its one-example run, all1), pooled and
              thinned by IoU 0.5 (best SAM score kept) = the "spots"
  examples    the first k example boxes of each asked type on the labelled sheet (k = 1 or 3), each in 8 poses
  score       for every spot and type: the network's probability, best over the example's poses and examples
  name        the type with the highest probability; the spot is written under that name with that probability
Writes records in score_multi's format, every asked type present (possibly with no box), plus "all_probs" per read
(spot box, SAM score, probability per type) for later study. SAM's boxes are read from sam_many.py's sam_preds.json
(bench.SAM_PREDS). Does not check: accuracy (score with eval_halves.py and name_acc.py).
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "pairnet"))
import bench as BN  # noqa: E402
import pn_lib as P  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
BENCH = BN.BENCH


def nms(b, thr=0.5):
    order = np.argsort(-b[:, 4], kind="stable")
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        r = order[1:]
        w = np.clip(np.minimum(b[i, 2], b[r, 2]) - np.maximum(b[i, 0], b[r, 0]), 0, None)
        h = np.clip(np.minimum(b[i, 3], b[r, 3]) - np.maximum(b[i, 1], b[r, 1]), 0, None)
        iou = w * h / (area[i] + area[r] - w * h + 1e-9)
        order = r[iou < thr]
    return b[keep]


@torch.no_grad()
def embed(net, ctx, device, poses=False, chunk=2048):
    out = []
    for k in range(0, len(ctx), chunk):
        x = P.centre_view(ctx[k:k + chunk]).to(device)
        if poses:
            x = P.poses8(x)                                   # 8n, pose-major
        out.append(net.embed(x))
    e = torch.cat(out)
    return e


@torch.no_grad()
def probs(net, ce, cwh, ee, ewh, n_ex, device, chunk=4096):
    """ce: N x D candidates; ee: (n_ex*8) x D examples of ONE type; -> N best probability over the examples x poses."""
    best = torch.full((len(ce),), -1e9, device=device)
    for j in range(len(ee)):
        sz = torch.from_numpy(P.size_feats(ewh[j][0], ewh[j][1], cwh[:, 0], cwh[:, 1])).to(device)
        e = ee[j:j + 1]
        for k in range(0, len(ce), chunk):
            c = ce[k:k + chunk]
            lg = net.compare(e.expand(len(c), -1), c, sz[k:k + chunk])
            best[k:k + chunk] = torch.maximum(best[k:k + chunk], lg)
    return torch.sigmoid(best).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("arm")
    ap.add_argument("k", type=int)
    ap.add_argument("out")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--only", default="", help="comma-separated units (smoke test)")
    a = ap.parse_args()
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    net = P.Net()
    net.load_state_dict(ck["state"])
    net = net.to(a.device).eval()
    units = BN.units()
    sam = defaultdict(list)
    for r in json.loads(BN.SAM_PREDS.read_text())["preds"]:
        if r["arm"] == "all1":
            sam[(r["unit"], r["image"])] += r["boxes"]
    recs, extra = [], {}
    t0 = time.time()
    reads = [(k, f) for k, u in sorted(units.items()) for f in u["search"] if not a.only or k in a.only.split(",")]
    gray_cache = {}

    def gray(f):
        if f not in gray_cache:
            if len(gray_cache) > 3:
                gray_cache.clear()
            gray_cache[f] = np.asarray(Image.open(BENCH / "images" / f).convert("L"))
        return gray_cache[f]

    for n, (unit, image) in enumerate(reads, 1):
        u = units[unit]
        types = [c["cls"] for c in u["classes"]]
        b = np.array(sam[(unit, image)], float).reshape(-1, 5)
        spots = nms(b) if len(b) else b
        g = gray(image)
        cctx = np.stack([P.context_crop(g, s[:4]) for s in spots]) if len(spots) else np.zeros((0, P.CTX, P.CTX), np.uint8)
        cwh = np.stack([spots[:, 2] - spots[:, 0], spots[:, 3] - spots[:, 1]], 1) if len(spots) else np.zeros((0, 2))
        P_all = np.zeros((len(spots), len(types)), np.float32)
        if len(spots):
            ce = embed(net, cctx, a.device)
            lab = gray(u["label"])
            for t, c in enumerate(u["classes"]):
                exs = c["examples"][:a.k]
                ectx = np.stack([P.context_crop(lab, e) for e in exs])
                ee = embed(net, ectx, a.device, poses=True)          # (8 * n_ex) x D, pose-major
                ewh = [(e[2] - e[0], e[3] - e[1]) for e in exs] * 8  # pose-major order: same size for every pose
                ewh = [ewh[(j % len(exs))] for j in range(len(ee))]
                P_all[:, t] = probs(net, ce, cwh, ee, ewh, len(exs), a.device)
        best = P_all.argmax(1) if len(spots) else np.zeros(0, int)
        per = {t: [] for t in types}
        for s, ti in zip(range(len(spots)), best):
            per[types[ti]].append([*(round(float(v), 1) for v in spots[s, :4]), round(float(P_all[s, ti]), 4)])
        for t in types:
            recs.append({"arm": a.arm, "unit": unit, "source": u["source"], "cls": t, "image": image, "boxes": per[t]})
        extra[f"{unit}|{image}"] = {"types": types, "spots": np.round(spots, 1).tolist(), "probs": np.round(P_all, 4).tolist()}
        if n % 20 == 0 or n == len(reads):
            print(f"{n}/{len(reads)} reads, last {unit} {image}: {len(b)} SAM boxes -> {len(spots)} spots "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    done = sorted({f"{a.arm}|{r['unit']}" for r in recs})
    Path(a.out).write_text(json.dumps({"preds": recs, "skipped": [], "done": done, "planned": done, "pages": 0,
                                       "model": a.model, "k": a.k}))
    Path(a.out).with_suffix(".probs.json").write_text(json.dumps(extra))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
