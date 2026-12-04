"""Train the pair network ("are these two crops the same symbol?") on cached crops.

usage: train.py <out.pt> <source,source,...> [--steps 15000] [--batch 256] [--device mps]

Pairs per batch (shares fixed): 45% SAME (two copies of one class, longest sides within 1.35x of each other),
20% LOOK-ALIKE (two classes of the same group: CAD file, drawing, drafter or set), 20% JUNK (a symbol vs a junk
crop of the same group), 10% PARTIAL (a symbol vs a box half on a symbol, same group), 5% two random symbols of
different sources. Sources are drawn with equal weight, so a big set does not drown a small one.
Augmentation: the view window inside the 96 px context is shifted (+-8 px) and scaled (0.85-1.15); the second crop
is put in one of 8 poses; line thickness is varied (3x3 min / max filter, p = 0.2 each); faint noise.
Validation: images whose index ends in 0 (about 10%) never enter training; at every check the same fixed set of
4,096 validation pairs is scored (AUC, accuracy at 0.5, per source).
Does not check: anything on the benchmark (it never reads it).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
import sys  # noqa: E402
sys.path.insert(0, str(HERE))
import pn_lib as P  # noqa: E402
SHARES = (("same", 0.45), ("look", 0.20), ("junk", 0.20), ("partial", 0.10), ("cross", 0.05))


def load(sources):
    parts = []
    for k, s in enumerate(sources):
        z = np.load(HERE / "cache" / f"{s}.npz")
        parts.append({"src": k, "name": s, "crops": z["crops"], "cls": z["cls"], "group": z["group"], "w": z["w"], "h": z["h"],
                      "image": z["image"]})
    return parts


class Sampler:
    """Index of one source, split into train / val by image index."""

    def __init__(self, part, val):
        keep = (part["image"] % 10 == 0) if val else (part["image"] % 10 != 0)
        self.p = part
        idx = np.flatnonzero(keep)
        cls, grp = part["cls"][idx], part["group"][idx]
        self.pos_by_cls = {}
        for i, c in zip(idx, cls):
            if c >= 0:
                self.pos_by_cls.setdefault(int(c), []).append(i)
        self.pos_by_cls = {c: np.array(v) for c, v in self.pos_by_cls.items() if len(v) >= 2}
        self.cls_list = np.array(sorted(self.pos_by_cls))
        self.sym = idx[cls >= 0]
        self.by_grp = {}
        for kind, sel in (("sym", cls >= 0), ("junk", cls == -1), ("partial", cls == -2)):
            for i, g in zip(idx[sel], grp[sel]):
                self.by_grp.setdefault((kind, int(g)), []).append(i)
        self.by_grp = {k: np.array(v) for k, v in self.by_grp.items()}

    def ok(self):
        return len(self.cls_list) > 0


def draw(samplers, n, rng):
    """-> list of (source a, index a, source b, index b, label)"""
    out = []
    kinds = rng.choice(len(SHARES), n, p=[s for _, s in SHARES])
    for k in kinds:
        kind = SHARES[k][0]
        si = rng.integers(len(samplers))
        S = samplers[si]
        p = S.p
        for _ in range(20):
            if kind == "same":
                c = S.cls_list[rng.integers(len(S.cls_list))]
                v = S.pos_by_cls[c]
                a, b = v[rng.choice(len(v), 2, replace=False)]
                la, lb = max(p["w"][a], p["h"][a]), max(p["w"][b], p["h"][b])
                if max(la, lb) / max(min(la, lb), 1) <= 1.35:
                    out.append((si, a, si, b, 1.0))
                    break
                continue
            a = S.sym[rng.integers(len(S.sym))]
            g = int(p["group"][a])
            if kind == "look":
                v = S.by_grp.get(("sym", g), np.zeros(0, int))
                v = v[p["cls"][v] != p["cls"][a]]
                if len(v):
                    out.append((si, a, si, v[rng.integers(len(v))], 0.0))
                    break
            elif kind in ("junk", "partial"):
                v = S.by_grp.get((kind, g), np.zeros(0, int))
                if len(v):
                    out.append((si, a, si, v[rng.integers(len(v))], 0.0))
                    break
            else:
                sj = (si + 1 + rng.integers(len(samplers) - 1)) % len(samplers) if len(samplers) > 1 else si
                T = samplers[sj]
                b = T.sym[rng.integers(len(T.sym))]
                if sj != si or p["cls"][b] != p["cls"][a]:
                    out.append((si, a, sj, b, 0.0))
                    break
    return out


def gather(parts, src, idx):
    """-> N x CTX x CTX uint8, in pair order, one fancy-index per source."""
    out = np.empty((len(idx), P.CTX, P.CTX), np.uint8)
    for s in np.unique(src):
        m = src == s
        out[m] = parts[s]["crops"][idx[m]]
    return out


def warp(raw, rng, train, pose_it, device):
    """Crop the VIEW window out of the CTX context in ONE batched resample on the device; when training also scale
    (0.85-1.15), shift (+-8 px), and (pose_it) turn / mirror; then vary line thickness and add faint noise."""
    n = len(raw)
    x = torch.from_numpy(raw).to(device, torch.float32)[:, None] / 255.0
    base = P.VIEW / P.CTX
    if train:
        sc = base * rng.uniform(0.85, 1.15, n)
        tx, ty = rng.uniform(-8, 8, n) / (P.CTX / 2), rng.uniform(-8, 8, n) / (P.CTX / 2)
    else:
        sc, tx, ty = np.full(n, base), np.zeros(n), np.zeros(n)
    k = rng.integers(8, size=n) if (train and pose_it) else np.zeros(n, int)
    ang = (k % 4) * np.pi / 2
    fl = np.where(k >= 4, -1.0, 1.0)
    c, s_ = np.cos(ang), np.sin(ang)
    theta = np.zeros((n, 2, 3), np.float32)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = sc * c * fl, -sc * s_, tx
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sc * s_ * fl, sc * c, ty
    grid = torch.nn.functional.affine_grid(torch.from_numpy(theta).to(device), (n, 1, P.VIEW, P.VIEW), align_corners=False)
    t = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if train:
        r = torch.from_numpy(rng.random(n).astype(np.float32)).to(device)[:, None, None, None]
        t = torch.where(r < 0.2, -F.max_pool2d(-t, 3, 1, 1), t)
        t = torch.where((r >= 0.2) & (r < 0.4), F.max_pool2d(t, 3, 1, 1), t)
        t = (t + 0.03 * torch.randn_like(t)).clamp(0, 1)
    return t


def batch(parts, pairs, rng, train, device):
    sa = np.array([p[0] for p in pairs]); ia = np.array([p[1] for p in pairs])
    sb = np.array([p[2] for p in pairs]); ib = np.array([p[3] for p in pairs])
    y = torch.tensor([p[4] for p in pairs], dtype=torch.float32)
    xa = warp(gather(parts, sa, ia), rng, train, False, device)
    xb = warp(gather(parts, sb, ib), rng, train, True, device)
    wa = np.array([parts[s]["w"][i] for s, i in zip(sa, ia)]); ha = np.array([parts[s]["h"][i] for s, i in zip(sa, ia)])
    wb = np.array([parts[s]["w"][i] for s, i in zip(sb, ib)]); hb = np.array([parts[s]["h"][i] for s, i in zip(sb, ib)])
    size = torch.from_numpy(P.size_feats(wa, ha, wb, hb))
    return xa, xb, size.to(device), y.to(device)


def auc(y, s):
    o = np.argsort(s)
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    npos = (y == 1).sum()
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / max(npos * (len(y) - npos), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("sources")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    parts = load(a.sources.split(","))
    tr = [Sampler(p, False) for p in parts]
    va = [Sampler(p, True) for p in parts]
    keep = [i for i in range(len(parts)) if tr[i].ok() and va[i].ok()]
    if len(keep) != len(parts):
        raise SystemExit(f"a source has no usable pairs: {[parts[i]['name'] for i in range(len(parts)) if i not in keep]}")
    for p, t, v in zip(parts, tr, va):
        print(f"{p['name']:9s} train classes {len(t.cls_list):5d} symbols {len(t.sym):6d} | val classes {len(v.cls_list):4d} symbols {len(v.sym):5d}", flush=True)
    vrng = np.random.default_rng(123)
    vpairs = draw(va, 4096, vrng)
    vsrc = np.array([p[0] for p in vpairs])
    net = P.Net().to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    log = []
    for step in range(1, a.steps + 1):
        net.train()
        xa, xb, size, y = batch(parts, draw(tr, a.batch, rng), rng, True, a.device)
        logit = net.compare(net.embed(xa), net.embed(xb), size)
        loss = F.binary_cross_entropy_with_logits(logit, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == a.steps:
            net.eval()
            sc = []
            with torch.no_grad():
                for k in range(0, len(vpairs), 512):
                    xa, xb, size, _ = batch(parts, vpairs[k:k + 512], vrng, False, a.device)
                    sc.append(torch.sigmoid(net.compare(net.embed(xa), net.embed(xb), size)).cpu().numpy())
            sc = np.concatenate(sc)
            yv = np.array([p[4] for p in vpairs])
            per = {parts[i]["name"]: round(auc(yv[vsrc == i], sc[vsrc == i]), 4) for i in range(len(parts))}
            row = {"step": step, "loss": round(float(loss.detach()), 4), "val_auc": round(auc(yv, sc), 4),
                   "val_acc": round(float(((sc >= 0.5) == (yv == 1)).mean()), 4), "per_source_auc": per,
                   "min": round((time.time() - t0) / 60, 1)}
            log.append(row)
            print(json.dumps(row), flush=True)
    torch.save({"state": net.state_dict(), "sources": a.sources, "steps": a.steps, "log": log}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
