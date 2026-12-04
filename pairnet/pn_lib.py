"""Pair network ("same symbol or not") - shared pieces: crop extraction, the network, pose helpers.

Crop = a square window centred on the box, side = SIDE_MULT x the box's longest side, resized to CTX px and turned
into DARKNESS (0 = paper, 255 = ink) with a per-crop normalisation (90th percentile of grey = paper, 2nd = ink), so
grey P&ID backgrounds, faint floor-plan lines and photographed hand drawings look alike. The network sees the centre
VIEW px of the CTX px context (= VIEW_MULT x the box's longest side); training jitters that window, inference does not.
Size: the two boxes' longest-side ratio and shortest-side ratio (log) are given to the head, so "same symbol" can use
"same size" (the same block in one project is drawn at one size). Both are rotation-invariant.
Network: shared encoder (4 conv stages 16-32-64-128, slim, so it trains on a laptop GPU, BatchNorm, ReLU) -> 256-d embedding per crop; head = MLP on
[a, b, |a - b|, a * b, size ratios] -> one logit. Pose: the example is shown in 8 poses (4 turns x mirror) and the best
logit is kept, so a turned or mirrored copy counts as the same symbol.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CTX, VIEW = 96, 64
SIDE_MULT = 1.725                 # context window / longest box side
VIEW_MULT = SIDE_MULT * VIEW / CTX  # = 1.15: what the network sees around the box


def context_crop(gray, box, inv=False):
    """gray: HxW uint8 (black ink on white unless inv). -> CTX x CTX uint8 darkness."""
    x0, y0, x1, y1 = box
    s = max(x1 - x0, y1 - y0, 8.0) * SIDE_MULT
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = int(round(cx - s / 2)), int(round(cy - s / 2))
    n = max(int(round(s)), 4)
    H, W = gray.shape
    win = np.full((n, n), 0 if inv else 255, np.uint8)
    ya, xa = max(b, 0), max(a, 0)
    yb, xb = min(b + n, H), min(a + n, W)
    if yb > ya and xb > xa:
        win[ya - b:yb - b, xa - a:xb - a] = gray[ya:yb, xa:xb]
    if inv:
        win = 255 - win
    win = cv2.resize(win, (CTX, CTX), interpolation=cv2.INTER_AREA if n > CTX else cv2.INTER_LINEAR)
    g = win.astype(np.float32)
    bg, lo = np.percentile(g, 90), np.percentile(g, 2)
    d = np.clip((bg - g) / max(bg - lo, 40.0), 0, 1)
    return (d * 255).astype(np.uint8)


def centre_view(ctx_batch):
    """N x CTX x CTX uint8 -> N x 1 x VIEW x VIEW float tensor (no jitter)."""
    o = (CTX - VIEW) // 2
    return torch.from_numpy(ctx_batch[:, o:o + VIEW, o:o + VIEW].astype(np.float32) / 255.0)[:, None]


def size_feats(wa, ha, wb, hb):
    """log longest-side ratio and log shortest-side ratio (rotation-invariant). Arrays in, N x 2 out."""
    la, sa = np.maximum(wa, ha), np.minimum(wa, ha)
    lb, sb = np.maximum(wb, hb), np.minimum(wb, hb)
    return np.stack([np.log(np.maximum(la, 1) / np.maximum(lb, 1)), np.log(np.maximum(sa, 1) / np.maximum(sb, 1))], 1).astype(np.float32)


def poses8(x):
    """x: N x 1 x V x V -> 8N x 1 x V x V (4 turns, then the same mirrored), grouped pose-major."""
    out = []
    for flip in (False, True):
        y = torch.flip(x, dims=[3]) if flip else x
        for k in range(4):
            out.append(torch.rot90(y, k, dims=[2, 3]))
    return torch.cat(out, 0)


class Net(nn.Module):
    def __init__(self, emb=256):
        super().__init__()

        def stage(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.s1, self.s2, self.s3, self.s4 = stage(1, 16), stage(16, 32), stage(32, 64), stage(64, 128)
        self.fc = nn.Linear(256, emb)
        self.head = nn.Sequential(nn.Linear(4 * emb + 2, 256), nn.ReLU(inplace=True), nn.Dropout(0.1),
                                  nn.Linear(256, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

    def embed(self, x):
        x = F.max_pool2d(self.s1(x), 2)
        x = F.max_pool2d(self.s2(x), 2)
        x = F.max_pool2d(self.s3(x), 2)
        x = self.s4(x)
        x = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
        return F.normalize(self.fc(x), dim=1)

    def compare(self, a, b, size):
        return self.head(torch.cat([a, b, (a - b).abs(), a * b, size], 1)).squeeze(1)
