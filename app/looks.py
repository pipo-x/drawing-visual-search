"""Drawing visual search, looks: how alike do two boxes look? The pair network, on this computer; SAM's score is not used.

For the boxes SAM found plus the examples, the pair network (../pairnet/pn_lib.py, weights ../pairnet/weights/pn_S.pt;
what it was trained on is listed in the README) gives for every two of them the probability that they show the same
thing: the second one is tried in 8 poses (4 turns x mirror) and the best is kept; pairs() averages both directions.
review.py uses it twice: each found box against the example(s), and the found boxes of one band against each other.
The environment variable DVS_PAIRNET names another weights file (pn_U.pt is the one trained with no benchmark-style
data).
Does not check: whether two boxes really are the same thing (the person decides); the probabilities are the network's,
never calibrated on the sheets opened here.
"""

import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

PN = Path(__file__).resolve().parent.parent / "pairnet"
MODEL = Path(os.environ.get("DVS_PAIRNET", PN / "weights/pn_S.pt")).expanduser()


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class Looks:
    def __init__(self):
        self.net = self.P = None
        self.lock = threading.Lock()
        self.device = None

    def _load(self):
        if self.net is not None:
            return
        import torch
        if str(PN) not in sys.path:
            sys.path.insert(0, str(PN))
        import pn_lib as P
        if not MODEL.exists():
            raise ValueError(f"the pair network weights are missing ({MODEL.name})")
        ck = torch.load(MODEL, map_location="cpu", weights_only=True)
        net = P.Net()
        net.load_state_dict(ck["state"])
        self.device = _device()
        self.net, self.P = net.to(self.device).eval(), P

    # ------------------------------------------------------------ crops
    def example_ctx(self, E, e):
        """Context crop of an example; a rotated example is turned upright first (same sign as engine.example_patch)."""
        P = self.P
        img = E.gray(e["sheet"], 1.0)
        cx, cy, w, h = e["cx"], e["cy"], e["w"], e["h"]
        a = ((e["angle"] + 180) % 360) - 180
        if abs(a) < 0.05:
            return P.context_crop(img, [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        n = int(np.ceil(max(w, h) * P.SIDE_MULT)) + 8
        M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
        M[0, 2] += n / 2 - cx
        M[1, 2] += n / 2 - cy
        patch = cv2.warpAffine(img, M, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        return P.context_crop(patch, [n / 2 - w / 2, n / 2 - h / 2, n / 2 + w / 2, n / 2 + h / 2])

    # ------------------------------------------------------------ the comparisons
    def embed(self, ctx, wh):
        """ctx: M x CTX x CTX uint8, wh: M x 2 (box width, height). -> what pairs() needs, on the device."""
        import torch
        P, net, dev = self.P, self.net, self.device
        with torch.no_grad():
            E0, EP = [], []
            for k in range(0, len(ctx), 512):
                x = P.centre_view(ctx[k:k + 512]).to(dev)
                E0.append(net.embed(x))
                EP.append(net.embed(P.poses8(x)).reshape(8, len(x), -1))
            E0, EP = torch.cat(E0), torch.cat(EP, 1)
            la = torch.from_numpy(np.log(np.maximum(wh.max(1), 1)).astype(np.float32)).to(dev)
            sa = torch.from_numpy(np.log(np.maximum(wh.min(1), 1)).astype(np.float32)).to(dev)
        return {"E0": E0, "EP": EP, "la": la, "sa": sa}

    def _block(self, emb, rows, cols):
        """Best logit over the 8 poses of the SECOND crop, for every (row, col): compare(row as is, col posed). -> R x C"""
        import torch
        net = self.net
        E0, EP, la, sa = emb["E0"], emb["EP"], emb["la"], emb["sa"]
        D = E0.shape[1]
        L1, L2, L3 = net.head[0], net.head[3], net.head[5]
        W = L1.weight
        Wa, Wb, Wd, Wm, Ws = W[:, :D], W[:, D:2 * D], W[:, 2 * D:3 * D], W[:, 3 * D:4 * D], W[:, 4 * D:]
        Sz = la[:, None] * Ws[:, 0][None] + sa[:, None] * Ws[:, 1][None]            # size term of (i, j) = Sz[i] - Sz[j]
        r, c = torch.as_tensor(rows, device=E0.device), torch.as_tensor(cols, device=E0.device)
        A = E0[r] @ Wa.T + L1.bias + Sz[r]
        best = torch.full((len(r), len(c)), -1e9, device=E0.device)
        chunk = max(1, 3_000_000 // max(len(c) * D, 1))
        for k in range(8):
            B = EP[k][c]
            Bb = B @ Wb.T - Sz[c]
            for i0 in range(0, len(r), chunk):
                a = E0[r[i0:i0 + chunk]]
                pre = A[i0:i0 + chunk, None] + Bb[None] + (a[:, None] - B[None]).abs() @ Wd.T + (a[:, None] * B[None]) @ Wm.T
                lg = L3(torch.relu(L2(torch.relu(pre)))).squeeze(-1)
                best[i0:i0 + chunk] = torch.maximum(best[i0:i0 + chunk], lg)
        return best

    def pairs(self, emb, rows, cols):
        """Probability "same symbol" for every (row, col), the average of both directions (each: best of 8 poses).
        rows, cols: index arrays into the embedded crops. -> R x C numpy float32 (1 where row and col are the same crop)."""
        import torch
        rows, cols = np.asarray(rows, int), np.asarray(cols, int)
        if not len(rows) or not len(cols):
            return np.zeros((len(rows), len(cols)), np.float32)
        with torch.no_grad():
            p = (torch.sigmoid(self._block(emb, rows, cols)) + torch.sigmoid(self._block(emb, cols, rows)).T) / 2
            p = p.cpu().numpy().astype(np.float32)
        p[rows[:, None] == cols[None]] = 1.0
        return p

    def matrix(self, ctx, wh, chunk=12):
        """ctx: M x CTX x CTX uint8, wh: M x 2. -> M x M probability (symmetric, diagonal 1), numpy float32."""
        idx = np.arange(len(ctx))
        return self.pairs(self.embed(ctx, np.asarray(wh, float)), idx, idx)


LOOKS = Looks()
