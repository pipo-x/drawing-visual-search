"""Check the rotated-example cut-out (engine.example_patch) on a drawing made here: no data, no model, no network.

usage: python tests/test_rotate.py

Draws a small lopsided symbol among other lines on a white sheet, turns the sheet 30 degrees clockwise, boxes the symbol
there with angle +30, and compares engine.example_patch's upright result with the original upright crop (normalised
correlation). A wrong sign (-30) or no angle must score clearly lower. Work files go to a temporary folder.
Does not check: the search itself (it needs SAM 3), or the box handles in the browser.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

TMP = tempfile.mkdtemp(prefix="dvs_test_")
os.environ["DVS_WORK"] = TMP
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import engine as E  # noqa: E402

try:
    W, H = 1400, 1000
    box = [660, 470, 722, 502]                                          # the symbol: 62 x 32 px, upright
    im = np.full((H, W), 255, np.uint8)
    for k in range(60, W, 170):                                         # other linework, so a wrong cut-out shows something else
        cv2.line(im, (k, 40), (k + 90, H - 40), 0, 2, cv2.LINE_AA)
    cv2.rectangle(im, (box[0] - 40, box[1] - 30), (box[2] + 40, box[3] + 30), 255, -1)
    cv2.rectangle(im, (box[0] + 2, box[1] + 2), (box[2] - 3, box[3] - 3), 0, 2, cv2.LINE_AA)
    cv2.line(im, (box[0] + 2, box[3] - 3), (box[0] + 30, box[1] + 2), 0, 2, cv2.LINE_AA)
    cv2.circle(im, (box[2] - 14, box[1] + 16), 7, 0, -1, cv2.LINE_AA)
    cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]
    orig = im[box[1]:box[3], box[0]:box[2]].astype(np.float32)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), -30, 1.0)               # 30 degrees clockwise on the screen
    rot = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC, borderValue=255)
    sheet = Path(TMP) / "rotated_sheet.png"
    cv2.imwrite(str(sheet), rot)
    meta = E.open_sheet(sheet, 1)
    ncx, ncy = M @ np.array([cx, cy, 1.0])

    def score(angle):
        patch, b = E.example_patch({"sheet": meta["sheet"], "cx": ncx, "cy": ncy, "w": w, "h": h, "angle": angle}, 1.0)
        x0, y0 = int(round(b[0])), int(round(b[1]))
        got = patch[y0:y0 + h, x0:x0 + w].astype(np.float32)
        if got.shape != orig.shape:
            return float("nan")
        a, c = got - got.mean(), orig - orig.mean()
        return float((a * c).sum() / (np.sqrt((a * a).sum() * (c * c).sum()) + 1e-9))

    good, wrong, none = score(30.0), score(-30.0), score(0.0)
    print(f"correlation with the original upright symbol: angle +30 -> {good:.3f}   angle -30 -> {wrong:.3f}   angle 0 -> {none:.3f}")
    unrot, _ = E.example_patch({"sheet": meta["sheet"], "cx": ncx, "cy": ncy, "w": w, "h": h, "angle": 0.0}, 1.0)
    print("an upright box is the sheet itself:", unrot.shape == rot.shape)
    ok = good > 0.9 and good > wrong + 0.3 and good > none + 0.3 and unrot.shape == rot.shape
    print("PASS" if ok else "ROTATION CHECK FAILED")
finally:
    shutil.rmtree(TMP, ignore_errors=True)
sys.exit(0 if ok else 1)
