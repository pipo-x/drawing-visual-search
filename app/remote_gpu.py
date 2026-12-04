"""Drawing visual search, the search on a rented GPU: the same SAM 3 page step as engine.py, run on Modal.

OPTIONAL. The app runs without it. It needs your own Modal account and your own copy of the SAM 3 checkpoint:
  modal volume create drawing-visual-search
  modal volume put drawing-visual-search weights/sam3.pt /weights/sam3.pt
  modal run app/remote_gpu.py::check_weights          (prints the file's sha256 and whether it is the official sam3.pt)
  modal deploy app/remote_gpu.py
then start the app with DVS_REMOTE_PYTHON set to a Python that has the `modal` package (see the README).

What runs here is engine.py's page step only (backbone, then one question per example, boxes under the strip with
score >= keep). This computer still renders the sheets, cuts the pages, builds the strip, and does the review (pair
network) afterwards. It sends, per call, the strip and a few page pieces (gray PNG); boxes come back in the page's own
pixels below the strip (engine.py adds the page origin and the sheet scale).
Differences from a local search, deliberate: the GPU is NVIDIA (CUDA), and the backbone reads BATCH pages at once.
Numbers can differ in the last digits.
Cost: containers stay up SCALEDOWN seconds after the last call; at most MAX_CONTAINERS at once. While the app's page is
open with "Rented GPU" selected it pings every 10 minutes, so ONE GPU stays up until the page is closed.
Does not check: anything about right or wrong.
"""

import io
import time

import modal

GPU, MAX_CONTAINERS, SCALEDOWN, BATCH = "L40S", 4, 900, 4
PAGE, FLOOR = 1008, 0.05
WEIGHTS = "/vol/weights/sam3.pt"
SHA256_OFFICIAL = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"   # sam3.pt as downloaded from its official page, Nov 2026

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git", "libgl1", "libglib2.0-0")
         .pip_install("torch==2.7.0", "torchvision==0.22.0", extra_index_url="https://download.pytorch.org/whl/cu126")
         .pip_install("ultralytics==8.4.182", "timm==1.0.30", "ftfy", "regex", "opencv-python-headless", "numpy<2.3",
                      "git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"))
vol = modal.Volume.from_name("drawing-visual-search")
app = modal.App("drawing-visual-search")


@app.function(image=image, volumes={"/vol": vol}, timeout=600, cpu=2)
def check_weights():
    import hashlib

    h = hashlib.sha256()
    with open(WEIGHTS, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return {"sha256": h.hexdigest(), "official_sam3": h.hexdigest() == SHA256_OFFICIAL}


@app.cls(image=image, gpu=GPU, volumes={"/vol": vol}, timeout=900, scaledown_window=SCALEDOWN, max_containers=MAX_CONTAINERS, cpu=4, memory=32768)
class Searcher:
    @modal.enter()
    def load(self):
        t0 = time.time()
        self.pr = {}
        self._predictor(False)
        self.load_s = round(time.time() - t0, 1)

    def _predictor(self, half):
        if half in self.pr:
            return self.pr[half]
        import torch
        import ultralytics.models.sam.build_sam3 as B
        from ultralytics.models.sam import SAM3SemanticPredictor

        B.torch_load = lambda f, *x, **k: torch.load(f, map_location="cpu", weights_only=True)
        ov = {"conf": FLOOR, "task": "segment", "mode": "predict", "model": WEIGHTS, "save": False, "verbose": False, "device": "cuda:0", "imgsz": PAGE}
        if half:
            ov["quantize"] = 16
        pr = SAM3SemanticPredictor(overrides=ov)
        pr.setup_model()
        pr.model._run_segmentation_heads = lambda **k: None
        vb = pr.model.backbone.vision_backbone
        pr._level = len(vb.convs) - 1 - pr.model.backbone.scalp
        if pr.model.num_feature_levels != 1:
            raise RuntimeError("this SAM 3 build reads more than one feature level")
        self.pr[half] = pr
        return pr

    def _boxes(self, pr, out):
        import torch
        import torchvision

        obj = out["pred_logits"].float().sigmoid().reshape(-1)
        pres = float(out["presence_logit_dec"].float().sigmoid().reshape(-1)[0])
        score = obj * pres
        b = out["pred_boxes"].float().reshape(-1, 4)
        xy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) * PAGE
        k = torch.nonzero(score > FLOOR).reshape(-1)
        k = k[torchvision.ops.nms(xy[k], score[k], pr.args.iou)]
        return xy[k].cpu().numpy(), score[k].cpu().numpy()

    @modal.method()
    def ping(self):
        import torch

        return {"gpu": torch.cuda.get_device_name(0), "load_s": self.load_s}

    @modal.method()
    def run(self, task):
        """task: {strip: png, sboxes, keep, half, pages: [{i, png}]} -> {pages: [{i, boxes: [[x0,y0,x1,y1,score,q]]}], sec}"""
        import cv2
        import numpy as np
        import torch

        t0 = time.time()
        pr = self._predictor(bool(task.get("half")))
        strip = cv2.imdecode(np.frombuffer(task["strip"], np.uint8), cv2.IMREAD_GRAYSCALE)
        sh, keep = strip.shape[0], float(task["keep"])
        vb = pr.model.backbone.vision_backbone
        out = []
        pages = task["pages"]
        for b0 in range(0, len(pages), BATCH):
            group = pages[b0:b0 + BATCH]
            ims = []
            for p in group:
                piece = cv2.imdecode(np.frombuffer(p["png"], np.uint8), cv2.IMREAD_GRAYSCALE)
                page = np.full((PAGE, PAGE), 255, np.uint8)
                page[:sh] = strip
                page[sh:sh + piece.shape[0], :piece.shape[1]] = piece
                ims.append(page)
            with torch.inference_mode():
                im = torch.from_numpy(np.stack(ims)).to(pr.device)[:, None].float().expand(-1, 3, -1, -1)
                im = (im - pr.mean) / pr.std
                im = im.half() if pr.model.fp16 else im.float()
                feat_all = vb.convs[pr._level](vb.trunk(im)[-1])
                for j, p in enumerate(group):
                    feat = feat_all[j:j + 1]
                    pos = vb.position_encoding(feat).to(feat.dtype)
                    feats = {"vision_features": feat, "vision_pos_enc": [pos], "backbone_fpn": [feat], "sam2_backbone_out": None}
                    boxes = []
                    for q, sb in enumerate(task["sboxes"]):
                        prompts = pr._prepare_geometric_prompts((PAGE, PAGE), [sb], [1])
                        xy, sc = self._boxes(pr, pr._inference_features(feats, *prompts))
                        cy = (xy[:, 1] + xy[:, 3]) / 2
                        k = (cy >= sh) & (sc >= keep)
                        for bb, s_ in zip(xy[k] - np.array([0, sh, 0, sh]), sc[k]):
                            boxes.append([float(v) for v in bb] + [float(s_), q])
                    out.append({"i": p["i"], "boxes": boxes})
        return {"pages": out, "sec": round(time.time() - t0, 2), "gpu": torch.cuda.get_device_name(0)}
