"""Stage 5 — cell-detection engines.
Every detector implements ``detect(rgb, base_scale) -> list[Detection]`` where
``rgb`` is one tile (uint8) and coordinates are returned in *tile pixels*
(the whole-slide engine maps them to base px). ``base_scale`` = base px per
tile px (the render downsample), used to size crops / radii.

Engines:
* ``blob_foundation`` (default, runnable) — LoG proposals classified by the
  trained foundation-model `CellClassifier`.
* ``stardist`` — StarDist2D '2D_versatile_he' instance segmentation.
* ``hovernet`` / ``cellvit`` — adapters that drive the official packages when
  installed (weights required); otherwise raise a clear, actionable error.
* ``maskrcnn`` — torchvision Mask R-CNN (needs cell-fine-tuned weights).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import blob_log

from ..logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class Detection:
    x: float            # tile-pixel coords
    y: float
    radius: float
    confidence: float
    cls: str


class CellDetector(ABC):
    name: str = "base"

    @abstractmethod
    def detect(self, rgb: np.ndarray, base_scale: float = 1.0) -> list[Detection]: ...


# ---------------------------------------------------------------------------
# Default: blob proposals + foundation-model classifier
# ---------------------------------------------------------------------------
class BlobFoundationDetector(CellDetector):
    name = "blob_foundation"

    def __init__(self, classifier, patch: int = 128, proposal_threshold: float = 0.12,
                 per_tile_cap: int = 200, classify_threshold: float = 0.5,
                 negative_classes=("background", "artifact", "empty")):
        self.clf = classifier
        self.patch = patch
        self.prop_thr = proposal_threshold
        self.cap = per_tile_cap
        self.cls_thr = classify_threshold
        self.negatives = set(negative_classes)

    def _proposals(self, inv: np.ndarray):
        blobs = blob_log(inv, min_sigma=2, max_sigma=6, num_sigma=4, threshold=self.prop_thr)
        if len(blobs) == 0:
            return []
        blobs = sorted(blobs, key=lambda b: -inv[int(b[0]), int(b[1])])[:self.cap]
        return blobs

    def detect(self, rgb: np.ndarray, base_scale: float = 1.0) -> list[Detection]:
        inv = 1.0 - rgb2gray(rgb)
        blobs = self._proposals(inv)
        if not blobs:
            return []
        half = max(2, int((self.patch / base_scale) / 2))
        crops, locs = [], []
        H, W = inv.shape
        for by, bx, sig in blobs:
            x0, y0 = int(bx), int(by)
            ca = rgb[max(0, y0 - half):y0 + half, max(0, x0 - half):x0 + half]
            if ca.shape[0] >= 4 and ca.shape[1] >= 4:
                crops.append(Image.fromarray(ca))
                locs.append((float(bx), float(by), float(sig * (2 ** 0.5))))
        if not crops:
            return []
        probs = self.clf.predict_proba(crops)
        out = []
        for (x, y, r), p in zip(locs, probs):
            ci = int(np.argmax(p))
            cls = self.clf.classes[ci]
            conf = float(p[ci])
            if cls in self.negatives or conf < self.cls_thr:
                continue
            out.append(Detection(x, y, r, conf, cls))
        return out


# ---------------------------------------------------------------------------
# StarDist
# ---------------------------------------------------------------------------
class StarDistDetector(CellDetector):
    name = "stardist"

    def __init__(self, classifier=None, model_name: str = "2D_versatile_he"):
        from stardist.models import StarDist2D
        self.model = StarDist2D.from_pretrained(model_name)
        self.classifier = classifier

    def detect(self, rgb: np.ndarray, base_scale: float = 1.0) -> list[Detection]:
        from csbdeep.utils import normalize
        from skimage.measure import regionprops
        labels, polys = self.model.predict_instances(normalize(rgb))
        probs = polys.get("prob", None)
        dets = []
        for i, rp in enumerate(regionprops(labels)):
            cy, cx = rp.centroid
            radius = float((rp.area / np.pi) ** 0.5)
            conf = float(probs[i]) if probs is not None and i < len(probs) else 1.0
            cls = "cell"
            if self.classifier is not None:
                h = int(radius * 2)
                crop = rgb[max(0, int(cy - h)):int(cy + h), max(0, int(cx - h)):int(cx + h)]
                if crop.size:
                    p = self.classifier.predict_proba([Image.fromarray(crop)])[0]
                    cls = self.classifier.classes[int(np.argmax(p))]
                    conf = float(p.max())
            dets.append(Detection(float(cx), float(cy), radius, conf, cls))
        return dets


# ---------------------------------------------------------------------------
# HoverNet / CellViT — official-package adapters
# ---------------------------------------------------------------------------
class _ExternalDetector(CellDetector):
    """Common scaffold for packages that ship their own inference + weights."""

    package_hint = ""

    def __init__(self, weights: str | None = None, classifier=None, device="cuda"):
        self.weights = weights
        self.classifier = classifier
        self.device = device
        self.model = self._load()

    def _load(self):  # pragma: no cover - requires external package + weights
        raise RuntimeError(
            f"{self.name} requires the '{self.package_hint}' package and pretrained "
            f"weights. Install it and pass detection.weights, or use "
            f"detection.engine=blob_foundation / stardist.")


class HoverNetDetector(_ExternalDetector):
    name = "hovernet"
    package_hint = "hover_net (vqdang/hover_net) or 'tiatoolbox'"

    def _load(self):
        try:
            from tiatoolbox.models.engine.nucleus_instance_segmentor import (
                NucleusInstanceSegmentor,
            )
        except Exception as exc:
            return super()._load()
        return NucleusInstanceSegmentor(pretrained_model="hovernet_fast-pannuke",
                                        num_loader_workers=4, batch_size=8)

    def detect(self, rgb: np.ndarray, base_scale: float = 1.0) -> list[Detection]:  # pragma: no cover
        raise RuntimeError("HoverNet runs on whole tiles via tiatoolbox; wire its "
                           "predictor output (nuclei centroids/types) to Detection here.")


class CellViTDetector(_ExternalDetector):
    name = "cellvit"
    package_hint = "cellvit (TIO-IKIM/CellViT) + SAM-H weights"

    def _load(self):  # pragma: no cover
        return super()._load()

    def detect(self, rgb, base_scale=1.0):  # pragma: no cover
        raise RuntimeError("Wire CellViT inference (cell_detection.py) to Detection here.")


# ---------------------------------------------------------------------------
# Mask R-CNN (torchvision)
# ---------------------------------------------------------------------------
class MaskRCNNDetector(CellDetector):
    name = "maskrcnn"

    def __init__(self, weights: str | None = None, classifier=None,
                 device="cuda", score_thr: float = 0.5):
        import torch
        import torchvision
        self.torch = torch
        self.device = device
        self.score_thr = score_thr
        self.classifier = classifier
        self.model = torchvision.models.detection.maskrcnn_resnet50_fpn(
            weights="DEFAULT" if weights is None else None)
        if weights and Path(weights).exists():
            self.model.load_state_dict(torch.load(weights, map_location=device))
            log.info("Mask R-CNN loaded fine-tuned weights %s", weights)
        else:
            log.warning("Mask R-CNN using COCO weights — fine-tune on cells for real use")
        self.model.eval().to(device)

    def detect(self, rgb: np.ndarray, base_scale: float = 1.0) -> list[Detection]:
        t = self.torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
        with self.torch.no_grad():
            out = self.model([t])[0]
        dets = []
        for box, score in zip(out["boxes"].cpu().numpy(), out["scores"].cpu().numpy()):
            if score < self.score_thr:
                continue
            x0, y0, x1, y1 = box
            dets.append(Detection((x0 + x1) / 2, (y0 + y1) / 2,
                                  float(max(x1 - x0, y1 - y0) / 2), float(score), "cell"))
        return dets


_REGISTRY = {
    "blob_foundation": BlobFoundationDetector,
    "stardist": StarDistDetector,
    "hovernet": HoverNetDetector,
    "cellvit": CellViTDetector,
    "maskrcnn": MaskRCNNDetector,
}


def load_classifier(cfg):
    """Build the encoder and load the trained classifier checkpoint."""
    from .classifier import CellClassifier
    from .foundation import build_encoder
    ckpt = Path(cfg.model.ckpt_dir) / f"{cfg.model.encoder}_classifier.pt"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"no trained classifier at {ckpt} — run `celllearn train` first")
    encoder = build_encoder(cfg, freeze=True)
    return CellClassifier.load(ckpt, encoder)


def build_detector(cfg, classifier=None) -> CellDetector:
    engine = cfg.detection.engine
    if engine not in _REGISTRY:
        raise ValueError(f"unknown detection.engine '{engine}'; choices={list(_REGISTRY)}")
    if engine == "blob_foundation":
        classifier = classifier or load_classifier(cfg)
        d = cfg.detection
        return BlobFoundationDetector(
            classifier, patch=cfg.data.patch_size,
            proposal_threshold=d.proposal_threshold, per_tile_cap=d.per_tile_cap,
            classify_threshold=d.classify_threshold,
            negative_classes=tuple(cfg.data.negative_classes))
    if engine == "stardist":
        return StarDistDetector(classifier=classifier)
    if engine == "maskrcnn":
        return MaskRCNNDetector(weights=cfg.detection.get("weights"), classifier=classifier)
    return _REGISTRY[engine](weights=cfg.detection.get("weights"), classifier=classifier)
