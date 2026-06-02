"""Stage 2 (a) — extract image patches around annotations + mine negatives."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd
from PIL import Image

from ..logging_utils import get_logger
from ..wsi.reader import WSIReader
from ..wsi.tissue import tissue_mask_for_reader

log = get_logger(__name__)


@dataclass
class PatchSample:
    image: Image.Image
    label: str            # normalised class folder (e.g. 'cell', 'background')
    item_id: str
    x: float
    y: float
    radius: float
    source: str           # 'annotation' | 'negative'


def extract_patch(reader: WSIReader, cx: float, cy: float, patch: int,
                  out: int | None = None) -> Image.Image:
    """Square, edge-clamped patch centered at (cx, cy); always returns patch×patch px."""
    sx, sy = reader.size
    half = patch / 2.0
    l, t = max(0, int(cx - half)), max(0, int(cy - half))
    r, b = min(sx, int(cx + half)), min(sy, int(cy + half))
    img = reader.read_region(l, t, r, b, out, out)
    if img.size != (patch, patch):
        img = img.resize((patch, patch), Image.BILINEAR)
    return img


def extract_positives(reader: WSIReader, rows: pd.DataFrame, item_id: str,
                      patch: int, label_map) -> Iterator[PatchSample]:
    for _, row in rows.iterrows():
        cls = label_map(row["label"])
        img = extract_patch(reader, row["x"], row["y"], patch)
        yield PatchSample(img, cls, item_id, float(row["x"]), float(row["y"]),
                          float(row.get("radius", patch / 4)), "annotation")


def mine_negatives(reader: WSIReader, pos_xy: np.ndarray, n: int, patch: int,
                   min_dist: float, neg_label: str = "background",
                   seed: int = 0, thumb_width: int = 2000) -> Iterator[PatchSample]:
    """Sample tissue patches far from every positive as negatives."""
    if n <= 0:
        return
    mask, fx, fy = tissue_mask_for_reader(reader, thumb_width=thumb_width)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        log.warning("no tissue found for negative mining")
        return
    sx, sy = reader.size
    inv_fx, inv_fy = sx / mask.shape[1], sy / mask.shape[0]
    rng = random.Random(seed)
    got = tries = 0
    while got < n and tries < n * 40:
        tries += 1
        k = rng.randrange(len(xs))
        bx, by = xs[k] * inv_fx, ys[k] * inv_fy
        if pos_xy.size and np.min(np.hypot(pos_xy[:, 0] - bx, pos_xy[:, 1] - by)) < min_dist:
            continue
        try:
            img = extract_patch(reader, bx, by, patch)
        except Exception:
            continue
        yield PatchSample(img, neg_label, getattr(reader, "item_id", ""),
                          float(bx), float(by), patch / 4, "negative")
        got += 1
    log.info("mined %d negative patches (%d tries)", got, tries)


def make_label_map(positive_classes, default_positive):
    positive = {c.lower() for c in positive_classes}

    def label_map(raw_label: str) -> str:
        lab = str(raw_label).strip().lower()
        return lab if lab in positive else default_positive

    return label_map
