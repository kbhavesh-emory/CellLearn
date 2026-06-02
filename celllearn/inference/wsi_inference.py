"""Stage 6 — whole-slide inference.

Tissue-detect -> tile (with overlap) -> run the detector per tile -> map tile
coords to global base px -> fuse overlaps with NMS / Weighted Box Fusion.
"""
from __future__ import annotations

import numpy as np
from tqdm.auto import tqdm

from ..logging_utils import get_logger
from ..wsi.reader import RemoteGirderReader
from ..wsi.tiling import tissue_tiles
from .nms import fuse

log = get_logger(__name__)


class WholeSlideInference:
    def __init__(self, cfg, conn, detector):
        self.cfg = cfg
        self.conn = conn
        self.detector = detector

    def run(self, item_id: str) -> list[dict]:
        inf = self.cfg.inference
        ds = max(1, int(self.cfg.data.work_downsample))
        reader = RemoteGirderReader(self.conn, item_id)
        tiles = tissue_tiles(reader, inf.tile_size, inf.overlap,
                             thumb_width=inf.tissue_thumb_width)
        log.info("%s: %d tissue tiles (tile=%d, overlap=%.2f, ds=%d)",
                 item_id, len(tiles), inf.tile_size, inf.overlap, ds)

        detections: list[dict] = []
        for tile in tqdm(tiles, desc=f"infer {item_id}"):
            out_w = max(1, tile.width // ds)
            out_h = max(1, tile.height // ds)
            arr = np.asarray(reader.read_region(tile.left, tile.top, tile.right,
                                                tile.bottom, out_w, out_h))
            scale_x = tile.width / arr.shape[1]
            scale_y = tile.height / arr.shape[0]
            for det in self.detector.detect(arr, base_scale=(scale_x + scale_y) / 2):
                detections.append({
                    "x": tile.left + det.x * scale_x,
                    "y": tile.top + det.y * scale_y,
                    "radius": det.radius * (scale_x + scale_y) / 2,
                    "confidence": det.confidence,
                    "class": det.cls,
                })

        log.info("%s: %d raw detections", item_id, len(detections))
        merged = fuse(detections, method=inf.fusion, iou_thr=inf.nms_iou)
        merged.sort(key=lambda d: -d["confidence"])
        merged = merged[: inf.max_cells]
        log.info("%s: %d detections after %s (cap %d)",
                 item_id, len(merged), inf.fusion, inf.max_cells)
        return merged
