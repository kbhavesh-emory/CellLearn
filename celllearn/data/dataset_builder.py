"""Stage 2 (b) — organise patches into a train/val/test ImageFolder dataset.

Output layout::

    dataset/
      train/ cell/ ... background/ ...
      val/   cell/ ... background/ ...
      test/  cell/ ... background/ ...
      dataset_manifest.json
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..bdsa.connector import BDSAConnector
from ..bdsa.harvester import harvest
from ..logging_utils import get_logger
from ..wsi.reader import RemoteGirderReader
from .roi_extractor import PatchSample, extract_positives, make_label_map, mine_negatives

log = get_logger(__name__)


def stratified_split(samples: list[PatchSample], splits: dict, seed: int = 42):
    by_cls: dict[str, list[PatchSample]] = defaultdict(list)
    for s in samples:
        by_cls[s.label].append(s)
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for cls, items in by_cls.items():
        rng.shuffle(items)
        n = len(items)
        n_tr = int(n * splits["train"])
        n_va = int(n * splits["val"])
        out["train"] += items[:n_tr]
        out["val"] += items[n_tr:n_tr + n_va]
        out["test"] += items[n_tr + n_va:]
    return out


class DatasetBuilder:
    def __init__(self, cfg, conn: BDSAConnector | None = None):
        self.cfg = cfg
        self.conn = conn or BDSAConnector.from_config(cfg)
        self.root = Path(cfg.data.classes_root)
        self.label_map = make_label_map(cfg.data.positive_classes,
                                        cfg.data.default_positive_class)

    def collect(self, df: pd.DataFrame | None = None) -> list[PatchSample]:
        d = self.cfg.data
        if df is None:
            df = harvest(self.conn, d.gt_item_ids, self.root.parent,
                         default_radius=d.default_radius,
                         default_label=d.default_positive_class)
        samples: list[PatchSample] = []
        for item_id in d.gt_item_ids:
            rows = df[df["item_id"] == item_id]
            if rows.empty:
                log.warning("no annotations for %s — skipping", item_id)
                continue
            reader = RemoteGirderReader(self.conn, item_id)
            pos = list(extract_positives(reader, rows, item_id, d.patch_size, self.label_map))
            pos_xy = np.array([[p.x, p.y] for p in pos]) if pos else np.zeros((0, 2))
            neg = list(mine_negatives(reader, pos_xy, d.negatives_per_slide,
                                      d.patch_size, d.neg_min_dist,
                                      neg_label=d.negative_classes[0],
                                      seed=self.cfg.project.seed))
            samples += pos + neg
            log.info("%s: %d positives + %d negatives", item_id, len(pos), len(neg))
        return samples

    def build(self, df: pd.DataFrame | None = None) -> dict:
        samples = self.collect(df)
        if not samples:
            raise RuntimeError("no patches collected — check gt_item_ids / annotations")
        split = stratified_split(samples, dict(self.cfg.data.splits), self.cfg.project.seed)

        counts: dict[str, dict[str, int]] = {}
        for split_name, items in split.items():
            counts[split_name] = defaultdict(int)
            for i, s in enumerate(items):
                cls_dir = self.root / split_name / s.label
                cls_dir.mkdir(parents=True, exist_ok=True)
                fname = f"{s.item_id}_{s.source}_{int(s.x)}_{int(s.y)}_{i}.png"
                s.image.save(cls_dir / fname)
                counts[split_name][s.label] += 1
            counts[split_name] = dict(counts[split_name])

        classes = sorted({s.label for s in samples})
        manifest = {
            "root": str(self.root),
            "patch_size": self.cfg.data.patch_size,
            "classes": classes,
            "counts": counts,
            "total": len(samples),
        }
        with open(self.root / "dataset_manifest.json", "w") as fh:
            json.dump(manifest, fh, indent=2)
        log.info("dataset built: %s", counts)
        return manifest
