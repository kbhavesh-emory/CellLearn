"""PatchDataset + DataLoader builders over the train/val/test ImageFolder tree."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..logging_utils import get_logger

log = get_logger(__name__)

_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def scan_split(split_dir: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    classes = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    items: list[tuple[Path, int]] = []
    for cls in classes:
        for p in (split_dir / cls).iterdir():
            if p.suffix.lower() in _EXT:
                items.append((p, cls_to_idx[cls]))
    return items, classes


class PatchDataset(Dataset):
    """Loads a patch, applies augmentation (uint8->uint8) then preprocess (->tensor)."""

    def __init__(self, split_dir: str | Path,
                 preprocess: Callable[[np.ndarray], torch.Tensor],
                 augment: Callable[[np.ndarray], np.ndarray] | None = None,
                 classes: list[str] | None = None):
        self.split_dir = Path(split_dir)
        self.items, found = scan_split(self.split_dir)
        self.classes = classes or found
        self.preprocess = preprocess
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        img = np.asarray(Image.open(path).convert("RGB"))
        if self.augment is not None:
            img = self.augment(img)
        tensor = self.preprocess(img)
        return tensor, label


def build_dataloaders(cfg, preprocess, augmenter_factory):
    """Return dict of loaders + class names. ``augmenter_factory(train: bool)``."""
    root = Path(cfg.data.classes_root)
    loaders, classes = {}, None
    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.exists():
            continue
        ds = PatchDataset(split_dir, preprocess,
                          augment=augmenter_factory(split == "train"),
                          classes=classes)
        classes = ds.classes
        loaders[split] = DataLoader(
            ds, batch_size=cfg.model.batch_size, shuffle=(split == "train"),
            num_workers=cfg.model.num_workers, pin_memory=True,
            drop_last=(split == "train" and len(ds) > cfg.model.batch_size),
            persistent_workers=cfg.model.num_workers > 0)
        log.info("%s: %d patches", split, len(ds))
    return loaders, classes
