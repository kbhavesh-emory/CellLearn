"""Stage 6 (b) — tile the slide over tissue with optional overlap."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass
class Tile:
    left: int
    top: int
    right: int
    bottom: int
    row: int
    col: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


def iter_tiles(size: tuple[int, int], tile: int, overlap: float = 0.0,
               mask: np.ndarray | None = None,
               mask_scale: tuple[float, float] | None = None) -> Iterator[Tile]:
    """Yield tiles covering the slide; if a tissue mask is given, skip empty tiles.

    ``mask_scale`` is (scale_x, scale_y) mapping base px -> mask px.
    """
    sx, sy = size
    step = max(1, int(round(tile * (1.0 - overlap))))
    n_cols = math.ceil(sx / step)
    n_rows = math.ceil(sy / step)
    for row in range(n_rows):
        for col in range(n_cols):
            left, top = col * step, row * step
            if left >= sx or top >= sy:
                continue
            right, bottom = min(left + tile, sx), min(top + tile, sy)
            if mask is not None and mask_scale is not None:
                fx, fy = mask_scale
                ml0, mt0 = int(left * fx), int(top * fy)
                ml1, mt1 = int(right * fx) + 1, int(bottom * fy) + 1
                if not mask[mt0:mt1, ml0:ml1].any():
                    continue
            yield Tile(left, top, right, bottom, row, col)


def tissue_tiles(reader, tile: int, overlap: float = 0.0,
                 thumb_width: int = 2000, method: str = "otsu") -> list[Tile]:
    from .tissue import tissue_mask_for_reader
    mask, fx, fy = tissue_mask_for_reader(reader, thumb_width=thumb_width, method=method)
    return list(iter_tiles(reader.size, tile, overlap, mask, (fx, fy)))
