"""Unified WSI reader.

Two backends behind one interface:
* ``RemoteGirderReader`` — pixels served by BDSA (``tiles/region``); the slide
  never has to be downloaded.
* ``LocalImageReader`` — local files via ``large_image`` (OpenSlide / tiff / etc.).

All coordinates are level-0 (base) pixels; ``out_w/out_h`` request a downsampled
render for memory-efficient reading.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from PIL import Image

from ..logging_utils import get_logger

log = get_logger(__name__)


class WSIReader(ABC):
    size: tuple[int, int]

    @abstractmethod
    def read_region(self, left: float, top: float, right: float, bottom: float,
                    out_w: int | None = None, out_h: int | None = None) -> Image.Image: ...

    @abstractmethod
    def thumbnail(self, width: int = 2000) -> Image.Image: ...

    def read_array(self, left, top, right, bottom, out_w=None, out_h=None) -> np.ndarray:
        return np.asarray(self.read_region(left, top, right, bottom, out_w, out_h))


class RemoteGirderReader(WSIReader):
    def __init__(self, connector, item_id: str):
        self.conn = connector
        self.item_id = item_id
        self.size = connector.image_size(item_id)

    def read_region(self, left, top, right, bottom, out_w=None, out_h=None) -> Image.Image:
        return self.conn.get_region(self.item_id, left, top, right, bottom, out_w, out_h)

    def thumbnail(self, width: int = 2000) -> Image.Image:
        return self.conn.get_thumbnail(self.item_id, width)


class LocalImageReader(WSIReader):
    """Reads local WSIs through large_image (OpenSlide / GDAL / tiff backends)."""

    def __init__(self, path: str):
        import large_image
        self._li = large_image
        self.ts = large_image.open(path)
        meta = self.ts.getMetadata()
        self.size = (meta["sizeX"], meta["sizeY"])
        self.path = path

    def read_region(self, left, top, right, bottom, out_w=None, out_h=None) -> Image.Image:
        region = dict(left=int(left), top=int(top), right=int(right),
                      bottom=int(bottom), units="base_pixels")
        output = dict(maxWidth=int(out_w), maxHeight=int(out_h)) if (out_w and out_h) else None
        arr, _ = self.ts.getRegion(
            region=region, output=output,
            format=self._li.constants.TILE_FORMAT_NUMPY)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[..., :3]
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")

    def thumbnail(self, width: int = 2000) -> Image.Image:
        thumb, _ = self.ts.getThumbnail(
            width=int(width), format=self._li.constants.TILE_FORMAT_NUMPY)
        return Image.fromarray(thumb[..., :3].astype(np.uint8)).convert("RGB")


def open_wsi(connector=None, item_id: str | None = None,
             path: str | None = None) -> WSIReader:
    if path is not None:
        return LocalImageReader(path)
    if connector is not None and item_id is not None:
        return RemoteGirderReader(connector, item_id)
    raise ValueError("open_wsi needs either path=, or connector= and item_id=")
