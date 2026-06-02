"""WSI access layer: readers, tissue detection, tiling."""
from .reader import LocalImageReader, RemoteGirderReader, WSIReader, open_wsi
from .tiling import Tile, iter_tiles, tissue_tiles
from .tissue import tissue_fraction, tissue_mask, tissue_mask_for_reader

__all__ = [
    "WSIReader", "RemoteGirderReader", "LocalImageReader", "open_wsi",
    "tissue_mask", "tissue_mask_for_reader", "tissue_fraction",
    "Tile", "iter_tiles", "tissue_tiles",
]
