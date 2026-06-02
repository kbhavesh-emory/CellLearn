"""Stage 6 (a) — tissue detection: Otsu thresholding -> binary tissue mask.

Removes white glass background and empty areas so inference only runs on tissue.
"""
from __future__ import annotations

import numpy as np
from skimage.color import rgb2hsv
from skimage.filters import threshold_otsu
from skimage.morphology import binary_closing, disk, remove_small_objects

from ..logging_utils import get_logger

log = get_logger(__name__)


def tissue_mask(rgb: np.ndarray, method: str = "otsu",
                min_size: int = 64, close_radius: int = 2) -> np.ndarray:
    """Boolean tissue mask for an RGB thumbnail/region.

    method='otsu' picks the saturation threshold automatically; 'htk' uses
    HistomicsTK's saturation deconvolution when available.
    """
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = (255 * (rgb / max(rgb.max(), 1))).astype(np.uint8)

    if method == "htk":
        try:
            from histomicstk.saliency.tissue_detection import get_tissue_mask
            mask = get_tissue_mask(rgb, deconvolve_first=True)[0] > 0
            return remove_small_objects(mask, min_size=min_size)
        except Exception as exc:  # pragma: no cover
            log.warning("HistomicsTK tissue mask failed (%s); using Otsu", exc)

    hsv = rgb2hsv(rgb)
    sat, val = hsv[..., 1], hsv[..., 2]
    try:
        thr = float(threshold_otsu(sat))
    except Exception:
        thr = 0.05
    mask = (sat > max(thr, 0.02)) & (val < 0.95)
    mask = binary_closing(mask, disk(close_radius))
    mask = remove_small_objects(mask, min_size=min_size)
    return mask


def tissue_mask_for_reader(reader, thumb_width: int = 2000,
                           method: str = "otsu") -> tuple[np.ndarray, float, float]:
    """Compute the mask on a thumbnail; return (mask, scale_x, scale_y) base->mask."""
    thumb = reader.thumbnail(width=thumb_width)
    mask = tissue_mask(np.asarray(thumb), method=method)
    sx, sy = reader.size
    return mask, mask.shape[1] / sx, mask.shape[0] / sy


def tissue_fraction(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else 0.0
