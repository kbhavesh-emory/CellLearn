"""Stage 3 — data augmentation.

Geometry + photometric augmentation via Albumentations (preferred) or a numpy
fallback, plus pathology-specific stain normalization (HistomicsTK Macenko /
Reinhard) and H&E stain perturbation. MONAI transforms are used for the
intensity/noise stack when ``backend='monai'``.

All augmenters operate on uint8 RGB HxWx3 arrays and return uint8 RGB — encoder
normalisation happens later, in the dataset's ``preprocess`` step.
"""
from __future__ import annotations

import numpy as np

from ..logging_utils import get_logger

log = get_logger(__name__)

try:
    import albumentations as A
    _HAS_ALBU = True
except Exception:  # pragma: no cover
    _HAS_ALBU = False

try:
    import monai.transforms as MT
    _HAS_MONAI = True
except Exception:  # pragma: no cover
    _HAS_MONAI = False


# ---------------------------------------------------------------------------
# H&E stain perturbation (works without external deps, via skimage HED space)
# ---------------------------------------------------------------------------
def hed_perturb(img: np.ndarray, sigma: float = 0.05, bias: float = 0.05,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Randomly scale/shift the H, E, DAB channels in optical-density space."""
    from skimage.color import hed2rgb, rgb2hed
    rng = rng or np.random.default_rng()
    hed = rgb2hed(img.astype(np.float32) / 255.0)
    alpha = 1.0 + rng.uniform(-sigma, sigma, size=3)
    beta = rng.uniform(-bias, bias, size=3)
    hed = hed * alpha + beta
    out = hed2rgb(hed)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


class StainNormalizer:
    """Macenko or Reinhard stain normalization via HistomicsTK (graceful no-op)."""

    def __init__(self, method: str = "macenko"):
        self.method = method
        self._ok = method != "none"
        self._target_mu = None
        self._target_sigma = None

    def fit(self, target_rgb: np.ndarray) -> "StainNormalizer":
        if self.method == "reinhard":
            try:
                from histomicstk.preprocessing.color_conversion import lab_mean_std
                self._target_mu, self._target_sigma = lab_mean_std(target_rgb)
            except Exception as exc:  # pragma: no cover
                log.warning("Reinhard fit failed (%s)", exc); self._ok = False
        return self

    def transform(self, img: np.ndarray) -> np.ndarray:
        if not self._ok:
            return img
        try:
            if self.method == "reinhard" and self._target_mu is not None:
                from histomicstk.preprocessing.color_normalization import reinhard
                return reinhard(img, self._target_mu, self._target_sigma).astype(np.uint8)
            if self.method == "macenko":
                from histomicstk.preprocessing.color_normalization import (
                    deconvolution_based_normalization,
                )
                return deconvolution_based_normalization(img).astype(np.uint8)
        except Exception as exc:  # pragma: no cover
            log.debug("stain norm skipped (%s)", exc)
        return img


# ---------------------------------------------------------------------------
# Augmenter factory
# ---------------------------------------------------------------------------
class _HEDPerturb:
    def __init__(self, sigma): self.sigma = sigma
    def __call__(self, img): return hed_perturb(img, self.sigma)


def _albumentations_pipeline(cfg, patch: int):
    t = [
        A.HorizontalFlip(p=0.5) if cfg.augment.flip else A.NoOp(),
        A.VerticalFlip(p=0.5) if cfg.augment.flip else A.NoOp(),
        A.RandomRotate90(p=0.75) if cfg.augment.rotate else A.NoOp(),
        A.Affine(scale=(0.9, 1.1), rotate=(-15, 15), translate_percent=0.05, p=0.5)
        if cfg.augment.rotate else A.NoOp(),
        A.RandomResizedCrop(size=(patch, patch), scale=(0.8, 1.0), p=0.5)
        if cfg.augment.random_crop else A.NoOp(),
        A.RandomBrightnessContrast(
            brightness_limit=cfg.augment.brightness,
            contrast_limit=cfg.augment.contrast, p=0.5),
        A.ColorJitter(brightness=cfg.augment.color_jitter, contrast=cfg.augment.color_jitter,
                      saturation=cfg.augment.color_jitter, hue=cfg.augment.color_jitter / 2, p=0.4),
        A.GaussNoise(p=0.3) if cfg.augment.gauss_noise else A.NoOp(),
    ]
    return A.Compose([x for x in t if not isinstance(x, A.NoOp)])


def build_augmenter(cfg, train: bool = True, patch: int | None = None):
    """Return ``aug(img_uint8) -> img_uint8``."""
    patch = patch or cfg.data.patch_size
    backend = cfg.augment.backend
    stain = StainNormalizer(cfg.augment.stain_norm)
    do_perturb = train and cfg.augment.stain_perturb

    if not train or not cfg.augment.train:
        def eval_aug(img):
            return stain.transform(np.asarray(img))
        return eval_aug

    if backend == "albumentations" and _HAS_ALBU:
        pipe = _albumentations_pipeline(cfg, patch)

        def albu_aug(img):
            img = np.asarray(img)
            if do_perturb:
                img = hed_perturb(img)
            img = pipe(image=img)["image"]
            return stain.transform(img)
        return albu_aug

    if backend == "monai" and _HAS_MONAI:
        pipe = MT.Compose([
            MT.EnsureChannelFirst(channel_dim=-1),
            MT.RandFlip(prob=0.5, spatial_axis=0),
            MT.RandFlip(prob=0.5, spatial_axis=1),
            MT.RandRotate90(prob=0.75),
            MT.RandGaussianNoise(prob=0.3),
            MT.RandAdjustContrast(prob=0.5),
        ])

        def monai_aug(img):
            img = np.asarray(img)
            if do_perturb:
                img = hed_perturb(img)
            out = np.asarray(pipe(img)).transpose(1, 2, 0)
            return stain.transform(np.clip(out, 0, 255).astype(np.uint8))
        return monai_aug

    # numpy fallback (no albumentations/monai installed)
    log.warning("augment backend '%s' unavailable; using numpy fallback", backend)
    rng = np.random.default_rng(cfg.project.seed)

    def numpy_aug(img):
        img = np.asarray(img).copy()
        if cfg.augment.flip and rng.random() < 0.5:
            img = img[:, ::-1]
        if cfg.augment.flip and rng.random() < 0.5:
            img = img[::-1, :]
        if cfg.augment.rotate:
            img = np.rot90(img, k=int(rng.integers(0, 4)))
        if rng.random() < 0.5:
            factor = 1.0 + rng.uniform(-cfg.augment.brightness, cfg.augment.brightness)
            img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        if do_perturb:
            img = hed_perturb(np.ascontiguousarray(img))
        return stain.transform(np.ascontiguousarray(img))
    return numpy_aug
