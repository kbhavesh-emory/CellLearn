"""Stage 4 — pathology foundation-model encoders.

A single ``FoundationEncoder`` exposes any of the modern WSI encoders behind one
API (``preprocess`` -> ``embed`` / ``_features``), with an automatic priority
fallback UNI -> CONCH -> Virchow -> Phikon -> DINOv2 -> ResNet-50 so the system
always loads *something* even without gated-model access.

* timm hub:   UNI, Virchow, ResNet-50
* HF ViT:     Phikon, DINOv2     (open)
* CONCH:      via the ``conch`` package (open_clip custom)

Gated models (UNI/CONCH/Virchow) need ``HF_TOKEN`` + approved access.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..logging_utils import get_logger

log = get_logger(__name__)

PRIORITY = ["uni", "conch", "virchow", "phikon", "dinov2", "resnet50"]

_TIMM_HUB = {
    "uni": "hf-hub:MahmoodLab/UNI",
    "uni2": "hf-hub:MahmoodLab/UNI2-h",
    "virchow": "hf-hub:paige-ai/Virchow",
    "virchow2": "hf-hub:paige-ai/Virchow2",
    "resnet50": "resnet50",
}
_HF_VIT = {
    "phikon": "owkin/phikon",
    "phikon2": "owkin/phikon-v2",
    "dinov2": "facebook/dinov2-base",
}


def _proc_size(proc, default: int = 224) -> int:
    size = getattr(proc, "size", None)
    if isinstance(size, dict):
        return int(size.get("shortest_edge") or size.get("height") or default)
    if isinstance(size, int):
        return size
    return default


class FoundationEncoder(nn.Module):
    def __init__(self, name: str = "phikon", device: str | None = None,
                 hf_token: str | None = None, freeze: bool = True,
                 input_size: int = 224):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hf_token = hf_token
        self.requested = name
        (self.name, self.kind, self.model, self.embed_dim,
         self.input_size, mean, std) = self._build_with_fallback(name, input_size)
        # CPU normalisation buffers (preprocess runs in dataloader workers)
        self._mean = torch.tensor(mean).view(1, 3, 1, 1)
        self._std = torch.tensor(std).view(1, 3, 1, 1)
        self.model.to(self.device)
        self.freeze = freeze
        if freeze:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
        log.info("encoder=%s (requested=%s) kind=%s dim=%d input=%d frozen=%s device=%s",
                 self.name, self.requested, self.kind, self.embed_dim,
                 self.input_size, freeze, self.device)

    # ---- construction with fallback ----------------------------------------
    def _candidates(self, name: str) -> list[str]:
        order = [name] + [p for p in PRIORITY if p != name]
        seen: set[str] = set()
        return [x for x in order if not (x in seen or seen.add(x))]

    def _build_with_fallback(self, name: str, input_size: int):
        last_err = None
        for cand in self._candidates(name):
            try:
                return self._build_one(cand, input_size)
            except Exception as exc:  # gated / missing package / no token
                log.warning("encoder '%s' unavailable (%s: %s); trying next",
                            cand, type(exc).__name__, str(exc)[:120])
                last_err = exc
        raise RuntimeError(f"no usable encoder could be loaded; last error: {last_err}")

    def _build_one(self, cand: str, input_size: int):
        if cand in _TIMM_HUB:
            import timm
            model = timm.create_model(_TIMM_HUB[cand], pretrained=True, num_classes=0)
            cfg = timm.data.resolve_data_config({}, model=model)
            return (cand, "timm", model, model.num_features,
                    cfg["input_size"][-1], cfg["mean"], cfg["std"])
        if cand in _HF_VIT:
            from transformers import AutoImageProcessor, AutoModel
            tok = self.hf_token
            proc = AutoImageProcessor.from_pretrained(_HF_VIT[cand], token=tok)
            model = AutoModel.from_pretrained(_HF_VIT[cand], token=tok)
            mean = list(getattr(proc, "image_mean", [0.485, 0.456, 0.406]))
            std = list(getattr(proc, "image_std", [0.229, 0.224, 0.225]))
            return (cand, "hf_vit", model, model.config.hidden_size,
                    _proc_size(proc, input_size), mean, std)
        if cand == "conch":
            from conch.open_clip_custom import create_model_from_pretrained
            model, _ = create_model_from_pretrained(
                "conch_ViT-B-16", "hf_hub:MahmoodLab/conch", hf_auth_token=self.hf_token)
            return (cand, "conch", model.visual, 512, 224,
                    [0.48145466, 0.4578275, 0.40821073],
                    [0.26862954, 0.26130258, 0.27577711])
        raise KeyError(f"unknown encoder '{cand}'")

    # ---- feature extraction -------------------------------------------------
    def _features(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "timm":
            return self.model(x)
        if self.kind == "hf_vit":
            out = self.model(pixel_values=x)
            if getattr(out, "pooler_output", None) is not None:
                return out.pooler_output
            return out.last_hidden_state[:, 0]
        if self.kind == "conch":
            return self.model(x)
        raise RuntimeError(self.kind)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._features(x)

    def preprocess(self, img) -> torch.Tensor:
        """uint8 HxWx3 (or PIL) -> normalised CHW float tensor at input_size (CPU)."""
        a = np.asarray(img)
        if a.dtype != np.float32:
            a = a.astype(np.float32) / 255.0
        t = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)
        if t.shape[-1] != self.input_size or t.shape[-2] != self.input_size:
            t = F.interpolate(t, size=(self.input_size, self.input_size),
                              mode="bilinear", align_corners=False)
        t = (t - self._mean) / self._std
        return t.squeeze(0)

    @torch.no_grad()
    def embed(self, images, batch_size: int = 256, l2_normalize: bool = True) -> np.ndarray:
        """List of uint8/PIL images -> (N, D) float32 embeddings."""
        self.model.eval()
        feats = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.preprocess(im) for im in images[i:i + batch_size]])
            with torch.autocast(self.device, enabled=self.device == "cuda"):
                f = self._features(batch.to(self.device))
            feats.append(f.float().cpu())
        if not feats:
            return np.zeros((0, self.embed_dim), np.float32)
        out = torch.cat(feats).numpy()
        if l2_normalize:
            out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
        return out


def build_encoder(cfg, freeze: bool | None = None) -> FoundationEncoder:
    token = os.environ.get(cfg.model.get("hf_token_env", "HF_TOKEN"))
    return FoundationEncoder(
        name=cfg.model.encoder,
        hf_token=token,
        freeze=cfg.model.freeze_encoder if freeze is None else freeze,
    )
