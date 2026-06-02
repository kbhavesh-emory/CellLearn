"""Classifier head + encoder-backed cell classifier (feature-extraction or fine-tune)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..logging_utils import get_logger
from .foundation import FoundationEncoder

log = get_logger(__name__)


class ClassifierHead(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, kind: str = "linear",
                 hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        if kind == "mlp":
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, n_classes))
        else:
            self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CellClassifier(nn.Module):
    """Foundation encoder + classification head. Supports frozen (transfer/linear
    probe) and unfrozen (fine-tune) modes; encoder runs under no_grad when frozen."""

    def __init__(self, encoder: FoundationEncoder, classes: list[str],
                 head: str = "linear"):
        super().__init__()
        self.encoder = encoder
        self.classes = classes
        self.head = ClassifierHead(encoder.embed_dim, len(classes), kind=head)
        self.head.to(encoder.device)

    @property
    def device(self) -> str:
        return self.encoder.device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.encoder.freeze:
            with torch.no_grad():
                feats = self.encoder._features(x)
            feats = feats.detach().float()
        else:
            feats = self.encoder._features(x).float()
        return self.head(feats)

    @torch.no_grad()
    def predict_proba(self, images, batch_size: int = 256) -> np.ndarray:
        """List of uint8/PIL images -> (N, n_classes) softmax probabilities."""
        self.eval()
        probs = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.encoder.preprocess(im)
                                 for im in images[i:i + batch_size]]).to(self.device)
            with torch.autocast(self.device, enabled=self.device == "cuda"):
                logits = self.forward(batch)
            probs.append(torch.softmax(logits.float(), dim=1).cpu())
        if not probs:
            return np.zeros((0, len(self.classes)), np.float32)
        return torch.cat(probs).numpy()

    # ---- persistence --------------------------------------------------------
    def save(self, path: str | Path, version: int = 1, metrics: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "head_state": self.head.state_dict(),
            "classes": self.classes,
            "encoder_name": self.encoder.name,
            "encoder_requested": self.encoder.requested,
            "embed_dim": self.encoder.embed_dim,
            "head_kind": "mlp" if isinstance(self.head.net[-1], nn.Linear)
                         and len(self.head.net) > 2 else "linear",
            "version": version,
            "metrics": metrics or {},
        }, path)
        log.info("saved classifier -> %s (classes=%s)", path, self.classes)

    @classmethod
    def load(cls, path: str | Path, encoder: FoundationEncoder) -> "CellClassifier":
        ckpt = torch.load(path, map_location=encoder.device, weights_only=False)
        model = cls(encoder, ckpt["classes"], head=ckpt.get("head_kind", "linear"))
        model.head.load_state_dict(ckpt["head_state"])
        model.eval()
        log.info("loaded classifier from %s (classes=%s, v%s)",
                 path, model.classes, ckpt.get("version"))
        return model
