"""Stage 4 — training loop.

Production touches: mixed precision (AMP), gradient accumulation, torch.compile,
discriminative LR (head vs encoder), cosine schedule, class-balanced sampling via
loss weighting, and best-checkpoint saving by validation macro-F1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..logging_utils import get_logger
from ..data.augment import build_augmenter
from ..data.torch_dataset import build_dataloaders
from .classifier import CellClassifier
from .foundation import build_encoder

log = get_logger(__name__)


def _class_weights(loader, n_classes: int) -> torch.Tensor:
    counts = np.zeros(n_classes)
    for _, y in loader.dataset.items:
        counts[y] += 1
    counts = np.maximum(counts, 1)
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model: CellClassifier, loader) -> dict:
    model.eval()
    n = len(model.classes)
    conf = np.zeros((n, n), dtype=np.int64)
    for x, y in loader:
        x = x.to(model.device)
        logits = model(x)
        pred = logits.argmax(1).cpu().numpy()
        for t, p in zip(y.numpy(), pred):
            conf[t, p] += 1
    acc = float(np.trace(conf) / max(conf.sum(), 1))
    f1s = []
    for c in range(n):
        tp = conf[c, c]; fp = conf[:, c].sum() - tp; fn = conf[c, :].sum() - tp
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-9))
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)), "confusion": conf.tolist()}


def train_classifier(cfg, encoder=None) -> tuple[CellClassifier, dict]:
    torch.manual_seed(cfg.project.seed)
    encoder = encoder or build_encoder(cfg)
    loaders, classes = build_dataloaders(
        cfg, preprocess=encoder.preprocess,
        augmenter_factory=lambda train: build_augmenter(cfg, train=train))
    if "train" not in loaders:
        raise RuntimeError(f"no train split under {cfg.data.classes_root}")

    model = CellClassifier(encoder, classes, head=cfg.model.head)
    if cfg.model.torch_compile and hasattr(torch, "compile"):
        try:
            model.encoder.model = torch.compile(model.encoder.model)
            log.info("torch.compile enabled on encoder")
        except Exception as exc:  # pragma: no cover
            log.warning("torch.compile failed: %s", exc)

    # discriminative learning rates
    params = [{"params": model.head.parameters(), "lr": cfg.model.head_lr}]
    if not cfg.model.freeze_encoder:
        params.append({"params": model.encoder.model.parameters(),
                       "lr": cfg.model.finetune_lr})
    opt = torch.optim.AdamW(params, weight_decay=cfg.model.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.model.epochs)
    weights = _class_weights(loaders["train"], len(classes)).to(model.device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.model.amp and model.device == "cuda")
    accum = max(1, cfg.model.grad_accum)

    ckpt_path = Path(cfg.model.ckpt_dir) / f"{cfg.model.encoder}_classifier.pt"
    best_f1, best_metrics = -1.0, {}

    for epoch in range(cfg.model.epochs):
        model.train()
        running = 0.0
        opt.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(loaders["train"]):
            x, y = x.to(model.device), y.to(model.device)
            with torch.autocast(model.device, enabled=scaler.is_enabled()):
                loss = criterion(model(x), y) / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            running += loss.item() * accum
        sched.step()

        metrics = evaluate(model, loaders.get("val", loaders["train"]))
        log.info("epoch %d/%d  loss=%.4f  val_acc=%.3f  val_f1=%.3f",
                 epoch + 1, cfg.model.epochs, running / max(len(loaders["train"]), 1),
                 metrics["accuracy"], metrics["macro_f1"])
        if metrics["macro_f1"] >= best_f1:
            best_f1, best_metrics = metrics["macro_f1"], metrics
            model.save(ckpt_path, version=cfg.upload.model_version, metrics=metrics)

    if "test" in loaders:
        best_metrics["test"] = evaluate(model, loaders["test"])
        log.info("test: acc=%.3f f1=%.3f",
                 best_metrics["test"]["accuracy"], best_metrics["test"]["macro_f1"])
    log.info("best val macro-F1=%.3f -> %s", best_f1, ckpt_path)
    return model, best_metrics
