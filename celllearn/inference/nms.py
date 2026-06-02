"""Detection merging: Non-Maximum Suppression and Weighted Box Fusion.

Detections are dicts ``{x, y, radius, confidence, class}`` in global base pixels;
circles are treated as axis-aligned boxes ``[x-r, y-r, x+r, y+r]`` for IoU.
"""
from __future__ import annotations

import numpy as np


def _boxes(dets: list[dict]) -> np.ndarray:
    return np.array([[d["x"] - d["radius"], d["y"] - d["radius"],
                      d["x"] + d["radius"], d["y"] + d["radius"]] for d in dets],
                    dtype=np.float32)


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x0 = np.maximum(box[0], boxes[:, 0]); y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2]); y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def nms(dets: list[dict], iou_thr: float = 0.3, per_class: bool = True) -> list[dict]:
    if not dets:
        return []
    if per_class:
        out = []
        for cls in {d["class"] for d in dets}:
            out += nms([d for d in dets if d["class"] == cls], iou_thr, per_class=False)
        return out
    boxes = _boxes(dets)
    scores = np.array([d["confidence"] for d in dets])
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = _iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_thr]
    return [dets[i] for i in keep]


def weighted_box_fusion(dets: list[dict], iou_thr: float = 0.3,
                        per_class: bool = True) -> list[dict]:
    """Confidence-weighted fusion of overlapping detections (Solovyev et al. 2021)."""
    if not dets:
        return []
    if per_class:
        out = []
        for cls in {d["class"] for d in dets}:
            out += weighted_box_fusion([d for d in dets if d["class"] == cls],
                                       iou_thr, per_class=False)
        return out
    boxes = _boxes(dets)
    scores = np.array([d["confidence"] for d in dets])
    order = list(scores.argsort()[::-1])
    used = np.zeros(len(dets), dtype=bool)
    fused = []
    for i in order:
        if used[i]:
            continue
        members = [i]
        used[i] = True
        ious = _iou(boxes[i], boxes)
        for j in np.where((ious > iou_thr) & (~used))[0]:
            members.append(int(j)); used[j] = True
        w = scores[members]
        wsum = w.sum() + 1e-9
        fused.append({
            "x": float((np.array([dets[m]["x"] for m in members]) * w).sum() / wsum),
            "y": float((np.array([dets[m]["y"] for m in members]) * w).sum() / wsum),
            "radius": float((np.array([dets[m]["radius"] for m in members]) * w).sum() / wsum),
            "confidence": float(w.max()),
            "class": dets[i]["class"],
        })
    return fused


def fuse(dets: list[dict], method: str = "wbf", iou_thr: float = 0.3) -> list[dict]:
    if method == "nms":
        return nms(dets, iou_thr)
    if method == "wbf":
        return weighted_box_fusion(dets, iou_thr)
    return dets
