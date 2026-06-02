"""Stage 9 — BDSA annotation upload.

Turns detections ``{x, y, radius, confidence, class}`` into HistomicsUI circle
annotations identical in shape to ``roi1`` and uploads them via GirderClient.
Annotation name follows ``AI_{Class}_v{version}`` (e.g. ``AI_Cell_v1``).
"""
from __future__ import annotations

from typing import Iterable

from ..logging_utils import get_logger
from .connector import BDSAConnector

log = get_logger(__name__)


def circle_element(x: float, y: float, radius: float, cls: str,
                   confidence: float, color: str, line_width: int) -> dict:
    return {
        "type": "circle",
        "center": [float(x), float(y), 0],
        "radius": float(max(1.0, radius)),
        "lineColor": color,
        "lineWidth": int(line_width),
        "fillColor": "rgba(0,0,0,0)",
        "group": cls,
        "label": {"value": f"{cls}:{confidence:.2f}"},
        # DSA rejects arbitrary top-level element keys; custom metadata must go
        # under the schema-sanctioned free-form "user" object (round-trips on read)
        "user": {"confidence": float(confidence), "class": cls},
    }


def build_annotation(name: str, detections: list[dict], cls: str, color: str,
                     line_width: int, model: str, version: int) -> dict:
    elements = [
        circle_element(d["x"], d["y"], d.get("radius", 12.0), cls,
                       float(d.get("confidence", d.get("score", 1.0))), color, line_width)
        for d in detections
    ]
    return {
        "name": name,
        "description": f"AI predictions ({model} v{version}) — {len(elements)} {cls}",
        "elements": elements,
        "attributes": {
            "source": "celllearn",
            "model": model,
            "model_version": version,
            "class": cls,
            "count": len(elements),
        },
    }


class BDSAUploader:
    def __init__(self, conn: BDSAConnector, cfg):
        self.conn = conn
        self.cfg = cfg
        self.tmpl = cfg.upload.name_template
        self.version = int(cfg.upload.model_version)
        self.color = cfg.upload.color
        self.line_width = int(cfg.upload.line_width)
        self.model = cfg.model.encoder

    def annotation_name(self, cls: str) -> str:
        return self.tmpl.format(cls=cls.capitalize(), version=self.version)

    def upload(self, item_id: str, detections: list[dict], cls: str,
               replace: bool = True) -> dict | None:
        """Upload all detections of a single class as one annotation document."""
        if not detections:
            log.info("no %s detections to upload for %s", cls, item_id)
            return None
        name = self.annotation_name(cls)
        if replace:
            self.conn.delete_annotations_named(item_id, name)
        ann = build_annotation(name, detections, cls, self.color, self.line_width,
                               self.model, self.version)
        res = self.conn.post_annotation(item_id, ann)
        log.info("uploaded '%s' (%d circles) -> %s | %s",
                 name, len(detections), item_id, self.conn.viewer_url(item_id))
        return res

    def upload_by_class(self, item_id: str, detections: list[dict],
                        replace: bool = True) -> dict[str, dict]:
        """Group detections by their 'class' field and upload one annotation per class."""
        by_cls: dict[str, list[dict]] = {}
        for d in detections:
            by_cls.setdefault(d.get("class", "cell"), []).append(d)
        return {cls: self.upload(item_id, dets, cls, replace)
                for cls, dets in by_cls.items()}
