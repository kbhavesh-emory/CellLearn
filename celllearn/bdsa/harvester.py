"""Stage 1 — annotation harvesting.

Downloads every annotation element (circle / point / rectangle / polygon / polyline)
from a set of slides, normalises geometry + metadata, and writes ``annotations.csv``
and ``annotations.json``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..logging_utils import get_logger
from .connector import BDSAConnector

log = get_logger(__name__)


@dataclass
class AnnotationRecord:
    item_id: str
    item_name: str
    annotation_id: str
    annotation_name: str
    element_id: str
    type: str
    label: str
    x: float                      # center x (base px)
    y: float                      # center y (base px)
    radius: float                 # base px (object scale)
    width: float
    height: float
    bbox: list[float] = field(default_factory=list)   # [l, t, r, b]
    n_points: int = 0
    creator: str = ""
    created: str = ""


def _element_label(element: dict, annotation_name: str, default: str) -> str:
    lab = element.get("label")
    if isinstance(lab, dict) and lab.get("value"):
        return str(lab["value"]).strip().lower()
    if element.get("group"):
        return str(element["group"]).strip().lower()
    if annotation_name:
        return str(annotation_name).strip().lower()
    return default


def _normalise_element(element: dict, default_radius: float) -> dict | None:
    """Return geometry as {x, y, radius, width, height, bbox, n_points} or None."""
    etype = element.get("type")
    if etype in ("point", "circle"):
        cx, cy = element["center"][0], element["center"][1]
        r = float(element.get("radius") or default_radius)
        return dict(x=cx, y=cy, radius=r, width=2 * r, height=2 * r,
                    bbox=[cx - r, cy - r, cx + r, cy + r], n_points=0)
    if etype == "rectangle":
        cx, cy = element["center"][0], element["center"][1]
        w, h = float(element["width"]), float(element["height"])
        return dict(x=cx, y=cy, radius=max(w, h) / 2, width=w, height=h,
                    bbox=[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], n_points=0)
    if etype in ("polyline", "polygon") and element.get("points"):
        pts = element["points"]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        l, t, r, b = min(xs), min(ys), max(xs), max(ys)
        return dict(x=(l + r) / 2, y=(t + b) / 2, radius=max(r - l, b - t) / 2,
                    width=r - l, height=b - t, bbox=[l, t, r, b], n_points=len(pts))
    return None


def harvest_item(conn: BDSAConnector, item_id: str,
                 default_radius: float, default_label: str) -> list[AnnotationRecord]:
    item = conn.get_item(item_id)
    item_name = item.get("name", item_id)
    records: list[AnnotationRecord] = []
    for ann_doc in conn.list_annotations(item_id):
        full = conn.get_annotation(ann_doc["_id"])
        ann = full["annotation"]
        ann_name = ann.get("name", "")
        creator = str(full.get("creatorId", ""))
        created = str(full.get("created", ""))
        for el in ann.get("elements", []):
            geom = _normalise_element(el, default_radius)
            if geom is None:
                continue
            records.append(AnnotationRecord(
                item_id=item_id, item_name=item_name,
                annotation_id=ann_doc["_id"], annotation_name=ann_name,
                element_id=str(el.get("id", "")), type=el["type"],
                label=_element_label(el, ann_name, default_label),
                creator=creator, created=created, **geom,
            ))
    log.info("%s: harvested %d annotation elements", item_name, len(records))
    return records


def harvest(conn: BDSAConnector, item_ids: list[str], out_dir: str | Path,
            default_radius: float = 12.0, default_label: str = "cell") -> pd.DataFrame:
    """Harvest all slides, persist annotations.csv + annotations.json, return DataFrame."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[AnnotationRecord] = []
    for item_id in item_ids:
        records.extend(harvest_item(conn, item_id, default_radius, default_label))

    rows = [asdict(r) for r in records]
    df = pd.DataFrame(rows)
    csv_path = out_dir / "annotations.csv"
    json_path = out_dir / "annotations.json"
    df.to_csv(csv_path, index=False)
    with open(json_path, "w") as fh:
        json.dump(rows, fh, indent=2)
    log.info("wrote %d records -> %s , %s", len(df), csv_path, json_path)
    if not df.empty:
        log.info("class distribution: %s", df["label"].value_counts().to_dict())
    return df
