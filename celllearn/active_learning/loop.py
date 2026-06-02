"""Stage 8 — active learning.

Detections whose confidence falls in the uncertainty band ``[low_conf, high_conf)``
are pushed back to BDSA as ``Review_Cell_NNN`` circles (distinct colour) for a
pathologist to confirm/correct. Once reviewed, those annotations are re-harvested
as ground truth and feed the next training round.
"""
from __future__ import annotations

from ..bdsa.connector import BDSAConnector
from ..logging_utils import get_logger

log = get_logger(__name__)

REVIEW_COLOR = "rgb(255,140,0)"   # orange = needs human review


class ActiveLearner:
    def __init__(self, cfg, conn: BDSAConnector):
        self.cfg = cfg
        self.conn = conn
        al = cfg.active_learning
        self.low = float(al.low_conf)
        self.high = float(al.high_conf)
        self.prefix = al.review_prefix
        self.max_review = int(al.max_review)

    def select_for_review(self, detections: list[dict]) -> list[dict]:
        band = [d for d in detections if self.low <= d["confidence"] < self.high]
        # most informative first: closest to the decision boundary
        band.sort(key=lambda d: abs(d["confidence"] - 0.5))
        selected = band[: self.max_review]
        log.info("active learning: %d/%d detections in review band [%.2f, %.2f)",
                 len(selected), len(detections), self.low, self.high)
        return selected

    def push_review(self, item_id: str, detections: list[dict],
                    replace: bool = True) -> dict | None:
        selected = self.select_for_review(detections)
        if not selected:
            return None
        name = f"{self.prefix}_v{self.cfg.upload.model_version}"
        if replace:
            self.conn.delete_annotations_named(item_id, name)
        elements = []
        for i, d in enumerate(selected, 1):
            elements.append({
                "type": "circle",
                "center": [float(d["x"]), float(d["y"]), 0],
                "radius": float(max(1.0, d["radius"])),
                "lineColor": REVIEW_COLOR, "lineWidth": 3, "fillColor": "rgba(0,0,0,0)",
                "group": "review",
                "label": {"value": f"{self.prefix}_{i:03d}"},
                "user": {"confidence": float(d["confidence"]),
                         "class": d.get("class", "cell")},
            })
        ann = {"name": name, "description": "low-confidence detections for human review",
               "elements": elements,
               "attributes": {"source": "celllearn", "stage": "active_learning",
                              "model": self.cfg.model.encoder,
                              "model_version": self.cfg.upload.model_version}}
        res = self.conn.post_annotation(item_id, ann)
        log.info("pushed %d '%s' review circles -> %s | %s",
                 len(elements), name, item_id, self.conn.viewer_url(item_id))
        return res

    def approved_annotations(self, df):
        """Filter a harvested DataFrame to human-approved (non-AI, non-review) rows.

        After review, the pathologist's kept/edited annotations are normal human
        annotations (not named AI_* or Review_*); those become new ground truth.
        """
        if df.empty:
            return df
        ai_prefix = self.cfg.upload.name_template.split("{")[0].lower()  # 'ai_'
        mask = ~df["annotation_name"].str.lower().str.startswith(
            (ai_prefix, self.prefix.lower()))
        approved = df[mask]
        log.info("active learning: %d approved annotations available for retraining",
                 len(approved))
        return approved
