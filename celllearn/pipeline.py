"""Stage 10 — continuous-learning orchestration.

    new annotation -> harvest -> dataset -> train -> index ->
    whole-slide inference -> upload -> human review -> retrain

Each step is callable on its own (see CLI) or chained via ``run_full`` / ``retrain``.
"""
from __future__ import annotations

from pathlib import Path

from .active_learning.loop import ActiveLearner
from .bdsa.connector import BDSAConnector
from .bdsa.harvester import harvest
from .bdsa.uploader import BDSAUploader
from .data.dataset_builder import DatasetBuilder
from .data.roi_extractor import extract_patch
from .inference.wsi_inference import WholeSlideInference
from .logging_utils import get_logger
from .models.detection import build_detector, load_classifier
from .models.foundation import build_encoder
from .models.train import train_classifier
from .similarity.faiss_index import SimilarityIndex, build_reference_index
from .wsi.reader import RemoteGirderReader


class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.log = get_logger("celllearn", cfg.logging.level, cfg.logging.dir)
        Path(cfg.project.work_dir).mkdir(parents=True, exist_ok=True)
        self.conn = BDSAConnector.from_config(cfg)
        self._encoder = None
        self._classifier = None
        self._detector = None
        self.df = None

    # ---- lazy singletons ----------------------------------------------------
    def encoder(self):
        if self._encoder is None:
            self._encoder = build_encoder(self.cfg)
        return self._encoder

    def detector(self):
        if self._detector is None:
            self._detector = build_detector(self.cfg, self._classifier)
        return self._detector

    # ---- stages -------------------------------------------------------------
    def harvest(self):
        self.df = harvest(self.conn, self.cfg.data.gt_item_ids,
                          Path(self.cfg.project.work_dir),
                          default_radius=self.cfg.data.default_radius,
                          default_label=self.cfg.data.default_positive_class)
        return self.df

    def build_dataset(self):
        return DatasetBuilder(self.cfg, self.conn).build(self.df)

    def train(self):
        model, metrics = train_classifier(self.cfg, self.encoder())
        self._classifier = model
        self._detector = None  # rebuild with the fresh classifier
        return metrics

    def build_index(self):
        return build_reference_index(self.cfg, self.encoder(), self.conn, self.df)

    def infer(self, item_id: str):
        return WholeSlideInference(self.cfg, self.conn, self.detector()).run(item_id)

    def upload(self, item_id: str, detections: list[dict]):
        return BDSAUploader(self.conn, self.cfg).upload_by_class(item_id, detections)

    def review(self, item_id: str, detections: list[dict]):
        return ActiveLearner(self.cfg, self.conn).push_review(item_id, detections)

    def find_similar(self, item_id: str, k: int | None = None, max_query: int = 500):
        """For each detection on `item_id`, find the most similar annotated cells."""
        k = k or self.cfg.similarity.top_k
        index = SimilarityIndex.load(self.cfg.similarity.index_path,
                                     self.cfg.similarity.meta_path)
        dets = self.infer(item_id)[:max_query]
        reader = RemoteGirderReader(self.conn, item_id)
        crops = [extract_patch(reader, d["x"], d["y"], self.cfg.data.patch_size) for d in dets]
        if not crops:
            return []
        emb = self.encoder().embed(crops, batch_size=self.cfg.inference.batch_size)
        neighbors = index.search(emb, k=k)
        for d, nn in zip(dets, neighbors):
            d["neighbors"] = nn
            if nn:
                d["matched_label"] = nn[0]["label"]
                d["match_score"] = nn[0]["score"]
        return dets

    # ---- orchestration ------------------------------------------------------
    def save_detections(self, item_id: str, dets: list[dict]) -> None:
        import json
        out = Path(self.cfg.project.work_dir) / "detections"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f"{item_id}.json", "w") as fh:
            json.dump(dets, fh)
        self.log.info("cached %d detections -> %s", len(dets), out / f"{item_id}.json")

    def load_detections(self, item_id: str) -> list[dict] | None:
        import json
        path = Path(self.cfg.project.work_dir) / "detections" / f"{item_id}.json"
        if path.exists():
            with open(path) as fh:
                return json.load(fh)
        return None

    def run_unknown(self, item_id: str, do_upload=True, do_review=True, use_cache=False):
        dets = (self.load_detections(item_id) if use_cache else None) or self.infer(item_id)
        self.save_detections(item_id, dets)
        by_cls = {}
        for d in dets:
            by_cls[d.get("class", "cell")] = by_cls.get(d.get("class", "cell"), 0) + 1
        self.log.info("%s detections by class: %s", item_id, by_cls)
        if do_upload:
            self.upload(item_id, dets)
        if do_review:
            self.review(item_id, dets)
        return dets

    def run_full(self):
        self.log.info("=== Stage 1: harvest ===");  self.harvest()
        self.log.info("=== Stage 2: dataset ===");  self.build_dataset()
        self.log.info("=== Stage 4: train ===");    metrics = self.train()
        self.log.info("=== Stage 7: index ===");    self.build_index()
        results = {}
        for item_id in self.cfg.data.unknown_item_ids:
            self.log.info("=== Stages 6/9/8: %s ===", item_id)
            results[item_id] = len(self.run_unknown(item_id))
        self.log.info("pipeline complete. train metrics=%s detections=%s", metrics, results)
        return {"metrics": metrics, "detections": results}

    def retrain(self, add_gt_items: list[str] | None = None):
        """Re-harvest (now including human-approved annotations) and train v+1."""
        if add_gt_items:
            for it in add_gt_items:
                if it not in self.cfg.data.gt_item_ids:
                    self.cfg.data.gt_item_ids.append(it)
        self.cfg.upload.model_version = int(self.cfg.upload.model_version) + 1
        self.log.info("retraining as model v%d (gt slides=%s)",
                      self.cfg.upload.model_version, self.cfg.data.gt_item_ids)
        self.harvest()
        self.build_dataset()
        return self.train()
