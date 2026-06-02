"""Stage 7 — similarity-based annotation matching.

Embeds every user annotation with the foundation model, stores the vectors in a
FAISS index (cosine via inner-product on L2-normalised vectors), and answers
"find cells similar to my annotated examples" for new slides. Falls back to a
numpy brute-force index when faiss is not installed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..logging_utils import get_logger

log = get_logger(__name__)

try:
    import faiss
    _HAS_FAISS = True
except Exception:  # pragma: no cover
    _HAS_FAISS = False


def _l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


class SimilarityIndex:
    def __init__(self, dim: int, metric: str = "cosine", backend: str = "faiss"):
        self.dim = dim
        self.metric = metric
        self.meta: list[dict] = []
        self.backend = backend if (backend == "faiss" and _HAS_FAISS) else "numpy"
        if self.backend == "faiss":
            self.index = (faiss.IndexFlatIP(dim) if metric == "cosine"
                          else faiss.IndexFlatL2(dim))
        else:
            self._mat = np.zeros((0, dim), dtype=np.float32)
            if backend == "faiss" and not _HAS_FAISS:
                log.warning("faiss not installed — using numpy brute-force index")

    def __len__(self) -> int:
        return len(self.meta)

    def add(self, vectors: np.ndarray, metas: list[dict]) -> None:
        vectors = np.ascontiguousarray(vectors.astype(np.float32))
        if self.metric == "cosine":
            vectors = _l2(vectors)
        if self.backend == "faiss":
            self.index.add(vectors)
        else:
            self._mat = np.vstack([self._mat, vectors])
        self.meta.extend(metas)
        log.info("index: +%d vectors (total %d)", len(metas), len(self.meta))

    def search(self, queries: np.ndarray, k: int = 20):
        queries = np.ascontiguousarray(queries.astype(np.float32))
        if self.metric == "cosine":
            queries = _l2(queries)
        k = min(k, max(len(self.meta), 1))
        if self.backend == "faiss":
            scores, idx = self.index.search(queries, k)
        else:
            sim = queries @ self._mat.T if self.metric == "cosine" else \
                -((queries[:, None, :] - self._mat[None]) ** 2).sum(-1)
            idx = np.argsort(-sim, axis=1)[:, :k]
            scores = np.take_along_axis(sim, idx, axis=1)
        results = [[{"score": float(scores[q, j]), **self.meta[int(idx[q, j])]}
                    for j in range(idx.shape[1]) if int(idx[q, j]) >= 0]
                   for q in range(len(queries))]
        return results

    def save(self, index_path: str | Path, meta_path: str | Path) -> None:
        index_path, meta_path = Path(index_path), Path(meta_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "faiss":
            faiss.write_index(self.index, str(index_path))
        else:
            np.save(index_path.with_suffix(".npy"), self._mat)
        with open(meta_path, "w") as fh:
            json.dump({"dim": self.dim, "metric": self.metric,
                       "backend": self.backend, "meta": self.meta}, fh)
        log.info("saved index (%d vectors) -> %s", len(self.meta), index_path)

    @classmethod
    def load(cls, index_path: str | Path, meta_path: str | Path) -> "SimilarityIndex":
        with open(meta_path) as fh:
            blob = json.load(fh)
        obj = cls(blob["dim"], blob["metric"], blob["backend"])
        obj.meta = blob["meta"]
        if obj.backend == "faiss":
            obj.index = faiss.read_index(str(index_path))
        else:
            obj._mat = np.load(Path(index_path).with_suffix(".npy"))
        return obj


def build_reference_index(cfg, encoder, conn, df=None) -> SimilarityIndex:
    """Embed every annotation patch from the GT slides and index it."""
    import pandas as pd
    from ..bdsa.harvester import harvest
    from ..data.roi_extractor import extract_patch
    from ..wsi.reader import RemoteGirderReader

    if df is None:
        df = harvest(conn, cfg.data.gt_item_ids, Path(cfg.project.work_dir),
                     default_radius=cfg.data.default_radius,
                     default_label=cfg.data.default_positive_class)
    index = SimilarityIndex(encoder.embed_dim, cfg.similarity.metric, cfg.similarity.backend)
    for item_id in cfg.data.gt_item_ids:
        rows = df[df["item_id"] == item_id]
        if rows.empty:
            continue
        reader = RemoteGirderReader(conn, item_id)
        imgs, metas = [], []
        for _, r in rows.iterrows():
            imgs.append(extract_patch(reader, r["x"], r["y"], cfg.data.patch_size))
            metas.append({"item_id": item_id, "x": float(r["x"]), "y": float(r["y"]),
                          "radius": float(r.get("radius", cfg.data.default_radius)),
                          "label": r["label"], "annotation": r.get("annotation_name", "")})
        if imgs:
            index.add(encoder.embed(imgs, batch_size=cfg.inference.batch_size), metas)
    index.save(cfg.similarity.index_path, cfg.similarity.meta_path)
    return index
