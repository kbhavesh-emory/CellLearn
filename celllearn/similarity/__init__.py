"""FAISS-backed similarity engine for annotation matching."""
from .faiss_index import SimilarityIndex, build_reference_index

__all__ = ["SimilarityIndex", "build_reference_index"]
