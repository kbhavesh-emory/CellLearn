"""Active learning: route low-confidence detections to human review."""
from .loop import ActiveLearner

__all__ = ["ActiveLearner"]
