"""celllearn — a self-learning cell-annotation system for BDSA / whole-slide images.

Pipeline:  harvest annotations -> build dataset -> train foundation model ->
whole-slide inference -> FAISS similarity -> active learning -> upload to BDSA -> retrain.
"""
from .config import Config, load_config

__version__ = "1.0.0"
__all__ = ["Config", "load_config", "__version__"]
