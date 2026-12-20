"""VectorForge: a vector search engine implemented from scratch on NumPy."""

from vectorforge.metrics import METRICS, get_metric
from vectorforge.store import VectorStore

__all__ = ["METRICS", "get_metric", "VectorStore"]
