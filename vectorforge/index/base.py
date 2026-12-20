"""Common interface every index implements, so benchmarks treat them uniformly."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from vectorforge.metrics import get_metric
from vectorforge.store import VectorStore


class Index(ABC):
    def __init__(self, metric: str = "euclidean"):
        self.metric_name = metric
        self.metric = get_metric(metric)
        self.store: VectorStore | None = None

    @abstractmethod
    def build(self, store: VectorStore) -> "Index":
        """Index every vector currently in `store`."""

    @abstractmethod
    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (rows, distances), nearest first.

        `rows` are store positions (use store.ids_for() for external ids). Exact
        indexes return k' = min(k, size) columns; approximate ones may pad with
        row -1 / distance inf when fewer than k candidates were examined.
        """

    def _check_ready(self, queries: np.ndarray) -> np.ndarray:
        if self.store is None:
            raise RuntimeError("index not built; call build(store) first")
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[None, :]
        if queries.ndim != 2 or queries.shape[1] != self.store.dim:
            raise ValueError(f"queries must have shape (q, {self.store.dim})")
        return queries

    @abstractmethod
    def memory_bytes(self) -> int:
        """Bytes used by the index structures (excluding the shared vector store)."""
