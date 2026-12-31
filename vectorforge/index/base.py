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

    def sync(self) -> "Index":
        """Index the rows added to the store since `build` (or the last `sync`). Default: nothing to do."""
        return self

    @abstractmethod
    def search(self, queries: np.ndarray, k: int, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (rows, distances), nearest first.

        `mask` (optional) is a boolean array over store rows, e.g. from `store.mask(where)`: only rows
        marked True can be returned. Deleted rows are never returned, mask or not.

        `rows` are store positions (use store.ids_for() for external ids). Exact
        indexes return k' = min(k, size) columns; approximate ones may pad with
        row -1 / distance inf when fewer than k candidates were examined.
        """

    def _allowed(self, mask: np.ndarray | None) -> np.ndarray | None:
        """Rows a search may return: the live rows AND `mask`. None means no restriction (the fast path)."""
        alive = self.store.alive_mask()
        if mask is None:
            return alive
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(self.store),):
            raise ValueError(f"mask must have shape ({len(self.store)},), got {mask.shape}")
        return mask if alive is None else mask & alive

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
