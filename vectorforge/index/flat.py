"""Exact brute-force search (FR3): the ground-truth baseline, O(N*D) per query."""

from __future__ import annotations

import numpy as np

from vectorforge.index.base import Index
from vectorforge.store import VectorStore
from vectorforge.topk import smallest_k


class FlatIndex(Index):
    # Process queries in blocks so the (block, N) distance matrix stays bounded.
    QUERY_BLOCK = 256

    def build(self, store: VectorStore) -> "FlatIndex":
        self.store = store
        return self

    def search(self, queries: np.ndarray, k: int, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        queries = self._check_ready(queries)
        vectors = self.store.vectors
        if len(vectors) == 0:
            raise ValueError("cannot search an empty store")
        allowed = self._allowed(mask)
        if allowed is not None:                      # exact search over the permitted rows only
            keep = np.flatnonzero(allowed)
            if len(keep) == 0:
                return np.empty((len(queries), 0), dtype=np.int64), np.empty((len(queries), 0), dtype=np.float32)
            rows, dists = self._search_rows(queries, vectors[keep], k)
            return keep[rows], dists
        return self._search_rows(queries, vectors, k)

    def _search_rows(self, queries, vectors, k):
        rows, dists = [], []
        for start in range(0, len(queries), self.QUERY_BLOCK):
            block = queries[start : start + self.QUERY_BLOCK]
            r, d = smallest_k(self.metric(block, vectors), k)
            rows.append(r)
            dists.append(d)
        return np.vstack(rows), np.vstack(dists)

    def memory_bytes(self) -> int:
        return 0  # no structure beyond the stored vectors
