"""Exact brute-force search (FR3): the ground-truth baseline, O(N*D) per query."""

from __future__ import annotations

import numpy as np

from vectorforge.index.base import Index
from vectorforge.store import VectorStore
from vectorforge.topk import smallest_k


class FlatIndex(Index):
    # Process queries in blocks so the (block, N) distance matrix stays bounded.
    QUERY_BLOCK = 256
    # ...and at most this many (query, vector) cells at a time, so a huge store does not make the block
    # matrix (and the int64 index array argpartition makes from it) huge: 256 queries x 1,000,000 vectors
    # would be 1 GB of distances plus 2 GB of indices. Below ~262,000 vectors the limit is not reached.
    MAX_CELLS = 2 ** 26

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
        step = max(1, min(self.QUERY_BLOCK, self.MAX_CELLS // max(len(vectors), 1)))
        for start in range(0, len(queries), step):
            block = queries[start : start + step]
            r, d = smallest_k(self.metric(block, vectors), k)
            rows.append(r)
            dists.append(d)
        return np.vstack(rows), np.vstack(dists)

    def memory_bytes(self) -> int:
        return 0  # no structure beyond the stored vectors
