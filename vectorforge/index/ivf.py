"""Inverted File index (IVF-Flat), an ANN algorithm built from scratch (FR4).

Build : k-means -> `nlist` centroids; each vector goes into the list of its nearest
        centroid. Lists are stored CSR-style: `order` holds row ids grouped by list,
        `offsets[c]:offsets[c+1]` delimits list c.
Search: rank centroids by distance to the query, scan only the `nprobe` best lists
        exhaustively, return the top-K among those candidates.

Cosine: vectors are clustered on their L2-normalised copies (spherical k-means
approximation), so clusters follow angle rather than length.
"""

from __future__ import annotations

import numpy as np

from vectorforge.index.base import Index
from vectorforge.index.kmeans import assign, kmeans
from vectorforge.store import VectorStore
from vectorforge.topk import smallest_k


def _normalise(x: np.ndarray) -> np.ndarray:
    norm = np.sqrt(np.einsum("ij,ij->i", x, x))[:, None]
    return x / np.maximum(norm, 1e-12)


class IVFIndex(Index):
    def __init__(
        self,
        metric: str = "euclidean",
        nlist: int = 64,
        nprobe: int = 4,
        max_train_points: int = 50_000,
        kmeans_iters: int = 25,
        seed: int = 0,
    ):
        super().__init__(metric)
        if nlist < 1 or nprobe < 1:
            raise ValueError("nlist and nprobe must be >= 1")
        self.nlist, self.nprobe = nlist, nprobe
        self.max_train_points, self.kmeans_iters, self.seed = max_train_points, kmeans_iters, seed
        self.centroids: np.ndarray | None = None
        self.order: np.ndarray | None = None
        self.offsets: np.ndarray | None = None

    def _geometry(self, x: np.ndarray) -> np.ndarray:
        return _normalise(x) if self.metric_name == "cosine" else x

    def build(self, store: VectorStore) -> "IVFIndex":
        n = len(store)
        if n == 0:
            raise ValueError("cannot build an index over an empty store")
        self.store = store
        nlist = min(self.nlist, n)
        data = self._geometry(store.vectors)
        # k-means on a subsample: centroid quality saturates quickly, cost is O(n*nlist*D*iters).
        if n > self.max_train_points:
            sample = np.random.default_rng(self.seed).choice(n, self.max_train_points, replace=False)
            train = data[sample]
        else:
            train = data
        self.centroids, _ = kmeans(train, nlist, max_iter=self.kmeans_iters, seed=self.seed)
        labels = assign(data, self.centroids)
        self.order = np.argsort(labels, kind="stable").astype(np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(np.bincount(labels, minlength=nlist))])
        return self

    def list_sizes(self) -> np.ndarray:
        return np.diff(self.offsets)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Rows are padded with -1 (distance inf) if fewer than k candidates were probed."""
        queries = self._check_ready(queries)
        if self.centroids is None:
            raise RuntimeError("index not built; call build(store) first")
        nprobe = min(self.nprobe, len(self.centroids))
        vectors = self.store.vectors
        # Rank clusters with the same geometry used to build them.
        probe_lists, _ = smallest_k(self.metric(self._geometry(queries), self.centroids), nprobe)

        rows_out = np.full((len(queries), k), -1, dtype=np.int64)
        dist_out = np.full((len(queries), k), np.inf, dtype=np.float32)
        for qi, lists in enumerate(probe_lists):
            cand = np.concatenate([self.order[self.offsets[c] : self.offsets[c + 1]] for c in lists])
            if len(cand) == 0:
                continue
            idx, d = smallest_k(self.metric(queries[qi : qi + 1], vectors[cand]), k)
            rows_out[qi, : idx.shape[1]] = cand[idx[0]]
            dist_out[qi, : idx.shape[1]] = d[0]
        return rows_out, dist_out

    def memory_bytes(self) -> int:
        return sum(a.nbytes for a in (self.centroids, self.order, self.offsets) if a is not None)
