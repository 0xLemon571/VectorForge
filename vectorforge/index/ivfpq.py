"""IVF-PQ: an inverted file whose lists store product-quantized codes instead of full vectors.

Build : k-means -> `nlist` coarse centroids (as in IVF-Flat). Every vector is replaced by its RESIDUAL,
        the vector minus the centroid of its list, and the residuals are quantized by a ProductQuantizer
        (`M` bytes per vector at nbits=8). Residuals are smaller and more uniform than raw vectors, so the
        same number of codes describes them more accurately. Codes are stored list by list (CSR layout:
        `order`, `offsets`, `codes`), so a list is one contiguous slice.
Search: rank centroids, take the `nprobe` best lists. For each probed list build an ADC table from the query's
        residual q - c (so the table depends on the list), then score every code in the list with M lookups.
        All probed lists are scored together in one gather. With `rerank = R > k`, the R best candidates by
        approximate distance are re-scored with exact distances from the full vectors in the store and the
        best k of those are returned; this costs access to the full vectors but repairs most quantization error.

Metrics:
  euclidean : ADC distance to the reconstruction c + r_hat.
  cosine    : vectors are L2-normalised first (as in IVF-Flat), so ||q - x||^2 = 2 - 2 cos and the ADC distance
              is reported as (sum of squared sub-distances) / 2, an approximation of 1 - cos. Rankings follow it.
  dot       : q.x = q.c + q.r, so distance = -(q.c) - sum of table entries; the table does not depend on the list.

Memory (reported by `memory_bytes`, excluding the store): centroids, order (int32), offsets, codes (n*M bytes) and
codebooks. The full vectors stay in the store; they are only read when `rerank` is set.
"""

from __future__ import annotations

import numpy as np

from vectorforge.index.base import Index
from vectorforge.index.ivf import _merge_perm
from vectorforge.index.kmeans import assign, kmeans
from vectorforge.quantization import ProductQuantizer
from vectorforge.store import VectorStore
from vectorforge.topk import smallest_k


def _normalise(x: np.ndarray) -> np.ndarray:
    norm = np.sqrt(np.einsum("ij,ij->i", x, x))[:, None]
    return x / np.maximum(norm, 1e-12)


class IVFPQIndex(Index):
    def __init__(
        self,
        metric: str = "euclidean",
        nlist: int = 64,
        nprobe: int = 4,
        M: int = 16,
        nbits: int = 8,
        rerank: int = 0,
        max_train_points: int = 50_000,
        kmeans_iters: int = 25,
        seed: int = 0,
    ):
        super().__init__(metric)
        if nlist < 1 or nprobe < 1:
            raise ValueError("nlist and nprobe must be >= 1")
        if rerank < 0:
            raise ValueError("rerank must be >= 0 (0 = no re-ranking)")
        self.nlist, self.nprobe, self.M, self.nbits, self.rerank = nlist, nprobe, M, nbits, rerank
        self.max_train_points, self.kmeans_iters, self.seed = max_train_points, kmeans_iters, seed
        self.centroids: np.ndarray | None = None
        self.order: np.ndarray | None = None       # row ids grouped by list (int32)
        self.offsets: np.ndarray | None = None     # list c is order[offsets[c]:offsets[c+1]]
        self.codes: np.ndarray | None = None       # (n, M) uint8, in list order
        self.pq: ProductQuantizer | None = None

    def _geometry(self, x: np.ndarray) -> np.ndarray:
        return _normalise(x) if self.metric_name == "cosine" else x

    def _make_pq(self, dim: int) -> ProductQuantizer:
        # Residual quantization: euclidean geometry for euclidean and (normalised) cosine, inner product for dot.
        return ProductQuantizer(dim, M=self.M, nbits=self.nbits, metric="dot" if self.metric_name == "dot" else "euclidean",
                                kmeans_iters=self.kmeans_iters, max_train_points=self.max_train_points, seed=self.seed)

    # ----- build ---------------------------------------------------------------------------------
    def build(self, store: VectorStore) -> "IVFPQIndex":
        n = len(store)
        if n == 0:
            raise ValueError("cannot build an index over an empty store")
        pq = self._make_pq(store.dim)  # validates M against the dimension before any work is done
        self.store = store
        nlist = min(self.nlist, n)
        data = self._geometry(store.vectors)
        if n > self.max_train_points:
            sample = np.random.default_rng(self.seed).choice(n, self.max_train_points, replace=False)
            train = data[sample]
        else:
            train = data
        self.centroids, _ = kmeans(train, nlist, max_iter=self.kmeans_iters, seed=self.seed)
        labels = assign(data, self.centroids)
        residuals = data - self.centroids[labels]
        self.pq = pq.train(residuals)
        codes = self.pq.encode(residuals)
        order = np.argsort(labels, kind="stable")
        self.order = order.astype(np.int32 if n < 2**31 else np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(np.bincount(labels, minlength=nlist))]).astype(np.int64)
        self.codes = np.ascontiguousarray(codes[order])
        return self

    def sync(self) -> "IVFPQIndex":
        """Add the store rows appended since build/sync, with the centroids and codebooks kept as trained.

        Each new vector is assigned to its nearest centroid, its residual is encoded with the existing
        codebooks and the codes are merged into the lists. Nothing is retrained, so the quantization error
        of vectors from a new distribution is larger than for the training data (DESIGN.md section 15).
        """
        if self.pq is None:
            raise RuntimeError("index not built; call build(store) first")
        done, n = len(self.order), len(self.store)
        if n == done:
            return self
        data = self._geometry(self.store.vectors[done:])
        labels = assign(data, self.centroids)
        codes = self.pq.encode(data - self.centroids[labels])
        self.order, self.offsets, perm = _merge_perm(self.order, self.offsets, np.arange(done, n), labels)
        self.codes = np.ascontiguousarray(np.concatenate([self.codes, codes])[perm])
        return self

    # ----- search --------------------------------------------------------------------------------
    def search(self, queries: np.ndarray, k: int, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Rows are padded with -1 (distance inf) if fewer than k candidates were probed.

        With `mask` (or deleted rows), forbidden candidates are dropped before the top-k and before the
        re-rank shortlist, so the shortlist is filled with permitted rows only.
        """
        queries = self._check_ready(queries)
        if self.centroids is None or self.codes is None:
            raise RuntimeError("index not built; call build(store) first")
        if k < 1:
            raise ValueError("k must be >= 1")
        nprobe = min(self.nprobe, len(self.centroids))
        geo = self._geometry(queries)
        allowed = self._allowed(mask)
        probe_lists, _ = smallest_k(self.metric(geo, self.centroids), nprobe)

        rows_out = np.full((len(queries), k), -1, dtype=np.int64)
        dist_out = np.full((len(queries), k), np.inf, dtype=np.float32)
        for qi in range(len(queries)):
            rows, dist = self._search_one(queries[qi], geo[qi], probe_lists[qi], k, allowed)
            rows_out[qi, : len(rows)] = rows
            dist_out[qi, : len(rows)] = dist
        return rows_out, dist_out

    def _search_one(self, query, geo, lists, k, allowed=None):
        off, M = self.offsets, self.M
        spans = [(off[c], off[c + 1]) for c in lists]
        sizes = np.array([b - a for a, b in spans])
        if sizes.sum() == 0:
            return np.empty(0, np.int64), np.empty(0, np.float32)
        codes = np.concatenate([self.codes[a:b] for a, b in spans])
        rows = np.concatenate([self.order[a:b] for a, b in spans]).astype(np.int64)
        list_of = np.repeat(np.arange(len(lists)), sizes)           # which probed list each candidate is in
        if allowed is not None:                                     # drop deleted / filtered-out candidates
            keep = allowed[rows]
            if not keep.any():
                return np.empty(0, np.int64), np.empty(0, np.float32)
            codes, rows, list_of = codes[keep], rows[keep], list_of[keep]
        sub = np.arange(M)[None, :]
        cents = self.centroids[lists]
        if self.metric_name == "dot":
            table = self.pq.distance_table(geo)[0]                  # (M, ksub), the same for every list
            approx = table[sub, codes].sum(axis=1) - (cents @ geo)[list_of]
        else:
            tables = self.pq.distance_table(geo[None, :] - cents)   # (nprobe, M, ksub): one per probed list
            total = tables[list_of[:, None], sub, codes].sum(axis=1)
            approx = np.sqrt(total) if self.metric_name == "euclidean" else total / 2.0
        if self.rerank > k and len(rows) > k:
            keep, _ = smallest_k(approx[None, :], min(self.rerank, len(rows)))
            rows = rows[keep[0]]
            exact = self.metric(query[None, :], self.store.vectors[rows])
            idx, d = smallest_k(exact, k)
            return rows[idx[0]], d[0]
        idx, d = smallest_k(approx[None, :], k)
        return rows[idx[0]], d[0]

    # ----- sizes and persistence helpers -----------------------------------------------------------
    def list_sizes(self) -> np.ndarray:
        return np.diff(self.offsets)

    def memory_bytes(self) -> int:
        arrays = (self.centroids, self.order, self.offsets, self.codes,
                  None if self.pq is None else self.pq.codebooks)
        return sum(a.nbytes for a in arrays if a is not None)

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {"centroids": self.centroids, "order": self.order, "offsets": self.offsets,
                "codes": self.codes, "codebooks": self.pq.codebooks}

    def restore(self, store: VectorStore, centroids, order, offsets, codes, codebooks) -> "IVFPQIndex":
        """Rebuild from saved arrays, checking that they describe one consistent index."""
        n, nlist = len(store), len(centroids)
        if len(order) != n or codes.shape != (n, self.M) or len(offsets) != nlist + 1:
            raise ValueError("saved IVF-PQ arrays do not match the stored vectors")
        if offsets[0] != 0 or offsets[-1] != n or np.any(np.diff(offsets) < 0):
            raise ValueError("saved IVF-PQ list offsets are inconsistent")
        if n and (order.min() < 0 or order.max() >= n or len(np.unique(order)) != n):
            raise ValueError("saved IVF-PQ order is not a permutation of the rows")
        self.store = store
        self.centroids, self.order, self.offsets, self.codes = centroids, order, offsets, codes
        self.pq = self._make_pq(store.dim)
        self.pq.set_codebooks(codebooks)
        return self
