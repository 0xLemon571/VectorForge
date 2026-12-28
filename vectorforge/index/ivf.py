"""Inverted File index (IVF-Flat), an ANN algorithm built from scratch (FR4).

Build : k-means -> `nlist` centroids; each vector goes into the list of its nearest
        centroid. Lists are stored CSR-style: `order` holds row ids grouped by list,
        `offsets[c]:offsets[c+1]` delimits list c.
Search: rank centroids by distance to the query, scan only the `nprobe` best lists
        exhaustively, return the top-K among those candidates.

Layout: besides `order`/`offsets`, the index keeps `list_vectors`, a copy of the vectors stored
        grouped by list, plus per-vector norms in the same order. Scanning a list is then a
        contiguous read instead of a gather of scattered rows (measured at N=100,000: 91 us vs
        1.5 us per query for the candidate access). The price is memory: the copy roughly doubles
        what the index holds. It is derived data: not saved, rebuilt by `prepare_layout()` on load.
        `list_copy=False` turns the copy off (default True): candidates are then gathered from the store
        through `order` at query time, the index holds only centroids, `order`, `offsets` and the norms,
        and searches are slower (measured in DESIGN.md section 8.6). Answers are the same either way.

Batches: with enough queries per list, search() switches to a list-major path (each probed list
        is scanned once for all the queries that probe it, one matrix multiply per list).

Cosine: vectors are clustered on their L2-normalised copies (spherical k-means
approximation), so clusters follow angle rather than length.
"""

from __future__ import annotations

import numpy as np

from vectorforge.index.base import Index
from vectorforge.index.kmeans import assign, kmeans
from vectorforge.metrics import vector_stats
from vectorforge.store import VectorStore
from vectorforge.topk import smallest_k


# search() uses the list-major batch path when, on average, at least this many (query, probed list) pairs
# share a list, i.e. queries * nprobe / nlist >= BATCH_PAIRS_PER_LIST. Measured break-even (Day 6): ratio
# ~2 is a tie or a loss, ratio 8 is 1.7-2.7x faster. Below it, one-query-at-a-time is faster.
BATCH_PAIRS_PER_LIST = 4
BATCH_CHUNK = 1024   # queries per chunk on the batch path (bounds the (chunk, nprobe*k) work arrays)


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
        list_copy: bool = True,
    ):
        super().__init__(metric)
        if nlist < 1 or nprobe < 1:
            raise ValueError("nlist and nprobe must be >= 1")
        self.nlist, self.nprobe = nlist, nprobe
        self.max_train_points, self.kmeans_iters, self.seed = max_train_points, kmeans_iters, seed
        self.list_copy = list_copy
        self.centroids: np.ndarray | None = None
        self.order: np.ndarray | None = None
        self.offsets: np.ndarray | None = None
        self.list_vectors: np.ndarray | None = None  # vectors grouped by list (derived; None if list_copy=False)
        self.list_stats: np.ndarray | None = None    # per-vector norms in the same order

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
        self.prepare_layout()
        return self

    def prepare_layout(self) -> None:
        """Build the list-ordered norms, and the vector copy unless `list_copy` is False (call after loading)."""
        grouped = np.ascontiguousarray(self.store.vectors[self.order])
        self.list_stats = vector_stats(self.metric_name, grouped)
        self.list_vectors = grouped if self.list_copy else None   # `grouped` is dropped when not kept

    def _candidates(self, a: int, b: int) -> np.ndarray:
        """Vectors of list positions a:b: a view of the copy, or a gather from the store without it."""
        if self.list_vectors is not None:
            return self.list_vectors[a:b]
        return self.store.vectors[self.order[a:b]]

    def list_sizes(self) -> np.ndarray:
        return np.diff(self.offsets)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Rows are padded with -1 (distance inf) if fewer than k candidates were probed."""
        queries = self._check_ready(queries)
        if self.centroids is None or self.order is None:
            raise RuntimeError("index not built; call build(store) first")
        if k < 1:
            raise ValueError("k must be >= 1")
        nprobe = min(self.nprobe, len(self.centroids))
        # Rank clusters with the same geometry used to build them.
        probe_lists, _ = smallest_k(self.metric(self._geometry(queries), self.centroids), nprobe)

        rows_out = np.full((len(queries), k), -1, dtype=np.int64)
        dist_out = np.full((len(queries), k), np.inf, dtype=np.float32)
        if len(queries) * nprobe < BATCH_PAIRS_PER_LIST * len(self.centroids):
            self._scan_each(queries, probe_lists, k, rows_out, dist_out)
        else:
            for s in range(0, len(queries), BATCH_CHUNK):
                sl = slice(s, s + BATCH_CHUNK)
                self._scan_batched(queries[sl], probe_lists[sl], k, rows_out[sl], dist_out[sl])
        return rows_out, dist_out

    def _scan_each(self, queries, probe_lists, k, rows_out, dist_out) -> None:
        """One query at a time: join the probed lists (contiguous slices) and score them together."""
        lv, ls, order, off = self.list_vectors, self.list_stats, self.order, self.offsets
        for qi, lists in enumerate(probe_lists):
            spans = [(off[c], off[c + 1]) for c in lists]
            if len(spans) == 1:
                a, b = spans[0]
                cand, st = order[a:b], None if ls is None else ls[a:b]
                x = self._candidates(a, b)
            else:
                cand = np.concatenate([order[a:b] for a, b in spans])
                st = None if ls is None else np.concatenate([ls[a:b] for a, b in spans])
                x = np.concatenate([lv[a:b] for a, b in spans]) if lv is not None else self.store.vectors[cand]
            if len(cand) == 0:
                continue
            idx, d = smallest_k(self.metric(queries[qi : qi + 1], x, st), k)
            rows_out[qi, : idx.shape[1]] = cand[idx[0]]
            dist_out[qi, : idx.shape[1]] = d[0]

    def _scan_batched(self, queries, probe_lists, k, rows_out, dist_out) -> None:
        """List-major: for each probed list, score all queries that probe it in one matrix multiply.

        Each (query, probed list) pair keeps its own top-k in a slot of width k; a final top-k over
        the nprobe*k slots of a query gives its answer. Unfilled slots stay (inf, -1), which sort last,
        so the padding convention matches the one-query path.
        """
        nq, nprobe = probe_lists.shape
        ls, order, off = self.list_stats, self.order, self.offsets
        slot_d = np.full((nq, nprobe * k), np.inf, dtype=np.float32)
        slot_r = np.full((nq, nprobe * k), -1, dtype=np.int64)

        pair_list = probe_lists.ravel()                  # list probed by each (query, slot) pair
        pair_query = np.repeat(np.arange(nq), nprobe)
        pair_slot = np.tile(np.arange(nprobe), nq)
        by_list = np.argsort(pair_list, kind="stable")   # group the pairs that share a list
        grouped = pair_list[by_list]
        edges = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1], True])
        for s, e in zip(edges[:-1], edges[1:]):
            c = grouped[s]
            a, b = off[c], off[c + 1]
            if a == b:
                continue
            members = by_list[s:e]
            qs, slots = pair_query[members], pair_slot[members]
            d = self.metric(queries[qs], self._candidates(a, b), None if ls is None else ls[a:b])
            kc = min(k, b - a)
            idx, dd = smallest_k(d, kc)
            cols = slots[:, None] * k + np.arange(kc)[None, :]
            slot_d[qs[:, None], cols] = dd
            slot_r[qs[:, None], cols] = order[a:b][idx]

        idx, d = smallest_k(slot_d, k)
        take = np.arange(nq)[:, None]
        rows_out[:, : idx.shape[1]] = slot_r[take, idx]
        dist_out[:, : idx.shape[1]] = d

    def memory_bytes(self) -> int:
        arrays = (self.centroids, self.order, self.offsets, self.list_vectors, self.list_stats)
        return sum(a.nbytes for a in arrays if a is not None)
