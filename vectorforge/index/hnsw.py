"""Hierarchical Navigable Small World graph (HNSW), a second ANN algorithm built from scratch.

Idea (Malkov & Yashunin, 2016): connect every vector to a few near neighbours, giving a graph in
which a greedy walk "from wherever you are, step to the neighbour closest to the query" reaches the
query's neighbourhood quickly. A single such graph can wander; HNSW stacks several:

    layer 2:   o-----------o                 few nodes, long jumps   (coarse)
    layer 1:   o----o------o----o            more nodes
    layer 0:   o-o-o-o-o-o-o-o-o-o-o-o       every node, short links (fine)

Every vector lives on layer 0. Each vector is also put on layers 1..l, where its top layer l is drawn
at random: P(l >= i) = M^-i (level = floor(-ln(U) / ln(M)), U uniform in (0, 1]). So each layer holds
about 1/M of the layer below, like the levels of a skip list.

Search: enter at the top, walk greedily down to layer 1 (one candidate), then run a wider best-first
search on layer 0 that keeps the `ef` best candidates, and return the k nearest of them.

Insert: draw the new node's level, descend greedily to that level, then on every layer from there to 0
find the `ef_construction` nearest nodes (`_search_layer`), link the new node to M of them and add the
reverse links, trimming any neighbour that ends up with too many links.

Parameters: `M` links per node on upper layers (2*M on layer 0), `ef_construction` candidate-list size
while building, `ef_search` candidate-list size while querying (the recall/speed dial, like IVF's nprobe).

Neighbour choice (`_select_neighbours`): the simple rule links a node to its M closest candidates, which
all tend to lie in the same dense neighbourhood, so links that would bridge to other regions are never
made (or are trimmed away later) and parts of the graph can become unreachable. The paper's heuristic
(Algorithm 4, `heuristic=True`, the default) walks the candidates nearest-first and keeps one only if it
is closer to the new node than to every neighbour already kept: a candidate "shadowed" by an already
chosen one adds no new direction. Skipped candidates are used last to fill up to M (`keep_pruned`).
The same rule trims an overfull neighbour list. `heuristic=False` gives the plain rule (the Day 8 baseline).
"""

from __future__ import annotations

import heapq
import itertools
import math

import numpy as np

from vectorforge.index.base import Index
from vectorforge.metrics import vector_stats
from vectorforge.store import VectorStore


class HNSWIndex(Index):
    def __init__(
        self,
        metric: str = "euclidean",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 0,
        heuristic: bool = True,
        keep_pruned: bool = True,
    ):
        super().__init__(metric)
        if M < 2:
            raise ValueError("M must be >= 2")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef_construction and ef_search must be >= 1")
        self.M, self.ef_construction, self.ef_search, self.seed = M, ef_construction, ef_search, seed
        self.heuristic, self.keep_pruned = heuristic, keep_pruned
        self.max_links0 = 2 * M          # layer 0 gets twice the links (paper's M_max0)
        self.level_mult = 1.0 / math.log(M)
        self.levels: list[int] = []                # top layer of every row
        self.links: list[list[list[int]]] = []     # links[row][layer] -> neighbour rows
        self.entry: int = -1                       # row where every search starts (a node on the top layer)
        self.max_level: int = -1
        self._stats: np.ndarray | None = None      # per-vector norms, computed once (see metrics.vector_stats)
        self._rng = np.random.default_rng(seed)

    # ---- distances -------------------------------------------------------------------------------

    def _dist(self, query: np.ndarray, rows: list[int] | np.ndarray) -> np.ndarray:
        """Distances from one query vector to the given store rows (one metric call)."""
        rows = np.asarray(rows, dtype=np.intp)
        stats = None if self._stats is None else self._stats[rows]
        return self.metric(query[None, :], self.store.vectors[rows], stats)[0]

    # ---- building --------------------------------------------------------------------------------

    def _random_level(self) -> int:
        # 1 - random() is in (0, 1], so log never sees 0.
        return int(-math.log(1.0 - self._rng.random()) * self.level_mult)

    def build(self, store: VectorStore) -> "HNSWIndex":
        n = len(store)
        if n == 0:
            raise ValueError("cannot build an index over an empty store")
        self.store = store
        self._rng = np.random.default_rng(self.seed)   # same seed -> same levels -> same graph
        self.levels, self.links, self.entry, self.max_level = [], [], -1, -1
        self._stats = vector_stats(self.metric_name, store.vectors)
        for row in range(n):
            self._insert(row)
        return self

    def _insert(self, row: int) -> None:
        level = self._random_level()
        self.levels.append(level)
        self.links.append([[] for _ in range(level + 1)])
        if self.entry < 0:                             # first node: nothing to connect to
            self.entry, self.max_level = row, level
            return

        query = self.store.vectors[row]
        # 1) layers above the new node's top: only steer towards the right region (ef = 1).
        eps = self._descend(query, level)
        # 2) from the node's top layer (or the graph's, if lower) down to 0: find and link neighbours.
        for layer in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(query, eps, self.ef_construction, layer)   # [(dist, row)] nearest first
            chosen = self._select_neighbours(found, self.M)
            self.links[row][layer] = chosen
            cap = self.max_links0 if layer == 0 else self.M
            for nb in chosen:
                nb_links = self.links[nb][layer]
                nb_links.append(row)
                if len(nb_links) > cap:                # neighbour overfull: keep only its closest `cap`
                    self.links[nb][layer] = self._shrink(nb, nb_links, cap)
            eps = [r for _, r in found]
        if level > self.max_level:                     # new top layer: this node becomes the entry point
            self.entry, self.max_level = row, level

    def _descend(self, query: np.ndarray, stop_layer: int) -> list[int]:
        """Greedy walk from the entry point down through layers max_level .. stop_layer+1.

        One candidate per layer (ef = 1): on each layer move to the nearest node found, then drop a layer
        and continue from there. Returns that node as the entry list for layer `stop_layer`.
        """
        eps = [self.entry]
        for layer in range(self.max_level, stop_layer, -1):
            eps = [self._search_layer(query, eps, 1, layer)[0][1]]
        return eps

    def _select_neighbours(self, candidates: list[tuple[float, int]], m: int) -> list[int]:
        """Pick up to m link targets from `candidates` ((dist to the new node, row), nearest first)."""
        if not self.heuristic:
            return [r for _, r in candidates[:m]]
        rows = [r for _, r in candidates]
        # One metric call gives every candidate-to-candidate distance (a c x c matrix) instead of one
        # call per candidate: this step was 71% of build time when done row by row (measured, N=2,000).
        idx = np.asarray(rows, dtype=np.intp)
        stats = None if self._stats is None else self._stats[idx]
        vecs = self.store.vectors[idx]
        between = self.metric(vecs, vecs, stats)
        chosen: list[int] = []          # positions in `candidates`
        skipped: list[int] = []
        # nearest[i] = distance from candidate i to the closest candidate chosen so far. Updating it when a
        # candidate is chosen (one vector minimum) replaces a fancy-indexed min per candidate tested.
        nearest = np.full(len(rows), np.inf, dtype=between.dtype)
        for i, (d_to_node, _) in enumerate(candidates):
            if len(chosen) >= m:
                break
            # Keep candidate i only if it is nearer to the node than to every neighbour chosen so far.
            if d_to_node < nearest[i]:
                chosen.append(i)
                np.minimum(nearest, between[:, i], out=nearest)
            else:
                skipped.append(i)
        if self.keep_pruned:                           # top up with the nearest skipped candidates
            chosen.extend(skipped[: m - len(chosen)])
        return [rows[i] for i in chosen]

    def _shrink(self, row: int, neighbours: list[int], cap: int) -> list[int]:
        """Reduce `row`'s neighbour list to `cap` entries, using the same rule as when linking."""
        d = self._dist(self.store.vectors[row], neighbours)
        order = np.argsort(d, kind="stable")
        return self._select_neighbours([(float(d[i]), neighbours[i]) for i in order], cap)

    # ---- searching -------------------------------------------------------------------------------

    def _search_layer(
        self, query: np.ndarray, entries: list[int], ef: int, layer: int, allowed: np.ndarray | None = None
    ) -> list[tuple[float, int]]:
        """Best-first search of one layer. Returns up to `ef` (distance, row) pairs, nearest first.

        With `allowed` (boolean per row), the walk still passes THROUGH forbidden nodes (they keep the graph
        connected, exactly like deleted nodes) but only permitted nodes are kept as results. Until `ef`
        permitted nodes are found the walk cannot stop, so a very selective filter makes it visit much of
        the graph (measured in DESIGN.md section 15).

        `candidates` is a min-heap of nodes still to expand; `best` holds the ef nearest seen so far
        as a max-heap (distances negated). The search stops when the nearest unexpanded candidate is
        already farther than the worst of the ef results: nothing it could reach would improve them.
        """
        visited = set(entries)
        d0 = self._dist(query, entries)
        candidates = [(float(d), r) for d, r in zip(d0, entries)]
        heapq.heapify(candidates)
        best = [(-d, r) for d, r in candidates if allowed is None or allowed[r]]
        heapq.heapify(best)
        while len(best) > ef:
            heapq.heappop(best)
        while candidates:
            dist, node = heapq.heappop(candidates)
            if len(best) >= ef and dist > -best[0][0]:
                break
            fresh = [nb for nb in self.links[node][layer] if nb not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            for d, nb in zip(self._dist(query, fresh).tolist(), fresh):
                if len(best) < ef or d < -best[0][0]:
                    heapq.heappush(candidates, (d, nb))
                    if allowed is None or allowed[nb]:
                        heapq.heappush(best, (-d, nb))
                        if len(best) > ef:
                            heapq.heappop(best)
        return sorted((-nd, r) for nd, r in best)

    def sync(self) -> "HNSWIndex":
        """Insert the store rows appended since build/sync: HNSW supports insertion natively, so this is
        the same `_insert` that build uses, one row at a time. Cost per row does not grow with N."""
        if self.store is None:
            raise RuntimeError("index not built; call build(store) first")
        done, n = len(self.levels), len(self.store)
        if n == done:
            return self
        extra = vector_stats(self.metric_name, self.store.vectors[done:])
        if self._stats is not None:
            self._stats = np.concatenate([self._stats, extra])
        for row in range(done, n):
            self._insert(row)
        return self

    def search(self, queries: np.ndarray, k: int, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        queries = self._check_ready(queries)
        if k < 1:
            raise ValueError("k must be >= 1")
        allowed = self._allowed(mask)
        rows = np.full((len(queries), k), -1, dtype=np.int64)
        dists = np.full((len(queries), k), np.inf, dtype=np.float32)
        ef = max(self.ef_search, k)
        for i, q in enumerate(queries):
            found = self._search_layer(q, self._descend(q, 0), ef, 0, allowed)[:k]
            rows[i, : len(found)] = [r for _, r in found]
            dists[i, : len(found)] = [d for d, _ in found]
        return rows, dists

    # ---- saving and loading (the file format itself lives in persistence.py) ---------------------------

    def to_arrays(self) -> dict[str, np.ndarray]:
        """The graph as three flat int64 arrays: `levels` (top layer per row), `link_counts` (neighbour count of
        every (row, layer) pair, rows in order and layers ascending) and `link_data` (all neighbour rows,
        concatenated in that same order)."""
        counts = np.fromiter((len(nbrs) for node in self.links for nbrs in node), dtype=np.int64)
        flat = itertools.chain.from_iterable(nbrs for node in self.links for nbrs in node)
        return {"levels": np.asarray(self.levels, dtype=np.int64), "link_counts": counts,
                "link_data": np.fromiter(flat, dtype=np.int64, count=int(counts.sum()))}

    def restore(self, store: VectorStore, levels: np.ndarray, link_counts: np.ndarray, link_data: np.ndarray,
                entry: int, max_level: int) -> "HNSWIndex":
        """Inverse of `to_arrays`. The norms are derived data and are recomputed here."""
        if len(levels) != len(store) or len(link_counts) != int(levels.sum()) + len(levels):
            raise ValueError("saved graph does not match the stored vectors")
        if int(link_counts.sum()) != len(link_data):
            raise ValueError("saved graph is inconsistent: link counts do not add up to the link data")
        self.store = store
        self.levels = levels.tolist()
        data, ends = link_data.tolist(), np.cumsum(link_counts).tolist()
        self.links, pair, start = [], 0, 0
        for level in self.levels:
            node = []
            for _ in range(level + 1):
                node.append(data[start:ends[pair]])
                start, pair = ends[pair], pair + 1
            self.links.append(node)
        self.entry, self.max_level = int(entry), int(max_level)
        self._stats = vector_stats(self.metric_name, store.vectors)
        self._rng = np.random.default_rng(self.seed)
        return self

    # ---- bookkeeping -----------------------------------------------------------------------------

    def memory_bytes(self) -> int:
        """Packed size: 8 bytes per link and per level plus the stored norms.

        This is the size the structure will have as flat int64 arrays (as it will be saved), not the
        larger size of the Python lists that hold it while building.
        """
        n_links = sum(len(layer) for node in self.links for layer in node)
        stats = 0 if self._stats is None else self._stats.nbytes
        return 8 * n_links + 8 * len(self.levels) + stats
