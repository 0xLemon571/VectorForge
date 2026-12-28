"""HNSW diagnostics: the simple "M closest" neighbour rule (Day 8) against the paper's heuristic (Day 9).

    python -m bench.hnsw_baseline

Prints (1) recall@10 against exact search as ef_search grows, on 5,000 x 128 synthetic vectors, and
(2) how much of the layer-0 graph is reachable from the entry point on well-separated clusters,
for both neighbour rules.
Numbers are printed, not stored: this is a diagnostic, not a benchmark (the sweeps come with Day 10).
"""

from __future__ import annotations

import time

import numpy as np

from bench.datasets import make_dataset
from bench.evaluate import recall_at_k
from vectorforge import VectorStore
from vectorforge.index import FlatIndex, HNSWIndex


def reachable(h: HNSWIndex, start: int) -> set[int]:
    """Rows reachable from `start` by following layer-0 links."""
    seen, stack = {start}, [start]
    while stack:
        for v in h.links[stack.pop()][0]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def recall_table(kind: str, heuristic: bool, n: int = 5000, dim: int = 128, M: int = 16,
                 ef_construction: int = 100) -> None:
    ds = make_dataset(kind, n, dim, n_queries=100)
    store = VectorStore(dim)
    store.add_batch(list(range(n)), ds.base)
    exact, _ = FlatIndex("euclidean").build(store).search(ds.queries, 10)
    t = time.perf_counter()
    h = HNSWIndex("euclidean", M=M, ef_construction=ef_construction, heuristic=heuristic).build(store)
    build = time.perf_counter() - t
    unreach = n - len(reachable(h, h.entry))
    print(f"{kind} [{'heuristic' if heuristic else 'simple'}]: N={n} D={dim} M={M} ef_construction={ef_construction}  build {build:.1f}s  "
          f"layers={h.max_level + 1}  unreachable from entry on layer 0: {unreach}")
    for ef in (10, 20, 50, 100, 200):
        h.ef_search = ef
        print(f"   ef_search={ef:<4d} recall@10 = {recall_at_k(exact, h.search(ds.queries, 10)[0]):.3f}")


def cluster_reachability(heuristic: bool, n: int = 2000, dim: int = 32, M: int = 8, ef_construction: int = 64) -> None:
    rng = np.random.default_rng(1)
    label = rng.integers(0, 12, n)
    centres = rng.normal(size=(12, dim)) * 3
    x = (centres[label] + rng.normal(size=(n, dim))).astype(np.float32)
    store = VectorStore(dim)
    store.add_batch(list(range(n)), x)
    h = HNSWIndex("euclidean", M=M, ef_construction=ef_construction, heuristic=heuristic).build(store)
    seen = reachable(h, h.entry)
    hit = sorted(set(label[list(seen)].tolist()))
    queries = (centres[rng.integers(0, 12, 60)] + rng.normal(size=(60, dim))).astype(np.float32)
    exact, _ = FlatIndex("euclidean").build(store).search(queries, 10)
    h.ef_search = 200
    rec = recall_at_k(exact, h.search(queries, 10)[0])
    print(f"12 separated clusters [{'heuristic' if heuristic else 'simple'}]: N={n} D={dim} M={M}: reachable from entry {len(seen)}/{n}; "
          f"clusters reached {len(hit)}/12; recall@10 at ef_search=200: {rec:.3f}")


if __name__ == "__main__":
    for kind in ("overlapping", "gaussian"):
        for heuristic in (False, True):
            recall_table(kind, heuristic)
    for heuristic in (False, True):
        cluster_reachability(heuristic)
