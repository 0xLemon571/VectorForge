"""Measurements for one index on one dataset: recall, latency, build time, memory, speedup.

Protocols (kept identical for every algorithm so comparisons are fair):
  * Ground truth : exact top-K from FlatIndex over the same vectors/metric.
  * Latency      : queries are issued ONE AT A TIME (a single-query call each), timed with
                   perf_counter after a short warm-up; we report mean, p50, p95 in ms.
  * Speedup      : brute-force mean latency / this index's mean latency, same protocol.
  * Memory       : array sizes (nbytes). `vectors_mb` is the stored data, `index_mb` the extra
                   structure, `total_mb` their sum. Not process RSS.
"""

from __future__ import annotations

import time

import numpy as np

from vectorforge import VectorStore
from vectorforge.index import FlatIndex, IVFIndex
from vectorforge.index.base import Index

MB = 1024 * 1024

# name -> (class, names of build-time params, names of search-time params).
# Search-time params are set on the built index, so one build serves a whole sweep.
ALGORITHMS: dict[str, tuple[type[Index], tuple[str, ...], tuple[str, ...]]] = {
    "flat": (FlatIndex, (), ()),
    "ivf": (IVFIndex, ("nlist",), ("nprobe",)),
}


def recall_at_k(exact_rows: np.ndarray, approx_rows: np.ndarray) -> float:
    """Mean over queries of |exact ∩ approx| / K. Padding (-1) never counts as a hit."""
    exact_rows, approx_rows = np.asarray(exact_rows), np.asarray(approx_rows)
    if exact_rows.ndim != 2 or len(exact_rows) != len(approx_rows):
        raise ValueError("exact and approximate results must be 2-D with one row per query")
    k = exact_rows.shape[1]
    hits = sum(len(set(e.tolist()) & set(a[a >= 0].tolist())) for e, a in zip(exact_rows, approx_rows))
    return hits / (len(exact_rows) * k)


def measure_search(index: Index, queries: np.ndarray, k: int, warmup: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Run queries one per search() call. Returns (per-query seconds, result rows (q, k)).

    Results are captured from the timed calls, so every query is searched exactly once.
    """
    for q in queries[: min(warmup, len(queries))]:
        index.search(q, k)
    times = np.empty(len(queries))
    rows = []
    for i, q in enumerate(queries):
        t0 = time.perf_counter()
        r, _ = index.search(q, k)
        times[i] = time.perf_counter() - t0
        rows.append(r[0])
    return times, np.vstack(rows)


def build_store(vectors: np.ndarray) -> VectorStore:
    store = VectorStore(vectors.shape[1], capacity=len(vectors))
    store.add_batch(list(range(len(vectors))), vectors)
    return store


def ground_truth(store: VectorStore, queries: np.ndarray, k: int, metric: str) -> np.ndarray:
    return FlatIndex(metric).build(store).search(queries, k)[0]


def evaluate(index: Index, queries: np.ndarray, truth_rows: np.ndarray, k: int,
             flat_mean_latency_s: float | None = None) -> dict:
    """Search/memory metrics for an already-built index (build time is the caller's).

    Pass flat_mean_latency_s (the baseline's mean) to get speedup; omit it for the
    baseline itself, whose speedup is 1 by definition.
    """
    lat, approx_rows = measure_search(index, queries, k)
    mean = float(lat.mean())
    vectors_mb = index.store.vectors.nbytes / MB
    index_mb = index.memory_bytes() / MB
    return {
        "recall": recall_at_k(truth_rows, approx_rows),
        "latency_ms_mean": mean * 1e3,
        "latency_ms_p50": float(np.percentile(lat, 50)) * 1e3,
        "latency_ms_p95": float(np.percentile(lat, 95)) * 1e3,
        "qps": 1.0 / mean,
        "speedup": (flat_mean_latency_s / mean) if flat_mean_latency_s else 1.0,
        "vectors_mb": vectors_mb,
        "index_mb": index_mb,
        "total_mb": vectors_mb + index_mb,
    }
