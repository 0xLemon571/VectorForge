"""Day 13 measurements: filtered search, deletion and incremental insert.

    python -m bench.dynamic            # writes bench/results/dynamic.json and .csv

Setup: overlapping clusters, D=128, Euclidean, K=10, 200 queries, N=10,000 (HNSW is pure Python, so
this stays small). Every index is built once with fixed parameters; recall is measured against exact
brute force over the SAME permitted rows. Latency follows bench/evaluate.py: one query per call, median
of repeated passes.

  filter  : random metadata `bucket` uniform in 0..99, so a filter on k buckets keeps k% of the rows and
            has no relation to where the vectors lie ("random" filter: the easy case for an ANN index;
            a filter correlated with the query's region is not measured here). Selectivity 100% (no
            filter), 50%, 10%, 1%. `returned` is the share of the K result slots that were filled.
  delete  : 20% of the ids deleted at random; recall against exact search over the live rows.
  insert  : (same) build on the first half, sync() the second half, versus building on all rows;
            (shifted) the first half is drawn from one set of cluster centres and the second half
            from another, queries come from the second set; sync() versus a fresh build.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from bench.datasets import make_dataset
from bench.evaluate import recall_at_k
from vectorforge import VectorStore
from vectorforge.index import FlatIndex, HNSWIndex, IVFIndex, IVFPQIndex

K, DIM, N, N_QUERIES, REPEATS, METRIC = 10, 128, 10_000, 200, 3, "euclidean"
SELECTIVITY = (1.0, 0.5, 0.1, 0.01)
OUT = Path(__file__).parent / "results"

# name -> (factory, search-time settings applied before measuring). One build per algorithm.
CONFIGS = {
    "flat": (lambda: FlatIndex(METRIC), [{}]),
    "ivf": (lambda: IVFIndex(METRIC, nlist=100, seed=0), [{"nprobe": 2}, {"nprobe": 8}, {"nprobe": 32}]),
    "ivfpq": (lambda: IVFPQIndex(METRIC, nlist=100, M=16, seed=0), [{"nprobe": 2, "rerank": 100}, {"nprobe": 8, "rerank": 100}, {"nprobe": 32, "rerank": 100}]),
    "hnsw": (lambda: HNSWIndex(METRIC, M=16, ef_construction=100, seed=0), [{"ef_search": 10}, {"ef_search": 50}, {"ef_search": 200}]),
}


def make_store(vectors: np.ndarray, buckets: np.ndarray) -> VectorStore:
    store = VectorStore(vectors.shape[1], capacity=len(vectors))
    store.add_batch(list(range(len(vectors))), vectors, [{"bucket": int(b)} for b in buckets])
    return store


def timed_search(index, queries, k, mask=None):
    """(rows (q, k') padded to k, mean latency ms as the median of REPEATS passes), one query per call."""
    for q in queries[:5]:
        index.search(q, k, mask)
    means, rows = [], None
    for _ in range(REPEATS):
        out, t = [], np.empty(len(queries))
        for i, q in enumerate(queries):
            t0 = time.perf_counter()
            r, _ = index.search(q, k, mask)
            t[i] = time.perf_counter() - t0
            out.append(r[0])
        means.append(t.mean())
        rows = out
    width = max(len(r) for r in rows)
    padded = np.full((len(rows), width), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        padded[i, : len(r)] = r
    return padded, float(np.median(means)) * 1e3


def apply(index, setting):
    for key, value in setting.items():
        setattr(index, key, value)


def returned_share(rows, k):
    return float((rows >= 0).sum()) / (len(rows) * k)


def run_filter_and_delete(data) -> list[dict]:
    rng = np.random.default_rng(1)
    buckets = rng.integers(0, 100, size=N)
    store = make_store(data.base, buckets)
    flat = FlatIndex(METRIC).build(store)
    rows_out = []
    built = {}
    for name, (factory, settings) in CONFIGS.items():
        t0 = time.perf_counter()
        built[name] = factory().build(store)
        print(f"  built {name} in {time.perf_counter() - t0:.1f}s", flush=True)

    def measure(experiment, label, mask):
        truth = flat.search(data.queries, K, mask)[0]
        for name, (_, settings) in CONFIGS.items():
            for setting in settings:
                index = built[name]
                apply(index, setting)
                rows, ms = timed_search(index, data.queries, K, mask)
                rows_out.append({"experiment": experiment, "setting": label, "algorithm": name,
                                 "params": json.dumps(setting), "recall": recall_at_k(truth, rows),
                                 "returned": returned_share(rows, K), "latency_ms": ms})
                print(f"  {experiment:7s} {label:>8s} {name:6s} {json.dumps(setting):32s} recall={rows_out[-1]['recall']:.3f} "
                      f"returned={rows_out[-1]['returned']:.2f} {ms:.3f} ms", flush=True)

    for s in SELECTIVITY:
        if s == 1.0:
            measure("filter", "100%", None)
            continue
        want = list(range(int(round(100 * s))))
        t0 = time.perf_counter()
        mask = store.mask({"bucket": want})
        mask_ms = (time.perf_counter() - t0) * 1e3
        print(f"  mask for {s:.0%}: {mask_ms:.1f} ms, keeps {mask.mean():.3f}", flush=True)
        rows_out.append({"experiment": "mask_cost", "setting": f"{s:.0%}", "algorithm": "store", "params": "{}",
                         "recall": None, "returned": float(mask.mean()), "latency_ms": mask_ms})
        measure("filter", f"{s:.0%}", mask)

    dead = rng.choice(N, size=N // 5, replace=False)
    store.delete_batch([int(i) for i in dead])
    measure("delete", "20% dead", None)
    return rows_out


def run_insert(label, first, second, queries) -> list[dict]:
    """Build on `first`, sync `second`, compare with one build on both."""
    out = []
    allv = np.vstack([first, second])
    truth_store = make_store(allv, np.zeros(len(allv), dtype=int))
    truth = FlatIndex(METRIC).build(truth_store).search(queries, K)[0]
    for name, (factory, settings) in CONFIGS.items():
        if name == "flat":
            continue
        store = make_store(first, np.zeros(len(first), dtype=int))
        index = factory()
        t0 = time.perf_counter()
        index.build(store)
        t_first = time.perf_counter() - t0
        store.add_batch(list(range(len(first), len(allv))), second)
        t0 = time.perf_counter()
        index.sync()
        t_sync = time.perf_counter() - t0
        fresh = factory()
        t0 = time.perf_counter()
        fresh.build(truth_store)
        t_full = time.perf_counter() - t0
        for setting in settings[:2]:          # the two lowest-effort settings: where a difference can still show
            apply(index, setting)
            apply(fresh, setting)
            r_sync, ms_sync = timed_search(index, queries, K)
            r_full, ms_full = timed_search(fresh, queries, K)
            row = {"experiment": "insert", "setting": label, "algorithm": name, "params": json.dumps(setting),
                   "recall_sync": recall_at_k(truth, r_sync), "recall_rebuild": recall_at_k(truth, r_full),
                   "build_first_half_s": t_first, "sync_second_half_s": t_sync, "build_all_s": t_full,
                   "latency_ms_sync": ms_sync, "latency_ms_rebuild": ms_full}
            out.append(row)
            print(f"  insert {label:8s} {name:6s} {json.dumps(setting):32s} recall sync={row['recall_sync']:.3f} "
                  f"rebuild={row['recall_rebuild']:.3f} | build half {t_first:.1f}s + sync {t_sync:.1f}s vs build all "
                  f"{t_full:.1f}s | {ms_sync:.3f} vs {ms_full:.3f} ms", flush=True)
    return out


def main() -> None:
    data = make_dataset("overlapping", N, DIM, n_queries=N_QUERIES, seed=0)
    print(f"dataset overlapping N={N} D={DIM}", flush=True)
    results = run_filter_and_delete(data)

    half = N // 2
    same = make_dataset("overlapping", N, DIM, n_queries=N_QUERIES, seed=0)
    results += run_insert("same", same.base[:half], same.base[half:], same.queries)
    old = make_dataset("overlapping", half, DIM, n_queries=N_QUERIES, seed=0)
    new = make_dataset("overlapping", half, DIM, n_queries=N_QUERIES, seed=1)   # different cluster centres
    results += run_insert("shifted", old.base, new.base, new.queries)

    OUT.mkdir(exist_ok=True)
    (OUT / "dynamic.json").write_text(json.dumps(results, indent=1))
    fields = sorted({k for r in results for k in r})
    with open(OUT / "dynamic.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)
    print(f"wrote {len(results)} rows to {OUT}/dynamic.json and .csv")


if __name__ == "__main__":
    main()
