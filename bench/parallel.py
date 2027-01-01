"""Day 14: does running queries on several threads raise throughput?

    python -m bench.parallel                       # writes bench/results/parallel_<tag>.json and .csv
    VECLIB_MAXIMUM_THREADS=1 python -m bench.parallel --tag blas1   # same, with the BLAS library kept to one thread

Throughput = queries answered per second for a batch of 1,000 queries (K = 10), median of 3 passes.
For every index it measures, on the same queries:
  serial_batch     one index.search(all queries) call (the library's own batching)
  serial_single    a loop of one-query calls (how a server handling requests one by one would run)
  serial_chunks    the same chunks a threaded run uses (the batch cut into w equal parts), answered one after
                   another on one thread. Smaller chunks are slower for IVF even without threads (its batch path
                   shares work between the queries of a chunk), so THIS, not serial_batch, is what a threaded run
                   must be compared with to see what the threads themselves add.
  threads w / c    parallel_search with w workers and tasks of c queries ("split" = the batch cut into w equal
                   parts, "1" = one query per task)
`rows_match` says whether the threaded answer equals the serial one (it must). Each threads row also carries
`baseline_qps`: serial_chunks for "split", serial_single for "1".
Data: overlapping clusters, D = 128, Euclidean; 100,000 vectors for Flat / IVF / IVF-PQ and 10,000 for HNSW,
whose pure-Python build is too slow for more. Threads can only help where NumPy releases the GIL (matrix
multiplies, sorts); the environment variable above tells BLAS to use one thread, to separate the two layers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

from bench.datasets import make_dataset
from bench.evaluate import build_store
from bench.run import environment
from vectorforge.index import FlatIndex, HNSWIndex, IVFIndex, IVFPQIndex
from vectorforge.parallel import parallel_search

K, DIM, REPEATS = 10, 128, 3
WORKERS = (2, 4, 8)   # one worker is parallel_search's serial shortcut (= serial_batch), so it is not listed
OUT = Path(__file__).parent / "results"


def configs(n_hnsw: int) -> dict:
    return {
        "flat": (lambda: FlatIndex("euclidean"), None),
        "ivf": (lambda: IVFIndex("euclidean", nlist=256, nprobe=8, seed=0), None),
        "ivfpq": (lambda: IVFPQIndex("euclidean", nlist=256, nprobe=8, M=16, rerank=100, seed=0), None),
        "hnsw": (lambda: HNSWIndex("euclidean", M=16, ef_construction=100, ef_search=50, seed=0), n_hnsw),
    }


def qps(fn, n_queries: int) -> float:
    """Queries per second: median over REPEATS timed passes of fn() (which answers all n_queries)."""
    fn()  # warm-up (thread pool start, caches)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return n_queries / statistics.median(times)


def measure(name: str, index, queries: np.ndarray) -> list[dict]:
    nq = len(queries)
    ref_rows, _ = index.search(queries, K)
    base = {"algorithm": name, "n": len(index.store), "queries": nq}
    rows_out = []

    def add(mode: str, workers: int, chunk, rate: float, rows, baseline: float | None = None) -> None:
        rows_out.append({**base, "mode": mode, "workers": workers, "chunk": chunk, "qps": rate,
                         "baseline_qps": baseline, "rows_match": bool(np.array_equal(rows, ref_rows))})
        print(f"  {name:6s} {mode:13s} workers={workers} chunk={str(chunk):5s} {rate:9.0f} qps  match={rows_out[-1]['rows_match']}",
              flush=True)

    add("serial_batch", 1, "all", qps(lambda: index.search(queries, K), nq), index.search(queries, K)[0])

    def one_by_one():
        return np.vstack([index.search(q, K)[0] for q in queries])
    single = qps(one_by_one, nq)
    add("serial_single", 1, 1, single, one_by_one())
    for w in WORKERS:
        size = -(-nq // w)                                           # the chunk size parallel_search picks by default

        def in_chunks():
            return np.vstack([index.search(queries[s:s + size], K)[0] for s in range(0, nq, size)])
        same_chunks = qps(in_chunks, nq)
        add("serial_chunks", 1, size, same_chunks, in_chunks())
        for label, chunk, baseline in (("split", None, same_chunks), ("1", 1, single)):
            rate = qps(lambda: parallel_search(index, queries, K, workers=w, chunk=chunk), nq)
            add("threads", w, label, rate, parallel_search(index, queries, K, workers=w, chunk=chunk)[0], baseline)
    return rows_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--hnsw-n", type=int, default=10_000)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--tag", default="default")
    a = ap.parse_args()
    results = []
    data_cache: dict[int, tuple] = {}
    for name, (factory, n_override) in configs(a.hnsw_n).items():
        n = n_override or a.n
        if n not in data_cache:
            d = make_dataset("overlapping", n, DIM, n_queries=a.queries, seed=0)
            data_cache[n] = (build_store(d.base), d.queries)
        store, queries = data_cache[n]
        t0 = time.perf_counter()
        index = factory().build(store)
        print(f"{name}: built over {n} vectors in {time.perf_counter() - t0:.1f}s", flush=True)
        results += measure(name, index, queries)
    env = environment()
    env["blas_threads_env"] = {k: os.environ.get(k) for k in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    OUT.mkdir(exist_ok=True)
    (OUT / f"parallel_{a.tag}.json").write_text(json.dumps({"environment": env, "rows": results}, indent=1))
    with open(OUT / f"parallel_{a.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"wrote {len(results)} rows to {OUT}/parallel_{a.tag}.json and .csv")


if __name__ == "__main__":
    main()
