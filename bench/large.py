"""Day 14: large-scale benchmark (1,000,000 vectors) for the indexes whose build time allows it.

    python -m bench.large                       # N = 1,000,000, D = 128; writes bench/results/large_<N>.json and .csv
    python -m bench.large --n 20000 --nlist 64 --out /tmp/x     # small smoke run

Indexes: brute force (ground truth and baseline), IVF-Flat and IVF-PQ. HNSW is not run: its pure-Python build
took 152-468 s at 100,000 vectors (DESIGN.md section 12), so 1,000,000 would take hours.

Data: 100 Gaussian cluster centres (spread 1, unit-variance noise), the `overlapping` recipe of bench/datasets.py, but
generated in chunks straight into float32 so the process never holds a multi-gigabyte float64 array (the machine has 8 GB).
It is therefore NOT the same random stream as `make_dataset("overlapping", ...)`, and the numbers are not directly
comparable with the N <= 100,000 sweeps beyond the trend. Queries are fresh draws from the same distribution.

Protocol as in bench/evaluate.py (one query per call, median of 3 passes, exact truth, speedup against brute force in
the same run). Extra columns: build_s, and peak_rss_mb = the process's peak resident memory so far (`ru_maxrss`), which
includes the data, every index built so far and temporary arrays, and only ever grows.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from bench.evaluate import evaluate, ground_truth
from bench.run import environment
from vectorforge import VectorStore
from vectorforge.index import FlatIndex, IVFIndex, IVFPQIndex

K, DIM, CHUNK = 10, 128, 100_000
OUT = Path(__file__).parent / "results"


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024   # bytes on macOS, KiB on Linux


def make_large(n: int, dim: int, n_queries: int, seed: int = 0, n_clusters: int = 100, spread: float = 1.0):
    """(store, queries): clustered float32 data built chunk by chunk."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(scale=spread, size=(n_clusters, dim)).astype(np.float32)
    store = VectorStore(dim, capacity=n)
    for start in range(0, n, CHUNK):
        m = min(CHUNK, n - start)
        chunk = centres[rng.integers(n_clusters, size=m)] + rng.standard_normal((m, dim), dtype=np.float32)
        store.add_batch(range(start, start + m), chunk)
    queries = centres[rng.integers(n_clusters, size=n_queries)] + rng.standard_normal((n_queries, dim), dtype=np.float32)
    return store, queries.astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--pq-m", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--nprobe", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--rerank", type=int, nargs="+", default=[0, 100, 500, 2000])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else OUT / f"large_{a.n}"

    t0 = time.perf_counter()
    store, queries = make_large(a.n, DIM, a.queries)
    print(f"data: {a.n} x {DIM} float32 ({store.vectors.nbytes / 2**20:.0f} MB) in {time.perf_counter() - t0:.1f}s, "
          f"peak RSS {peak_rss_mb():.0f} MB", flush=True)
    rows: list[dict] = []

    def record(algo: str, params: dict, build_s: float, stats: dict) -> None:
        rows.append({"algorithm": algo, "n": a.n, "dim": DIM, "k": K, **params, "build_s": build_s,
                     "peak_rss_mb": peak_rss_mb(), **stats})
        print(f"  {algo:6s} {json.dumps(params):42s} recall={stats['recall']:.3f} {stats['latency_ms_mean']:8.3f} ms "
              f"speedup={stats['speedup']:6.2f}x index={stats['index_mb']:8.1f} MB build={build_s:6.1f}s rss={rows[-1]['peak_rss_mb']:.0f} MB",
              flush=True)

    t0 = time.perf_counter()
    truth = ground_truth(store, queries, K, "euclidean")
    print(f"ground truth in {time.perf_counter() - t0:.1f}s", flush=True)
    flat = FlatIndex("euclidean").build(store)
    flat_stats = evaluate(flat, queries, truth, K)
    record("flat", {}, 0.0, flat_stats)
    base = flat_stats["latency_ms_mean"] / 1e3

    t0 = time.perf_counter()
    ivf = IVFIndex("euclidean", nlist=a.nlist, seed=0).build(store)
    build = time.perf_counter() - t0
    for nprobe in a.nprobe:
        if nprobe <= a.nlist:
            ivf.nprobe = nprobe
            record("ivf", {"nlist": a.nlist, "nprobe": nprobe}, build, evaluate(ivf, queries, truth, K, base))
    del ivf
    gc.collect()

    for m in a.pq_m:
        t0 = time.perf_counter()
        pq = IVFPQIndex("euclidean", nlist=a.nlist, M=m, seed=0).build(store)
        build = time.perf_counter() - t0
        for nprobe in a.nprobe:
            for rerank in a.rerank:
                if nprobe <= a.nlist:
                    pq.nprobe, pq.rerank = nprobe, rerank
                    record("ivfpq", {"nlist": a.nlist, "M": m, "nprobe": nprobe, "rerank": rerank}, build,
                           evaluate(pq, queries, truth, K, base))
        del pq
        gc.collect()

    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"environment": environment(), "rows": rows}, indent=1))
    fields = sorted({k for r in rows for k in r})
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}.json and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
