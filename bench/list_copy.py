"""Cost of turning off IVF's list-ordered vector copy (`IVFIndex(list_copy=False)`).

    python -m bench.list_copy

Same data and protocol as bench.optimise (overlapping, D=128, Euclidean, K=10, seed 0, 1,000 queries; single-query
latency uses the first 200). For each size it builds the index with and without the copy and prints build time,
index memory, latency and whether the answers are identical. Printed, not stored.
"""

from __future__ import annotations

import time

import numpy as np

from bench.datasets import make_dataset
from bench.evaluate import build_store, ground_truth, recall_at_k
from bench.optimise import K, N_QUERIES, SINGLE_QUERIES, batch_ms, single_query_ms
from vectorforge.index import IVFIndex

CONFIGS = [(10_000, 128, [4]), (100_000, 512, [4, 16])]


def main() -> None:
    print("N        nlist nprobe copy   build_s  index_MB  vec_MB  single_ms  batch_ms/q  recall  same_rows")
    for n, nlist, nprobes in CONFIGS:
        ds = make_dataset("overlapping", n, 128, n_queries=N_QUERIES, seed=0)
        store = build_store(ds.base)
        exact = ground_truth(store, ds.queries, K, "euclidean")
        vec_mb = store.vectors.nbytes / 2**20
        built, rows = {}, {}
        for copy in (True, False):
            t = time.perf_counter()
            built[copy] = IVFIndex("euclidean", nlist=nlist, list_copy=copy).build(store)
            build_s = time.perf_counter() - t
            for nprobe in nprobes:
                idx = built[copy]
                idx.nprobe = nprobe
                rows[copy, nprobe] = idx.search(ds.queries, K)[0]
                same = "-" if copy else str(np.array_equal(rows[True, nprobe], rows[False, nprobe]))
                print(f"{n:<8d} {nlist:<5d} {nprobe:<6d} {str(copy):<5s} {build_s:7.2f}  {idx.memory_bytes() / 2**20:8.2f}  "
                      f"{vec_mb:6.1f}  {single_query_ms(idx, ds.queries[:SINGLE_QUERIES]):9.3f}  "
                      f"{batch_ms(idx, ds.queries):10.3f}  {recall_at_k(exact, rows[copy, nprobe]):.3f}  {same}")


if __name__ == "__main__":
    main()
