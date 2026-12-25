"""Before/after measurements for the IVF optimisation work (Day 6).

    python -m bench.optimise --label before     # run with the old code, writes optimise_before.*
    python -m bench.optimise --label after      # run with the new code
    python -m bench.optimise --compare          # table: before vs after + whether answers changed

What is measured (synthetic `overlapping` data, D=128, euclidean, K=10, seed 0):
  build_s          IVFIndex.build wall time (k-means dominates)
  single_ms        mean ms per query, one query per search() call (the Day 2 protocol), median of passes
  batch_ms         mean ms per query when all queries go through ONE search() call (throughput view)
  recall           recall@10 against exact search; `same_rows` in --compare says whether the answers match

The result rows are stored next to the timings (optimise_<label>.npz) so --compare can show that an
optimisation changed speed but not answers.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from bench.datasets import make_dataset
from bench.evaluate import build_store, ground_truth, recall_at_k
from vectorforge.index import FlatIndex, IVFIndex

OUT = Path("bench/results")
# (n, nlist, [nprobe, ...]); one build serves every nprobe of a row.
CONFIGS = [(1_000, 16, [2]), (10_000, 128, [4]), (100_000, 512, [4, 16])]
K, DIM, N_QUERIES, SINGLE_QUERIES, PASSES = 10, 128, 1000, 200, 5


def _median_pass_mean(fn, passes: int) -> float:
    return float(np.median([fn() for _ in range(passes)]))


def single_query_ms(index, queries: np.ndarray) -> float:
    for q in queries[:5]:
        index.search(q, K)

    def one_pass() -> float:
        t0 = time.perf_counter()
        for q in queries:
            index.search(q, K)
        return (time.perf_counter() - t0) / len(queries)

    return _median_pass_mean(one_pass, PASSES) * 1e3


def batch_ms(index, queries: np.ndarray, passes: int = 3) -> float:
    index.search(queries[:10], K)

    def one_pass() -> float:
        t0 = time.perf_counter()
        index.search(queries, K)
        return (time.perf_counter() - t0) / len(queries)

    return _median_pass_mean(one_pass, passes) * 1e3


def run(label: str) -> None:
    rows, arrays = [], {}
    flat_cache = {}
    for n, nlist, nprobes in CONFIGS:
        data = make_dataset("overlapping", n, DIM, N_QUERIES, seed=0)
        store = build_store(data.base)
        truth = ground_truth(store, data.queries, K, "euclidean")
        flat = FlatIndex("euclidean").build(store)
        flat_cache[n] = {"flat_single_ms": single_query_ms(flat, data.queries[:SINGLE_QUERIES]),
                         "flat_batch_ms": batch_ms(flat, data.queries)}
        builds = []
        for _ in range(3 if n <= 10_000 else 1):
            t0 = time.perf_counter()
            index = IVFIndex("euclidean", nlist=nlist).build(store)
            builds.append(time.perf_counter() - t0)
        for p in nprobes:
            index.nprobe = p
            res_rows, res_d = index.search(data.queries, K)
            row = {"n": n, "nlist": nlist, "nprobe": p, "build_s": float(np.median(builds)),
                   "single_ms": single_query_ms(index, data.queries[:SINGLE_QUERIES]),
                   "batch_ms": batch_ms(index, data.queries),
                   "recall": recall_at_k(truth, res_rows), **flat_cache[n]}
            rows.append(row)
            arrays[f"rows_{n}_{p}"], arrays[f"dist_{n}_{p}"] = res_rows, res_d
            print(f"  N={n:>7,} nlist={nlist} nprobe={p:>2}: build {row['build_s']:.2f}s  single {row['single_ms']:.3f}ms  "
                  f"batch {row['batch_ms']:.3f}ms  recall {row['recall']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"label": label, "python": platform.python_version(), "numpy": np.__version__,
            "machine": platform.machine(), "k": K, "dim": DIM, "queries": N_QUERIES,
            "single_queries": SINGLE_QUERIES, "passes": PASSES}
    (OUT / f"optimise_{label}.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    np.savez_compressed(OUT / f"optimise_{label}.npz", **arrays)


def compare() -> str:
    b = json.loads((OUT / "optimise_before.json").read_text())["rows"]
    a = json.loads((OUT / "optimise_after.json").read_text())["rows"]
    zb, za = np.load(OUT / "optimise_before.npz"), np.load(OUT / "optimise_after.npz")
    lines = ["| N | nlist | nprobe | build before -> after | single-query ms | batch ms/query | recall before -> after | same result rows |",
             "|---|---|---|---|---|---|---|---|"]
    for x, y in zip(b, a):
        key = f"{x['n']}_{x['nprobe']}"
        same = float(np.mean(zb["rows_" + key] == za["rows_" + key]))
        lines.append(
            f"| {x['n']:,} | {x['nlist']} | {x['nprobe']} | {x['build_s']:.2f}s -> {y['build_s']:.2f}s ({x['build_s'] / y['build_s']:.1f}x) | "
            f"{x['single_ms']:.3f} -> {y['single_ms']:.3f} ({x['single_ms'] / y['single_ms']:.2f}x) | "
            f"{x['batch_ms']:.3f} -> {y['batch_ms']:.3f} ({x['batch_ms'] / y['batch_ms']:.2f}x) | "
            f"{x['recall']:.3f} -> {y['recall']:.3f} | {same:.1%} of entries |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", choices=["before", "after"])
    p.add_argument("--compare", action="store_true")
    a = p.parse_args()
    if a.compare:
        text = compare()
        print(text)
        (OUT / "optimise_summary.md").write_text(text + "\n")
    elif a.label:
        run(a.label)
    else:
        p.error("give --label or --compare")


if __name__ == "__main__":
    main()
