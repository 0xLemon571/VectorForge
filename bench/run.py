"""Sweep runner and CLI.

    python -m bench.run --kind clustered --sizes 1000 10000 --dim 128 \
        --algo ivf --nlist 32 100 --nprobe 1 2 4 8 --out bench/results/ivf_clustered

Each (dataset size) is benchmarked against brute force on the same data. For every combination
of build params one index is built (build time recorded) and every search-param value is
evaluated on it. Writes <out>.json (rows + environment metadata) and <out>.csv.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from bench.datasets import KINDS, make_dataset
from bench.evaluate import ALGORITHMS, build_store, evaluate, ground_truth
from vectorforge.index import FlatIndex


def environment() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "timestamp_utc": datetime.now(timezone.utc).isoformat()}


def _grid(params: dict[str, list]) -> list[dict]:
    keys = list(params)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(params[k] for k in keys))]


def sweep(kind: str, n: int, dim: int, algo: str, metric: str, k: int,
          build_grid: dict[str, list], search_grid: dict[str, list],
          n_queries: int = 200, seed: int = 0, repeats: int = 3) -> list[dict]:
    """Benchmark one algorithm over a parameter grid on one dataset. Returns result rows."""
    if algo not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algo!r}; choose from {sorted(ALGORITHMS)}")
    cls, build_keys, search_keys = ALGORITHMS[algo]
    if set(build_grid) != set(build_keys) or set(search_grid) != set(search_keys):
        raise ValueError(f"{algo} needs build params {build_keys} and search params {search_keys}")

    data = make_dataset(kind, n, dim, n_queries, seed)
    store = build_store(data.base)
    k = min(k, n)
    truth = ground_truth(store, data.queries, k, metric)

    common = {"dataset": kind, "n": n, "dim": dim, "n_queries": n_queries, "k": k,
              "metric": metric, "seed": seed}
    rows = []
    # The brute-force baseline is always a row (plots use it as a reference); its measured
    # mean latency is the denominator of every speedup in this sweep.
    flat = FlatIndex(metric)
    t0 = time.perf_counter()
    flat.build(store)
    flat_build = time.perf_counter() - t0
    flat_row = evaluate(flat, data.queries, truth, k, repeats=repeats)
    flat_mean = flat_row["latency_ms_mean"] / 1e3
    rows.append({**common, "algo": "flat", "build_s": flat_build, **flat_row})
    if algo == "flat":
        return rows

    for build_params in _grid(build_grid):
        index = cls(metric, **build_params)
        t0 = time.perf_counter()
        index.build(store)
        build_s = time.perf_counter() - t0
        for search_params in _grid(search_grid):
            # Probing more lists than exist is the same as probing all of them: skip the
            # duplicate of the nprobe == nlist row.
            if algo in ("ivf", "ivfpq") and search_params["nprobe"] > build_params["nlist"]:
                continue
            for name, value in search_params.items():
                setattr(index, name, value)
            rows.append({**common, "algo": algo, "build_s": build_s, **build_params, **search_params,
                         **evaluate(index, data.queries, truth, k, flat_mean, repeats)})
    return rows


def save_results(rows: list[dict], out: str | Path, config: dict) -> tuple[Path, Path]:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = out.with_suffix(".json"), out.with_suffix(".csv")
    json_path.write_text(json.dumps({"environment": environment(), "config": config, "rows": rows}, indent=1))
    fields = list(dict.fromkeys(key for row in rows for key in row))  # union, first-seen order
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark VectorForge indexes against brute force.")
    p.add_argument("--kind", choices=KINDS, default="clustered")
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000])
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--metric", choices=["euclidean", "cosine", "dot"], default="euclidean")
    p.add_argument("--algo", choices=sorted(ALGORITHMS), default="ivf")
    p.add_argument("--nlist", type=int, nargs="+", default=[32])
    p.add_argument("--nprobe", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--M", type=int, nargs="+", default=[16], help="HNSW: links per node; IVF-PQ: bytes per code (subspaces)")
    p.add_argument("--rerank", type=int, nargs="+", default=[0, 100], help="IVF-PQ: candidates re-scored exactly (0 = none)")
    p.add_argument("--ef-construction", type=int, nargs="+", default=[100], help="HNSW: build candidate-list size")
    p.add_argument("--ef-search", type=int, nargs="+", default=[10, 20, 50, 100, 200], help="HNSW: query candidate-list size")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3, help="timing passes per measurement (median reported)")
    p.add_argument("--out", required=True, help="output path without extension")
    a = p.parse_args(argv)

    build_grid = {"ivf": {"nlist": a.nlist}, "ivfpq": {"nlist": a.nlist, "M": a.M}, "hnsw": {"M": a.M, "ef_construction": a.ef_construction}}.get(a.algo, {})
    search_grid = {"ivf": {"nprobe": a.nprobe}, "ivfpq": {"nprobe": a.nprobe, "rerank": a.rerank}, "hnsw": {"ef_search": a.ef_search}}.get(a.algo, {})
    rows: list[dict] = []
    for n in a.sizes:
        print(f"[{a.kind} n={n} dim={a.dim}] {a.algo} ...", flush=True)
        rows += sweep(a.kind, n, a.dim, a.algo, a.metric, a.k, build_grid, search_grid, a.queries, a.seed, a.repeats)
    json_path, csv_path = save_results(rows, a.out, vars(a))
    print(f"{len(rows)} rows -> {json_path}, {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
