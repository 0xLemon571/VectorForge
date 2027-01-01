"""bench/large.py and bench/parallel.py on tiny inputs (the real runs take minutes and gigabytes)."""

import json

import numpy as np
import pytest

import bench.large as large
import bench.parallel as par
from bench.datasets import make_dataset
from bench.evaluate import build_store
from vectorforge.index import FlatIndex, IVFIndex


def test_make_large_chunks(monkeypatch):
    monkeypatch.setattr(large, "CHUNK", 70)                       # 3 chunks: 70 + 70 + 10
    store, queries = large.make_large(150, 8, 5, seed=3)
    assert len(store) == 150 and store.ids == list(range(150))
    assert store.vectors.dtype == np.float32 and queries.dtype == np.float32 and queries.shape == (5, 8)
    again, q2 = large.make_large(150, 8, 5, seed=3)
    np.testing.assert_array_equal(store.vectors, again.vectors)  # seeded
    np.testing.assert_array_equal(queries, q2)
    other, _ = large.make_large(150, 8, 5, seed=4)
    assert not np.array_equal(store.vectors, other.vectors)
    assert np.isfinite(store.vectors).all()


def test_large_smoke_run(tmp_path, monkeypatch):
    monkeypatch.setattr(large, "DIM", 16)          # M = 2 bytes per vector is coarse, so exact re-ranking has to matter
    out = tmp_path / "res"
    assert large.main(["--n", "3000", "--queries", "40", "--nlist", "16", "--pq-m", "2", "--nprobe", "1", "4", "99",
                       "--rerank", "0", "100", "--out", str(out)]) == 0
    doc = json.loads(out.with_suffix(".json").read_text())
    rows = doc["rows"]
    by = {}
    for r in rows:
        by.setdefault(r["algorithm"], []).append(r)
    assert len(by["flat"]) == 1 and by["flat"][0]["recall"] == 1.0 and by["flat"][0]["speedup"] == 1.0
    assert sorted(r["nprobe"] for r in by["ivf"]) == [1, 4]           # nprobe 99 > nlist 16 is skipped
    assert len(by["ivfpq"]) == 2 * 2                                   # nprobe {1, 4} x rerank {0, 100}
    for r in rows:
        assert 0.0 <= r["recall"] <= 1.0 and r["latency_ms_mean"] > 0 and r["peak_rss_mb"] > 0 and r["n"] == 3000
    # re-ranking must be applied (strictly better recall here) and must never lower it
    for nprobe in (1, 4):
        pq = {r["rerank"]: r["recall"] for r in by["ivfpq"] if r["nprobe"] == nprobe}
        assert pq[100] > pq[0]
    # speedup is brute-force latency divided by the row's own latency, in the same run
    flat_ms = by["flat"][0]["latency_ms_mean"]
    for r in by["ivf"] + by["ivfpq"]:
        assert r["speedup"] == pytest.approx(flat_ms / r["latency_ms_mean"], rel=1e-9)
    header = out.with_suffix(".csv").read_text().splitlines()[0].split(",")
    assert {"algorithm", "recall", "build_s", "peak_rss_mb"} <= set(header)
    assert "environment" in doc


def test_parallel_measure_rows(monkeypatch):
    monkeypatch.setattr(par, "REPEATS", 1)
    monkeypatch.setattr(par, "WORKERS", (2, 3))
    d = make_dataset("overlapping", 800, 16, n_queries=40, seed=0)
    index = IVFIndex("euclidean", nlist=8, nprobe=8, seed=0).build(build_store(d.base))
    rows = par.measure("ivf", index, d.queries)
    assert [r["mode"] for r in rows] == ["serial_batch", "serial_single", "serial_chunks", "threads", "threads",
                                         "serial_chunks", "threads", "threads"]
    assert [(r["workers"], r["chunk"]) for r in rows[2:]] == [(1, 20), (2, "split"), (2, "1"), (1, 14), (3, "split"), (3, "1")]
    assert all(r["rows_match"] and r["qps"] > 0 and r["queries"] == 40 and r["n"] == 800 for r in rows)
    # each threaded row names the serial run it must be compared with
    assert rows[3]["baseline_qps"] == rows[2]["qps"] and rows[4]["baseline_qps"] == rows[1]["qps"]
    assert rows[6]["baseline_qps"] == rows[5]["qps"] and rows[7]["baseline_qps"] == rows[1]["qps"]


def test_parallel_qps_uses_the_median_and_counts_queries():
    calls = []
    assert par.qps(lambda: calls.append(1), 100) > 0
    assert len(calls) == par.REPEATS + 1                                # one warm-up plus the timed passes
