"""bench/dynamic.py: the Day 13 measurement script, run on a tiny dataset (the real run takes minutes)."""

import json

import numpy as np

import bench.dynamic as dyn
from bench.datasets import make_dataset
from vectorforge.index import FlatIndex, IVFIndex


def tiny(monkeypatch):
    monkeypatch.setattr(dyn, "N", 600)
    monkeypatch.setattr(dyn, "DIM", 16)
    monkeypatch.setattr(dyn, "REPEATS", 1)
    monkeypatch.setattr(dyn, "SELECTIVITY", (1.0, 0.5, 0.1))
    monkeypatch.setattr(dyn, "CONFIGS", {
        "flat": (lambda: FlatIndex("euclidean"), [{}]),
        "ivf": (lambda: IVFIndex("euclidean", nlist=8, seed=0), [{"nprobe": 1}, {"nprobe": 8}]),
    })
    return make_dataset("overlapping", 600, 16, n_queries=20, seed=0)


def test_filter_and_delete_rows(monkeypatch):
    rows = dyn.run_filter_and_delete(tiny(monkeypatch))
    costs = [r for r in rows if r["experiment"] == "mask_cost"]
    assert [c["setting"] for c in costs] == ["50%", "10%"]
    assert abs(costs[0]["returned"] - 0.5) < 0.1 and abs(costs[1]["returned"] - 0.1) < 0.1   # share of rows kept
    measured = [r for r in rows if r["experiment"] in ("filter", "delete")]
    assert {r["experiment"] for r in measured} == {"filter", "delete"}
    assert len([r for r in measured if r["experiment"] == "filter"]) == 3 * 3     # 3 selectivities x 3 settings
    for r in measured:
        assert 0.0 <= r["recall"] <= 1.0 and 0.0 <= r["returned"] <= 1.0 and r["latency_ms"] > 0
        json.dumps(r)                                                              # results must be serialisable
        if r["algorithm"] == "flat" or r["params"] == '{"nprobe": 8}':             # exact, or probing every list
            assert r["recall"] == 1.0


def test_insert_rows_compare_sync_with_rebuild(monkeypatch):
    data = tiny(monkeypatch)
    rows = dyn.run_insert("same", data.base[:300], data.base[300:], data.queries)
    assert [r["algorithm"] for r in rows] == ["ivf", "ivf"]                        # flat has nothing to sync
    for r in rows:
        assert r["sync_second_half_s"] >= 0 and r["build_all_s"] > 0
        assert r["recall_rebuild"] == 1.0 or r["params"] == '{"nprobe": 1}'
    full = [r for r in rows if r["params"] == '{"nprobe": 8}'][0]
    assert full["recall_sync"] == 1.0                                              # probing all lists is exact


def test_returned_share_counts_padding():
    assert dyn.returned_share(np.array([[1, 2, -1, -1], [3, 4, 5, 6]]), 4) == 6 / 8
