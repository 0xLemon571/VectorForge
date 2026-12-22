import csv
import json

import numpy as np
import pytest

from bench.datasets import make_dataset
from bench.evaluate import build_store, ground_truth, measure_search, recall_at_k
from bench.run import main, save_results, sweep


def test_recall_perfect_partial_and_padding():
    exact = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    assert recall_at_k(exact, exact) == 1.0
    half = np.array([[0, 1, 9, 8], [4, 5, 6, 7]])  # query 0: 2/4, query 1: 4/4
    assert recall_at_k(exact, half) == pytest.approx(0.75)
    padded = np.array([[0, -1, -1, -1], [-1, -1, -1, -1]])  # -1 is padding, never a hit
    assert recall_at_k(exact, padded) == pytest.approx(1 / 8)
    order_free = exact[:, ::-1]
    assert recall_at_k(exact, order_free) == 1.0  # recall ignores ordering
    with pytest.raises(ValueError):
        recall_at_k(exact, exact[:1])


@pytest.mark.parametrize("kind", ["clustered", "overlapping", "gaussian"])
def test_dataset_reproducible_and_well_formed(kind):
    a, b = make_dataset(kind, 500, 16, 20, seed=3), make_dataset(kind, 500, 16, 20, seed=3)
    np.testing.assert_array_equal(a.base, b.base)
    np.testing.assert_array_equal(a.queries, b.queries)
    assert a.base.shape == (500, 16) and a.queries.shape == (20, 16)
    assert a.base.dtype == a.queries.dtype == np.float32
    assert not np.array_equal(a.base, make_dataset(kind, 500, 16, 20, seed=4).base)
    # queries are fresh samples, never copies of stored vectors
    assert not any((a.base == q).all(axis=1).any() for q in a.queries)


def test_overlapping_clusters_are_less_separated_than_clustered():
    tight = make_dataset("clustered", 2000, 32, 5, seed=0).base
    merged = make_dataset("overlapping", 2000, 32, 5, seed=0).base
    # total variance per coordinate = spread^2 + 1: about 10 versus about 2
    assert tight.var() > 3 * merged.var()


def test_dataset_validation():
    with pytest.raises(ValueError):
        make_dataset("uniform", 10, 4)
    with pytest.raises(ValueError):
        make_dataset("gaussian", 0, 4)


def test_ground_truth_matches_naive_argsort():
    d = make_dataset("gaussian", 300, 8, 10, seed=1)
    truth = ground_truth(build_store(d.base), d.queries, 5, "euclidean")
    naive = np.argsort(((d.queries[:, None, :] - d.base[None]) ** 2).sum(-1), axis=1)[:, :5]
    np.testing.assert_array_equal(truth, naive)


def test_measure_search_one_result_row_per_query():
    from vectorforge.index import FlatIndex
    d = make_dataset("gaussian", 200, 8, 12, seed=0)
    index = FlatIndex().build(build_store(d.base))
    times, rows = measure_search(index, d.queries, 3)
    assert times.shape == (12,) and (times > 0).all() and rows.shape == (12, 3)


def test_sweep_rows_and_invariants():
    rows = sweep("clustered", 2000, 16, "ivf", "euclidean", 5, {"nlist": [8, 16]}, {"nprobe": [1, 16]},
                 n_queries=30)
    # (nlist=8, nprobe=16) is skipped: probing 16 of 8 lists duplicates nprobe=8's "probe all"
    assert [(r["algo"], r.get("nlist"), r.get("nprobe")) for r in rows] == [
        ("flat", None, None), ("ivf", 8, 1), ("ivf", 16, 1), ("ivf", 16, 16)]
    flat, ivf = rows[0], rows[1:]
    assert flat["recall"] == 1.0 and flat["speedup"] == 1.0
    assert all(0.0 <= r["recall"] <= 1.0 for r in rows)
    # nprobe=16 with nlist=16 probes every list -> must be exact
    full = [r for r in ivf if r["nlist"] == 16 and r["nprobe"] == 16][0]
    assert full["recall"] == 1.0
    # rows sharing one build report the same build time; index memory is positive
    same = [r["build_s"] for r in ivf if r["nlist"] == 16]
    assert len(same) == 2 and same[0] == same[1] and all(r["index_mb"] > 0 for r in ivf)
    assert all(r["latency_rel_range"] >= 0 for r in rows)
    assert flat["index_mb"] == 0 and flat["total_mb"] == flat["vectors_mb"]


def test_repeats_is_validated_and_used():
    from bench.evaluate import evaluate
    from vectorforge.index import FlatIndex
    d = make_dataset("gaussian", 100, 4, 5, seed=0)
    store = build_store(d.base)
    index = FlatIndex().build(store)
    truth = ground_truth(store, d.queries, 3, "euclidean")
    with pytest.raises(ValueError):
        evaluate(index, d.queries, truth, 3, repeats=0)
    one, five = evaluate(index, d.queries, truth, 3, repeats=1), evaluate(index, d.queries, truth, 3, repeats=5)
    assert one["latency_rel_range"] == 0.0 and five["latency_rel_range"] >= 0.0
    assert one["recall"] == five["recall"] == 1.0


def test_sweep_validates_params_and_clamps_k():
    with pytest.raises(ValueError):
        sweep("clustered", 100, 4, "hnsw", "euclidean", 5, {}, {})
    with pytest.raises(ValueError):
        sweep("clustered", 100, 4, "ivf", "euclidean", 5, {}, {"nprobe": [1]})  # missing nlist
    rows = sweep("gaussian", 20, 4, "flat", "euclidean", 50, {}, {}, n_queries=3)
    assert rows[0]["k"] == 20  # k cannot exceed the dataset size


def test_save_results_and_cli(tmp_path):
    rows = [{"a": 1, "x": 2.0}, {"a": 2, "y": 3.0}]
    jp, cp = save_results(rows, tmp_path / "sub" / "r", {"cfg": 1})
    data = json.loads(jp.read_text())
    assert data["rows"] == rows and data["config"] == {"cfg": 1} and "numpy" in data["environment"]
    with open(cp) as f:
        assert next(csv.reader(f)) == ["a", "x", "y"]  # union of keys

    out = tmp_path / "cli"
    assert main(["--sizes", "300", "--dim", "8", "--queries", "10", "--nlist", "4", "--nprobe", "1", "4",
                 "--out", str(out)]) == 0
    assert len(json.loads(out.with_suffix(".json").read_text())["rows"]) == 3
