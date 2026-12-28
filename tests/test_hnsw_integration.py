"""HNSW saved to disk, driven from the CLI, and swept by the benchmark harness."""

import json

import numpy as np
import pytest

from bench.run import main as bench_main
from bench.run import sweep
from vectorforge import VectorStore
from vectorforge.cli import main
from vectorforge.index import HNSWIndex
from vectorforge.persistence import load_index, save_index


def make(n=400, dim=16, n_queries=20, seed=2, ids=None):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)).astype(np.float32)
    q = rng.normal(size=(n_queries, dim)).astype(np.float32)
    store = VectorStore(dim)
    store.add_batch(ids or list(range(n)), x)
    return store, x, q


# ---- persistence ------------------------------------------------------------------------------

@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_roundtrip_gives_the_same_graph_and_answers(tmp_path, metric):
    store, _, q = make()
    h = HNSWIndex(metric, M=6, ef_construction=40, ef_search=30).build(store)
    save_index(h, tmp_path / "h.npz")
    loaded = load_index(tmp_path / "h.npz")
    assert isinstance(loaded, HNSWIndex) and loaded.metric_name == metric
    assert loaded.links == h.links and loaded.levels == h.levels
    assert (loaded.entry, loaded.max_level) == (h.entry, h.max_level)
    rows, dists = h.search(q, 5)
    rows2, dists2 = loaded.search(q, 5)
    assert np.array_equal(rows, rows2) and np.array_equal(dists, dists2)
    assert loaded.memory_bytes() == h.memory_bytes()


def test_all_settings_survive(tmp_path):
    store, _, _ = make(n=120)
    h = HNSWIndex("cosine", M=5, ef_construction=33, ef_search=17, seed=9, heuristic=False, keep_pruned=False).build(store)
    save_index(h, tmp_path / "h.npz")
    got = load_index(tmp_path / "h.npz")
    assert (got.M, got.ef_construction, got.ef_search, got.seed, got.heuristic, got.keep_pruned) == (5, 33, 17, 9, False, False)
    assert got.max_links0 == 10


def test_string_ids_and_a_single_vector(tmp_path):
    store, _, q = make(n=1, dim=4, n_queries=2, ids=["only"])
    save_index(HNSWIndex(M=4).build(store), tmp_path / "one.npz")
    loaded = load_index(tmp_path / "one.npz")
    rows, _ = loaded.search(q, 2)
    assert loaded.store.ids == ["only"] and rows[0].tolist() == [0, -1]


def test_loaded_index_accepts_a_new_ef_search(tmp_path):
    store, _, q = make()
    save_index(HNSWIndex(M=6, ef_construction=40, ef_search=10).build(store), tmp_path / "h.npz")
    loaded = load_index(tmp_path / "h.npz")
    loaded.ef_search = 100
    assert loaded.search(q, 5)[0].shape == (20, 5)


def test_to_arrays_layout():
    store, _, _ = make(n=150)
    h = HNSWIndex(M=5, ef_construction=30).build(store)
    a = h.to_arrays()
    assert len(a["levels"]) == 150
    assert len(a["link_counts"]) == int(a["levels"].sum()) + 150          # one entry per (row, layer)
    assert a["link_counts"].sum() == len(a["link_data"])
    assert all(v.dtype == np.int64 for v in a.values())


def test_inconsistent_arrays_are_rejected():
    store, _, _ = make(n=60)
    a = HNSWIndex(M=4, ef_construction=20).build(store).to_arrays()
    fresh = lambda: HNSWIndex(M=4)
    with pytest.raises(ValueError):
        fresh().restore(store, a["levels"][:-1], a["link_counts"], a["link_data"], 0, 0)       # wrong row count
    with pytest.raises(ValueError):
        fresh().restore(store, a["levels"], a["link_counts"], a["link_data"][:-1], 0, 0)       # counts do not add up
    with pytest.raises(ValueError):
        fresh().restore(store, a["levels"], a["link_counts"][:-1], a["link_data"], 0, 0)       # wrong pair count


def test_no_pickle_in_the_file(tmp_path):
    store, _, _ = make(n=50)
    save_index(HNSWIndex(M=4, ef_construction=20).build(store), tmp_path / "h.npz")
    with np.load(tmp_path / "h.npz", allow_pickle=False) as z:           # would raise if an object array were stored
        assert {"vectors", "levels", "link_counts", "link_data", "meta"} <= set(z.files)
        assert json.loads(str(z["meta"]))["type"] == "HNSWIndex"


# ---- CLI --------------------------------------------------------------------------------------

def test_cli_build_info_search(tmp_path, capsys):
    _, x, _ = make(n=300, dim=8)
    np.save(tmp_path / "v.npy", x)
    idx = str(tmp_path / "h.npz")
    assert main(["build", "--vectors", str(tmp_path / "v.npy"), "--index", "hnsw", "--M", "6",
                 "--ef-construction", "40", "--ef-search", "30", "--out", idx]) == 0
    assert "HNSWIndex" in capsys.readouterr().out
    assert main(["info", "--index", idx]) == 0
    assert "type=HNSWIndex" in capsys.readouterr().out
    assert main(["search", "--index", idx, "--id", "17", "-k", "3", "--ef-search", "60"]) == 0
    assert "id=17" in capsys.readouterr().out.splitlines()[0]          # a stored vector finds itself first
    assert load_index(idx).M == 6


def test_cli_search_override_reaches_the_loaded_index(tmp_path, monkeypatch, capsys):
    import vectorforge.cli as cli
    _, x, _ = make(n=100, dim=8)
    np.save(tmp_path / "v.npy", x)
    idx = str(tmp_path / "h.npz")
    assert main(["build", "--vectors", str(tmp_path / "v.npy"), "--index", "hnsw", "--M", "4",
                 "--ef-construction", "20", "--ef-search", "5", "--out", idx]) == 0
    seen = []
    real = cli.load_index
    monkeypatch.setattr(cli, "load_index", lambda path: seen.append(real(path)) or seen[-1])
    assert main(["search", "--index", idx, "--id", "3", "-k", "2"]) == 0
    assert seen[-1].ef_search == 5                                     # no override: the saved value
    assert main(["search", "--index", idx, "--id", "3", "-k", "2", "--ef-search", "77"]) == 0
    assert seen[-1].ef_search == 77


def test_cli_build_defaults_to_the_documented_hnsw_parameters(tmp_path):
    _, x, _ = make(n=40, dim=8)
    np.save(tmp_path / "v.npy", x)
    assert main(["build", "--vectors", str(tmp_path / "v.npy"), "--index", "hnsw", "--out", str(tmp_path / "h.npz")]) == 0
    h = load_index(tmp_path / "h.npz")
    assert (h.M, h.ef_construction, h.ef_search) == (16, 200, 50)


# ---- benchmark harness ------------------------------------------------------------------------

def test_sweep_rows_for_hnsw():
    rows = sweep("overlapping", 300, 16, "hnsw", "euclidean", 5,
                 {"M": [4, 8], "ef_construction": [20]}, {"ef_search": [5, 30]}, n_queries=20, repeats=1)
    assert rows[0]["algo"] == "flat" and len(rows) == 1 + 2 * 1 * 2
    hnsw = rows[1:]
    assert {(r["M"], r["ef_search"]) for r in hnsw} == {(4, 5), (4, 30), (8, 5), (8, 30)}
    assert all(r["algo"] == "hnsw" and r["ef_construction"] == 20 for r in hnsw)
    assert all(0.0 <= r["recall"] <= 1.0 and r["index_mb"] > 0 and r["build_s"] > 0 for r in hnsw)
    by_ef = {(r["M"], r["ef_search"]): r["recall"] for r in hnsw}
    assert by_ef[(8, 30)] >= by_ef[(8, 5)]                              # more candidates cannot hurt on this data
    assert len({r["build_s"] for r in hnsw if r["M"] == 4}) == 1          # one build serves every ef_search


def test_sweep_checks_the_parameter_names():
    with pytest.raises(ValueError):
        sweep("overlapping", 100, 8, "hnsw", "euclidean", 3, {"nlist": [4]}, {"ef_search": [5]}, n_queries=5, repeats=1)


def test_bench_run_cli_writes_hnsw_results(tmp_path):
    out = tmp_path / "hnsw_try"
    assert bench_main(["--kind", "overlapping", "--sizes", "200", "--dim", "8", "--algo", "hnsw", "--M", "4",
                       "--ef-construction", "20", "--ef-search", "5", "20", "--queries", "10", "--repeats", "1",
                       "--out", str(out)]) == 0
    rows = json.loads(out.with_suffix(".json").read_text())["rows"]
    assert [r["algo"] for r in rows] == ["flat", "hnsw", "hnsw"]
    assert [(r["M"], r["ef_construction"], r["ef_search"]) for r in rows[1:]] == [(4, 20, 5), (4, 20, 20)]   # options reached the index
