"""IVF-PQ index: search, persistence, CLI and benchmark integration (Day 12)."""

import json

import numpy as np
import pytest

from bench.evaluate import build_store, recall_at_k
from bench.run import main as bench_main
from bench.run import sweep
from vectorforge import VectorStore
from vectorforge.cli import main
from vectorforge.index import FlatIndex, IVFPQIndex
from vectorforge.metrics import METRICS
from vectorforge.persistence import load_index, save_index


def dataset(n=1200, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, (10, dim))
    x = (centres[rng.integers(10, size=n)] + rng.normal(0, 1, (n, dim))).astype(np.float32)
    q = (centres[rng.integers(10, size=30)] + rng.normal(0, 1, (30, dim))).astype(np.float32)
    return build_store(x), x, q


def small(metric="euclidean", **kw):
    params = dict(nlist=8, nprobe=3, M=4, nbits=5, seed=1)
    params.update(kw)
    return IVFPQIndex(metric, **params)


@pytest.fixture(scope="module")
def built():
    store, x, q = dataset()
    return store, x, q, small().build(store)


# ----- validation ----------------------------------------------------------------------------------
def test_validation():
    with pytest.raises(ValueError):
        IVFPQIndex(nlist=0)
    with pytest.raises(ValueError):
        IVFPQIndex(nprobe=0)
    with pytest.raises(ValueError, match="rerank"):
        IVFPQIndex(rerank=-1)
    store, _, _ = dataset(dim=16)
    with pytest.raises(ValueError, match="divide"):
        IVFPQIndex(M=5).build(store)
    with pytest.raises(ValueError, match="empty"):
        IVFPQIndex(M=4).build(VectorStore(16))
    with pytest.raises(RuntimeError, match="not built"):
        small().search(np.zeros((1, 16), np.float32), 3)
    with pytest.raises(ValueError, match="k must"):
        small().build(store).search(np.zeros((1, 16), np.float32), 0)


# ----- structure -----------------------------------------------------------------------------------
def test_every_row_is_in_exactly_one_list_and_codes_follow_the_order(built):
    store, x, _, ix = built
    assert sorted(ix.order.tolist()) == list(range(len(x)))
    assert ix.offsets[0] == 0 and ix.offsets[-1] == len(x) and ix.list_sizes().sum() == len(x)
    assert ix.codes.shape == (len(x), 4) and ix.codes.dtype == np.uint8
    # code at list position i must be the code of row order[i]'s residual w.r.t. its own list centroid
    list_of_pos = np.repeat(np.arange(len(ix.centroids)), ix.list_sizes())
    residual = x[ix.order] - ix.centroids[list_of_pos]
    assert np.array_equal(ix.codes, ix.pq.encode(residual))


def test_memory_counts_codes_not_vectors(built):
    store, x, _, ix = built
    expected = sum(a.nbytes for a in (ix.centroids, ix.order, ix.offsets, ix.codes, ix.pq.codebooks))
    assert ix.memory_bytes() == expected
    assert ix.codes.nbytes == len(x) * 4
    assert ix.memory_bytes() < x.nbytes / 3            # far below the raw vectors even with the overheads


# ----- search semantics ----------------------------------------------------------------------------
@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_probing_everything_and_reranking_everything_is_exact(metric):
    store, x, q = dataset()
    ix = small(metric, nlist=8, nprobe=8, rerank=len(x)).build(store)
    rows, dist = ix.search(q, 10)
    exact_rows, exact_dist = FlatIndex(metric).build(store).search(q, 10)
    assert np.array_equal(rows, exact_rows)
    assert np.allclose(dist, exact_dist, atol=1e-4)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_approximate_distance_matches_the_reconstruction(metric):
    # Without re-ranking, the reported distance is the metric between the query and c + decode(code).
    store, x, q = dataset()
    ix = small(metric, nprobe=8).build(store)
    rows, dist = ix.search(q[:5], 5)
    list_of_row = np.empty(len(x), dtype=np.int64)
    list_of_row[ix.order] = np.repeat(np.arange(len(ix.centroids)), ix.list_sizes())
    pos_of_row = np.empty(len(x), dtype=np.int64)
    pos_of_row[ix.order] = np.arange(len(x))
    for qi in range(5):
        for r, d in zip(rows[qi], dist[qi]):
            recon = ix.centroids[list_of_row[r]] + ix.pq.decode(ix.codes[pos_of_row[r]][None, :])[0]
            if metric == "euclidean":
                want = np.linalg.norm(q[qi] - recon)
            elif metric == "dot":
                want = -float(q[qi] @ recon)
            else:
                qn = q[qi] / np.linalg.norm(q[qi])
                want = float(((qn - recon) ** 2).sum() / 2)
            assert d == pytest.approx(want, rel=1e-3, abs=1e-3)


def test_rerank_returns_true_metric_distances_of_a_subset_of_candidates(built):
    store, x, q, _ = built
    ix = small(nprobe=8, rerank=50).build(store)
    rows, dist = ix.search(q, 5)
    assert np.allclose(dist, METRICS["euclidean"](q[:, None, :][:, 0], x)[np.arange(30)[:, None], rows], atol=1e-4)
    assert (np.diff(dist, axis=1) >= 0).all()


def test_rerank_not_larger_than_k_changes_nothing():
    store, x, q = dataset()
    a = small(nprobe=4, rerank=0).build(store)
    b = small(nprobe=4, rerank=5).build(store)
    assert np.array_equal(a.search(q, 5)[0], b.search(q, 5)[0])


def test_reranking_and_more_probing_raise_recall():
    # Structureless data: neighbours spread over many lists, so probing matters; and 4 bytes per vector
    # quantize coarsely, so re-ranking matters. Each knob is checked with the other held fixed.
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1500, 16)).astype(np.float32)
    q = rng.normal(size=(40, 16)).astype(np.float32)
    store = build_store(x)
    truth = FlatIndex("euclidean").build(store).search(q, 10)[0]
    ix = IVFPQIndex(nlist=16, nprobe=1, M=4, nbits=5, seed=1).build(store)
    r = {}
    for nprobe, rerank in [(1, 0), (8, 0), (1, 200), (8, 200)]:
        ix.nprobe, ix.rerank = nprobe, rerank
        r[nprobe, rerank] = recall_at_k(truth, ix.search(q, 10)[0])
    assert r[8, 200] > r[1, 200] + 0.1      # probing more lists, re-ranking fixed
    assert r[8, 200] > r[8, 0] + 0.1        # re-ranking, probing fixed


def test_padding_when_probed_lists_are_too_small():
    store, x, q = dataset(n=300)
    ix = IVFPQIndex(nlist=100, nprobe=1, M=4, nbits=4, seed=1).build(store)   # about 3 vectors per list
    rows, dist = ix.search(q[:5], 50)
    assert (rows == -1).any() and np.isinf(dist[rows == -1]).all()
    assert (rows[rows >= 0] < 300).all()


def test_batch_equals_one_query_at_a_time(built):
    _, _, q, ix = built
    rows, dist = ix.search(q, 7)
    for i in range(len(q)):
        r1, d1 = ix.search(q[i], 7)
        assert np.array_equal(rows[i], r1[0]) and np.allclose(dist[i], d1[0])


def test_nprobe_above_nlist_is_clamped(built):
    store, _, q, _ = built
    ix = small(nprobe=500).build(store)
    assert ix.search(q[:2], 3)[0].shape == (2, 3)


# ----- persistence ---------------------------------------------------------------------------------
@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_round_trip_gives_identical_results(tmp_path, metric):
    store, x, q = dataset()
    ix = small(metric, nprobe=4, rerank=20).build(store)
    save_index(ix, tmp_path / "i.npz")
    back = load_index(tmp_path / "i.npz")
    assert isinstance(back, IVFPQIndex)
    for name in ("nlist", "nprobe", "M", "nbits", "rerank", "seed"):
        assert getattr(back, name) == getattr(ix, name)
    assert back.memory_bytes() == ix.memory_bytes()
    r1, d1 = ix.search(q, 6)
    r2, d2 = back.search(q, 6)
    assert np.array_equal(r1, r2) and np.array_equal(d1, d2)


def test_saved_file_has_no_pickled_objects(tmp_path, built):
    store, _, _, ix = built
    save_index(ix, tmp_path / "i.npz")
    with np.load(tmp_path / "i.npz", allow_pickle=False) as z:
        assert {"centroids", "order", "offsets", "codes", "codebooks", "vectors"} <= set(z.files)
        assert z["codes"].dtype == np.uint8


def test_restore_rejects_inconsistent_arrays(built):
    store, _, _, ix = built
    a = ix.to_arrays()

    def attempt(**changes):
        arrays = {**a, **changes}
        return IVFPQIndex("euclidean", nlist=8, M=4, nbits=5).restore(
            store, arrays["centroids"], arrays["order"], arrays["offsets"], arrays["codes"], arrays["codebooks"])

    attempt()  # the unchanged arrays are accepted
    with pytest.raises(ValueError, match="do not match"):
        attempt(codes=a["codes"][:-1])
    with pytest.raises(ValueError, match="do not match"):
        attempt(order=a["order"][:-1])
    with pytest.raises(ValueError, match="offsets"):
        attempt(offsets=a["offsets"] + 1)
    with pytest.raises(ValueError, match="permutation"):
        attempt(order=np.zeros_like(a["order"]))
    with pytest.raises(ValueError, match="codebooks"):
        attempt(codebooks=a["codebooks"][:, :8])


# ----- CLI -----------------------------------------------------------------------------------------
def test_cli_build_info_search(tmp_path, capsys):
    _, x, _ = dataset(n=600)
    np.save(tmp_path / "v.npy", x)
    idx = str(tmp_path / "p.npz")
    assert main(["build", "--vectors", str(tmp_path / "v.npy"), "--index", "ivfpq", "--nlist", "6", "--pq-m", "4",
                 "--nbits", "5", "--rerank", "30", "--nprobe", "6", "--out", idx]) == 0
    assert "IVFPQIndex" in capsys.readouterr().out
    assert main(["info", "--index", idx]) == 0
    assert "type=IVFPQIndex" in capsys.readouterr().out
    assert main(["search", "--index", idx, "--id", "11", "-k", "3"]) == 0
    assert "id=11" in capsys.readouterr().out.splitlines()[0]
    back = load_index(idx)
    assert (back.nlist, back.M, back.nbits, back.rerank) == (6, 4, 5, 30)


def test_cli_search_overrides_reach_the_loaded_index(tmp_path, monkeypatch, capsys):
    import vectorforge.cli as cli
    _, x, _ = dataset(n=600)
    np.save(tmp_path / "v.npy", x)
    idx = str(tmp_path / "p.npz")
    assert main(["build", "--vectors", str(tmp_path / "v.npy"), "--index", "ivfpq", "--nlist", "6", "--pq-m", "4",
                 "--nbits", "5", "--rerank", "10", "--nprobe", "2", "--out", idx]) == 0
    seen = []
    real = cli.load_index
    monkeypatch.setattr(cli, "load_index", lambda path: seen.append(real(path)) or seen[-1])
    assert main(["search", "--index", idx, "--id", "3", "-k", "2"]) == 0
    assert (seen[-1].nprobe, seen[-1].rerank) == (2, 10)
    assert main(["search", "--index", idx, "--id", "3", "-k", "2", "--nprobe", "5", "--rerank", "40"]) == 0
    assert (seen[-1].nprobe, seen[-1].rerank) == (5, 40)


def test_cli_build_defaults(tmp_path):
    _, x, _ = dataset(n=300, dim=16)
    np.save(tmp_path / "v.npy", x)
    assert main(["build", "--vectors", str(tmp_path / "v.npy"), "--index", "ivfpq", "--nlist", "4",
                 "--out", str(tmp_path / "d.npz")]) == 0
    ix = load_index(tmp_path / "d.npz")
    assert (ix.M, ix.nbits, ix.rerank, ix.nprobe) == (16, 8, 0, 4)


# ----- benchmark harness ---------------------------------------------------------------------------
def test_sweep_rows_for_ivfpq():
    rows = sweep("overlapping", 400, 16, "ivfpq", "euclidean", 5,
                 {"nlist": [4], "M": [4, 8]}, {"nprobe": [1, 4], "rerank": [0, 20]}, n_queries=20, repeats=1)
    assert rows[0]["algo"] == "flat" and len(rows) == 1 + 2 * 2 * 2
    pq = rows[1:]
    assert {(r["M"], r["nprobe"], r["rerank"]) for r in pq} == {(m, p, r) for m in (4, 8) for p in (1, 4) for r in (0, 20)}
    assert all(r["algo"] == "ivfpq" and r["nlist"] == 4 and 0 <= r["recall"] <= 1 for r in pq)
    assert len({r["build_s"] for r in pq if r["M"] == 4}) == 1            # one build serves every search setting
    assert all(r["index_mb"] < r["vectors_mb"] for r in pq)


def test_bench_run_cli_writes_ivfpq_results(tmp_path):
    out = tmp_path / "pq_try"
    assert bench_main(["--kind", "overlapping", "--sizes", "300", "--dim", "16", "--algo", "ivfpq", "--nlist", "4",
                       "--M", "4", "--nprobe", "2", "--rerank", "0", "30", "--queries", "10", "--repeats", "1",
                       "--out", str(out)]) == 0
    rows = json.loads(out.with_suffix(".json").read_text())["rows"]
    assert [r["algo"] for r in rows] == ["flat", "ivfpq", "ivfpq"]
    assert [(r["nlist"], r["M"], r["nprobe"], r["rerank"]) for r in rows[1:]] == [(4, 4, 2, 0), (4, 4, 2, 30)]


def test_coarse_clustering_trains_on_the_capped_sample(monkeypatch):
    import vectorforge.index.ivfpq as m
    sizes = []
    real = m.kmeans
    monkeypatch.setattr(m, "kmeans", lambda p, k, **kw: (sizes.append(len(p)), real(p, k, **kw))[1])
    store, _, _ = dataset(n=900)
    IVFPQIndex(nlist=4, M=4, nbits=4, max_train_points=300, seed=1).build(store)
    assert sizes[0] == 300                    # coarse k-means saw the sample, not all 900 vectors


def test_sweep_skips_nprobe_above_nlist_for_ivfpq():
    rows = sweep("overlapping", 300, 16, "ivfpq", "euclidean", 5,
                 {"nlist": [4], "M": [4]}, {"nprobe": [2, 100], "rerank": [0]}, n_queries=10, repeats=1)
    assert [r["nprobe"] for r in rows[1:]] == [2]
