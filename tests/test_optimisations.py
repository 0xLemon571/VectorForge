"""Tests for the Day 6 optimisations: each must change speed, never answers."""

import numpy as np
import pytest

from vectorforge import VectorStore
from vectorforge.index import FlatIndex, IVFIndex, ivf as ivf_module
from vectorforge.index.kmeans import _cluster_sums, assign, kmeans
from vectorforge.metrics import METRICS, vector_stats
from vectorforge.persistence import load_index, save_index
from vectorforge.topk import smallest_k


def make_store(n=600, dim=16, seed=0):
    x = np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)
    s = VectorStore(dim)
    s.add_batch(list(range(n)), x)
    return s, x


# ---- k-means ---------------------------------------------------------------------------------

def test_cluster_sums_match_scatter_add_reference_including_empty_clusters():
    rng = np.random.default_rng(1)
    pts = rng.standard_normal((200, 8)).astype(np.float32)
    labels = rng.choice([0, 2, 5], size=200)  # clusters 1, 3, 4, 6 are empty
    ref = np.zeros((7, 8))
    np.add.at(ref, labels, pts)
    got = _cluster_sums(pts, labels, 7)
    assert got.dtype == np.float64 and np.allclose(got, ref, atol=1e-9)
    assert not got[[1, 3, 4, 6]].any()


def test_assign_matches_full_distance_argmin():
    rng = np.random.default_rng(2)
    pts, cents = rng.standard_normal((500, 12)).astype(np.float32), rng.standard_normal((9, 12)).astype(np.float32)
    ref = ((pts[:, None, :] - cents[None]) ** 2).sum(-1).argmin(1)
    assert np.array_equal(assign(pts, cents, block=64), ref)  # block smaller than n exercises the loop


def test_kmeans_is_deterministic_and_lowers_inertia_vs_random_centroids():
    pts = np.random.default_rng(3).standard_normal((400, 6)).astype(np.float32)
    c1, l1 = kmeans(pts, 8, seed=4)
    c2, l2 = kmeans(pts, 8, seed=4)
    assert np.array_equal(c1, c2) and np.array_equal(l1, l2)
    inertia = ((pts - c1[l1]) ** 2).sum()
    random_c = pts[np.random.default_rng(5).choice(400, 8, replace=False)]
    assert inertia < ((pts - random_c[assign(pts, random_c)]) ** 2).sum()


# ---- top-K -----------------------------------------------------------------------------------

@pytest.mark.parametrize("shape,k", [((1, 800), 10), ((30, 200), 7), ((4, 5), 5), ((4, 5), 9)])
def test_smallest_k_equals_full_sort(shape, k):
    d = np.random.default_rng(6).standard_normal(shape).astype(np.float32)
    idx, vals = smallest_k(d, k)
    kk = min(k, shape[1])
    assert np.array_equal(vals, np.sort(d, axis=1)[:, :kk])
    assert np.array_equal(np.take_along_axis(d, idx, axis=1), vals)  # indices point at those values


# ---- precomputed per-vector statistics -------------------------------------------------------

@pytest.mark.parametrize("name", ["euclidean", "cosine", "dot"])
def test_precomputed_stats_do_not_change_distances(name):
    rng = np.random.default_rng(7)
    q, x = rng.standard_normal((5, 10)).astype(np.float32), rng.standard_normal((40, 10)).astype(np.float32)
    assert np.allclose(METRICS[name](q, x), METRICS[name](q, x, vector_stats(name, x)), atol=1e-5)
    assert (vector_stats(name, x) is None) == (name == "dot")


def test_vector_stats_rejects_unknown_metric():
    with pytest.raises(ValueError):
        vector_stats("manhattan", np.ones((2, 2), dtype=np.float32))


# ---- IVF layout and the two scan paths -------------------------------------------------------

@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_batched_path_matches_one_at_a_time(metric, monkeypatch):
    store, x = make_store()
    index = IVFIndex(metric, nlist=12, nprobe=3).build(store)
    queries = np.random.default_rng(8).standard_normal((50, 16)).astype(np.float32)

    monkeypatch.setattr(ivf_module, "BATCH_PAIRS_PER_LIST", 10**9)  # force one-at-a-time
    rows_a, dist_a = index.search(queries, 10)
    monkeypatch.setattr(ivf_module, "BATCH_PAIRS_PER_LIST", 0)      # force batched
    rows_b, dist_b = index.search(queries, 10)
    assert np.array_equal(rows_a, rows_b)
    assert np.allclose(dist_a, dist_b, atol=1e-5)


@pytest.mark.parametrize("pairs", [10**9, 0])
def test_both_paths_are_exact_at_full_probe(pairs, monkeypatch):
    monkeypatch.setattr(ivf_module, "BATCH_PAIRS_PER_LIST", pairs)
    store, x = make_store()
    index = IVFIndex("euclidean", nlist=10, nprobe=10).build(store)
    queries = x[:20] + 0.01
    exact = FlatIndex("euclidean").build(store).search(queries, 5)
    got = index.search(queries, 5)
    assert np.array_equal(got[0], exact[0]) and np.allclose(got[1], exact[1], atol=1e-4)


@pytest.mark.parametrize("pairs", [10**9, 0])
def test_both_paths_pad_when_fewer_than_k_candidates(pairs, monkeypatch):
    monkeypatch.setattr(ivf_module, "BATCH_PAIRS_PER_LIST", pairs)
    store, _ = make_store(n=40)
    index = IVFIndex("euclidean", nlist=20, nprobe=1).build(store)  # ~2 vectors per list
    rows, dist = index.search(np.random.default_rng(9).standard_normal((6, 16)).astype(np.float32), 10)
    pad = rows == -1
    assert pad.any() and np.all(np.isinf(dist[pad])) and np.all(np.isfinite(dist[~pad]))
    assert all(np.all(np.diff(d[~p]) >= 0) for d, p in zip(dist, pad))  # sorted nearest first


def test_list_layout_matches_store_order_and_counts_in_memory():
    store, x = make_store()
    index = IVFIndex("cosine", nlist=8).build(store)
    assert np.array_equal(index.list_vectors, x[index.order])
    assert np.allclose(index.list_stats, np.linalg.norm(x[index.order], axis=1), atol=1e-5)
    assert index.memory_bytes() >= index.list_vectors.nbytes  # the copy is not hidden from the accounting


def test_layout_is_rebuilt_on_load_not_stored(tmp_path):
    store, x = make_store()
    index = IVFIndex("euclidean", nlist=8, nprobe=8).build(store)
    save_index(index, tmp_path / "i.npz")
    with np.load(tmp_path / "i.npz") as z:
        assert "list_vectors" not in z.files           # file format unchanged
    loaded = load_index(tmp_path / "i.npz")
    assert np.array_equal(loaded.list_vectors, index.list_vectors)
    q = x[:30]
    assert np.array_equal(loaded.search(q, 5)[0], index.search(q, 5)[0])


def test_search_before_build_and_bad_k_still_raise():
    with pytest.raises(RuntimeError):
        IVFIndex("euclidean", nlist=2).search(np.zeros((1, 4), dtype=np.float32), 3)
    store, x = make_store()
    with pytest.raises(ValueError):
        IVFIndex("euclidean", nlist=4).build(store).search(x[:2], 0)


def reference_lloyd(points, init, iters=25):
    """Textbook Lloyd with float64 distances and np.add.at: the slow, obviously-correct version."""
    p, c = points.astype(np.float64), init.astype(np.float64).copy()
    for _ in range(iters):
        labels = ((p[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        sums, counts = np.zeros_like(c), np.bincount(labels, minlength=len(c))
        np.add.at(sums, labels, p)
        c[counts > 0] = sums[counts > 0] / counts[counts > 0, None]
    labels = ((p[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
    return float(((p - c[labels]) ** 2).sum())


@pytest.mark.parametrize("kind", ["structured", "gaussian"])
def test_kmeans_quality_matches_reference_lloyd(kind):
    """On structureless data rounding-level differences may send the optimised and the reference runs to
    different (equally good) local minima, so the property is equal clustering quality, not equal labels."""
    from vectorforge.index.kmeans import _kmeans_pp_init

    rng = np.random.default_rng(10)
    if kind == "structured":
        pts = (rng.normal(scale=6, size=(6, 10))[rng.integers(6, size=1500)] + rng.normal(size=(1500, 10)))
    else:
        pts = rng.standard_normal((1500, 10))
    pts = pts.astype(np.float32)
    init = _kmeans_pp_init(pts, 12, np.random.default_rng(0))
    ref = reference_lloyd(pts, init)
    c, labels = kmeans(pts, 12, seed=0)
    got = float(((pts.astype(np.float64) - c[labels]) ** 2).sum())
    assert abs(got - ref) / ref < 0.01
