import numpy as np
import pytest

from vectorforge import VectorStore, get_metric
from vectorforge.index import FlatIndex
from vectorforge.topk import smallest_k


def naive_distance(name, q, x):
    """Independent per-pair reference, written with plain loops over the maths."""
    out = np.zeros((len(q), len(x)))
    for i, a in enumerate(q.astype(np.float64)):
        for j, b in enumerate(x.astype(np.float64)):
            if name == "euclidean":
                out[i, j] = np.sqrt(sum((a - b) ** 2))
            elif name == "dot":
                out[i, j] = -sum(a * b)
            else:
                out[i, j] = 1 - sum(a * b) / (np.sqrt(sum(a * a)) * np.sqrt(sum(b * b)))
    return out


@pytest.mark.parametrize("name", ["euclidean", "cosine", "dot"])
def test_metrics_match_naive_reference(name):
    rng = np.random.default_rng(0)
    q, x = rng.normal(size=(4, 16)), rng.normal(size=(9, 16))
    np.testing.assert_allclose(get_metric(name)(q, x), naive_distance(name, q, x), atol=1e-4)


def test_cosine_zero_vector_is_distance_one_not_nan():
    d = get_metric("cosine")(np.zeros((1, 3)), np.ones((1, 3)))
    assert d[0, 0] == pytest.approx(1.0)


def test_euclidean_self_distance_is_near_zero_not_nan():
    # ||q||^2 + ||x||^2 - 2q.x cancels catastrophically in float32: the squared
    # error is ~1e-5, and sqrt magnifies it near 0 (distance ~4e-3). Hence we
    # check the squared distance, and that clipping prevents NaN from negatives.
    x = np.random.default_rng(1).normal(size=(5, 64)).astype(np.float32)
    d = get_metric("euclidean")(x, x)
    assert np.isfinite(d).all()
    assert np.allclose(np.diag(d) ** 2, 0, atol=1e-3)


def test_unknown_metric():
    with pytest.raises(ValueError):
        get_metric("manhattan")


def test_smallest_k_sorted_and_clamped():
    d = np.array([[5.0, 1.0, 3.0, 2.0]])
    idx, dist = smallest_k(d, 2)
    assert idx.tolist() == [[1, 3]] and dist.tolist() == [[1.0, 2.0]]
    assert smallest_k(d, 10)[0].shape == (1, 4)
    with pytest.raises(ValueError):
        smallest_k(d, 0)


def test_store_add_get_growth_and_validation():
    s = VectorStore(3, capacity=2)
    s.add_batch(["a", "b", "c"], np.eye(3))  # forces growth past capacity
    assert len(s) == 3 and "b" in s
    np.testing.assert_array_equal(s.get("c"), [0, 0, 1])
    with pytest.raises(ValueError):
        s.add("a", [1, 2, 3])  # duplicate id
    with pytest.raises(ValueError):
        s.add("z", [1, 2])  # wrong dim
    with pytest.raises(ValueError):
        s.add("z", [np.nan, 0, 0])
    assert len(s) == 3  # failed adds changed nothing
    with pytest.raises(KeyError):
        s.get("missing")


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_flat_search_matches_full_sort(metric):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(300, 32)).astype(np.float32)
    q = rng.normal(size=(5, 32)).astype(np.float32)
    store = VectorStore(32)
    store.add_batch(list(range(300)), x)
    rows, dists = FlatIndex(metric).build(store).search(q, 7)
    full = get_metric(metric)(q, x)
    np.testing.assert_array_equal(rows, np.argsort(full, axis=1)[:, :7])
    np.testing.assert_allclose(dists, np.sort(full, axis=1)[:, :7], rtol=1e-5, atol=1e-5)


def test_flat_search_errors_and_k_larger_than_n():
    store = VectorStore(2)
    idx = FlatIndex()
    with pytest.raises(RuntimeError):
        idx.search([0, 0], 1)
    idx.build(store)
    with pytest.raises(ValueError):
        idx.search([0, 0], 1)  # empty store
    store.add_batch(["x", "y"], np.array([[0, 0], [1, 1]]))
    rows, _ = idx.search([0.1, 0.1], 5)
    assert rows.shape == (1, 2)
    with pytest.raises(ValueError):
        idx.search([0, 0, 0], 1)  # wrong query dim
