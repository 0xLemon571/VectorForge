import numpy as np
import pytest

from vectorforge import VectorStore
from vectorforge.index import FlatIndex, IVFIndex
from vectorforge.index.kmeans import kmeans


def clustered(n=2000, d=16, centers=8, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(scale=5, size=(centers, d))
    return (c[rng.integers(centers, size=n)] + rng.normal(size=(n, d))).astype(np.float32)


def make_store(x):
    s = VectorStore(x.shape[1])
    s.add_batch(list(range(len(x))), x)
    return s


def recall(exact, approx):
    return np.mean([len(set(e) & set(a[a >= 0])) / len(e) for e, a in zip(exact, approx)])


def test_kmeans_recovers_well_separated_clusters():
    x = clustered(n=800, centers=4, seed=1)
    cents, labels = kmeans(x, 4, seed=0)
    assert cents.shape == (4, 16) and len(np.unique(labels)) == 4
    # Each cluster should be tight relative to the spacing between centres.
    within = np.mean(np.linalg.norm(x - cents[labels], axis=1))
    assert within < 0.5 * np.linalg.norm(cents[0] - cents[1:], axis=1).min() + 6


def test_kmeans_validates_and_handles_duplicates():
    with pytest.raises(ValueError):
        kmeans(np.zeros((3, 2)), 5)
    cents, labels = kmeans(np.ones((10, 2), dtype=np.float32), 3)  # all identical points
    assert np.isfinite(cents).all() and len(labels) == 10


def test_lists_partition_every_vector_exactly_once():
    store = make_store(clustered())
    idx = IVFIndex(nlist=16).build(store)
    assert idx.list_sizes().sum() == len(store)
    assert sorted(idx.order.tolist()) == list(range(len(store)))


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_full_probe_equals_exact_search(metric):
    x = clustered()
    store, q = make_store(x), x[:20] + 0.1
    exact, _ = FlatIndex(metric).build(store).search(q, 10)
    approx, _ = IVFIndex(metric, nlist=16, nprobe=16).build(store).search(q, 10)
    assert recall(exact, approx) == 1.0  # probing every list scans everything


def test_recall_increases_with_nprobe():
    x = clustered(n=4000, d=32, centers=20, seed=3)
    store, q = make_store(x), x[:100] + np.random.default_rng(9).normal(scale=0.5, size=(100, 32)).astype(np.float32)
    exact, _ = FlatIndex().build(store).search(q, 10)
    idx = IVFIndex(nlist=32).build(store)
    recalls = []
    for nprobe in (1, 4, 32):
        idx.nprobe = nprobe
        recalls.append(recall(exact, idx.search(q, 10)[0]))
    assert recalls[0] <= recalls[1] <= recalls[2] == 1.0
    assert recalls[1] > 0.8


def test_padding_when_fewer_than_k_candidates():
    store = make_store(clustered(n=50, centers=5))
    idx = IVFIndex(nlist=25, nprobe=1).build(store)
    rows, dists = idx.search(store.vectors[:3], 40)
    assert rows.shape == (3, 40)
    assert ((rows == -1) == np.isinf(dists)).all() and (rows == -1).any()
    assert all(len(ids) <= 40 for ids in store.ids_for(rows))


def test_ivf_errors():
    with pytest.raises(ValueError):
        IVFIndex(nlist=0)
    with pytest.raises(ValueError):
        IVFIndex().build(VectorStore(4))
    with pytest.raises(RuntimeError):
        IVFIndex().search(np.zeros(4), 1)
    assert IVFIndex(nlist=999).build(make_store(clustered(n=30))).centroids.shape[0] == 30
