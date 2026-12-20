import numpy as np
import pytest

from vectorforge import VectorStore
from vectorforge.index import FlatIndex, IVFIndex
from vectorforge.persistence import load_index, save_index


def store_of(n=500, d=8, ids=None):
    x = np.random.default_rng(0).normal(size=(n, d)).astype(np.float32)
    s = VectorStore(d)
    s.add_batch(ids or [f"doc{i}" for i in range(n)], x)
    return s


@pytest.mark.parametrize("make", [lambda: FlatIndex("cosine"), lambda: IVFIndex("cosine", nlist=8, nprobe=3)])
def test_roundtrip_gives_identical_results(tmp_path, make):
    index = make().build(store_of())
    q = np.random.default_rng(1).normal(size=(10, 8)).astype(np.float32)
    save_index(index, tmp_path / "i.npz")
    loaded = load_index(tmp_path / "i.npz")
    assert type(loaded) is type(index) and loaded.metric_name == "cosine"
    assert loaded.store.ids == index.store.ids
    for a, b in zip(index.search(q, 5), loaded.search(q, 5)):
        np.testing.assert_array_equal(a, b)
    assert not list(tmp_path.glob("*.tmp"))


def test_int_ids_survive(tmp_path):
    save_index(FlatIndex().build(store_of(20, ids=list(range(20)))), tmp_path / "i.npz")
    assert load_index(tmp_path / "i.npz").store.ids == list(range(20))


def test_save_unbuilt_and_bad_file(tmp_path):
    with pytest.raises(ValueError):
        save_index(FlatIndex(), tmp_path / "x.npz")
    np.savez(tmp_path / "bad.npz", meta='{"version": 99}')
    with pytest.raises(ValueError):
        load_index(tmp_path / "bad.npz")
