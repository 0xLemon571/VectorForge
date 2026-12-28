"""IVFIndex(list_copy=False): same answers without the list-ordered vector copy, less memory."""

import json

import numpy as np
import pytest

from vectorforge import VectorStore
from vectorforge.cli import main
from vectorforge.index import FlatIndex, IVFIndex
from vectorforge.persistence import load_index, save_index


def make(n=3000, dim=24, n_queries=40, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)).astype(np.float32)
    q = rng.normal(size=(n_queries, dim)).astype(np.float32)
    store = VectorStore(dim)
    store.add_batch(list(range(n)), x)
    return store, x, q


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
@pytest.mark.parametrize("n_queries", [3, 200])        # 3: one-at-a-time scan; 200: list-major batch scan
def test_same_answers_with_and_without_the_copy(metric, n_queries):
    store, _, q = make(n_queries=n_queries)
    on = IVFIndex(metric, nlist=16, nprobe=4).build(store)
    off = IVFIndex(metric, nlist=16, nprobe=4, list_copy=False).build(store)
    rows_on, d_on = on.search(q, 10)
    rows_off, d_off = off.search(q, 10)
    assert np.array_equal(rows_on, rows_off)
    assert np.allclose(d_on, d_off, atol=1e-5)


def test_copy_is_default_and_off_holds_no_vector_copy():
    store, _, _ = make()
    assert IVFIndex().list_copy is True
    on = IVFIndex(nlist=16).build(store)
    off = IVFIndex(nlist=16, list_copy=False).build(store)
    assert on.list_vectors is not None
    assert off.list_vectors is None and off.list_stats is not None   # norms are kept: 4 bytes per vector


def test_memory_difference_is_exactly_the_copy():
    store, x, _ = make()
    on = IVFIndex("euclidean", nlist=16).build(store)
    off = IVFIndex("euclidean", nlist=16, list_copy=False).build(store)
    assert on.memory_bytes() - off.memory_bytes() == x.nbytes
    assert off.memory_bytes() < 0.2 * x.nbytes             # centroids + order + offsets + norms only


def test_full_probe_is_exact_without_the_copy():
    store, _, q = make(n=800, n_queries=10)
    exact, _ = FlatIndex("euclidean").build(store).search(q, 10)
    off = IVFIndex("euclidean", nlist=8, nprobe=8, list_copy=False).build(store)
    assert np.array_equal(off.search(q, 10)[0], exact)


def test_padding_matches_when_too_few_candidates():
    store, _, q = make(n=60, dim=8, n_queries=4)
    kwargs = dict(nlist=30, nprobe=1)
    rows_on, d_on = IVFIndex(**kwargs).build(store).search(q, 20)
    rows_off, d_off = IVFIndex(list_copy=False, **kwargs).build(store).search(q, 20)
    assert (rows_off == -1).any()
    assert np.array_equal(rows_on, rows_off) and np.array_equal(np.isinf(d_on), np.isinf(d_off))


def test_setting_survives_save_and_load(tmp_path):
    store, _, q = make()
    off = IVFIndex("cosine", nlist=16, nprobe=4, list_copy=False).build(store)
    save_index(off, tmp_path / "off.npz")
    loaded = load_index(tmp_path / "off.npz")
    assert loaded.list_copy is False and loaded.list_vectors is None
    assert np.array_equal(loaded.search(q, 5)[0], off.search(q, 5)[0])
    on = IVFIndex("cosine", nlist=16, nprobe=4).build(store)
    save_index(on, tmp_path / "on.npz")
    assert load_index(tmp_path / "on.npz").list_copy is True


def test_file_written_before_the_setting_existed_loads_with_the_copy(tmp_path):
    store, _, q = make()
    index = IVFIndex("euclidean", nlist=16).build(store)
    save_index(index, tmp_path / "new.npz")
    with np.load(tmp_path / "new.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("meta")))
    del meta["params"]["list_copy"]                        # what an earlier version wrote
    np.savez(tmp_path / "old.npz", meta=json.dumps(meta), **arrays)
    loaded = load_index(tmp_path / "old.npz")
    assert loaded.list_copy is True and loaded.list_vectors is not None
    assert np.array_equal(loaded.search(q, 5)[0], index.search(q, 5)[0])


def test_cli_flag(tmp_path, capsys):
    _, x, _ = make(n=500, dim=8)
    np.save(tmp_path / "v.npy", x)
    out = tmp_path / "i.npz"
    assert main(["build", "--vectors", str(tmp_path / "v.npy"), "--nlist", "8", "--no-list-copy", "--out", str(out)]) == 0
    assert load_index(out).list_copy is False
    assert main(["search", "--index", str(out), "--id", "3", "-k", "3"]) == 0
    assert main(["build", "--vectors", str(tmp_path / "v.npy"), "--nlist", "8", "--out", str(out)]) == 0
    assert load_index(out).list_copy is True
