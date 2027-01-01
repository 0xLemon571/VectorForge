"""Parallel query processing and the bounded Flat block (Day 14)."""

import threading

import numpy as np
import pytest

from vectorforge import VectorStore
from vectorforge.index import FlatIndex, HNSWIndex, IVFIndex, IVFPQIndex
from vectorforge.parallel import parallel_search

DIM = 16


def data(n=500, q=37, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, (8, DIM))
    x = (centres[rng.integers(8, size=n)] + rng.normal(0, 1, (n, DIM))).astype(np.float32)
    qs = (centres[rng.integers(8, size=q)] + rng.normal(0, 1, (q, DIM))).astype(np.float32)
    return x, qs


def built(kind, x):
    s = VectorStore(DIM)
    s.add_batch(list(range(len(x))), x)
    index = {"flat": lambda: FlatIndex(), "ivf": lambda: IVFIndex(nlist=8, nprobe=3, seed=1),
             "ivfpq": lambda: IVFPQIndex(nlist=8, nprobe=3, M=4, nbits=5, rerank=50, seed=1),
             "hnsw": lambda: HNSWIndex(M=6, ef_construction=40, ef_search=30, seed=1)}[kind]()
    return index.build(s)


@pytest.mark.parametrize("kind", ["flat", "ivf", "ivfpq", "hnsw"])
@pytest.mark.parametrize("workers,chunk", [(1, None), (2, None), (3, None), (4, 1), (5, 7), (8, None)])
def test_same_answer_as_serial_search(kind, workers, chunk):
    x, q = data()
    index = built(kind, x)
    want = index.search(q, 6)
    got = parallel_search(index, q, 6, workers=workers, chunk=chunk)
    np.testing.assert_array_equal(got[0], want[0])      # same rows in the same (query) order
    # Distances agree to float32 rounding, not bit for bit: a chunk of queries reaches the matrix multiply with a
    # different shape than the whole batch, and BLAS then sums in a different order (differences of ~4e-6 seen).
    np.testing.assert_allclose(got[1], want[1], rtol=1e-5)


@pytest.mark.parametrize("kind", ["flat", "ivf", "ivfpq", "hnsw"])
def test_mask_and_deletion_are_passed_through(kind):
    x, q = data()
    index = built(kind, x)
    index.store.delete_batch([0, 1, 2, 3])
    mask = np.arange(len(x)) % 3 == 0
    want = index.search(q, 5, mask)
    got = parallel_search(index, q, 5, workers=4, mask=mask, chunk=5)
    np.testing.assert_array_equal(got[0], want[0])
    assert not np.isin(got[0], [0, 1, 2, 3]).any() and mask[got[0][got[0] >= 0]].all()


def test_single_query_and_more_workers_than_queries():
    x, q = data()
    index = built("ivf", x)
    np.testing.assert_array_equal(parallel_search(index, q[0], 4, workers=8)[0], index.search(q[0], 4)[0])
    np.testing.assert_array_equal(parallel_search(index, q[:3], 4, workers=8)[0], index.search(q[:3], 4)[0])


def test_validation():
    x, q = data(100)
    index = built("flat", x)
    with pytest.raises(ValueError, match="workers"):
        parallel_search(index, q, 3, workers=0)
    with pytest.raises(ValueError, match="chunk"):
        parallel_search(index, q, 3, workers=2, chunk=0)
    with pytest.raises(ValueError, match="queries must have shape"):
        parallel_search(index, np.zeros((3, DIM + 1)), 3, workers=2)
    with pytest.raises(RuntimeError, match="not built"):
        parallel_search(FlatIndex(), q, 3, workers=2)


def test_searches_really_overlap_in_time():
    """Two searches must be inside index.search at the same moment; a single-thread run would time out."""
    x, q = data(100, q=4)
    index = built("flat", x)
    barrier = threading.Barrier(2, timeout=5)
    real = index.search

    def rendezvous(queries, k, mask=None):
        barrier.wait()                      # returns only when a second thread arrives
        return real(queries, k, mask)

    index.search = rendezvous
    rows, _ = parallel_search(index, q, 3, workers=2, chunk=2)
    assert rows.shape == (4, 3)


def test_a_failure_in_a_worker_is_raised():
    x, q = data(100, q=6)
    index = built("flat", x)

    def boom(queries, k, mask=None):
        raise RuntimeError("worker failed")

    index.search = boom
    with pytest.raises(RuntimeError, match="worker failed"):
        parallel_search(index, q, 3, workers=2, chunk=3)


def test_many_threads_on_one_index_repeatedly_give_the_same_answer():
    x, q = data(400, q=60)
    for kind in ("ivf", "ivfpq", "hnsw"):
        index = built(kind, x)
        want = index.search(q, 5)[0]
        for _ in range(5):
            np.testing.assert_array_equal(parallel_search(index, q, 5, workers=6, chunk=1)[0], want)


# ----- FlatIndex keeps its distance matrix bounded -------------------------------------------------------
def test_flat_block_is_capped_by_cells_and_answers_do_not_change(monkeypatch):
    x, q = data(500, q=50)
    index = built("flat", x)
    want = index.search(q, 7)
    shapes = []
    real = index.metric
    index.metric = lambda a, b, *rest: (shapes.append((len(a), len(b))), real(a, b, *rest))[1]
    monkeypatch.setattr(FlatIndex, "MAX_CELLS", 500 * 8)          # at most 8 queries per block
    got = index.search(q, 7)
    assert max(a for a, _ in shapes) == 8 and len(shapes) == 7     # 50 queries in blocks of 8
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_allclose(got[1], want[1], rtol=1e-5)          # block shape changes BLAS rounding slightly


def test_flat_block_never_drops_below_one_query(monkeypatch):
    x, q = data(300, q=5)
    index = built("flat", x)
    want = index.search(q, 3)[0]
    monkeypatch.setattr(FlatIndex, "MAX_CELLS", 1)                 # smaller than one row of the matrix
    np.testing.assert_array_equal(index.search(q, 3)[0], want)


def test_flat_block_unchanged_for_normal_sizes():
    x, q = data(500, q=300)
    index = built("flat", x)
    shapes = []
    real = index.metric
    index.metric = lambda a, b, *rest: (shapes.append(len(a)), real(a, b, *rest))[1]
    index.search(q, 3)
    assert shapes == [256, 44]                                     # QUERY_BLOCK still rules below 262,000 vectors
