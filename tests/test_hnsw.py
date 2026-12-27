"""HNSWIndex: graph invariants, level sampling, layer search, and recall against FlatIndex."""

import math

import numpy as np
import pytest

from bench.evaluate import recall_at_k
from vectorforge import VectorStore
from vectorforge.index import FlatIndex, HNSWIndex


def make_store(n, dim=16, seed=3, n_queries=50):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)).astype(np.float32)
    q = rng.normal(size=(n_queries, dim)).astype(np.float32)
    store = VectorStore(dim)
    store.add_batch(list(range(n)), x)
    return store, q


@pytest.fixture(scope="module")
def built():
    store, q = make_store(1500)
    return store, q, HNSWIndex("euclidean", M=8, ef_construction=100).build(store)


# ---- graph structure --------------------------------------------------------------------------

def test_graph_invariants(built):
    store, _, h = built
    n = len(store)
    assert len(h.levels) == len(h.links) == n
    assert h.max_level == max(h.levels) and h.levels[h.entry] == h.max_level
    for row in range(n):
        assert len(h.links[row]) == h.levels[row] + 1
        for layer, nbrs in enumerate(h.links[row]):
            cap = h.max_links0 if layer == 0 else h.M
            assert len(nbrs) <= cap                                  # degree bound
            assert row not in nbrs                                   # no self loop
            assert len(set(nbrs)) == len(nbrs)                       # no duplicate edge
            assert all(0 <= v < n and h.levels[v] >= layer for v in nbrs)   # neighbour exists on that layer


def test_every_node_after_the_first_has_a_layer0_link(built):
    _, _, h = built
    assert all(len(h.links[r][0]) >= 1 for r in range(len(h.links)))


def test_level_sampling_is_geometric():
    h = HNSWIndex(M=8, seed=5)
    levels = np.array([h._random_level() for _ in range(40_000)])
    assert levels.min() == 0
    for i in (1, 2):                                                 # P(level >= i) = M^-i
        assert abs((levels >= i).mean() - 8.0 ** -i) < 0.01


def test_upper_layers_get_thinner(built):
    _, _, h = built
    counts = [sum(lv >= i for lv in h.levels) for i in range(h.max_level + 1)]
    assert counts[0] == len(h.levels)
    assert all(a > b for a, b in zip(counts, counts[1:]))
    assert counts[1] < 0.3 * counts[0]


def test_same_seed_same_graph_different_seed_different_levels():
    store, _ = make_store(300)
    a = HNSWIndex(M=6, ef_construction=40, seed=1).build(store)
    b = HNSWIndex(M=6, ef_construction=40, seed=1).build(store)
    c = HNSWIndex(M=6, ef_construction=40, seed=2).build(store)
    assert a.levels == b.levels and a.links == b.links and a.entry == b.entry
    assert a.levels != c.levels


# ---- layer search ----------------------------------------------------------------------------

def test_search_layer_sorted_unique_and_distances_are_true(built):
    store, q, h = built
    found = h._search_layer(q[0], [h.entry], 30, 0)
    dists = [d for d, _ in found]
    rows = [r for _, r in found]
    assert len(found) == 30 and dists == sorted(dists) and len(set(rows)) == 30
    exact = FlatIndex("euclidean").build(store).metric(q[:1], store.vectors[rows])[0]
    assert np.allclose(dists, exact, atol=1e-4)


def test_search_layer_never_returns_more_than_ef(built):
    _, q, h = built
    for ef in (1, 5, 17):
        assert len(h._search_layer(q[1], [h.entry], ef, 0)) == ef


def test_search_layer_with_several_entry_points(built):
    _, q, h = built
    found = h._search_layer(q[2], [0, 100, 700], 10, 0)
    assert len(found) == 10


def test_descent_moves_towards_the_query(built):
    """The greedy walk through the upper layers must never end farther than where it started, and on
    average should end clearly nearer: that is its whole purpose."""
    store, q, h = built
    assert h.max_level >= 1
    start = h._dist(q[0], [h.entry])[0]
    gains = []
    for query in q:
        (end,) = h._descend(query, 0)
        d_start, d_end = h._dist(query, [h.entry])[0], h._dist(query, [end])[0]
        assert d_end <= d_start + 1e-6
        assert h.levels[end] >= 1                     # it stayed on the upper layers' nodes
        gains.append(d_end < d_start)
    assert np.mean(gains) > 0.8


def test_search_descends_before_searching_layer_0(built, monkeypatch):
    """Every query must go through the upper layers first, and layer 0 must start from where that walk ended."""
    _, q, h = built
    calls, starts = [], []
    real_descend, real_layer = h._descend, h._search_layer

    def spy_descend(query, stop):
        out = real_descend(query, stop)
        calls.append(stop)
        return out

    def spy_layer(query, entries, ef, layer):
        if layer == 0 and ef == max(h.ef_search, 5):
            starts.append(list(entries))
        return real_layer(query, entries, ef, layer)

    monkeypatch.setattr(h, "_descend", spy_descend)
    monkeypatch.setattr(h, "_search_layer", spy_layer)
    h.search(q[:4], 5)
    assert calls == [0, 0, 0, 0]
    assert len(starts) == 4 and any(s != [h.entry] for s in starts)


def test_descent_to_the_top_layer_is_a_no_op(built):
    _, q, h = built
    assert h._descend(q[0], h.max_level) == [h.entry]


def test_complete_graph_search_is_exact():
    """With M large enough that every node links to every other, the search must be exact."""
    store, q = make_store(40, dim=8, n_queries=20)
    exact, _ = FlatIndex().build(store).search(q, 10)
    h = HNSWIndex(M=40, ef_construction=40, ef_search=40).build(store)
    rows, _ = h.search(q, 10)
    assert (rows == exact).all()


# ---- search results --------------------------------------------------------------------------

@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_recall_and_distances_against_flat(metric):
    store, q = make_store(1500)
    exact_rows, _ = FlatIndex(metric).build(store).search(q, 10)
    h = HNSWIndex(metric, M=8, ef_construction=100, ef_search=100).build(store)
    rows, dists = h.search(q, 10)
    # Measured on this data: 0.996 (euclidean, dot) and 1.0 (cosine) at ef_search=100.
    assert recall_at_k(exact_rows, rows) >= 0.98
    assert (np.diff(dists, axis=1) >= -1e-6).all()                       # nearest first
    recomputed = h.metric(q[:, None, :][0], store.vectors[rows[0]])[0]   # reported distance == metric
    assert np.allclose(dists[0], recomputed, atol=1e-4)


def test_larger_ef_search_does_not_reduce_recall():
    store, q = make_store(1500)
    exact_rows, _ = FlatIndex().build(store).search(q, 10)
    h = HNSWIndex(M=8, ef_construction=100).build(store)
    recalls = []
    for ef in (10, 50, 200):
        h.ef_search = ef
        recalls.append(recall_at_k(exact_rows, h.search(q, 10)[0]))
    assert recalls[0] < recalls[1] <= recalls[2] and recalls[2] >= 0.99      # measured 0.80 / ~0.99 / 1.0


def test_results_are_unique_per_query(built):
    _, q, h = built
    rows, _ = h.search(q, 10)
    assert all(len(set(r)) == 10 for r in rows)


def test_single_query_vector_and_batch_agree(built):
    _, q, h = built
    batch_rows, _ = h.search(q[:5], 5)
    for i in range(5):
        one_rows, _ = h.search(q[i], 5)
        assert (one_rows[0] == batch_rows[i]).all()


def test_ef_search_smaller_than_k_still_returns_k():
    store, q = make_store(300)
    h = HNSWIndex(M=8, ef_construction=50, ef_search=3).build(store)
    rows, _ = h.search(q[:3], 10)
    assert (rows >= 0).all()


# ---- edge cases and errors -------------------------------------------------------------------

def test_single_vector_index_pads_the_rest():
    store = VectorStore(4)
    store.add_batch(["only"], np.ones((1, 4)))
    rows, dists = HNSWIndex(M=4).build(store).search(np.ones(4), 3)
    assert rows[0].tolist() == [0, -1, -1] and np.isinf(dists[0, 1:]).all()


def test_k_larger_than_n_pads_with_minus_one():
    store, q = make_store(5, dim=4, n_queries=2)
    rows, dists = HNSWIndex(M=4, ef_search=10).build(store).search(q, 8)
    assert rows.shape == (2, 8)
    assert (rows[:, :5] >= 0).all() and (rows[:, 5:] == -1).all() and np.isinf(dists[:, 5:]).all()


def test_errors():
    store, q = make_store(20, dim=4)
    h = HNSWIndex(M=4)
    with pytest.raises(RuntimeError):
        h.search(q, 3)                                               # not built
    with pytest.raises(ValueError):
        h.build(VectorStore(4))                                      # empty store
    h.build(store)
    with pytest.raises(ValueError):
        h.search(q, 0)
    with pytest.raises(ValueError):
        h.search(np.ones((2, 7)), 3)                                 # wrong dimension
    for bad in ({"M": 1}, {"ef_construction": 0}, {"ef_search": 0}):
        with pytest.raises(ValueError):
            HNSWIndex(**bad)


def test_rebuild_resets_state():
    store, q = make_store(200)
    h = HNSWIndex(M=6, ef_construction=40)
    first = h.build(store).search(q, 5)[0]
    second = h.build(store).search(q, 5)[0]
    assert (first == second).all() and len(h.levels) == 200


def test_memory_bytes_counts_links_levels_and_norms(built):
    store, _, h = built
    n_links = sum(len(l) for node in h.links for l in node)
    assert h.memory_bytes() == 8 * n_links + 8 * len(store) + 4 * len(store)
    assert h.memory_bytes() > 0
    assert math.isclose(h.level_mult, 1 / math.log(8))
