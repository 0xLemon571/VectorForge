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

    def spy_layer(query, entries, ef, layer, allowed=None):
        if layer == 0 and ef == max(h.ef_search, 5):
            starts.append(list(entries))
        return real_layer(query, entries, ef, layer, allowed)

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


# ---- neighbour-selection heuristic (Day 9) ----------------------------------------------------

def reference_select(h, node_vec, cand_rows, m, keep_pruned):
    """Straight transcription of the paper's heuristic, one pair at a time (no matrix tricks)."""
    def d(a, b):
        return float(h.metric(np.asarray(a, dtype=np.float32)[None], np.asarray(b, dtype=np.float32)[None])[0, 0])
    vecs = h.store.vectors
    cands = sorted(((d(node_vec, vecs[r]), r) for r in cand_rows))
    chosen, skipped = [], []
    for d_q, r in cands:
        if len(chosen) >= m:
            break
        if all(d_q < d(vecs[r], vecs[c]) for c in chosen):
            chosen.append(r)
        else:
            skipped.append(r)
    if keep_pruned:
        chosen += skipped[: m - len(chosen)]
    return cands, chosen


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
@pytest.mark.parametrize("keep_pruned", [True, False])
def test_heuristic_matches_a_plain_reference(metric, keep_pruned):
    store, q = make_store(300, dim=12, n_queries=10)
    h = HNSWIndex(metric, M=6, ef_construction=30, keep_pruned=keep_pruned).build(store)
    rng = np.random.default_rng(0)
    for qi in range(10):
        cand_rows = rng.choice(300, size=40, replace=False).tolist()
        cands, expected = reference_select(h, q[qi], cand_rows, 6, keep_pruned)
        # use the same distances the index would have computed for the candidates
        got = h._select_neighbours([(float(h._dist(q[qi], [r])[0]), r) for _, r in cands], 6)
        assert got == expected


def test_heuristic_skips_a_shadowed_candidate_by_hand():
    store = VectorStore(2)
    # node at the origin; A and B lie in the same direction (B is nearer to A than to the node); C is elsewhere
    store.add_batch(["A", "B", "C"], np.array([[1.0, 0.0], [1.2, 0.1], [0.0, 2.0]]))
    cands = [(1.0, 0), (1.204, 1), (2.0, 2)]                      # (distance to origin, row), nearest first
    simple = HNSWIndex(M=2, heuristic=False).build(store)
    assert simple._select_neighbours(cands, 2) == [0, 1]           # plain rule: the two closest
    heur = HNSWIndex(M=2, keep_pruned=False).build(store)
    assert heur._select_neighbours(cands, 2) == [0, 2]             # B is shadowed by A, C adds a new direction
    assert HNSWIndex(M=3).build(store)._select_neighbours(cands, 3) == [0, 2, 1]   # keep_pruned appends B last


def test_heuristic_selection_properties():
    store, q = make_store(400, dim=10)
    h = HNSWIndex(M=5, ef_construction=40).build(store)
    for qi in range(10):
        rows = list(range(qi * 20, qi * 20 + 30))
        d = h._dist(q[qi], rows)
        cands = sorted(zip(d.tolist(), rows))
        for m in (1, 5, 12):
            got = h._select_neighbours(cands, m)
            assert len(got) == min(m, len(cands)) and len(set(got)) == len(got)    # keep_pruned fills up to m
            assert set(got) <= set(rows) and got[0] == cands[0][1]                 # nearest is always kept


def test_shrink_returns_cap_entries_that_were_neighbours():
    store, _ = make_store(200, dim=8)
    h = HNSWIndex(M=4, ef_construction=30).build(store)
    nbrs = list(range(1, 25))
    out = h._shrink(0, nbrs, 8)
    assert len(out) == 8 and set(out) <= set(nbrs)
    plain = HNSWIndex(M=4, heuristic=False).build(store)
    d = plain._dist(store.vectors[0], nbrs)
    assert plain._shrink(0, nbrs, 8) == [nbrs[i] for i in np.argsort(d, kind="stable")[:8]]


def separated_clusters(n=2000, dim=32, seed=1):
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 12, n)
    centres = rng.normal(size=(12, dim)) * 3
    x = (centres[label] + rng.normal(size=(n, dim))).astype(np.float32)
    q = (centres[rng.integers(0, 12, 60)] + rng.normal(size=(60, dim))).astype(np.float32)
    store = VectorStore(dim)
    store.add_batch(list(range(n)), x)
    return store, q


def reachable_count(h):
    seen, stack = {h.entry}, [h.entry]
    while stack:
        for v in h.links[stack.pop()][0]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen)


def test_heuristic_keeps_separated_clusters_connected_and_the_simple_rule_does_not():
    store, q = separated_clusters()
    exact, _ = FlatIndex().build(store).search(q, 10)
    simple = HNSWIndex(M=8, ef_construction=64, ef_search=200, heuristic=False).build(store)
    heur = HNSWIndex(M=8, ef_construction=64, ef_search=200).build(store)
    # measured: simple reaches 1649 of 2000 nodes (recall 0.930), the heuristic reaches all 2000 (recall 1.000)
    assert reachable_count(simple) < len(store)
    assert reachable_count(heur) == len(store)
    assert recall_at_k(exact, simple.search(q, 10)[0]) < 0.96
    assert recall_at_k(exact, heur.search(q, 10)[0]) >= 0.99


@pytest.mark.parametrize("heuristic", [True, False])
def test_degree_and_layer_invariants_hold_for_both_rules(heuristic):
    store, _ = make_store(500, dim=12)
    h = HNSWIndex(M=5, ef_construction=40, heuristic=heuristic).build(store)
    for row in range(len(store)):
        for layer, nbrs in enumerate(h.links[row]):
            assert len(nbrs) <= (h.max_links0 if layer == 0 else h.M)
            assert row not in nbrs and len(set(nbrs)) == len(nbrs)
            assert all(h.levels[v] >= layer for v in nbrs)


def test_shrink_uses_the_heuristic_when_it_is_on():
    store = VectorStore(2)
    # row 0 is the origin; neighbours: A (row 1) and B (row 2) in the same direction, C (row 3) elsewhere
    store.add_batch(["o", "A", "B", "C"], np.array([[0.0, 0.0], [1.0, 0.0], [1.2, 0.1], [0.0, 2.0]]))
    assert HNSWIndex(M=2, keep_pruned=False).build(store)._shrink(0, [1, 2, 3], 2) == [1, 3]
    assert HNSWIndex(M=2, heuristic=False).build(store)._shrink(0, [1, 2, 3], 2) == [1, 2]
