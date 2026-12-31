"""Dynamic insert, delete and metadata filtering (Day 13): store, all four indexes, persistence, CLI."""

import json

import numpy as np
import pytest

from vectorforge import VectorStore
from vectorforge.cli import main
from vectorforge.collection import Collection
from vectorforge.index import FlatIndex, HNSWIndex, IVFIndex, IVFPQIndex
from vectorforge.index.kmeans import assign
from vectorforge.persistence import load_index, save_index

DIM = 16


def data(n=600, q=25, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, (8, DIM))
    x = (centres[rng.integers(8, size=n)] + rng.normal(0, 1, (n, DIM))).astype(np.float32)
    qs = (centres[rng.integers(8, size=q)] + rng.normal(0, 1, (q, DIM))).astype(np.float32)
    return x, qs


def store_of(x, metadata=None):
    s = VectorStore(DIM, capacity=4)  # tiny capacity so growth is exercised
    s.add_batch(list(range(len(x))), x, metadata)
    return s


# Each factory returns an index configured to be exact when the whole index is probed.
def make(kind, metric="euclidean"):
    if kind == "flat":
        return FlatIndex(metric)
    if kind == "ivf":
        return IVFIndex(metric, nlist=8, nprobe=8, seed=1)
    if kind == "ivfpq":
        return IVFPQIndex(metric, nlist=8, nprobe=8, M=4, nbits=5, rerank=400, seed=1)
    return HNSWIndex(metric, M=8, ef_construction=100, ef_search=700, seed=1)


KINDS = ["flat", "ivf", "ivfpq", "hnsw"]


def truth(x, queries, allowed, k, metric="euclidean"):
    """Brute force restricted to `allowed` rows, written independently of the library."""
    rows = np.flatnonzero(allowed)
    out = []
    for q in queries:
        if metric == "euclidean":
            d = ((x[rows] - q) ** 2).sum(1)
        else:  # cosine
            d = 1 - (x[rows] @ q) / (np.linalg.norm(x[rows], axis=1) * np.linalg.norm(q))
        out.append(rows[np.argsort(d, kind="stable")[:k]])
    return np.array(out)


# ----- store: metadata, deletion, masks ---------------------------------------------------------------
def test_metadata_validation_and_atomicity():
    s = VectorStore(2)
    v = np.ones((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="metadata entries"):
        s.add_batch([1, 2], v, [{"a": 1}])
    with pytest.raises(ValueError, match="dicts"):
        s.add_batch([1, 2], v, [{"a": 1}, "oops"])
    assert len(s) == 0 and len(s.metadata) == 0           # a rejected batch changes nothing
    s.add_batch([1, 2], v, [{"a": 1}, None])
    assert s.metadata_of(1) == {"a": 1} and s.metadata_of(2) == {}
    s.metadata_of(1)["a"] = 99                             # a copy: the store is not changed by callers
    assert s.metadata_of(1) == {"a": 1}


def test_delete_semantics():
    x, _ = data(10)
    s = store_of(x)
    assert s.alive_mask() is None and s.n_alive == 10      # nothing deleted: the fast path
    with pytest.raises(KeyError):
        s.delete_batch([1, 999])
    assert s.n_alive == 10 and 1 in s                      # an unknown id in the batch deletes nothing
    with pytest.raises(ValueError, match="duplicate"):
        s.delete_batch([1, 1])
    s.delete(3)
    assert len(s) == 10 and s.n_alive == 9 and 3 not in s  # len counts rows, n_alive the live ones
    assert not s.alive_mask()[3] and s.alive_mask().sum() == 9
    with pytest.raises(KeyError):
        s.get(3)
    with pytest.raises(KeyError):
        s.metadata_of(3)
    s.add(3, np.full(DIM, 7.0))                            # the id is free again and gets a NEW row
    assert len(s) == 11 and s.get(3)[0] == 7.0 and s.alive_mask()[10] and not s.alive_mask()[3]


def test_dead_flags_survive_store_growth():
    s = VectorStore(2, capacity=2)
    s.add_batch([0, 1], np.zeros((2, 2)))
    s.delete(0)
    s.add_batch(list(range(2, 40)), np.zeros((38, 2)))     # forces several reallocations
    mask = s.alive_mask()
    assert len(mask) == 40 and not mask[0] and mask[1:].all()


def test_mask_conditions():
    s = VectorStore(1)
    meta = [{"lang": "en", "year": 2020}, {"lang": "fr", "year": 2021}, {"lang": "en", "year": 2022},
            {"year": 2023}, None]
    s.add_batch(list("abcde"), np.zeros((5, 1)), meta)
    assert s.mask({"lang": "en"}).tolist() == [True, False, True, False, False]       # equality
    assert s.mask({"lang": ["en", "fr"]}).tolist() == [True, True, True, False, False]  # membership
    assert s.mask({"year": lambda y: y >= 2021}).tolist() == [False, True, True, True, False]
    assert s.mask({"lang": "en", "year": 2022}).tolist() == [False, False, True, False, False]  # all must match
    assert s.mask(lambda m: m.get("year", 0) > 2021).tolist() == [False, False, True, True, False]
    assert not s.mask({"missing": 1}).any()                # a row without the field never matches
    s.delete("c")
    assert s.mask({"lang": "en"}).tolist() == [True, False, False, False, False]      # dead rows excluded
    with pytest.raises(TypeError):
        s.mask("lang=en")


def test_from_state_round_trip():
    s = VectorStore.from_state(2, ["a", "b", "a"], np.arange(6, dtype=np.float32).reshape(3, 2),
                               np.array([False, True, True]), [None, {"k": 1}, {"k": 2}])
    assert len(s) == 3 and s.n_alive == 2 and s.get("a")[0] == 4.0   # the live "a" is row 2, not row 0
    assert s.metadata_of("b") == {"k": 1}


# ----- search with a mask / with deletions, all indexes ---------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_masked_search_returns_only_permitted_rows_and_matches_brute_force(kind):
    x, q = data()
    s = store_of(x)
    allowed = np.random.default_rng(3).random(len(x)) < 0.3
    index = make(kind).build(s)
    rows, _ = index.search(q, 10, allowed)
    assert allowed[rows[rows >= 0]].all()
    # Index parameters make every index exact, so the filtered answer must equal the independent brute force.
    np.testing.assert_array_equal(rows, truth(x, q, allowed, 10))


def test_a_mask_does_not_change_the_score_of_the_rows_it_keeps():
    """Without re-ranking, IVF-PQ distances are approximate; filtering must only remove candidates, never
    pair a surviving code with another list's lookup table."""
    x, q = data()
    s = store_of(x)
    index = IVFPQIndex(nlist=8, nprobe=8, M=4, nbits=5, rerank=0, seed=1).build(s)
    full_rows, full_d = index.search(q, len(x))               # every row, with its approximate distance
    allowed = np.random.default_rng(8).random(len(x)) < 0.25
    rows, dists = index.search(q, 10, allowed)
    for qi in range(len(q)):
        score = dict(zip(full_rows[qi].tolist(), full_d[qi].tolist()))
        for r, d in zip(rows[qi], dists[qi]):
            assert d == pytest.approx(score[int(r)], rel=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_deleted_rows_are_never_returned_even_when_they_are_the_nearest(kind):
    x, q = data()
    s = store_of(x)
    index = make(kind).build(s)
    before, _ = index.search(q, 5)
    victims = sorted(set(before[:, 0].tolist()))           # every query's true nearest neighbour
    s.delete_batch(victims)
    after, _ = index.search(q, 5)
    assert not np.isin(after, victims).any()
    alive = s.alive_mask()
    np.testing.assert_array_equal(after, truth(x, q, alive, 5))


@pytest.mark.parametrize("kind", KINDS)
def test_mask_and_deletion_combine(kind):
    x, q = data()
    s = store_of(x)
    index = make(kind).build(s)
    s.delete_batch(list(range(0, 600, 3)))
    mask = np.arange(len(x)) < 300
    rows, _ = index.search(q, 7, mask)
    np.testing.assert_array_equal(rows, truth(x, q, mask & s.alive_mask(), 7))


@pytest.mark.parametrize("kind", KINDS)
def test_empty_permission_set_returns_nothing(kind):
    x, q = data()
    index = make(kind).build(store_of(x))
    rows, dists = index.search(q[:3], 5, np.zeros(len(x), dtype=bool))
    if kind == "flat":                                       # exact search returns fewer columns, never padding
        assert rows.shape == (3, 0) and dists.shape == (3, 0)
    else:                                                    # ANN indexes pad with row -1 / distance inf
        assert rows.shape == (3, 5) and (rows == -1).all() and np.isinf(dists).all()


@pytest.mark.parametrize("kind", KINDS)
def test_mask_must_have_one_entry_per_row(kind):
    x, q = data(100)
    index = make(kind).build(store_of(x))
    with pytest.raises(ValueError, match="mask must have shape"):
        index.search(q, 3, np.ones(50, dtype=bool))


def test_ivf_filter_works_on_both_scan_paths_and_without_list_copy():
    x, q = data(400, q=200)
    allowed = np.random.default_rng(5).random(len(x)) < 0.4
    for list_copy in (True, False):
        index = IVFIndex(nlist=4, nprobe=4, seed=1, list_copy=list_copy).build(store_of(x))
        for queries in (q[:2], q):                          # 2*4 < 4*4 -> one-by-one; 200*4 >= 16 -> batched
            rows, _ = index.search(queries, 6, allowed)
            np.testing.assert_array_equal(rows, truth(x, queries, allowed, 6))


def test_ivf_filter_with_few_probed_lists_pads_instead_of_leaking():
    x, q = data()
    s = store_of(x)
    index = IVFIndex(nlist=8, nprobe=1, seed=1).build(s)
    allowed = np.zeros(len(x), dtype=bool)
    allowed[:5] = True                                       # fewer permitted rows than k
    rows, dists = index.search(q, 10, allowed)
    assert ((rows == -1) | allowed[np.maximum(rows, 0)]).all()
    assert (rows[:, 5:] == -1).all() and np.isinf(dists[:, 5:]).all()


def test_cosine_filter():
    x, q = data()
    allowed = np.random.default_rng(2).random(len(x)) < 0.5
    for kind in ("flat", "ivf"):
        rows, _ = make(kind, "cosine").build(store_of(x)).search(q, 5, allowed)
        np.testing.assert_array_equal(rows, truth(x, q, allowed, 5, "cosine"))


# ----- sync (incremental insert) ---------------------------------------------------------------------------
def test_sync_is_idempotent_and_flat_needs_nothing():
    x, _ = data(100)
    s = store_of(x)
    flat = FlatIndex().build(s)
    assert flat.sync() is flat
    ivf = IVFIndex(nlist=4).build(s)
    before = (ivf.order.copy(), ivf.offsets.copy())
    ivf.sync()
    np.testing.assert_array_equal(ivf.order, before[0])
    np.testing.assert_array_equal(ivf.offsets, before[1])


def test_ivf_sync_puts_new_rows_in_their_nearest_list():
    x, q = data(500)
    s = store_of(x[:300])
    index = IVFIndex(nlist=8, nprobe=8, seed=1).build(s)
    old_order = index.order.copy()
    centroids = index.centroids.copy()
    s.add_batch(list(range(300, 500)), x[300:])
    index.sync()
    np.testing.assert_array_equal(index.centroids, centroids)       # nothing is retrained
    assert sorted(index.order) == list(range(500)) and index.offsets[-1] == 500
    labels = assign(x, centroids)
    for c in range(8):
        members = index.order[index.offsets[c]:index.offsets[c + 1]]
        assert (labels[members] == c).all()                          # every row sits in its nearest list
        assert set(members) == set(np.flatnonzero(labels == c))
        old = [r for r in members if r < 300]
        assert old == [r for r in old_order if r in set(old)]        # old rows keep their relative order
    np.testing.assert_array_equal(index.list_vectors, x[index.order])  # the list-ordered copy was refreshed
    rows, _ = index.search(q, 5)
    np.testing.assert_array_equal(rows, truth(x, q, np.ones(500, bool), 5))


def test_ivf_sync_uses_the_cosine_geometry_for_new_rows():
    x, _ = data(400)
    # Norms span six orders of magnitude, angles are untouched. Without normalising, a tiny vector is
    # 'nearest' to whichever centroid is shortest, whatever its direction; with it, direction decides.
    x = (x * 10 ** np.random.default_rng(4).uniform(-3, 3, (400, 1))).astype(np.float32)
    s = store_of(x[:250])
    index = IVFIndex("cosine", nlist=6, nprobe=6, seed=1).build(s)
    s.add_batch(list(range(250, 400)), x[250:])
    index.sync()
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    labels = assign(unit, index.centroids)                    # centroids live on the unit sphere
    for c in range(6):
        assert (labels[index.order[index.offsets[c]:index.offsets[c + 1]]] == c).all()


def test_ivfpq_sync_encodes_new_rows_with_the_existing_codebooks():
    x, q = data(500)
    s = store_of(x[:300])
    index = IVFPQIndex(nlist=8, nprobe=8, M=4, nbits=5, rerank=500, seed=1).build(s)
    codebooks = index.pq.codebooks.copy()
    s.add_batch(list(range(300, 500)), x[300:])
    index.sync()
    np.testing.assert_array_equal(index.pq.codebooks, codebooks)
    assert sorted(index.order) == list(range(500)) and index.codes.shape == (500, 4)
    # Each stored code must be the code of ITS OWN row's residual: re-encode independently and compare.
    labels = assign(x, index.centroids)
    expected = index.pq.encode(x - index.centroids[labels])
    np.testing.assert_array_equal(index.codes, expected[index.order])
    for c in range(8):
        assert (labels[index.order[index.offsets[c]:index.offsets[c + 1]]] == c).all()
    rows, _ = index.search(q, 5)
    np.testing.assert_array_equal(rows, truth(x, q, np.ones(500, bool), 5))


def test_hnsw_sync_gives_the_same_graph_as_building_everything_at_once():
    x, q = data(300)
    a = HNSWIndex(M=6, ef_construction=40, seed=3).build(store_of(x[:200]))
    s = a.store
    s.add_batch(list(range(200, 300)), x[200:])
    a.sync()
    b = HNSWIndex(M=6, ef_construction=40, seed=3).build(store_of(x))
    # Same seed -> same levels, same insertion order -> the same graph, link for link.
    assert a.levels == b.levels and a.links == b.links and (a.entry, a.max_level) == (b.entry, b.max_level)
    np.testing.assert_array_equal(a._stats, b._stats)
    np.testing.assert_array_equal(a.search(q, 5)[0], b.search(q, 5)[0])


def test_hnsw_sync_dot_metric_has_no_norms_to_extend():
    x, _ = data(80)
    index = HNSWIndex("dot", M=4, ef_construction=20, seed=0).build(store_of(x[:50]))
    index.store.add_batch(list(range(50, 80)), x[50:])
    index.sync()
    assert len(index.levels) == 80 and index._stats is None


@pytest.mark.parametrize("kind", ["ivf", "ivfpq", "hnsw"])
def test_every_synced_row_is_findable(kind):
    x, _ = data(400)
    s = store_of(x[:250])
    index = make(kind).build(s)
    s.add_batch(list(range(250, 400)), x[250:])
    index.sync()
    rows, dists = index.search(x[250:], 1)                   # each new vector's nearest neighbour is itself
    np.testing.assert_array_equal(rows[:, 0], np.arange(250, 400))
    # The matmul-expansion distance (|q|^2 + |x|^2 - 2q.x) is not exactly 0 for q == x: float32 cancellation
    # at squared norms of ~1e3 leaves ~4e-3. The row check above is the one that proves the row is indexed.
    assert (dists[:, 0] < 0.05).all()


def test_sync_before_build_is_an_error():
    for index in (IVFIndex(), IVFPQIndex(), HNSWIndex()):
        with pytest.raises(RuntimeError):
            index.sync()


# ----- persistence -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_save_load_keeps_deletions_and_metadata(kind, tmp_path):
    x, q = data(300)
    meta = [{"g": i % 3} for i in range(300)]
    s = store_of(x, meta)
    index = make(kind).build(s)
    s.delete_batch([5, 6, 7])
    s.add(6, x[0] + 1.0, {"g": 9})                            # id 6 is reused: dead row 6, live row 300
    index.sync()
    save_index(index, tmp_path / "i.npz")
    loaded = load_index(tmp_path / "i.npz")
    assert loaded.store.n_alive == 298 and len(loaded.store) == 301
    assert 5 not in loaded.store and loaded.store.get(6)[0] == pytest.approx(x[0, 0] + 1.0)
    assert loaded.store.metadata_of(6) == {"g": 9} and loaded.store.metadata_of(8) == {"g": 2}
    mask = loaded.store.mask({"g": 0})
    np.testing.assert_array_equal(index.search(q, 5, mask)[0], loaded.search(q, 5, mask)[0])
    assert not np.isin(loaded.search(q, 5)[0], [5, 7]).any()


def test_files_without_deletions_or_metadata_stay_in_the_old_format(tmp_path):
    x, _ = data(50)
    save_index(FlatIndex().build(store_of(x)), tmp_path / "old.npz")
    with np.load(tmp_path / "old.npz") as z:
        assert "alive" not in z.files
        assert "metadata" not in json.loads(str(z["meta"]))
    loaded = load_index(tmp_path / "old.npz")
    assert loaded.store.n_alive == 50 and loaded.store.alive_mask() is None


# ----- Collection ------------------------------------------------------------------------------------------------
def test_collection_workflow(tmp_path):
    x, q = data(300)
    c = Collection(DIM, IVFIndex(nlist=4, nprobe=4, seed=1))
    c.add([f"v{i}" for i in range(200)], x[:200], [{"half": i % 2} for i in range(200)])
    assert not c.built and len(c) == 200
    c.build()
    c.add([f"v{i}" for i in range(200, 300)], x[200:], [{"half": i % 2} for i in range(200, 300)])
    assert len(c) == 300
    hit = c.search(x[250], 1)[0][0]
    assert hit[0] == "v250" and hit[1] < 1e-3                 # inserted after build, found at once
    c.delete(["v250", "v1"])
    assert len(c) == 298 and "v250" not in [i for i, _ in c.search(x[250], 5)[0]]
    ids = [i for i, _ in c.search(q[0], 20, where={"half": 1})[0]]
    assert ids and all(int(i[1:]) % 2 == 1 for i in ids) and "v1" not in ids
    c.save(tmp_path / "c.npz")
    again = Collection.load(tmp_path / "c.npz")
    assert len(again) == 298 and again.search(q[0], 20, where={"half": 1}) == c.search(q[0], 20, where={"half": 1})


def test_collection_search_before_build_fails_clearly():
    c = Collection(DIM, FlatIndex())
    c.add([1], np.zeros((1, DIM)))
    with pytest.raises(RuntimeError, match="not built"):
        c.search(np.zeros(DIM), 1)


# ----- CLI -----------------------------------------------------------------------------------------------------------
def test_cli_add_delete_and_where(tmp_path, capsys):
    x, _ = data(120)
    np.save(tmp_path / "d.npy", x[:100])
    np.save(tmp_path / "more.npy", x[100:])
    (tmp_path / "m.json").write_text(json.dumps([{"lang": "en" if i % 2 else "fr", "year": 2000 + i % 5} for i in range(100)]))
    (tmp_path / "m2.json").write_text(json.dumps([{"lang": "en", "year": 2099}] * 20))
    idx = str(tmp_path / "i.npz")
    assert main(["build", "--vectors", str(tmp_path / "d.npy"), "--index", "ivf", "--nlist", "4", "--nprobe", "4",
                 "--metadata", str(tmp_path / "m.json"), "--out", idx]) == 0
    assert main(["add", "--index", idx, "--vectors", str(tmp_path / "more.npy"), "--metadata", str(tmp_path / "m2.json")]) == 0
    assert "added 20 vectors" in capsys.readouterr().out
    capsys.readouterr()
    assert main(["info", "--index", idx]) == 0
    assert "vectors=120 dim=16" in capsys.readouterr().out
    assert main(["delete", "--index", idx, "--id", "7", "--id", "110"]) == 0
    capsys.readouterr()
    assert main(["info", "--index", idx]) == 0
    out = capsys.readouterr().out
    assert "vectors=118" in out and "deleted=2" in out
    # a query equal to row 110 (deleted) must not return it; with --where year=2099 only inserted rows qualify
    np.save(tmp_path / "q.npy", x[110])
    assert main(["search", "--index", idx, "--query", str(tmp_path / "q.npy"), "-k", "5", "--where", "year=2099"]) == 0
    out = capsys.readouterr().out
    ids = [int(line.split("id=")[1].split()[0]) for line in out.splitlines()]
    assert ids and all(100 <= i < 120 and i != 110 for i in ids)
    assert main(["search", "--index", idx, "--id", "7", "-k", "1"]) == 1     # deleted id is unknown now
    assert main(["search", "--index", idx, "--id", "8", "-k", "1", "--where", "oops"]) == 1
    assert main(["delete", "--index", idx, "--id", "7"]) == 1                 # already deleted


def test_cli_info_reports_deleted_count(tmp_path, capsys):
    x, _ = data(30)
    np.save(tmp_path / "d.npy", x)
    idx = str(tmp_path / "i.npz")
    main(["build", "--vectors", str(tmp_path / "d.npy"), "--index", "flat", "--out", idx])
    main(["delete", "--index", idx, "--id", "0"])
    capsys.readouterr()
    main(["info", "--index", idx])
    out = capsys.readouterr().out
    assert "vectors=29" in out and "deleted=1" in out


def test_cli_add_text_ids_requires_ids_file(tmp_path, capsys):
    x, _ = data(20)
    np.save(tmp_path / "d.npy", x[:10])
    np.save(tmp_path / "more.npy", x[10:])
    (tmp_path / "ids.txt").write_text("\n".join(f"a{i}" for i in range(10)))
    (tmp_path / "ids2.txt").write_text("\n".join(f"b{i}" for i in range(10)))
    idx = str(tmp_path / "i.npz")
    main(["build", "--vectors", str(tmp_path / "d.npy"), "--ids", str(tmp_path / "ids.txt"), "--index", "flat", "--out", idx])
    assert main(["add", "--index", idx, "--vectors", str(tmp_path / "more.npy")]) == 1
    assert main(["add", "--index", idx, "--vectors", str(tmp_path / "more.npy"), "--ids", str(tmp_path / "ids2.txt")]) == 0
    assert main(["search", "--index", idx, "--id", "b3", "-k", "1"]) == 0
    assert "id=b3" in capsys.readouterr().out
