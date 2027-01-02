"""End-to-end regression (Day 15): every index through the whole life cycle, and the README run as written.

The unit tests check each piece alone. These check that the pieces still work together, in the order a user
meets them: build, search, save, load, insert, delete, filter, search on threads, and the CLI commands the README
prints. Ground truth is an independent brute force written here (it shares no code with the library), so a bug in
the library's own distance code cannot hide behind itself.
"""

import json
import re
import shlex
from pathlib import Path

import numpy as np
import pytest

from vectorforge.cli import main
from vectorforge.collection import Collection
from vectorforge.index import FlatIndex, HNSWIndex, IVFIndex, IVFPQIndex
from vectorforge.parallel import parallel_search

ROOT = Path(__file__).resolve().parent.parent
DIM = 16
KINDS = ["flat", "ivf", "ivfpq", "hnsw"]
METRICS = ["euclidean", "cosine", "dot"]


def make(kind, metric):
    """An index that is exact when the whole index is probed (same recipe as test_dynamic)."""
    if kind == "flat":
        return FlatIndex(metric)
    if kind == "ivf":
        return IVFIndex(metric, nlist=8, nprobe=8, seed=1)
    if kind == "ivfpq":
        return IVFPQIndex(metric, nlist=8, nprobe=8, M=4, nbits=5, rerank=500, seed=1)
    return HNSWIndex(metric, M=8, ef_construction=100, ef_search=700, seed=1)


def dataset(n=600, q=20, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, (8, DIM))
    x = (centres[rng.integers(8, size=n)] + rng.normal(0, 1, (n, DIM))).astype(np.float32)
    qs = (centres[rng.integers(8, size=q)] + rng.normal(0, 1, (q, DIM))).astype(np.float32)
    meta = [{"lang": "en" if i % 3 else "fr", "year": 2020 + i % 5} for i in range(n)]
    return x, qs, meta


def truth(x, queries, keep, k, metric):
    """Ids (row numbers) of the k nearest among the rows where `keep` is true; plain NumPy, float64."""
    rows = np.flatnonzero(keep)
    xs = x[rows].astype(np.float64)
    out = []
    for q in queries.astype(np.float64):
        if metric == "euclidean":
            d = ((xs - q) ** 2).sum(1)
        elif metric == "cosine":
            d = 1 - (xs @ q) / (np.linalg.norm(xs, axis=1) * np.linalg.norm(q))
        else:
            d = -(xs @ q)
        out.append(set(rows[np.argsort(d, kind="stable")[:k]].tolist()))
    return out


def check(c, x, queries, keep, k, metric, where=None, label="", min_recall=1.0):
    """Collection.search returns the true neighbours, nearest first, and never a removed or filtered-out row.

    With min_recall == 1 every query must return exactly the true set. A lower bound is used only where a documented
    limitation of the index makes exactness impossible (see `test_hnsw_dot_...`).
    """
    want = truth(x, queries, keep, k, metric)
    got = c.search(queries, k=k, where=where)
    allowed = set(np.flatnonzero(keep).tolist())
    hit = 0
    for g, w in zip(got, want):
        ids = [int(i.split("-")[1]) for i, _ in g]
        assert set(ids) <= allowed, f"{label}: returned a deleted or filtered-out row"
        assert len(ids) == len(w), f"{label}: returned {len(ids)} results, expected {len(w)}"
        dists = [d for _, d in g]
        assert dists == sorted(dists), f"{label}: not sorted nearest first"
        if min_recall == 1.0:
            assert set(ids) == w, label
        hit += len(set(ids) & w)
    assert hit / sum(len(w) for w in want) >= min_recall, f"{label}: recall {hit / sum(len(w) for w in want):.3f}"


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("kind", KINDS)
def test_life_cycle_matches_an_independent_brute_force_at_every_stage(kind, metric, tmp_path):
    x, qs, meta = dataset()
    ids = [f"doc-{i}" for i in range(len(x))]
    keep = np.zeros(len(x), dtype=bool)
    k = 10

    # stage 1: build on the first 400
    c = Collection(DIM, make(kind, metric))
    c.add(ids[:400], x[:400], meta[:400])
    c.build()
    keep[:400] = True
    check(c, x, qs, keep, k, metric, label="after build")

    # stage 2: save, load, and the loaded copy gives the same answers to the bit
    path = tmp_path / "c.npz"
    c.save(path)
    c2 = Collection.load(path)
    r1, d1 = c.index.search(qs, k)
    r2, d2 = c2.index.search(qs, k)
    assert np.array_equal(r1, r2) and np.array_equal(d1, d2)

    # stage 3: insert 200 more into the loaded copy (indexed without retraining)
    c2.add(ids[400:], x[400:], meta[400:])
    keep[:] = True
    check(c2, x, qs, keep, k, metric, label="after insert")

    # stage 4: delete 60 rows, spread over old and new
    gone = list(range(0, 600, 10))
    c2.delete([ids[i] for i in gone])
    keep[gone] = False
    assert len(c2) == 540
    check(c2, x, qs, keep, k, metric, label="after delete")

    # stage 5: filter (a value, a predicate, and both) on top of the deletions. HNSW with `dot` is the one documented
    # exception: its graph leaves some nodes unreachable (DESIGN.md 17.3), which only a filter can expose, so it gets a
    # recall bound (measured 0.993-1.000 over four seeds, 100 queries) instead of exact equality.
    floor = 0.95 if (kind, metric) == ("hnsw", "dot") else 1.0
    fr = np.array([m["lang"] == "fr" for m in meta])
    check(c2, x, qs, keep & fr, k, metric, where={"lang": "fr"}, label="filter value", min_recall=floor)
    recent = np.array([m["year"] >= 2023 for m in meta])
    check(c2, x, qs, keep & recent & ~fr, k, metric, where={"year": lambda y: y >= 2023, "lang": "en"},
          label="filter predicate + value", min_recall=floor)

    # stage 6: save again, reload, deletions and metadata survived; answers unchanged
    c2.save(path)
    c3 = Collection.load(path)
    assert len(c3) == 540
    check(c3, x, qs, keep & fr, k, metric, where={"lang": "fr"}, label="reloaded", min_recall=floor)

    # stage 7: the threaded path returns the serial rows for the same mask, and never a removed row
    mask = c3.store.mask({"lang": "fr"})
    serial = c3.index.search(qs, k, mask)
    threaded = parallel_search(c3.index, qs, k, workers=3, mask=mask, chunk=7)
    assert np.array_equal(serial[0], threaded[0])
    np.testing.assert_allclose(serial[1], threaded[1], rtol=1e-5)
    allowed = set(np.flatnonzero(keep & fr).tolist())
    assert {int(r) for r in threaded[0].ravel() if r >= 0} <= allowed


@pytest.mark.parametrize("kind", KINDS)
def test_everything_deleted_or_filtered_away_returns_nothing(kind):
    x, qs, meta = dataset(n=200, q=3)
    c = Collection(DIM, make(kind, "euclidean"))
    c.add([f"doc-{i}" for i in range(200)], x, meta)
    c.build()
    assert c.search(qs, k=5, where={"lang": "nowhere"}) == [[], [], []]
    c.delete([f"doc-{i}" for i in range(200)])
    assert len(c) == 0 and c.search(qs, k=5) == [[], [], []]


@pytest.mark.parametrize("kind", ["flat", "ivf", "hnsw"])
def test_a_single_vector_index_works(kind):
    v = np.ones((1, DIM), dtype=np.float32)
    idx = {"flat": FlatIndex(), "ivf": IVFIndex(nlist=1, nprobe=1), "hnsw": HNSWIndex(M=4, ef_construction=10, ef_search=10)}[kind]
    c = Collection(DIM, idx)
    c.add(["only"], v)
    c.build()
    assert [i for i, _ in c.search(v, k=3)[0]] == ["only"]


def test_ivfpq_needs_enough_training_vectors_and_says_so():
    c = Collection(DIM, IVFPQIndex(nlist=1, nprobe=1, M=4, nbits=2))
    c.add(["only"], np.ones((1, DIM), dtype=np.float32))
    with pytest.raises(ValueError, match="at least 4 training vectors"):
        c.build()


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_hnsw_graph_reaches_every_node_for_true_metrics(metric):
    """Bottom layer: every node can be reached from the entry point (a node that cannot is never returned)."""
    from vectorforge import VectorStore
    x, _, _ = dataset(n=1500)
    s = VectorStore(DIM)
    s.add_batch(list(range(len(x))), x)
    h = make("hnsw", metric).build(s)
    seen, stack = {h.entry}, [h.entry]
    while stack:
        for v in h.links[stack.pop()][0]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    assert len(seen) == len(x)


def test_hnsw_dot_unfiltered_search_is_still_accurate():
    """`dot` is not a metric: HNSW leaves some nodes unreachable (measured 9-20 of 600, 330-420 of 2,000). They are
    nodes that are never a top dot-product neighbour, so unfiltered search is unaffected (measured recall 1.000 at
    ef_search 50-700, 100 queries); a filter can expose them (DESIGN.md section 17.3)."""
    from vectorforge import VectorStore
    x, qs, _ = dataset(n=2000, q=60)
    s = VectorStore(DIM)
    s.add_batch(list(range(len(x))), x)
    h = HNSWIndex("dot", M=8, ef_construction=100, ef_search=50, seed=1).build(s)
    rows, _ = h.search(qs, 10)
    want = truth(x, qs, np.ones(len(x), dtype=bool), 10, "dot")
    recall = np.mean([len(set(r.tolist()) & w) / 10 for r, w in zip(rows, want)])
    assert recall >= 0.99


# ----- the README, run as written --------------------------------------------------------------------
def readme_blocks(language):
    text = (ROOT / "README.md").read_text()
    return re.findall(rf"```{language}\n(.*?)```", text, flags=re.S)


def test_readme_library_example_runs():
    block = next(b for b in readme_blocks("python") if "IVFIndex(metric=\"cosine\"" in b)
    ns = {}
    exec(compile(block, "README:library", "exec"), ns)
    assert len(ns["rows"]) == 1 and ns["rows"].shape == (1, 5)
    assert len(ns["store"].ids_for(ns["rows"])[0]) == 5


def test_readme_collection_example_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    block = next(b for b in readme_blocks("python") if "Collection(dim=128" in b)
    # the snippet writes `...` for "more of the same" and names its inputs; give it real ones
    block = block.replace('metadata=[{"lang": "en", "year": 2024}, ...]', 'metadata=[{"lang": "en", "year": 2024}] * len(ids)')
    assert '}, ...]' not in block
    rng = np.random.default_rng(0)
    ns = {"ids": [f"doc-{i}" for i in range(400)], "vectors": rng.random((400, 128), dtype=np.float32),
          "more_ids": [f"new-{i}" for i in range(50)], "more_vectors": rng.random((50, 128), dtype=np.float32),
          "query": rng.random(128, dtype=np.float32), "queries": rng.random((30, 128), dtype=np.float32)}
    exec(compile(block, "README:collection", "exec"), ns)
    rows, dists = ns["rows"], ns["dists"]
    assert rows.shape == (30, 10) and dists.shape == (30, 10)
    assert "doc-17" not in {ns["c"].store.ids[r] for r in rows.ravel() if r >= 0}      # it was deleted in the snippet


def test_every_readme_cli_command_runs_and_does_what_it_says(tmp_path, monkeypatch, capsys):
    """Each `python -m vectorforge ...` line of the README, in order, on small real files."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 3, (6, 128))
    make_rows = lambda n: (centres[rng.integers(6, size=n)] + rng.normal(0, 1, (n, 128))).astype(np.float32)
    np.save("data.npy", make_rows(1200))
    np.save("more.npy", make_rows(30))
    Path("meta.json").write_text(json.dumps([{"lang": "en" if i % 2 else "fr", "year": 2023 + i % 2} for i in range(1200)]))
    Path("more_meta.json").write_text(json.dumps([{"lang": "en", "year": 2024}] * 30))

    lines = [l.strip() for b in readme_blocks("bash") for l in b.splitlines()
             if l.strip().startswith(".venv/bin/python -m vectorforge ")]
    assert len(lines) == 11, "the README CLI block changed: update this test to cover the new commands"
    outputs = {}
    for line in lines:
        argv = shlex.split(line)[3:]               # drop `.venv/bin/python -m vectorforge`
        capsys.readouterr()
        assert main(argv) == 0, line
        outputs[line] = capsys.readouterr().out

    def out(fragment):
        return next(o for l, o in outputs.items() if fragment in l)

    assert "built IVFIndex over 1200 vectors" in out("--metric cosine")
    assert "type=IVFIndex metric=cosine vectors=1200 dim=128" in out("info")
    assert "built IVFPQIndex" in out("--index ivfpq") and "built HNSWIndex" in out("--index hnsw")
    # filtered search: every hit satisfies lang=en and year=2024, i.e. odd rows (i % 2 == 1 gives en and 2024)
    hits = [int(m) for m in re.findall(r"id=(\d+)", out("--where lang=en")) ]
    assert hits and all(h % 2 == 1 for h in hits)
    assert "added 30 vectors" in out("add    --index") and "(1230 live)" in out("add    --index")
    assert "deleted 2 vectors" in out("delete") and "(1228 live)" in out("delete")
    # the saved file, not just the command's printout, reflects the add and the delete: reload index.npz (built by the
    # README's second `build`, then filtered-searched, added to and deleted from)
    from vectorforge.persistence import load_index
    saved = load_index("index.npz")
    assert saved.store.n_alive == 1228 and 42 not in saved.store and 43 not in saved.store
    assert 1200 in saved.store                                   # first added vector: ids continue after 1199
    saved.nprobe = saved.nlist                                   # probe every list so only "was it indexed?" matters
    rows, _ = saved.search(saved.store.get(1200), 1)
    assert saved.store.ids[rows[0][0]] == 1200                   # indexed by `add` (sync ran before the save)
    # the searches by id find the vector itself first (distance ~0) for every index type
    for line, o in outputs.items():
        if " search " in line and "--where" not in line:
            assert re.search(r"^\s*1\s+id=42\s", o, flags=re.M), line


@pytest.mark.parametrize("kind", ["ivf", "ivfpq", "hnsw"])
def test_cli_results_equal_library_results_for_the_same_saved_file(kind, tmp_path, monkeypatch, capsys):
    """The CLI is a thin wrapper: its hits for a saved index equal `load_index(...).search` for the same query."""
    from vectorforge.persistence import load_index
    monkeypatch.chdir(tmp_path)
    x, _, _ = dataset(n=300)
    np.save("d.npy", x)
    extra = {"ivf": ["--nlist", "8", "--nprobe", "3"], "ivfpq": ["--nlist", "8", "--nprobe", "3", "--pq-m", "4", "--nbits", "5",
                                                                   "--rerank", "50"],
             "hnsw": ["--M", "8", "--ef-construction", "60", "--ef-search", "40"]}[kind]
    assert main(["build", "--vectors", "d.npy", "--index", kind, "--out", "i.npz", *extra]) == 0
    capsys.readouterr()
    assert main(["search", "--index", "i.npz", "--id", "7", "-k", "8"]) == 0
    cli = [(int(a), float(b)) for a, b in re.findall(r"id=(\d+)\s+distance=([0-9.]+)", capsys.readouterr().out)]
    idx = load_index("i.npz")
    rows, dists = idx.search(idx.store.get(7), 8)
    lib = list(zip([int(idx.store.ids[r]) for r in rows[0]], dists[0]))
    assert [i for i, _ in cli] == [i for i, _ in lib]
    np.testing.assert_allclose([d for _, d in cli], [d for _, d in lib], atol=1e-5)
