"""Tests for the search interface, shell, CLI and held-out evaluation (fake embedder, tiny corpus)."""

import io
import json

import numpy as np
import pytest

from app import __main__ as cli
from app.evaluate import (heldout_eval, plot_heldout, run, same_topic, split_heldout, summary_markdown,
                          text_query_eval)
from app.ingest import ingest
from app.search import SemanticSearch, format_response
from app_helpers import FakeEmbedder, make_docs
from vectorforge import VectorStore
from vectorforge.index.flat import FlatIndex
from vectorforge.persistence import save_index


@pytest.fixture
def data_dir(tmp_path):
    ingest(make_docs(60), FakeEmbedder(), tmp_path, nlist=4, nprobe=2)
    return tmp_path


@pytest.fixture
def search(data_dir):
    return SemanticSearch.load(data_dir, FakeEmbedder())


def test_load_missing_data_names_the_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="app.ingest"):
        SemanticSearch.load(tmp_path)


def test_load_rejects_a_flat_index_file(tmp_path):
    docs, emb = make_docs(10), FakeEmbedder()
    store = VectorStore(emb.dim)
    store.add_batch([d.doc_id for d in docs], emb.encode([d.text for d in docs]))
    save_index(FlatIndex("cosine").build(store), tmp_path / "index.npz")
    (tmp_path / "docs.jsonl").write_text("")
    with pytest.raises(TypeError, match="IVFIndex"):
        SemanticSearch.load(tmp_path)


def test_docs_must_match_the_index(data_dir):
    good = SemanticSearch.load(data_dir, FakeEmbedder())
    with pytest.raises(ValueError, match="docs"):
        SemanticSearch(good.index, good.docs[:-1])
    with pytest.raises(ValueError, match="ordered"):
        SemanticSearch(good.index, good.docs[::-1])


def test_search_ranks_by_similarity_and_finds_the_right_topic(search):
    resp = search.search("rocket launch to the moon", k=5, nprobe=4)
    sims = [h.similarity for h in resp.hits]
    assert [h.rank for h in resp.hits] == [1, 2, 3, 4, 5]
    assert sims == sorted(sims, reverse=True)
    assert {h.category for h in resp.hits} == {"space"}
    assert resp.mode == "ivf" and resp.nprobe == 4
    assert resp.embed_ms >= 0 and resp.search_ms >= 0


def test_full_probe_equals_exact_search(search):
    ivf = search.search("engine brake wheel", k=7, nprobe=4)  # nprobe == nlist
    exact = search.search("engine brake wheel", k=7, exact=True)
    assert exact.mode == "exact" and exact.nprobe is None
    assert [h.doc_id for h in ivf.hits] == [h.doc_id for h in exact.hits]
    assert search.overlap(ivf, exact) == 1.0


def test_nprobe_is_clamped_to_nlist_and_overlap_in_range(search):
    resp = search.search("rocket", k=5, nprobe=999)
    assert resp.nprobe == 4
    low = search.search("rocket", k=5, nprobe=1)
    assert 0.0 <= search.overlap(low, search.search("rocket", k=5, exact=True)) <= 1.0


@pytest.mark.parametrize("kwargs", [{"query": "  "}, {"query": "x", "k": 0}, {"query": "x", "nprobe": 0}])
def test_search_validates_input(search, kwargs):
    with pytest.raises(ValueError):
        search.search(**kwargs)


def test_embedder_dimension_mismatch_is_caught(data_dir):
    class Wrong(FakeEmbedder):
        dim = 16

    with pytest.raises(ValueError, match="dim"):
        SemanticSearch.load(data_dir, Wrong()).search("rocket")


def test_format_response_shows_mode_category_and_timings(search):
    text = format_response(search.search("rocket", k=2, nprobe=2), snippet=40)
    assert "IVF, nprobe=2" in text and "[space]" in text and "embedding" in text
    assert "exact (brute force)" in format_response(search.search("rocket", k=2, exact=True))


def test_shell_commands_and_queries(search):
    out = io.StringIO()
    cli.run_shell(search, [":k 2", ":nprobe 3", "rocket launch", ":exact on", "rocket launch", ":help", ":quit",
                           "never reached"], out)
    text = out.getvalue()
    assert text.count("Query:") == 2 and "never reached" not in text
    assert "IVF, nprobe=3" in text and "exact (brute force)" in text and ":compare" in text
    assert text.count("  1. ") == 2 and "  3. " not in text  # k = 2


def test_shell_reports_bad_input_and_keeps_going(search):
    out = io.StringIO()
    cli.run_shell(search, [":nprobe 0", ":k abc", ":bogus", ":exact maybe", "rocket"], out)
    text = out.getvalue()
    assert text.count("error:") == 4 and "Query:" in text


def test_shell_compare_prints_overlap(search):
    out = io.StringIO()
    cli.run_shell(search, [":compare on", "rocket launch"], out)
    assert "vs exact:" in out.getvalue()


def test_cli_missing_data_returns_error_code(tmp_path, capsys):
    assert cli.main(["--data-dir", str(tmp_path / "nope"), "search", "hello"]) == 2
    assert "app.ingest" in capsys.readouterr().err


def test_split_heldout_is_disjoint_complete_and_seeded():
    index, held = split_heldout(100, 20, seed=3)
    assert len(held) == 20 and set(index).isdisjoint(held) and set(index) | set(held) == set(range(100))
    assert np.array_equal(held, split_heldout(100, 20, seed=3)[1])
    for bad in (0, 100):
        with pytest.raises(ValueError):
            split_heldout(100, bad)


def test_same_topic_counts_padding_as_a_miss():
    labels = np.array(["a", "b", "a"])
    rows = np.array([[0, 2, -1], [1, 1, 1]])
    assert same_topic(rows, labels, np.array(["a", "b"])) == pytest.approx((2 + 3) / 6)


def eval_inputs(n=60):
    docs = make_docs(n)
    return FakeEmbedder().encode([d.text for d in docs]), [d.category for d in docs]


def test_heldout_eval_full_probe_is_exact_and_skips_oversized_nprobe():
    emb, cats = eval_inputs()
    res = heldout_eval(emb, cats, [1, 2, 4, 99], k=5, n_heldout=10, repeats=1, nlist=4)
    assert [r["nprobe"] for r in res["ivf"]] == [1, 2, 4]
    assert res["ivf"][-1]["recall"] == 1.0 and res["ivf"][-1]["fraction_scanned"] == 1.0
    assert res["config"]["n_index"] == 50 and res["config"]["n_heldout"] == 10
    assert res["exact"]["speedup"] == 1.0 and res["exact"]["same_topic"] > 0.9
    with pytest.raises(ValueError):
        heldout_eval(emb, cats[:-1], [1], n_heldout=10)


def test_text_query_eval_returns_fractions(search):
    res = text_query_eval(search, k=3, nprobe=4)
    assert len(res["queries"]) == 14
    for key in ("mean_ivf_on_topic", "mean_exact_on_topic", "mean_overlap_with_exact"):
        assert 0.0 <= res[key] <= 1.0
    assert res["mean_overlap_with_exact"] == 1.0  # nprobe == nlist


def test_run_writes_results_summary_and_plot(data_dir, tmp_path):
    out = tmp_path / "res"
    res = run(data_dir, out, n_heldout=10, nprobes=(1, 4), text_queries=False, repeats=1)
    assert json.loads((out / "heldout.json").read_text())["config"] == res["config"]
    assert "| nprobe |" in (out / "summary.md").read_text()
    assert (out / "recall_vs_latency.png").stat().st_size > 1000


def test_summary_markdown_includes_text_queries_section(search):
    emb, cats = eval_inputs()
    res = heldout_eval(emb, cats, [2], k=5, n_heldout=10, repeats=1, nlist=4)
    md = summary_markdown(res, text_query_eval(search, k=3, nprobe=4))
    assert "Hand-written text queries" in md and "how do rockets reach orbit" in md
