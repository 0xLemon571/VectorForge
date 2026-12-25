"""Tests for the semantic-search application pipeline, using a fake embedder (no torch needed)."""

import json

import numpy as np
import pytest

from app.corpus import clean
from app.ingest import default_nlist, embed_corpus, ingest, read_docs
from app_helpers import FakeEmbedder, make_docs
from vectorforge.persistence import load_index


def test_clean_drops_short_and_duplicates_and_renumbers():
    long = "x" * 60
    docs = clean(["tiny", long, long, f"  {long}\n\n y "], ["a", "b", "c", "d"])
    assert [d.category for d in docs] == ["b", "d"]
    assert [d.doc_id for d in docs] == [0, 1]
    assert "\n" not in docs[1].text


def test_clean_rejects_length_mismatch():
    with pytest.raises(ValueError):
        clean(["a"], [])


def test_default_nlist_is_sqrt():
    assert default_nlist(10_000) == 100
    assert default_nlist(1) == 1


def test_embedding_cache_is_reused_and_invalidated_on_size_change(tmp_path):
    docs, emb = make_docs(20), FakeEmbedder()
    first = embed_corpus(docs, emb, tmp_path / "e.npy")
    again = embed_corpus(docs, emb, tmp_path / "e.npy")
    assert emb.calls == 1 and np.array_equal(first, again)
    embed_corpus(docs[:10], emb, tmp_path / "e.npy")  # corpus changed -> recompute
    assert emb.calls == 2


def test_ingest_writes_all_artifacts_and_index_answers_queries(tmp_path):
    docs, emb = make_docs(60), FakeEmbedder()
    manifest = ingest(docs, emb, tmp_path, nlist=4, nprobe=4)
    assert manifest["n_docs"] == 60 and manifest["nlist"] == 4 and manifest["dim"] == emb.dim
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    assert read_docs(tmp_path / "docs.jsonl") == docs

    index = load_index(tmp_path / "index.npz")
    rows, _ = index.search(emb.encode(["rocket launch to the moon"]), k=5)
    cats = [docs[i].category for i in index.store.ids_for(rows)[0]]
    assert cats == ["space"] * 5  # nprobe == nlist, so exact; the query is about space


def test_ingest_rejects_empty_corpus(tmp_path):
    with pytest.raises(ValueError):
        ingest([], FakeEmbedder(), tmp_path)


def test_ingest_rejects_wrong_embedding_shape(tmp_path):
    class Bad(FakeEmbedder):
        def encode(self, texts, batch_size=64):
            return super().encode(texts)[:-1]

    with pytest.raises(ValueError):
        ingest(make_docs(10), Bad(), tmp_path)
