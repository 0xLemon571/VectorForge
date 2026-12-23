"""Tests for the semantic-search application pipeline, using a fake embedder (no torch needed)."""

import json
import zlib

import numpy as np
import pytest

from app.corpus import Doc, clean
from app.ingest import default_nlist, embed_corpus, ingest, read_docs
from vectorforge.persistence import load_index


class FakeEmbedder:
    """Deterministic bag-of-words hashing: texts sharing words get similar vectors."""

    dim = 32
    model_name = "fake"

    def __init__(self):
        self.calls = 0

    def encode(self, texts, batch_size=64):
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, zlib.crc32(w.encode()) % self.dim] += 1
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out


def make_docs(n=60):
    topics = {"space": "rocket orbit launch satellite nasa moon", "cars": "engine brake wheel gearbox tire road"}
    docs = []
    for i in range(n):
        cat = "space" if i % 2 == 0 else "cars"
        docs.append(Doc(i, cat, f"{topics[cat]} post number {i} with some filler words to be long enough"))
    return docs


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
    assert manifest["n_docs"] == 60 and manifest["nlist"] == 4 and manifest["dim"] == 32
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
