"""Ingestion pipeline: corpus -> embeddings -> IVF index on disk.

Layout of the data directory (all derived, safe to delete and rebuild):
    docs.jsonl        one {"doc_id", "category", "text"} per line
    embeddings.npy    (n, dim) float32, row i belongs to doc i; the expensive step, so cached
    index.npz         the saved IVFIndex (persistence format of the engine)
    manifest.json     what was built (model, counts, nlist, timings)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from app.corpus import Doc
from app.embedder import Embedder
from vectorforge import VectorStore
from vectorforge.index.ivf import IVFIndex
from vectorforge.persistence import save_index

DEFAULT_DIR = Path("app/data")


def default_nlist(n: int) -> int:
    """About sqrt(n) lists: each list then holds about sqrt(n) vectors."""
    return max(1, round(n ** 0.5))


def write_docs(docs: list[Doc], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"doc_id": d.doc_id, "category": d.category, "text": d.text}) + "\n")


def read_docs(path: Path) -> list[Doc]:
    with open(path, encoding="utf-8") as f:
        return [Doc(**json.loads(line)) for line in f]


def embed_corpus(docs: list[Doc], embedder: Embedder, cache: Path, batch_size: int = 64) -> np.ndarray:
    """Embed every doc, reusing `cache` when it matches the corpus size and dimension."""
    if cache.exists():
        cached = np.load(cache)
        if cached.shape == (len(docs), embedder.dim):
            return cached
    vectors = embedder.encode([d.text for d in docs], batch_size=batch_size)
    if vectors.shape != (len(docs), embedder.dim):
        raise ValueError(f"embedder returned {vectors.shape}, expected {(len(docs), embedder.dim)}")
    tmp = cache.with_name(cache.name + ".tmp.npy")
    np.save(tmp, vectors)
    tmp.replace(cache)
    return vectors


def ingest(docs: list[Doc], embedder: Embedder, data_dir: Path = DEFAULT_DIR,
           nlist: int | None = None, nprobe: int = 8, seed: int = 0) -> dict:
    """Run the full pipeline and return the manifest that was written."""
    if not docs:
        raise ValueError("nothing to ingest")
    data_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    write_docs(docs, data_dir / "docs.jsonl")
    vectors = embed_corpus(docs, embedder, data_dir / "embeddings.npy")
    t_embed = time.perf_counter() - t0

    store = VectorStore(embedder.dim, capacity=len(docs))
    store.add_batch([d.doc_id for d in docs], vectors)
    nlist = min(nlist or default_nlist(len(docs)), len(docs))
    t1 = time.perf_counter()
    index = IVFIndex("cosine", nlist=nlist, nprobe=min(nprobe, nlist), seed=seed).build(store)
    t_build = time.perf_counter() - t1
    save_index(index, data_dir / "index.npz")

    manifest = {"model": getattr(embedder, "model_name", type(embedder).__name__),
                "n_docs": len(docs), "dim": embedder.dim, "metric": "cosine",
                "nlist": nlist, "nprobe": index.nprobe,
                "embed_seconds": round(t_embed, 2), "index_build_seconds": round(t_build, 2)}
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="Build the semantic-search index over 20 Newsgroups.")
    p.add_argument("--limit", type=int, default=None, help="use only the first N cleaned posts")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--nlist", type=int, default=None)
    args = p.parse_args(argv)

    from app.corpus import load_newsgroups
    from app.embedder import SentenceTransformerEmbedder

    docs = load_newsgroups(args.limit)
    print(f"{len(docs)} documents after cleaning")
    print(json.dumps(ingest(docs, SentenceTransformerEmbedder(), args.data_dir, args.nlist), indent=2))


if __name__ == "__main__":
    main()
