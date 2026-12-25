"""Query side of the application: text in, ranked posts out.

    app = SemanticSearch.load()                       # reads app/data/ written by app.ingest
    resp = app.search("how do rockets reach orbit", k=5, nprobe=8)
    resp = app.search("...", exact=True)              # brute force, for comparison

The timings separate the two costs of a query: turning text into a vector (the neural model)
and finding its neighbours (the VectorForge index). The model dominates; see DESIGN.md.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

from app.corpus import Doc
from app.embedder import Embedder
from app.ingest import DEFAULT_DIR, read_docs
from vectorforge.index.flat import FlatIndex
from vectorforge.index.ivf import IVFIndex
from vectorforge.persistence import load_index
from vectorforge.store import VectorStore


@dataclass(frozen=True)
class Hit:
    rank: int            # 1 = best
    doc_id: int
    category: str
    similarity: float    # cosine similarity = 1 - cosine distance
    text: str


@dataclass(frozen=True)
class SearchResponse:
    query: str
    mode: str            # "ivf" or "exact"
    nprobe: int | None   # lists probed (None for exact search)
    hits: list[Hit]
    embed_ms: float      # query text -> vector
    search_ms: float     # vector -> neighbours (the VectorForge part)


class SemanticSearch:
    def __init__(self, index: IVFIndex, docs: list[Doc], embedder: Embedder | None = None):
        if index.store is None or index.centroids is None:
            raise ValueError("the index has not been built")
        if len(docs) != len(index.store):
            raise ValueError(f"{len(docs)} docs but the index holds {len(index.store)} vectors")
        if any(d.doc_id != i for i, d in enumerate(docs)):
            raise ValueError("docs must be ordered by doc_id (the id stored in the index)")
        self.index = index
        self.store: VectorStore = index.store
        self.nlist = len(index.centroids)
        self.docs = docs
        self._embedder = embedder
        self._flat: FlatIndex | None = None

    @classmethod
    def load(cls, data_dir: Path = DEFAULT_DIR, embedder: Embedder | None = None) -> "SemanticSearch":
        data_dir = Path(data_dir)
        for name in ("index.npz", "docs.jsonl"):
            if not (data_dir / name).exists():
                raise FileNotFoundError(f"{data_dir / name} not found; run `python -m app.ingest` first")
        index = load_index(data_dir / "index.npz")
        if not isinstance(index, IVFIndex):
            raise TypeError(f"{data_dir / 'index.npz'} holds a {type(index).__name__}, expected an IVFIndex")
        return cls(index, read_docs(data_dir / "docs.jsonl"), embedder)

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:  # loading the model takes seconds, so only when first needed
            from app.embedder import SentenceTransformerEmbedder

            self._embedder = SentenceTransformerEmbedder()
        if self._embedder.dim != self.store.dim:
            raise ValueError(f"embedder dim {self._embedder.dim} != index dim {self.store.dim}")
        return self._embedder

    def warmup(self) -> None:
        """Load the model and run one throw-away query on both indexes, so that later timings show
        steady-state cost instead of one-off start-up (model load, first-call caching)."""
        self.search("warm up", k=1)
        self.search("warm up", k=1, exact=True)

    def embed(self, query: str) -> np.ndarray:
        if not query.strip():
            raise ValueError("query is empty")
        return self.embedder.encode([query])

    def search(self, query: str, k: int = 5, nprobe: int | None = None, exact: bool = False) -> SearchResponse:
        if k < 1:
            raise ValueError("k must be >= 1")
        if nprobe is not None and nprobe < 1:
            raise ValueError("nprobe must be >= 1")
        t0 = time.perf_counter()
        vec = self.embed(query)
        t1 = time.perf_counter()
        if exact:
            if self._flat is None:
                self._flat = FlatIndex("cosine").build(self.store)
            rows, dist = self._flat.search(vec, k)
            used = None
        else:
            if nprobe is not None:
                self.index.nprobe = nprobe  # search-time parameter; one build serves any value
            rows, dist = self.index.search(vec, k)
            used = min(self.index.nprobe, self.nlist)
        t2 = time.perf_counter()

        hits = []
        for rank, (doc_id, d) in enumerate(zip(self.store.ids_for(rows)[0], dist[0]), start=1):
            doc = self.docs[cast(int, doc_id)]  # ids are doc positions (checked in __init__)
            hits.append(Hit(rank, doc.doc_id, doc.category, float(1.0 - d), doc.text))
        return SearchResponse(query, "exact" if exact else "ivf", used, hits,
                              (t1 - t0) * 1e3, (t2 - t1) * 1e3)

    def overlap(self, a: SearchResponse, b: SearchResponse) -> float:
        """Fraction of `a`'s hits that `b` also returned (per-query recall when b is exact)."""
        ids_a, ids_b = {h.doc_id for h in a.hits}, {h.doc_id for h in b.hits}
        return len(ids_a & ids_b) / max(len(ids_a), 1)


def format_response(resp: SearchResponse, snippet: int = 160) -> str:
    mode = "exact (brute force)" if resp.mode == "exact" else f"IVF, nprobe={resp.nprobe}"
    lines = [f'Query: "{resp.query}"   [{mode}]']
    for h in resp.hits:
        text = h.text if len(h.text) <= snippet else h.text[: snippet - 3].rstrip() + "..."
        lines.append(f"  {h.rank}. {h.similarity:.3f}  [{h.category}]  {text}")
    lines.append(f"  embedding {resp.embed_ms:.1f} ms + index search {resp.search_ms:.2f} ms")
    return "\n".join(lines)
