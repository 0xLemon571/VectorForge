"""Collection: a store and an index used together, with insert, delete and filtered search (Day 13).

    c = Collection(dim=128, index=IVFIndex("cosine", nlist=64))
    c.add(ids, vectors, metadata=[{"lang": "en"}, ...])
    c.build()                                   # first batch: train the index
    c.add(more_ids, more_vectors)               # later batches are indexed incrementally (index.sync)
    c.delete(["a", "b"])                        # tombstones: never returned again
    c.search(query, k=5, where={"lang": "en"})  # -> [[(id, distance), ...]]

The class only wires things together: the store owns vectors, ids, metadata and tombstones; the index owns
the search structure. Everything here is also reachable without it (store.add_batch, index.sync, store.mask).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Hashable, Sequence

import numpy as np

from vectorforge.index.base import Index
from vectorforge.persistence import load_index, save_index
from vectorforge.store import VectorStore


class Collection:
    def __init__(self, dim: int, index: Index):
        self.store = VectorStore(dim)
        self.index = index

    @property
    def built(self) -> bool:
        return self.index.store is not None

    def __len__(self) -> int:
        return self.store.n_alive

    def build(self) -> "Collection":
        """Train / build the index over everything added so far (needed once, before the first search)."""
        self.index.build(self.store)
        return self

    def add(self, ids: Sequence[Hashable], vectors: np.ndarray, metadata: Sequence[dict | None] | None = None) -> None:
        """Store the vectors; if the index is already built, index them too (see `Index.sync` for the cost)."""
        self.store.add_batch(ids, vectors, metadata)
        if self.built:
            self.index.sync()

    def delete(self, ids: Sequence[Hashable]) -> None:
        """Tombstone the ids. Space is not reclaimed (see DESIGN.md section 15)."""
        self.store.delete_batch(list(ids))

    def search(self, queries: np.ndarray, k: int = 10, where: dict | Callable[[dict], bool] | None = None
               ) -> list[list[tuple[Hashable, float]]]:
        """Nearest ids with distances for every query, optionally only among rows matching `where`."""
        mask = None if where is None else self.store.mask(where)
        rows, dists = self.index.search(queries, k, mask)
        return [[(self.store.ids[r], float(d)) for r, d in zip(rr, dd) if r >= 0] for rr, dd in zip(rows, dists)]

    def save(self, path: str | Path) -> None:
        save_index(self.index, path)

    @classmethod
    def load(cls, path: str | Path) -> "Collection":
        index = load_index(path)
        out = cls.__new__(cls)
        out.store, out.index = index.store, index
        return out
