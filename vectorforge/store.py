"""Vector storage with unique identifiers and a fixed dimension (FR1, FR6).

Vectors live in one contiguous float32 matrix (row = internal position). External
ids (int or str) map to rows through a dict. Indexes work with row positions and
the store translates back to ids, so index code never deals with id types.

Day 13 adds two things, both per row:
  metadata : an optional dict ({"lang": "en", "year": 2024}) used to filter searches (`mask`).
  deletion : `delete` is a TOMBSTONE: the row stays where it is (so every index's row numbers stay
             valid), is marked dead, and its id becomes free to use again. Searches skip dead rows.
             `len(store)` therefore counts ROWS including dead ones; `n_alive` counts the live ones.
"""

from __future__ import annotations

from typing import Any, Callable, Hashable, Sequence

import numpy as np


class VectorStore:
    def __init__(self, dim: int, capacity: int = 1024):
        if not isinstance(dim, int) or dim < 1:
            raise ValueError("dim must be a positive integer")
        self.dim = dim
        self._data = np.empty((max(capacity, 1), dim), dtype=np.float32)
        self._ids: list[Hashable] = []        # one entry per row, dead rows included
        self._row_of: dict[Hashable, int] = {}  # live ids only
        self._alive = np.ones(max(capacity, 1), dtype=bool)
        self._n_dead = 0
        self._meta: list[dict | None] = []

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, vector_id: Hashable) -> bool:
        return vector_id in self._row_of

    @property
    def vectors(self) -> np.ndarray:
        """View of the stored vectors, shape (len, dim). Do not mutate."""
        return self._data[: len(self._ids)]

    @property
    def ids(self) -> list[Hashable]:
        return self._ids

    @property
    def metadata(self) -> list[dict | None]:
        """One entry per row (None = no metadata), dead rows included. Do not mutate."""
        return self._meta

    @property
    def n_alive(self) -> int:
        """Number of live (not deleted) vectors. `len(store)` counts rows, dead ones included."""
        return len(self._ids) - self._n_dead

    def add(self, vector_id: Hashable, vector: Sequence[float], metadata: dict | None = None) -> None:
        self.add_batch([vector_id], np.asarray(vector, dtype=np.float32)[None, :],
                       None if metadata is None else [metadata])

    def add_batch(self, ids: Sequence[Hashable], vectors: np.ndarray,
                  metadata: Sequence[dict | None] | None = None) -> None:
        """Bulk insert. Validates everything first so a bad batch changes nothing."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"vectors must have shape (n, {self.dim}), got {vectors.shape}")
        if len(ids) != len(vectors):
            raise ValueError(f"{len(ids)} ids for {len(vectors)} vectors")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain NaN or infinity")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids within batch")
        clash = [i for i in ids if i in self._row_of]
        if clash:
            raise ValueError(f"ids already stored: {clash[:5]}")
        if metadata is not None:
            if len(metadata) != len(ids):
                raise ValueError(f"{len(metadata)} metadata entries for {len(ids)} vectors")
            if any(m is not None and not isinstance(m, dict) for m in metadata):
                raise ValueError("metadata entries must be dicts (or None)")

        start, end = len(self._ids), len(self._ids) + len(ids)
        if end > len(self._data):  # amortised O(1) growth by doubling
            grown = np.empty((max(end, 2 * len(self._data)), self.dim), dtype=np.float32)
            grown[:start] = self._data[:start]
            self._data = grown
            alive = np.ones(len(grown), dtype=bool)
            alive[:start] = self._alive[:start]
            self._alive = alive
        self._data[start:end] = vectors
        self._meta.extend([None] * len(ids) if metadata is None else [None if m is None else dict(m) for m in metadata])
        for offset, vector_id in enumerate(ids):
            self._row_of[vector_id] = start + offset
        self._ids.extend(ids)

    def get(self, vector_id: Hashable) -> np.ndarray:
        try:
            return self._data[self._row_of[vector_id]]
        except KeyError:
            raise KeyError(f"unknown id {vector_id!r}") from None

    # ---- deletion and filtering (Day 13) -----------------------------------------------------------

    def delete(self, vector_id: Hashable) -> None:
        self.delete_batch([vector_id])

    def delete_batch(self, ids: Sequence[Hashable]) -> None:
        """Tombstone the given ids. Validates first, so an unknown id changes nothing."""
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids in delete batch")
        missing = [i for i in ids if i not in self._row_of]
        if missing:
            raise KeyError(f"unknown ids {missing[:5]}")
        for vector_id in ids:
            self._alive[self._row_of.pop(vector_id)] = False
        self._n_dead += len(ids)

    def alive_mask(self) -> np.ndarray | None:
        """Boolean array over rows, True = live; None when nothing was ever deleted (the fast path)."""
        return None if self._n_dead == 0 else self._alive[: len(self._ids)]

    def metadata_of(self, vector_id: Hashable) -> dict:
        try:
            return dict(self._meta[self._row_of[vector_id]] or {})
        except KeyError:
            raise KeyError(f"unknown id {vector_id!r}") from None

    def mask(self, where: dict | Callable[[dict], bool]) -> np.ndarray:
        """Boolean array over rows: live AND metadata matches `where`.

        `where` is a dict {field: condition}: the condition is a value (equality), a list/tuple/set
        (membership) or a function of the field's value; every field must match, and a row without the
        field never matches. Or `where` is a function of the whole metadata dict. One Python pass over the
        metadata, O(rows): compute it once and reuse it for many queries.
        """
        if callable(where):
            def match(meta: dict) -> bool:
                return bool(where(meta))
        elif isinstance(where, dict):
            tests = []
            for key, cond in where.items():
                if callable(cond):
                    tests.append((key, cond))
                elif isinstance(cond, (list, tuple, set, frozenset)):
                    tests.append((key, set(cond).__contains__))
                else:
                    tests.append((key, lambda value, want=cond: value == want))

            def match(meta: dict) -> bool:
                return all(key in meta and test(meta[key]) for key, test in tests)
        else:
            raise TypeError("where must be a dict or a function")
        n = len(self._ids)
        out = np.fromiter((match(m or {}) for m in self._meta), dtype=bool, count=n)
        return out & self._alive[:n]

    @classmethod
    def from_state(cls, dim: int, ids: list, vectors: np.ndarray, alive: np.ndarray | None,
                   metadata: list | None) -> "VectorStore":
        """Rebuild a store exactly as saved, dead rows included (their ids may repeat live ones)."""
        n = len(ids)
        store = cls(dim, capacity=max(n, 1))
        if n:
            store._data[:n] = vectors
        store._ids = list(ids)
        store._alive[:n] = True if alive is None else alive
        store._meta = [None] * n if metadata is None else [None if m is None else dict(m) for m in metadata]
        store._row_of = {i: r for r, i in enumerate(store._ids) if store._alive[r]}
        store._n_dead = int(n - store._alive[:n].sum())
        return store

    def ids_for(self, rows: np.ndarray) -> list[list[Hashable]]:
        """Translate a (q, k) array of row positions into external ids.

        Negative rows are padding (an ANN index found fewer than k candidates) and are skipped.
        """
        return [[self._ids[r] for r in row if r >= 0] for row in rows]
