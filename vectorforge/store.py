"""Vector storage with unique identifiers and a fixed dimension (FR1, FR6).

Vectors live in one contiguous float32 matrix (row = internal position). External
ids (int or str) map to rows through a dict. Indexes work with row positions and
the store translates back to ids, so index code never deals with id types.
"""

from __future__ import annotations

from typing import Hashable, Sequence

import numpy as np


class VectorStore:
    def __init__(self, dim: int, capacity: int = 1024):
        if not isinstance(dim, int) or dim < 1:
            raise ValueError("dim must be a positive integer")
        self.dim = dim
        self._data = np.empty((max(capacity, 1), dim), dtype=np.float32)
        self._ids: list[Hashable] = []
        self._row_of: dict[Hashable, int] = {}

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

    def add(self, vector_id: Hashable, vector: Sequence[float]) -> None:
        self.add_batch([vector_id], np.asarray(vector, dtype=np.float32)[None, :])

    def add_batch(self, ids: Sequence[Hashable], vectors: np.ndarray) -> None:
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

        start, end = len(self._ids), len(self._ids) + len(ids)
        if end > len(self._data):  # amortised O(1) growth by doubling
            grown = np.empty((max(end, 2 * len(self._data)), self.dim), dtype=np.float32)
            grown[:start] = self._data[:start]
            self._data = grown
        self._data[start:end] = vectors
        for offset, vector_id in enumerate(ids):
            self._row_of[vector_id] = start + offset
        self._ids.extend(ids)

    def get(self, vector_id: Hashable) -> np.ndarray:
        try:
            return self._data[self._row_of[vector_id]]
        except KeyError:
            raise KeyError(f"unknown id {vector_id!r}") from None

    def ids_for(self, rows: np.ndarray) -> list[list[Hashable]]:
        """Translate a (q, k) array of row positions into external ids.

        Negative rows are padding (an ANN index found fewer than k candidates) and are skipped.
        """
        return [[self._ids[r] for r in row if r >= 0] for row in rows]
