"""Top-K selection shared by every index."""

from __future__ import annotations

import numpy as np


def smallest_k(distances: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, distances) of the k smallest entries per row, sorted ascending.

    np.argpartition finds the k smallest in O(n) (introselect) and only those k are
    then fully sorted, O(n + k log k) instead of O(n log n) for a full sort.
    If a row has fewer than k entries, all of them are returned.
    """
    if distances.ndim != 2:
        raise ValueError("distances must be 2-D (queries, candidates)")
    if k < 1:
        raise ValueError("k must be >= 1")
    n = distances.shape[1]
    k = min(k, n)
    if k < n:
        part = np.argpartition(distances, k - 1, axis=1)[:, :k]
    else:
        part = np.broadcast_to(np.arange(n), distances.shape).copy()
    part_d = np.take_along_axis(distances, part, axis=1)
    order = np.argsort(part_d, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(part_d, order, axis=1)
