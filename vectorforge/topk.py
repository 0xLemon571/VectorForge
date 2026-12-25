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
    # Plain advanced indexing instead of np.take_along_axis: same result, far less Python overhead per
    # call, which matters because IVF calls this once per query on small arrays.
    rows = np.arange(distances.shape[0])[:, None]
    part_d = distances[rows, part]
    order = np.argsort(part_d, axis=1, kind="stable")
    return part[rows, order], part_d[rows, order]
