"""K-means clustering from scratch (needed by IVF; PQ will reuse it).

Lloyd's algorithm: alternate (1) assign each point to its nearest centroid,
(2) move each centroid to the mean of its points, until assignments stop moving
or `max_iter` is reached. Initialised with k-means++ (D^2 sampling), which spreads
the starting centroids and avoids the bad local minima of uniform random starts.
"""

from __future__ import annotations

import numpy as np

from vectorforge.metrics import euclidean_distance


def assign(points: np.ndarray, centroids: np.ndarray, block: int = 4096) -> np.ndarray:
    """Nearest-centroid index for every point, computed in blocks to bound memory."""
    c_sq = np.einsum("ij,ij->i", centroids, centroids)
    out = np.empty(len(points), dtype=np.int64)
    for s in range(0, len(points), block):
        d = euclidean_distance(points[s : s + block], centroids, c_sq)
        out[s : s + block] = d.argmin(axis=1)
    return out


def _kmeans_pp_init(points: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    centroids = np.empty((k, points.shape[1]), dtype=np.float32)
    centroids[0] = points[rng.integers(len(points))]
    closest_sq = euclidean_distance(points, centroids[:1])[:, 0] ** 2
    for i in range(1, k):
        total = closest_sq.sum()
        if total <= 0:  # all remaining points coincide with a centroid
            centroids[i] = points[rng.integers(len(points))]
        else:
            centroids[i] = points[rng.choice(len(points), p=closest_sq / total)]
        closest_sq = np.minimum(closest_sq, euclidean_distance(points, centroids[i : i + 1])[:, 0] ** 2)
    return centroids


def kmeans(
    points: np.ndarray, k: int, max_iter: int = 25, tol: float = 1e-4, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster `points` (n, D) into k groups. Returns (centroids (k, D), labels (n,))."""
    points = np.asarray(points, dtype=np.float32)
    n = len(points)
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    rng = np.random.default_rng(seed)
    centroids = _kmeans_pp_init(points, k, rng)
    labels = assign(points, centroids)

    for _ in range(max_iter):
        counts = np.bincount(labels, minlength=k)
        sums = np.zeros_like(centroids, dtype=np.float64)
        np.add.at(sums, labels, points)  # per-cluster vector sums
        new = centroids.copy()
        nonempty = counts > 0
        new[nonempty] = (sums[nonempty] / counts[nonempty, None]).astype(np.float32)
        # An empty cluster would waste a slot: re-seed it on the point farthest
        # from its current centroid (the worst-represented point).
        for c in np.flatnonzero(~nonempty):
            err = np.einsum("ij,ij->i", points - new[labels], points - new[labels])
            far = int(err.argmax())
            new[c] = points[far]
            labels[far] = c
        shift = float(np.abs(new - centroids).max())
        centroids = new
        labels = assign(points, centroids)
        if shift < tol:
            break
    return centroids, labels
