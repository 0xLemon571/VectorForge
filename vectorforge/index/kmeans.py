"""K-means clustering from scratch (needed by IVF; PQ will reuse it).

Lloyd's algorithm: alternate (1) assign each point to its nearest centroid,
(2) move each centroid to the mean of its points, until assignments stop moving
or `max_iter` is reached. Initialised with k-means++ (D^2 sampling), which spreads
the starting centroids and avoids the bad local minima of uniform random starts.
"""

from __future__ import annotations

import numpy as np



def assign(points: np.ndarray, centroids: np.ndarray, block: int = 4096) -> np.ndarray:
    """Nearest-centroid index for every point, computed in blocks to bound memory.

    Only the ranking of centroids matters, so the full distance is not needed:
    ||p-c||^2 = ||p||^2 + ||c||^2 - 2 p.c, and ||p||^2 is the same for every centroid (and sqrt is
    monotonic), so argmin over ||c||^2 - 2 p.c gives the same answer with one matmul and no sqrt.
    """
    c_sq = np.einsum("ij,ij->i", centroids, centroids)
    out = np.empty(len(points), dtype=np.int64)
    for s in range(0, len(points), block):
        score = c_sq[None, :] - 2.0 * (points[s : s + block] @ centroids.T)
        out[s : s + block] = score.argmin(axis=1)
    return out


def _cluster_sums(points: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Per-cluster vector sums, (k, D) in float64.

    Sorting by label makes every cluster a contiguous run, so one np.add.reduceat sums them all.
    This replaces np.add.at(sums, labels, points), whose unbuffered scatter-add took 74% of the
    k-means time at N=50,000, nlist=512 (measured, Day 6).
    """
    sums = np.zeros((k, points.shape[1]), dtype=np.float64)
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    starts = np.flatnonzero(np.r_[True, sorted_labels[1:] != sorted_labels[:-1]])
    sums[sorted_labels[starts]] = np.add.reduceat(points[order], starts, axis=0, dtype=np.float64)
    return sums


def _kmeans_pp_init(points: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    centroids = np.empty((k, points.shape[1]), dtype=np.float32)
    centroids[0] = points[rng.integers(len(points))]
    point_sq = np.einsum("ij,ij->i", points, points)  # computed once, not once per new centroid

    def sq_dist_to(c: np.ndarray) -> np.ndarray:
        return np.maximum(point_sq + c @ c - 2.0 * (points @ c), 0.0)  # clip rounding below 0

    closest_sq = sq_dist_to(centroids[0])
    for i in range(1, k):
        total = closest_sq.sum()
        if total <= 0:  # all remaining points coincide with a centroid
            centroids[i] = points[rng.integers(len(points))]
        else:
            centroids[i] = points[rng.choice(len(points), p=closest_sq / total)]
        closest_sq = np.minimum(closest_sq, sq_dist_to(centroids[i]))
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
        sums = _cluster_sums(points, labels, k)
        new = centroids.copy()
        nonempty = counts > 0
        new[nonempty] = (sums[nonempty] / counts[nonempty, None]).astype(np.float32)
        # An empty cluster would waste a slot: re-seed it on the point farthest
        # from its current centroid (the worst-represented point).
        empty = np.flatnonzero(~nonempty)
        if len(empty):
            diff = points - new[labels]
            err = np.einsum("ij,ij->i", diff, diff)
            for c in empty:
                far = int(err.argmax())
                new[c] = points[far]
                labels[far] = c
                err[far] = 0.0  # now sits exactly on its own centroid
        shift = float(np.abs(new - centroids).max())
        centroids = new
        labels = assign(points, centroids)
        if shift < tol:
            break
    return centroids, labels
