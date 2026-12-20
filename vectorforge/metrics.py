"""Similarity / distance metrics (FR2), implemented from scratch.

Convention: every metric is exposed as a *distance* where SMALLER IS BETTER, so
all search code shares one top-K path. For queries Q (q, D) and vectors X (n, D)
each metric returns a (q, n) matrix.

    euclidean : ||a - b||_2
    cosine    : 1 - (a . b) / (||a|| ||b||)
    dot       : -(a . b)          (negated so larger inner product ranks first)

Only matrix multiplication and elementwise ops from NumPy are used.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

_EPS = 1e-12  # guards against division by zero for all-zero vectors


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x[None, :] if x.ndim == 1 else x


def dot_distance(queries: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Negative inner product."""
    return -(_as_2d(queries) @ _as_2d(vectors).T)


def euclidean_distance(
    queries: np.ndarray, vectors: np.ndarray, vector_sq_norms: np.ndarray | None = None
) -> np.ndarray:
    """L2 distance via ||q-x||^2 = ||q||^2 + ||x||^2 - 2 q.x.

    This turns the pairwise computation into one matrix multiply (BLAS) instead of
    materialising a (q, n, D) difference tensor. Rounding can make the squared
    value slightly negative, so it is clipped at 0 before the square root.
    Pass precomputed `vector_sq_norms` to avoid recomputing them per query batch.
    """
    q, x = _as_2d(queries), _as_2d(vectors)
    q_sq = np.einsum("ij,ij->i", q, q)[:, None]
    x_sq = np.einsum("ij,ij->i", x, x) if vector_sq_norms is None else vector_sq_norms
    sq = q_sq + x_sq[None, :] - 2.0 * (q @ x.T)
    return np.sqrt(np.maximum(sq, 0.0))


def cosine_distance(queries: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """1 - cosine similarity. A zero vector has similarity 0 (distance 1)."""
    q, x = _as_2d(queries), _as_2d(vectors)
    q_norm = np.sqrt(np.einsum("ij,ij->i", q, q))[:, None]
    x_norm = np.sqrt(np.einsum("ij,ij->i", x, x))[None, :]
    return 1.0 - (q @ x.T) / np.maximum(q_norm * x_norm, _EPS)


METRICS: dict[str, Callable[..., np.ndarray]] = {
    "euclidean": euclidean_distance,
    "cosine": cosine_distance,
    "dot": dot_distance,
}


def get_metric(name: str) -> Callable[..., np.ndarray]:
    try:
        return METRICS[name]
    except KeyError:
        raise ValueError(f"Unknown metric {name!r}; choose from {sorted(METRICS)}") from None
