"""Reproducible synthetic datasets for benchmarking.

Two kinds, chosen because they sit at opposite ends of difficulty for IVF:
  clustered : Gaussian mixture. Real embeddings are clustered, so this is the
              realistic, IVF-friendly case.
  gaussian  : isotropic Gaussian, no structure. In high dimensions all points are
              roughly equidistant, the hardest case for any ANN index.

Queries are fresh samples from the same distribution (never copies of base vectors),
so a query's true neighbours are not trivially itself. Everything is seeded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KINDS = ("clustered", "gaussian")


@dataclass(frozen=True)
class Dataset:
    kind: str
    base: np.ndarray      # (n, dim) float32
    queries: np.ndarray   # (n_queries, dim) float32
    seed: int

    @property
    def n(self) -> int:
        return len(self.base)

    @property
    def dim(self) -> int:
        return self.base.shape[1]


def make_dataset(kind: str, n: int, dim: int, n_queries: int = 200, seed: int = 0,
                 n_clusters: int | None = None, cluster_spread: float = 3.0) -> Dataset:
    if kind not in KINDS:
        raise ValueError(f"unknown dataset kind {kind!r}; choose from {KINDS}")
    if n < 1 or dim < 1 or n_queries < 1:
        raise ValueError("n, dim and n_queries must be >= 1")
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        base = rng.standard_normal((n, dim))
        queries = rng.standard_normal((n_queries, dim))
    else:
        c = n_clusters or int(min(100, max(5, n // 100)))
        centres = rng.normal(scale=cluster_spread, size=(c, dim))
        base = centres[rng.integers(c, size=n)] + rng.standard_normal((n, dim))
        queries = centres[rng.integers(c, size=n_queries)] + rng.standard_normal((n_queries, dim))
    return Dataset(kind, base.astype(np.float32), queries.astype(np.float32), seed)
