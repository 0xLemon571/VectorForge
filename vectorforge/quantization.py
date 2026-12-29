"""Product quantization (PQ), built from scratch on the k-means in `index/kmeans.py`.

Idea: a D-dimensional float32 vector costs 4*D bytes. Split it into M contiguous sub-vectors of
D/M dimensions and replace each sub-vector by the id of its nearest *centroid* in a small codebook
of 2**nbits entries trained for that subspace. The vector becomes M small integers (a "code"):
M bytes when nbits=8, a compression of 4*D/M (D=128, M=16: 32x).

Train  : per subspace, k-means over that subspace's columns -> codebook (M, ksub, D/M).
Encode : per subspace, nearest centroid -> uint8 code (n, M).
Decode : gather the centroids back -> an approximation of the vector (the "reconstruction").

Search uses ASYMMETRIC distance computation (ADC): the query stays exact, only the stored vectors are
quantized. For one query, `distance_table` computes, for every subspace m and centroid j, the
contribution of "sub-vector m is centroid j"; the distance to a stored code is then M table lookups
and a sum, with no D-dimensional arithmetic per stored vector. The result equals the exact distance
between the query and the stored vector's reconstruction (tests check this), so the only error is the
quantization of the stored vectors.

Metrics (all returned as distances, smaller is better, like the rest of the library):
  euclidean : sum of per-subspace squared distances, then sqrt (subspaces are orthogonal).
  dot       : minus the sum of per-subspace inner products.
  cosine    : vectors are L2-normalised before training and encoding (as IVF does for its clustering);
              distance = 1 - q.x_hat / |x_hat|, where |x_hat|^2 is the sum over subspaces of the
              chosen centroids' squared norms (also exact, from a table, no extra storage).
"""

from __future__ import annotations

import numpy as np

from vectorforge.index.kmeans import assign, kmeans
from vectorforge.metrics import METRICS

_EPS = 1e-12


def _normalise(x: np.ndarray) -> np.ndarray:
    norm = np.sqrt(np.einsum("ij,ij->i", x, x))[:, None]
    return x / np.maximum(norm, _EPS)


class ProductQuantizer:
    def __init__(
        self,
        dim: int,
        M: int = 8,
        nbits: int = 8,
        metric: str = "euclidean",
        kmeans_iters: int = 25,
        max_train_points: int = 50_000,
        seed: int = 0,
    ):
        if metric not in METRICS:
            raise ValueError(f"Unknown metric {metric!r}; choose from {sorted(METRICS)}")
        if M < 1 or dim % M != 0:
            raise ValueError(f"M must be >= 1 and divide dim; got dim={dim}, M={M}")
        if not 1 <= nbits <= 8:
            raise ValueError("nbits must be between 1 and 8 (codes are stored as uint8)")
        self.dim, self.M, self.nbits, self.metric_name = dim, M, nbits, metric
        self.dsub, self.ksub = dim // M, 1 << nbits
        self.kmeans_iters, self.max_train_points, self.seed = kmeans_iters, max_train_points, seed
        self.codebooks: np.ndarray | None = None   # (M, ksub, dsub) float32
        self._centroid_sq: np.ndarray | None = None  # (M, ksub): squared norms of the centroids

    # ----- helpers -------------------------------------------------------------------------------
    def _geometry(self, x: np.ndarray) -> np.ndarray:
        return _normalise(x) if self.metric_name == "cosine" else x

    def _check(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim})")
        return x

    def _trained(self) -> np.ndarray:
        if self.codebooks is None:
            raise RuntimeError("quantizer not trained; call train(vectors) first")
        return self.codebooks

    def _sub(self, x: np.ndarray, m: int) -> np.ndarray:
        return np.ascontiguousarray(x[:, m * self.dsub : (m + 1) * self.dsub])

    # ----- training, encoding, decoding ----------------------------------------------------------
    def train(self, vectors: np.ndarray) -> "ProductQuantizer":
        """Learn one codebook per subspace by k-means over (a sample of) the vectors."""
        x = self._check(vectors)
        if len(x) < self.ksub:
            raise ValueError(f"need at least {self.ksub} training vectors for nbits={self.nbits}, got {len(x)}")
        if len(x) > self.max_train_points:
            sample = np.random.default_rng(self.seed).choice(len(x), self.max_train_points, replace=False)
            x = x[sample]
        x = self._geometry(x)
        books = np.empty((self.M, self.ksub, self.dsub), dtype=np.float32)
        for m in range(self.M):
            # a different seed per subspace so the subspaces do not all start from the same row choices
            books[m], _ = kmeans(self._sub(x, m), self.ksub, max_iter=self.kmeans_iters, seed=self.seed + m)
        self.set_codebooks(books)
        return self

    def set_codebooks(self, books: np.ndarray) -> None:
        """Install trained codebooks (used by `train` and when loading a saved index)."""
        books = np.ascontiguousarray(books, dtype=np.float32)
        if books.shape != (self.M, self.ksub, self.dsub):
            raise ValueError(f"codebooks must have shape {(self.M, self.ksub, self.dsub)}, got {books.shape}")
        self.codebooks = books
        self._centroid_sq = np.einsum("mkd,mkd->mk", books, books)

    def encode(self, vectors: np.ndarray, block: int = 65_536) -> np.ndarray:
        """Codes (n, M) uint8: for every subspace, the id of the nearest centroid."""
        books = self._trained()
        x = self._geometry(self._check(vectors))
        codes = np.empty((len(x), self.M), dtype=np.uint8)
        for s in range(0, len(x), block):
            part = x[s : s + block]
            for m in range(self.M):
                codes[s : s + block, m] = assign(self._sub(part, m), books[m])
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Reconstruction (n, D) float32: the chosen centroids, concatenated.

        For cosine the reconstruction lives in the normalised space (unit-length originals).
        """
        books = self._trained()
        codes = self._check_codes(codes)
        out = np.empty((len(codes), self.dim), dtype=np.float32)
        for m in range(self.M):
            out[:, m * self.dsub : (m + 1) * self.dsub] = books[m][codes[:, m]]
        return out

    def _check_codes(self, codes: np.ndarray) -> np.ndarray:
        codes = np.asarray(codes)
        if codes.ndim != 2 or codes.shape[1] != self.M:
            raise ValueError(f"codes must have shape (n, {self.M})")
        return codes

    # ----- asymmetric distances ------------------------------------------------------------------
    def distance_table(self, queries: np.ndarray) -> np.ndarray:
        """(q, M, ksub) table: contribution of every centroid to the query's distance.

        euclidean : squared distance between the query's sub-vector and the centroid.
        dot/cosine: minus the inner product between them (cosine uses the normalised query).
        """
        books = self._trained()
        queries = self._geometry(self._check(queries))
        table = np.empty((len(queries), self.M, self.ksub), dtype=np.float32)
        for m in range(self.M):
            q = self._sub(queries, m)
            ip = q @ books[m].T                                   # (q, ksub)
            if self.metric_name == "euclidean":
                q_sq = np.einsum("ij,ij->i", q, q)[:, None]
                table[:, m, :] = np.maximum(q_sq + self._centroid_sq[m][None, :] - 2.0 * ip, 0.0)
            else:
                table[:, m, :] = -ip
        return table

    def distances(self, queries: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Approximate distances (q, n) from every query to every code, via the lookup table."""
        codes = self._check_codes(codes)
        table = self.distance_table(queries)
        total = np.zeros((len(table), len(codes)), dtype=np.float32)
        for m in range(self.M):
            total += table[:, m, :][:, codes[:, m]]               # M lookups, summed
        if self.metric_name == "euclidean":
            return np.sqrt(total)
        if self.metric_name == "dot":
            return total
        # cosine: total = -q_hat . x_hat, so the distance is 1 - cos(q, x_hat) = 1 + total / |x_hat|
        rec_sq = np.zeros(len(codes), dtype=np.float32)
        for m in range(self.M):
            rec_sq += self._centroid_sq[m][codes[:, m]]
        return 1.0 + total / np.maximum(np.sqrt(rec_sq), _EPS)[None, :]

    # ----- sizes ---------------------------------------------------------------------------------
    def code_bytes(self, n: int) -> int:
        """Bytes needed for n codes (one uint8 per subspace)."""
        return n * self.M

    def codebook_bytes(self) -> int:
        """Bytes of the codebooks: ksub * D * 4, independent of how many vectors are stored."""
        return self.M * self.ksub * self.dsub * 4

    def compression_ratio(self) -> float:
        """Original bytes per vector over code bytes per vector (codebooks not counted)."""
        return 4 * self.dim / self.M
