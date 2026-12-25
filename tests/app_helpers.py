"""Shared fakes for the application tests (no torch, no model download)."""

import zlib

import numpy as np

from app.corpus import Doc


class FakeEmbedder:
    """Deterministic bag-of-words hashing: texts sharing words get similar vectors.

    A small per-text pseudo-random component makes every distance distinct. Without it, posts that
    differ only by an unrelated token tie exactly, and then which ids fill the top-K is arbitrary
    (both searches are right), which would make id-level assertions meaningless. Real embeddings do not tie.
    """

    dim = 64
    model_name = "fake"

    def __init__(self):
        self.calls = 0

    def encode(self, texts, batch_size=64):
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, zlib.crc32(w.encode()) % self.dim] += 1
            out[i] += 0.1 * np.random.default_rng(zlib.crc32(t.encode())).standard_normal(self.dim)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out


def make_docs(n=60):
    topics = {"space": "rocket orbit launch satellite nasa moon", "cars": "engine brake wheel gearbox tire road"}
    docs = []
    for i in range(n):
        cat = "space" if i % 2 == 0 else "cars"
        docs.append(Doc(i, cat, f"{topics[cat]} post number {i} with some filler words to be long enough"))
    return docs
