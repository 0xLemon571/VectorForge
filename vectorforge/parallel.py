"""Run a batch of queries on several threads (Day 14).

    rows, dists = parallel_search(index, queries, k=10, workers=4)

The queries are cut into chunks, each chunk goes through `index.search` on a worker thread, and the
answers are put back in query order, so the result is the same as `index.search(queries, k)`.

Why threads can help at all: Python holds the GIL (global interpreter lock) while running Python code,
so two threads never run Python bytecode at the same time. NumPy releases it inside its long C loops
(matrix multiplies, sorts, partitions), so threads overlap only in those parts. What is left in the GIL
(the per-query Python glue in IVF and IVF-PQ, all of HNSW's graph walk) is serialised. How much is gained
is therefore a measurement, not a given (DESIGN.md section 16).

Safety: `search` only reads the index (no index method changes shared state while searching), so
concurrent searches are safe. Adding, deleting or syncing while a search runs is NOT: finish the
mutation first.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from vectorforge.index.base import Index


def parallel_search(index: Index, queries: np.ndarray, k: int, workers: int = 4,
                    mask: np.ndarray | None = None, chunk: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Same answer as `index.search(queries, k, mask)`, computed by `workers` threads.

    `chunk` is the number of queries per task; the default splits the batch into `workers` equal parts.
    A small chunk (1 = one query per task) balances load better but pays one task hand-off per query.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if chunk is not None and chunk < 1:
        raise ValueError("chunk must be >= 1")
    queries = index._check_ready(queries)
    n = len(queries)
    if chunk is None:
        chunk = max(1, -(-n // workers))          # ceil(n / workers)
    spans = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
    if workers == 1 or len(spans) <= 1:
        return index.search(queries, k, mask)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(lambda span: index.search(queries[span[0]:span[1]], k, mask), spans))
    return np.vstack([r for r, _ in parts]), np.vstack([d for _, d in parts])
