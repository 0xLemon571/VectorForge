"""Product quantizer measurements: reconstruction error, compression, ADC recall and ADC scan cost.

    python -m bench.pq_quantizer            # writes bench/results/pq_quantizer.json and .csv

For each dataset kind (D=128, Euclidean, K=10) and each number of subspaces M (nbits=8, 256 centroids per
subspace) it trains a ProductQuantizer on the base vectors, encodes them, and measures:
  * rel_error      mean ||x - x_hat||^2 divided by mean ||x - mean||^2 (1.0 = no better than storing the mean)
  * compression    512 bytes per vector / M bytes per code
  * recall_adc     Recall@10 of ranking ALL codes by asymmetric distance
  * recall_rerank  Recall@10 when the 100 best codes by ADC are re-ranked with exact distances
                   (needs the original vectors, so it costs memory; reported to show what quantization loses)
  * adc_ms, flat_ms  median single-query time of one exhaustive ADC scan vs the exact brute-force scan
Latency uses the same protocol as bench/evaluate.py: one query per call, median of repeated passes.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from bench.datasets import KINDS, make_dataset
from bench.evaluate import build_store, ground_truth, recall_at_k
from vectorforge.index import FlatIndex
from vectorforge.metrics import euclidean_distance
from vectorforge.quantization import ProductQuantizer

K, RERANK, DIM, N_QUERIES, REPEATS = 10, 100, 128, 200, 5
SUBSPACES = (4, 8, 16, 32, 64)
SIZES = (10_000, 100_000)
OUT = Path(__file__).parent / "results"


def median_ms(fn, queries: np.ndarray) -> float:
    for q in queries[:5]:
        fn(q)
    passes = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        passes.append((time.perf_counter() - t0) / len(queries) * 1000)
    return float(np.median(passes))


def rerank_rows(pq: ProductQuantizer, codes, vectors, queries) -> np.ndarray:
    adc = pq.distances(queries, codes)
    short = np.argpartition(adc, RERANK, axis=1)[:, :RERANK]
    out = np.empty((len(queries), K), dtype=np.int64)
    for i, cand in enumerate(short):
        d = euclidean_distance(queries[i], vectors[cand])[0]
        out[i] = cand[np.argsort(d)[:K]]
    return out


def run_one(kind: str, n: int, M: int) -> dict:
    ds = make_dataset(kind, n, DIM, n_queries=N_QUERIES, seed=0)
    store = build_store(ds.base)
    truth = ground_truth(store, ds.queries, K, "euclidean")
    pq = ProductQuantizer(DIM, M=M, nbits=8, metric="euclidean", seed=0)
    t = time.perf_counter(); pq.train(ds.base); train_s = time.perf_counter() - t
    t = time.perf_counter(); codes = pq.encode(ds.base); encode_s = time.perf_counter() - t
    err = ((ds.base - pq.decode(codes)) ** 2).sum(1).mean() / ((ds.base - ds.base.mean(0)) ** 2).sum(1).mean()
    adc_rows = np.argsort(pq.distances(ds.queries, codes), axis=1)[:, :K]
    flat = FlatIndex("euclidean").build(store)
    return {
        "kind": kind, "n": n, "dim": DIM, "M": M, "nbits": 8,
        "train_s": round(train_s, 3), "encode_s": round(encode_s, 3),
        "rel_error": round(float(err), 4), "compression": pq.compression_ratio(),
        "code_mb": round(pq.code_bytes(n) / 2**20, 3), "codebook_mb": round(pq.codebook_bytes() / 2**20, 3),
        "vectors_mb": round(ds.base.nbytes / 2**20, 3),
        "recall_adc": round(recall_at_k(truth, adc_rows), 4),
        "recall_rerank": round(recall_at_k(truth, rerank_rows(pq, codes, ds.base, ds.queries)), 4),
        "adc_ms": round(median_ms(lambda q: pq.distances(q, codes), ds.queries), 3),
        "flat_ms": round(median_ms(lambda q: flat.search(q, K), ds.queries), 3),
    }


def main() -> None:
    rows = []
    print("kind         N      M   train_s  rel_err  compr  recall_adc  recall_rerank  adc_ms  flat_ms")
    for n in SIZES:
        for kind in KINDS:
            for M in SUBSPACES:
                r = run_one(kind, n, M)
                rows.append(r)
                print(f"{kind:<12s} {n:<6d} {M:<3d} {r['train_s']:7.2f}  {r['rel_error']:7.4f}  {r['compression']:5.0f}  "
                      f"{r['recall_adc']:10.3f}  {r['recall_rerank']:13.3f}  {r['adc_ms']:6.2f}  {r['flat_ms']:7.2f}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "pq_quantizer.json").write_text(json.dumps(rows, indent=1))
    with open(OUT / "pq_quantizer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
