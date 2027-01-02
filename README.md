# VectorForge

A vector search engine built from scratch on NumPy: vector storage, exact search,
approximate nearest-neighbour (ANN) indexing, persistence, and a command-line interface.
No FAISS, Annoy, hnswlib, ChromaDB, or other vector-search libraries are used.

## Problem

Comparing a query against every stored vector costs O(N·D) per query. ANN indexes trade a
little accuracy for large speed gains. VectorForge implements an exact baseline and ANN
indexes so that trade-off can be measured.

## Features

- Vector store with unique ids (int or str) and configurable dimension; bulk insertion
- Cosine, Euclidean and dot-product metrics implemented from scratch
- `FlatIndex`: exact brute-force search (baseline)
- `IVFIndex`: inverted-file ANN index with its own k-means clustering (by default keeps a list-ordered copy of the vectors for fast scans, so it uses about as much memory as the vectors themselves; `list_copy=False` / `--no-list-copy` turns that off: about 3% of the memory, single queries about 2x slower at 100,000 vectors)
- `HNSWIndex`: hierarchical navigable small-world graph with the paper's neighbour-selection heuristic
- `ProductQuantizer`: product quantization from scratch (codebooks via the same k-means, encode/decode, asymmetric distance tables for all three metrics); 8-128x compression at D=128 (`DESIGN.md` section 13)
- `IVFPQIndex`: inverted file over product-quantized residuals, with optional exact re-ranking; the index is 4-8% of the vector memory at 100,000 vectors, but without re-ranking recall stays at or below 0.60 (`DESIGN.md` section 14)
- Configurable top-K; save/load to a single `.npz` file (all four indexes)
- Metadata filtering (`where={"lang": "en"}`), deletion (tombstones) and incremental insert (`sync()`) for all four indexes, wrapped by `Collection`
- `parallel_search`: a query batch on several threads (measured: about 1.2x at best for IVF / IVF-PQ with two workers, slower for HNSW; `DESIGN.md` section 16)
- CLI: `build`, `search`, `add`, `delete`, `info`
- `bench.compare`: the three ANN indexes side by side from the stored sweeps (plots and a summary table; `DESIGN.md` section 17)

Scope: three ANN indexes, IVF-Flat, HNSW and IVF-PQ. Rows added after the build are indexed without retraining, which
works well for data like the original and badly for data from a new distribution (`DESIGN.md` section 15). Known limits and their measured effects are listed in `DESIGN.md` section 5.

## Demo video

Demo video (up to 10 minutes): _link to be added_

## Documentation

| File | Contents |
|---|---|
| `DESIGN.md` | Architecture, algorithms, design decisions, complexity, limitations, measured results, requirement-to-test table |
| `DEVELOPMENT.md` | Commands and conventions for working on the code |
| `bench/results/summary.md` | Generated benchmark tables |
| `app/results/summary.md` | Generated application evaluation |

## Installation

Developed and tested on Python 3.14 with NumPy 2.5; other versions have not been tested.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

Library:

```python
import numpy as np
from vectorforge import VectorStore
from vectorforge.index import IVFIndex

store = VectorStore(dim=128)
store.add_batch(list(range(10_000)), np.random.rand(10_000, 128))

index = IVFIndex(metric="cosine", nlist=100, nprobe=8).build(store)
rows, distances = index.search(np.random.rand(128), k=5)
print(store.ids_for(rows))   # one list of 5 ids per query; a single query comes back as a (1, 5) result
```

Insert, delete and filter (`DESIGN.md` section 15):

```python
from vectorforge.collection import Collection
from vectorforge.index import IVFIndex
from vectorforge.parallel import parallel_search

c = Collection(dim=128, index=IVFIndex("cosine", nlist=64, nprobe=8))
c.add(ids, vectors, metadata=[{"lang": "en", "year": 2024}, ...])   # metadata: one dict (or None) per vector
c.build()                                                           # first batch trains the index
c.add(more_ids, more_vectors)                                       # later batches are indexed without retraining
c.delete(["doc-17"])                                                # never returned again; space is not reclaimed
c.search(query, k=5, where={"lang": "en", "year": lambda y: y >= 2020})   # [[(id, distance), ...]]
c.save("index.npz"); c = Collection.load("index.npz")
rows, dists = parallel_search(c.index, queries, k=10, workers=2)     # many queries at once, on two threads
```

CLI (vectors come from a `.npy` array of shape `(n, D)`):

```bash
.venv/bin/python -m vectorforge build  --vectors data.npy --index ivf --metric cosine --nlist 64 --out index.npz
.venv/bin/python -m vectorforge search --index index.npz --id 42 -k 5 --nprobe 8
.venv/bin/python -m vectorforge info   --index index.npz

# metadata (a JSON list with one object per vector), filtered search, insert, delete
.venv/bin/python -m vectorforge build  --vectors data.npy --index ivf --metadata meta.json --out index.npz
.venv/bin/python -m vectorforge search --index index.npz --id 42 -k 5 --where lang=en --where year=2024
.venv/bin/python -m vectorforge add    --index index.npz --vectors more.npy --metadata more_meta.json
.venv/bin/python -m vectorforge delete --index index.npz --id 42 --id 43

# IVF-PQ: M-byte codes per vector; --rerank re-scores that many candidates exactly (needs the full vectors)
.venv/bin/python -m vectorforge build  --vectors data.npy --index ivfpq --nlist 256 --pq-m 16 --rerank 100 --out pq.npz
.venv/bin/python -m vectorforge search --index pq.npz --id 42 -k 5 --nprobe 8 --rerank 100

# HNSW instead of IVF
.venv/bin/python -m vectorforge build  --vectors data.npy --index hnsw --M 16 --ef-construction 100 --out hnsw.npz
.venv/bin/python -m vectorforge search --index hnsw.npz --id 42 -k 5 --ef-search 100
```

## Configuration

HNSW parameters: `M` (links per node, 2M on the bottom layer; more = better recall, more memory, slower build),
`ef_construction` (candidates examined while building; more = better graph, slower build) and `ef_search` (candidates
examined per query; the recall/speed dial, like `nprobe`). Building HNSW is slow (pure Python): see `DESIGN.md` section 12.

IVF-PQ parameters: `nlist`, `nprobe` as for IVF; `M` (bytes per vector, must divide the dimension; CLI `--pq-m`), `nbits` (bits per code, default 8) and `rerank` (candidates re-scored with exact distances, 0 = none; the recall dial that costs memory).

IVF parameters: `nlist` (number of clusters; more = faster scans, slower build),
`nprobe` (clusters scanned per query; more = higher recall, slower search) and `list_copy`
(default `True`; `False` trades search speed for memory, see `DESIGN.md` section 8.6).

## Benchmarking

Compare an index against brute force (recall@K, latency, build time, memory, speedup):

```bash
.venv/bin/python -m bench.run --kind overlapping --sizes 1000 10000 --dim 128 \
    --algo ivf --nlist 32 100 --nprobe 1 2 4 8 --out bench/results/my_run
.venv/bin/python -m bench.plot          # plots + summary.md from bench/results/ivf_*.json
sh bench/run_day3_sweeps.sh             # re-create the stored sweeps (resumable)
.venv/bin/python -m bench.optimise --compare   # before/after table for the IVF optimisations
```

Datasets are synthetic and seeded (`--kind clustered|overlapping|gaussian`, `--seed`), so recall is
reproducible; latency varies slightly per run (each measurement is the median of repeated passes).
Results and analysis: `bench/results/summary.md`, `bench/results/plots/`, and `DESIGN.md` section 6.

HNSW sweeps (M, ef_construction, ef_search) are separate; the 100,000-vector builds take minutes each:

```bash
sh bench/run_day10_sweeps.sh && .venv/bin/python -m bench.plot_hnsw   # writes bench/results/summary_hnsw.md and plots/hnsw_*.png
```

Measured on this machine (synthetic data, D=128, recall@10 >= 0.95): IVF is up to 40x faster than brute force at 100,000
vectors; this pure-Python HNSW is up to 6.7x faster there and slower than brute force below 10,000 vectors. See `DESIGN.md`
section 12 for the full comparison and its caveats.

IVF-PQ sweeps (nlist, M, nprobe, rerank), about 15 minutes:

```bash
sh bench/run_day12_sweeps.sh && .venv/bin/python -m bench.plot_ivfpq   # writes bench/results/summary_ivfpq.md and plots/ivfpq_*.png
```

At 100,000 vectors IVF-PQ is 5-6x faster than brute force at recall >= 0.95 (IVF-Flat: 37-40x) with a 3.7 MB index, but that needs
re-ranking, which reads the full vectors; see `DESIGN.md` section 14.

All three ANN indexes side by side (re-plots the stored sweeps, takes seconds, measures nothing new):

```bash
.venv/bin/python -m bench.compare     # bench/results/summary_compare.md and plots/compare_*.png
```

At 100,000 vectors and recall@10 >= 0.95 on clustered data: IVF-Flat 40.2x faster than brute force (build 0.9 s), HNSW 6.7x (build 225 s), IVF-PQ 6.0x (build 17 s, 3.7 MB index but it re-ranks from the full vectors); on Gaussian data only IVF-Flat matches brute force (0.99x). HNSW with the `dot` metric leaves some graph nodes unreachable, which a filter can expose (`DESIGN.md` section 17.3).

Threads and 1,000,000 vectors (`DESIGN.md` section 16):

```bash
.venv/bin/python -m bench.parallel --tag default    # threaded query throughput, about 4 minutes
.venv/bin/python -m bench.large                     # brute force, IVF-Flat and IVF-PQ at 1,000,000 x 128; about 3 minutes, peak memory about 1.6 GB
```

At 1,000,000 vectors IVF-Flat was 89x faster than brute force at recall 0.966 (30.1 ms against 0.34 ms per query); IVF-PQ needed re-ranking 500-2,000 candidates to pass 0.95 and was 14-21x faster.
Threads gave IVF and IVF-PQ at most about 1.2x (two workers) and made HNSW slower.

Filtering, deletion and insert (about 4 minutes; 10,000 vectors):

```bash
.venv/bin/python -m bench.dynamic     # writes bench/results/dynamic.json and .csv
```

With a selective filter (under 10% of the rows kept) exact search over the permitted rows was the fastest option at 10,000 vectors, IVF and IVF-PQ lose recall unless
`nprobe` is raised, and HNSW stays accurate but is slow; data from a new distribution inserted into IVF or IVF-PQ lowers recall until the index is rebuilt. See `DESIGN.md` section 15.

## Application: semantic search over 20 Newsgroups

`app/` is a demo built on the engine: it embeds ~17.8k newsgroup posts with
`all-MiniLM-L6-v2` (384-d), stores them in a cosine `IVFIndex`, and saves everything to `app/data/`.
It uses sentence-transformers (with torch) and scikit-learn, which are in `requirements.txt`; the engine itself needs only NumPy.

```bash
.venv/bin/python -m app.ingest              # download, embed, build and save (about 1-2 minutes)
.venv/bin/python -m app.ingest --limit 500  # quick trial on the first 500 posts
```

Posts shorter than 50 characters and exact duplicates are dropped; the model truncates each post to
its first 256 tokens.

Search it:

```bash
.venv/bin/python -m app search "how do rockets reach orbit" -k 5 --compare   # one query; --compare checks it against exact search
.venv/bin/python -m app search "back pain treatment" --nprobe 16 --exact     # tune IVF, or force brute force
.venv/bin/python -m app shell                                                # interactive; type :help for :k, :nprobe, :exact, :compare
.venv/bin/python -m app evaluate --text-queries                              # held-out recall/latency; writes app/results/
```

Each answer lists rank, cosine similarity, newsgroup and the start of the post, plus the time spent
embedding the query and the time spent in the index search. Measured on this corpus (500 held-out posts as
queries, 17,325 indexed): IVF with `nprobe=16` returns 97% of the exact top-10 and is 8.0x faster than brute
force for the index search; `nprobe=8` gives 92% at 12.3x. Results, plot and caveats:
`app/results/summary.md`, `app/results/recall_vs_latency.png`, `DESIGN.md` section 7.

## Project layout

```
vectorforge/   the engine: store, metrics, top-K, k-means, FlatIndex, IVFIndex, HNSWIndex, product quantizer, IVFPQIndex, persistence, CLI (NumPy only)
bench/         benchmark harness, sweep script, plots and stored results
app/           semantic-search demo on 20 Newsgroups (uses sentence-transformers)
tests/         pytest suites
```

## Testing

```bash
.venv/bin/python -m pytest
```

## Troubleshooting

- `ModuleNotFoundError: numpy`: run commands through `.venv/bin/python`.
- `IVFIndex` returning fewer than `k` results: raise `nprobe`; missing slots are row `-1`.
- Euclidean distance of a vector to itself may print ~0.004 instead of 0 (float32 rounding in
  the matrix-multiply formulation); rankings are unaffected.
