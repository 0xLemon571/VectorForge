# VectorForge design

Covers: architecture, algorithms, design decisions, complexity analysis, limitations.
Status of this document: describes what is implemented today (store, metrics, flat, k-means,
IVF, persistence, CLI, benchmark harness). New algorithms are added here as they land.

Notation: N stored vectors, D dimensions, Q queries, K results per query,
L = `nlist`, P = `nprobe`.

## 1. Architecture

### Data flow

```
vectors (.npy / arrays)
   -> VectorStore (contiguous float32 matrix + id<->row map)
   -> Index.build(store)            FlatIndex | IVFIndex
   -> Index.search(queries, k)  ->  (rows, distances)
   -> store.ids_for(rows)       ->  external ids
persistence.save_index / load_index  <->  .npz file
cli.py drives all of the above
```

### Directory layout and file responsibilities

```
vectorforge/        library package
  metrics.py        cosine / euclidean / dot distances (no internal dependencies)
  topk.py           smallest_k(): top-K selection (used by every index)
  store.py          VectorStore (used by indexes, persistence, CLI)
  persistence.py    save_index / load_index (depends on store, index/*)
  cli.py, __main__.py   command line (depends on everything above)
  index/
    base.py         Index interface (depends on metrics, store)
    flat.py         FlatIndex, exact search (depends on base, topk)
    kmeans.py       kmeans(), assign() (depends on metrics)
    ivf.py          IVFIndex (depends on base, kmeans, topk)
tests/              pytest suites: test_core, test_ivf, test_persistence, test_cli, test_bench
bench/              benchmark harness (datasets.py, evaluate.py, run.py; results/ holds outputs)
reports/            daily study reports (not part of the library)
```

| Module | Responsibility |
|---|---|
| `metrics.py` | Cosine, Euclidean, dot distances; all "smaller is better" |
| `topk.py` | Shared top-K selection |
| `store.py` | Vector storage, validation, id mapping |
| `index/base.py` | `Index` interface: `build`, `search`, `memory_bytes` |
| `index/flat.py` | Exact brute-force baseline |
| `index/kmeans.py` | k-means++ init and Lloyd iterations |
| `index/ivf.py` | IVF-Flat approximate index |
| `persistence.py` | `.npz` save/load, per-index state |
| `cli.py` | `build` / `search` / `info` commands |
| `bench/datasets.py` | Seeded synthetic datasets (clustered, gaussian) |
| `bench/evaluate.py` | Recall, latency, memory, speedup for one built index; algorithm registry |
| `bench/run.py` | Parameter sweeps, result files, benchmark CLI |

Dependencies point one way: `metrics`, `topk` <- `store` <- `index/*` <- `persistence` <- `cli`.
The only external dependency is NumPy (matplotlib for plots, pytest for tests).

### Where to change what

| To change... | Edit |
|---|---|
| Distance maths | `metrics.py` |
| Top-K behaviour | `topk.py` |
| Validation of inserted data | `store.py` |
| IVF behaviour | `index/ivf.py` |
| Clustering | `index/kmeans.py` |
| File format | `persistence.py` |
| Benchmark protocol / metrics | `bench/evaluate.py` |
| Which algorithms and params are swept | `ALGORITHMS` in `bench/evaluate.py` |
| CLI commands | `cli.py` |

### Extension points

Add an index: subclass `Index`, then register its save/load in `persistence.py`.
Add a metric: add a function to `metrics.py` and the `METRICS` dict.

## 2. Algorithms

### 2.1 Distance metrics (`metrics.py`)
- Euclidean: ‖q−x‖, computed as sqrt(max(‖q‖² + ‖x‖² − 2 q·x, 0)). The cross term q·x for all
  pairs is one matrix multiply.
- Cosine: 1 − q·x / (‖q‖‖x‖), with a 1e-12 floor on the norm product so zero vectors give distance 1.
- Dot: −q·x.

### 2.2 Top-K selection (`topk.py`)
`np.argpartition` isolates the K smallest per row (introselect), then only those K are sorted.

### 2.3 Brute force (`FlatIndex`)
Compute all distances from each query to every vector (queries in blocks of 256), select top-K.
Exact by construction; it is the ground truth for recall.

### 2.4 k-means (`index/kmeans.py`)
k-means++ initialisation (D² sampling), then Lloyd iterations until the largest centroid
movement is below `tol` or `max_iter` (default 25). Empty clusters are re-seeded on the point
farthest from its centroid.

### 2.5 IVF-Flat (`index/ivf.py`)
- Build: k-means (on up to `max_train_points` = 50,000 sampled vectors) gives L centroids; every
  vector is assigned to its nearest centroid. Lists are stored as `order` (rows grouped by list)
  and `offsets` (list boundaries).
- Search: rank the L centroids for the query, take the P nearest, compute exact distances to all
  vectors in those lists, return top-K.
- P = L reproduces exact search (verified by test); smaller P trades recall for speed.
- Cosine: clustering uses L2-normalised vectors. Centroids are ranked with the index metric.

### 2.6 Benchmark protocol (`bench/`)
- Ground truth: exact top-K from `FlatIndex` on the same vectors and metric.
- Recall@K = |exact ∩ approx| / K, averaged over queries; padding (-1) never counts; order is ignored.
- Latency: queries issued one per `search()` call after a 5-query warm-up; mean, p50, p95 reported.
- Speedup = brute-force mean latency / index mean latency, measured with the same protocol in the same sweep.
- Build time: wall time of `build()`. One build serves every search-time parameter (e.g. `nprobe`), so rows sharing a build report the same build time.
- Memory: array `nbytes` for vectors and index structures (not process RSS).
- Datasets are seeded; queries are fresh samples, never copies of stored vectors. Recall is deterministic for a given seed; latency varies by a few percent between runs.
- Results go to `.json` (rows plus Python/NumPy/platform metadata) and `.csv`.

## 3. Design decisions

| Decision | Reason | Cost |
|---|---|---|
| Indexes return store **rows**, not ids | Keeps int/str id handling in one place | Callers translate with `ids_for` |
| Every metric is a distance (smaller = better); dot is negated | One top-K path for all metrics | Dot distances are negative |
| Euclidean via matmul expansion | One BLAS call instead of an (Q, N, D) tensor | float32 cancellation near zero distance (see 5) |
| Contiguous float32 matrix, doubling growth | Fast scans, half the memory of float64, amortised O(1) append | Precision limit; one big allocation |
| Validate whole batch before inserting | A failed insert never leaves partial state | Extra pass over ids |
| IVF lists as CSR arrays (`order` + `offsets`) | Compact, fast to save, no per-list Python objects | Not cheaply extendable (see 5) |
| k-means on a sample for large N | Centroid quality saturates; build cost stays bounded | Slightly worse centroids than full-data training |
| `.npz`, `allow_pickle=False`, write-then-rename | Loading cannot execute code; crash cannot corrupt an existing file | Ids limited to JSON types |
| ANN pads missing results with row -1 / distance inf | Fixed-shape output even when P is too small | Callers must handle -1 (`ids_for` does) |
| Own k-means, no library clustering | Required by the project spec | More code to maintain |
| Latency measured one query per call | Matches how a service answers queries; same protocol for every algorithm | Does not show batch throughput, where Flat's matmul benefits most |
| Search-time params set on a built index | One build serves a whole sweep | Algorithms must expose such params as attributes |

## 4. Complexity analysis

Time (distance computations dominate):

| Operation | Time | Notes |
|---|---|---|
| Store `add_batch` of B vectors | O(B·D + B) amortised | copy + id checks; growth doubles capacity |
| Flat search | O(Q·N·D) distances + O(Q·N) selection | exact |
| k-means++ init (n points, k clusters) | O(n·k·D) | k passes over the data |
| k-means Lloyd | O(iters·n·k·D) | each iteration: assign O(n·k·D), update O(n·D) |
| IVF build | O(iters·m·L·D + N·L·D + N log N) | m = min(N, 50,000); the N log N is the sort into lists |
| IVF search per query | O(L·D + P·(N/L)·D) | assumes balanced lists |
| Save / load | O(N·D) I/O | |

IVF speed-up over flat is about N / (L + P·N/L). With L ≈ √N this is roughly √N / (1 + P) for
balanced lists. Skewed data makes some lists much longer than N/L, and cost then depends on which
lists are probed. These are estimates from the algorithm, not measurements; measured results will
come from the benchmark suite.

Memory (bytes):

| Structure | Size |
|---|---|
| Vectors (shared) | 4·N·D |
| Flat index overhead | 0 |
| IVF centroids | 4·L·D |
| IVF `order` | 8·N |
| IVF `offsets` | 8·(L+1) |
| Search scratch | Flat: 4·block·N for the distance block; IVF: candidates of P lists per query |

## 5. Limitations

- **float32 precision:** Euclidean distance of a vector to itself comes out near 0.004, not 0
  (observed on random 64-D data). Rankings are fine; do not rely on `distance == 0` to detect
  exact duplicates.
- **IVF with dot product:** clusters are built with L2 distance, which does not match maximum
  inner-product ordering. Recall for the `dot` metric can be worse than for the others at the
  same P.
- **Static indexes:** IVF is built from a complete store; there is no insert or delete after
  build (planned).
- **Python-level search loop:** IVF queries are processed one at a time in a Python loop; Flat is
  vectorised. The code adds no threading of its own (NumPy's BLAS may).
- **List imbalance:** IVF latency depends on how evenly k-means splits the data.
- **Everything in RAM:** store and index are loaded fully into memory; no memory-mapping.
- **Ids** must be JSON-serialisable (int or str) to be saved.
- **Concurrency:** the structures are not designed for concurrent mutation.
- **Benchmarks use synthetic data only so far:** results will not transfer unchanged to real embeddings.
- **No measured performance claims yet:** the harness exists; the sweeps and their analysis are added to this document once run.
