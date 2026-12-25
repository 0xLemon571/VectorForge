# VectorForge design

Covers: architecture, algorithms, design decisions, complexity analysis, limitations.
Status of this document: describes what is implemented today (store, metrics, flat, k-means,
IVF, persistence, CLI, benchmark harness, IVF benchmark results, semantic-search application). New algorithms are added here as they land.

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

Application (app/, sits on top of the library; the library never imports it):
20 Newsgroups -> corpus.clean -> Embedder.encode (MiniLM, 384-d, unit length)
   -> embeddings.npy (cache) -> VectorStore (id = doc position) -> IVFIndex("cosine") -> save_index
Query: text -> Embedder.encode -> index.search (IVF, or FlatIndex for comparison) -> ids_for -> docs[id]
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
app/                semantic-search application (corpus, embedder, ingest, search, evaluate, __main__); needs
                    requirements.txt; derived files go to app/data/ (git-ignored)
tests/              pytest suites: test_core, test_ivf, test_persistence, test_cli, test_bench, test_plot, test_app, test_app_search
bench/              benchmark harness (datasets.py, evaluate.py, run.py, plot.py, overhead.py);
                    run_day3_sweeps.sh reproduces results/ (json/csv per sweep, plots/, summary.md)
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
| `bench/plot.py` | Plots and `summary.md` generated from the result files |
| `bench/overhead.py` | cProfile breakdown of one IVF query (small vs large N) |
| `app/corpus.py` | Load 20 Newsgroups; drop short posts and duplicates; number the rest |
| `app/embedder.py` | `Embedder` interface and the sentence-transformers implementation |
| `app/ingest.py` | Corpus -> cached embeddings -> cosine IVF index -> files in `app/data/` |
| `app/search.py` | `SemanticSearch`: load, embed query, IVF or exact search, ranked `Hit`s with separate embed/search timings |
| `app/__main__.py` | `search`, `shell`, `evaluate` commands |
| `app/evaluate.py` | Held-out recall/latency/same-topic evaluation, hand-written text queries, plot and `summary.md` in `app/results/` |

Dependencies point one way: `metrics`, `topk` <- `store` <- `index/*` <- `persistence` <- `cli`.
The library's only external dependency is NumPy (matplotlib for plots, pytest for tests). `app/` additionally
uses sentence-transformers (with torch) and scikit-learn (dataset download only), pinned in `requirements.txt`.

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
| Which posts are kept / how text is cleaned | `app/corpus.py` |
| Embedding model | `app/embedder.py` (`MODEL_NAME`); delete `app/data/embeddings.npy` afterwards |
| Application index settings (nlist, nprobe) | `app/ingest.py` (build), `--nprobe` / `:nprobe` (query) |
| What the application evaluation measures | `app/evaluate.py` |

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
- Datasets are seeded; queries are fresh samples, never copies of stored vectors. Recall is deterministic for a given seed (identical across independent runs); latency is not (see 6.4).
- Each latency measurement is repeated (7 passes for N <= 10,000, 5 for 100,000); the reported mean is the median of the pass means.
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
| Application in a separate `app/` package, behind an `Embedder` interface | Library stays NumPy-only; tests run without torch; the model can be swapped | One more layer to maintain |
| Embeddings cached in `embeddings.npy`, invalidated only on shape change | Encoding is the slow step (57 s for 17.8k posts) | Changing the model or the cleaning rules without changing the shape needs a manual delete of the cache |
| Application timings reported as embedding ms and index-search ms, after an untimed warm-up | The neural model, not the index, is most of a query's cost; model load and first-call effects would otherwise be counted | A one-query CLI run reports steady-state, not cold-start, cost |
| Held-out queries for the application evaluation (posts removed from the index first) | A query that is itself indexed finds itself and inflates recall | Index is built on 500 fewer posts than the saved one |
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

IVF speed-up over flat in *distance computations* is about N / (L + P·N/L). With L ≈ √N this is
roughly √N / (1 + P) for balanced lists. Skewed data makes some lists much longer than N/L, and
cost then depends on which lists are probed. Measured latency speedups are much smaller than this
ideal because of per-query fixed costs (section 6.3).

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
  inner-product ordering. Measured: recall@10 at nprobe=1 was 0.759 for `dot` against 0.973 for
  Euclidean (section 6.5).
- **Static indexes:** IVF is built from a complete store; there is no insert or delete after
  build (planned).
- **Python-level search loop:** IVF queries are processed one at a time in a Python loop; Flat is
  vectorised. The code adds no threading of its own (NumPy's BLAS may). Profiling shows the
  resulting per-call NumPy overhead is why IVF gives no speedup at N = 1,000 (section 6.3).
- **List imbalance:** IVF latency depends on how evenly k-means splits the data.
- **Everything in RAM:** store and index are loaded fully into memory; no memory-mapping.
- **Ids** must be JSON-serialisable (int or str) to be saved.
- **Concurrency:** the structures are not designed for concurrent mutation.
- **Section 6 benchmarks use synthetic data only:** results will not transfer unchanged to real embeddings.
  Even the `overlapping` set is easier than typical embeddings; `gaussian` is the worst case. Real-embedding behaviour is
  measured in section 7 (held-out queries): it needs much more probing than the synthetic clustered data.
- **Application:** the model truncates each post to its first 256 tokens, so long posts are searched by
  their opening only; the corpus is 1990s English newsgroup text and quoted replies/signatures were
  stripped by the loader, not by us.
- **Timing noise:** reported latencies reproduce to about 5-12% (median) between independent runs, with
  occasional outliers; speedup differences below roughly 20-30% between configurations are not
  meaningful (section 6.4).
- **Only IVF is benchmarked so far.** HNSW and PQ comparisons, and a memory-versus-accuracy trade-off
  plot (IVF-Flat's index is only 1.6-8% of the vector memory, so memory barely varies), come with those algorithms.

## 6. Experimental results: IVF-Flat vs brute force

Setup: D = 128, Euclidean, K = 10, 200 queries per dataset, one query per call, seed 0, single machine
(Python 3.14.6, NumPy 2.5.5, 8 CPUs, macOS arm64). Raw rows: `bench/results/ivf_<kind>_<N>.json/.csv`;
every number below is copied from `bench/results/summary.md` (generated by `python -m bench.plot`).
Reproduce everything with `sh bench/run_day3_sweeps.sh && python -m bench.plot`.
Grid per N: nlist in {8..64} (1k), {16..256} (10k), {64..1024} (100k); nprobe in powers of two up to nlist.

### 6.1 Speedup at a recall floor (best configuration in the grid)

| Data | N | brute force ms/query | speedup at recall >= 0.90 | speedup at recall >= 0.95 |
|---|---|---|---|---|
| clustered | 1,000 | 0.057 | 1.02x | 1.02x |
| clustered | 10,000 | 0.281 | 4.46x | 4.01x |
| clustered | 100,000 | 3.327 | 17.20x | 15.67x |
| overlapping | 1,000 | 0.059 | 1.01x | 1.01x |
| overlapping | 10,000 | 0.295 | 4.63x | 4.02x |
| overlapping | 100,000 | 3.297 | 13.33x | 11.94x |
| gaussian | 1,000 | 0.062 | 0.58x | 0.56x |
| gaussian | 10,000 | 0.309 | 0.38x | 0.38x |
| gaussian | 100,000 | 3.240 | 0.23x | 0.23x |

(0.23x means IVF was about 4x *slower* than brute force.) Plots: `bench/results/plots/`
(`recall_vs_latency_*.png`, `recall_vs_nprobe_*.png`, `build_and_memory_vs_nlist.png`, `speedup_at_recall_0.90.png`).

### 6.2 What the results show

- **Speedup grows with N and depends on structure.** On clustered and overlapping data IVF reaches
  recall >= 0.95 with 12-16x lower latency at 100,000 vectors, 4x at 10,000, and none at 1,000.
- **`nprobe` is the accuracy/speed dial:** recall rises steeply over the first few probes and
  saturates near 1.0 (`recall_vs_nprobe_*.png`); beyond that more probing only adds latency.
- **Without cluster structure IVF loses.** On isotropic Gaussian data in 128-D, recall stays low until
  a large share of the lists is scanned (N = 100,000, nlist = 256: scanning 6% of the lists gave recall
  0.26, 25% gave 0.64, 50% gave 0.87), so reaching recall 0.9 needs scanning most of the data and the
  best qualifying setting is slower than brute force at every size. This is the expected
  limit of partition-based ANN in high dimensions, not a bug (probing every list returns exact results).
- **Build time and memory:** at 100,000 vectors the index builds in 5-9 s (k-means dominates; it
  trains on a 50,000-vector sample) and adds 0.8-1.3 MB for 48.8 MB of vectors. Index size relative to
  the vectors is 1.6-2.6% at 100,000 and up to 8.1% at 1,000. Build time is not monotonic in nlist
  (the number of k-means iterations until convergence varies).

### 6.3 Why small N shows no speedup, and why measured speedup is below the ideal

`python -m bench.overhead` profiles single-query IVF search (cProfile; shares, not absolute times, are
meaningful, and profiling inflates call-heavy code). At N = 1,000 (nlist 16, nprobe 2) a query scans
about 125 vectors instead of 1,000, yet roughly a third of the time is NumPy call bookkeeping
(`take_along_axis` and helpers inside `smallest_k`, `issubdtype`), a fixed cost per call that does not
shrink with the data. At N = 100,000 (nlist 512, nprobe 4) the idealised work drops about 77x
(100,000 / (512 + 4 x 195)) but measured latency drops 17x; there the largest share of time (44%) is the
body of `IVFIndex.search` itself, which includes gathering candidate rows by fancy indexing (we infer,
but did not separately time, that this copy dominates). Both point to the per-query Python path as the
optimisation target (planned: batched queries and a cheaper top-K for 1-D input).

### 6.4 Measurement reliability

Recall is deterministic: identical to the last digit across two independent full runs. Latency is not.
Comparing the reported latency of every configuration across the two runs: median change 5% (N=1k),
12% (10k), 5% (100k); 90th percentile 31%, 38%, 20%; worst case 378% (a 0.02 ms measurement at N=1k).
About 15% of rows in the final run show a >50% spread between their fastest and slowest pass (the median
reported is robust to a single bad pass). "Best speedup" picks the maximum over many noisy configurations
and is therefore biased slightly upward. Treat differences under roughly 20-30% as noise.

### 6.5 Metric comparison (overlapping data, N = 10,000, nlist = 64)

| metric | recall@10 at nprobe = 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| euclidean | 0.973 | 0.994 | 1.000 | 1.000 | 1.000 |
| cosine | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| dot | 0.759 | 0.851 | 0.906 | 0.951 | 0.997 |

Dot-product search needs more probes for the same recall because clusters are formed by L2 distance,
not inner product. (Cosine was already saturated on this dataset; it says little beyond "works".)

## 7. Experimental results: the semantic-search application (real embeddings)

Setup: 17,825 cleaned 20 Newsgroups posts, `all-MiniLM-L6-v2` (384-d), cosine. For the evaluation, 500 random posts
(seed 0) are removed, an index with `nlist` = 132 (about sqrt(N)) is built on the other 17,325, and the removed
posts are the queries, K = 10. Latency is one query per call, median of 5 passes, index search only (the query
embedding step is excluded). Machine: 8 CPUs, CPU only. Source: `app/results/heldout.json`, reproduced by
`python -m app evaluate --text-queries`; plot: `app/results/recall_vs_latency.png`.

Exact search takes 1.67 ms per query.

| nprobe | lists scanned | recall@10 | same-topic@10 | ms/query | speedup |
|---|---|---|---|---|---|
| 1 | 0.8% | 0.540 | 0.649 | 0.113 | 14.8x |
| 2 | 1.5% | 0.700 | 0.665 | 0.152 | 11.0x |
| 4 | 3.0% | 0.831 | 0.676 | 0.228 | 7.3x |
| 8 | 6.1% | 0.923 | 0.683 | 0.382 | 4.4x |
| 16 | 12.1% | 0.970 | 0.680 | 0.696 | 2.4x |
| 32 | 24.2% | 0.990 | 0.680 | 1.442 | 1.2x (spread 40%) |
| 64 | 48.5% | 0.998 | 0.680 | 2.850 | 0.59x |

### 7.1 What the results show

- **Recall is reproducible, latency is not exactly.** Recall was identical in two full runs. In the first run the
  `nprobe = 8` row measured 0.509 ms with a 75% spread between passes; in the second, 0.382 ms with 8%. Treat
  latency differences under roughly 30% as noise, as in section 6.4.
- **The best useful setting here is modest.** The best speedup with recall@10 >= 0.95 is 2.4x (`nprobe = 16`).
  Synthetic data at N = 10,000 gave about 4x and at 100,000 about 12-16x (section 6.1), so the gain here is smaller;
  the likely causes are the small corpus (17k) and embeddings that are less cleanly clustered than the synthetic
  data, but neither was isolated by an experiment. No attempt was made to tune `nlist` for this data; only `nlist` = 132 was run.
- **Past about 25% of the lists scanned, IVF is no faster than exact search** (1.2x at 32, slower at 64): it pays
  for ranking centroids and gathering candidates on top of scanning.
- **Same-topic@10 barely moves** (0.649 at nprobe 1, 0.680 from nprobe 16 on, the same as exact search): missing
  true neighbours costs little in newsgroup terms (a plausible reason, not tested: the missed posts are
  near-ties from the same group). Exact search itself reaches only 0.680 because many groups overlap in subject (for example the three
  religion groups, or the PC and Mac hardware groups); it is a proxy, not a relevance score.
- **Text queries (14 hand-written, K = 5, nprobe = 8, real model).** Mean fraction of results in an on-topic
  newsgroup: IVF 0.957, exact 0.943 (a difference of one or two results among 70; not meaningful). Overlap of IVF
  with exact: 0.971. The accepted newsgroups for each query were fixed before running.
- **End-to-end, the model dominates.** Median per query: embedding 4.6 ms, IVF search 0.49 ms, exact search
  1.77 ms. Replacing exact search by IVF saves about 1.3 ms of roughly 6.4 ms, so at this corpus size the
  application would feel the same with brute force; the index matters as the corpus grows (section 6: 12-16x at
  100k vectors). A few queries had embedding times of 100-600 ms (outliers, cause not investigated), which is why
  the report quotes medians.

Limitations of this evaluation: one dataset, one seed, one `nlist`; same-topic is a proxy; the 500 held-out queries are
whole posts, which are longer than typical search queries (the 14 text queries are the short-query check).
