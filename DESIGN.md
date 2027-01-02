# VectorForge design

Covers: architecture, algorithms, design decisions, complexity analysis, limitations.
Status of this document: describes what is implemented today (store, metrics, flat, k-means,
IVF with its optimised scan paths, HNSW with the neighbour heuristic, persistence, CLI, benchmark harness, IVF and HNSW benchmark results, semantic-search application). New algorithms are added here as they land.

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
  collection.py     Collection: store + index with add / delete / filtered search / save / load (depends on persistence; section 15)
  parallel.py       parallel_search: a query batch on several threads (depends on index/base; section 16)
  quantization.py   ProductQuantizer: train, encode, decode, ADC tables (depends on index/kmeans, metrics; used by index/ivfpq.py; section 13)
  cli.py, __main__.py   command line (depends on everything above)
  index/
    base.py         Index interface (depends on metrics, store)
    flat.py         FlatIndex, exact search (depends on base, topk)
    kmeans.py       kmeans(), assign() (depends on metrics)
    ivf.py          IVFIndex (depends on base, kmeans, topk)
    hnsw.py         HNSWIndex (depends on base, metrics, store)
app/                semantic-search application (corpus, embedder, ingest, search, evaluate, __main__); needs
                    requirements.txt; derived files go to app/data/ (git-ignored)
tests/              pytest suites: test_core, test_dynamic, test_bench_dynamic, test_parallel, test_bench_large, test_compare, test_integration_all, test_ivf, test_optimisations, test_hnsw, test_hnsw_integration, test_list_copy, test_persistence, test_cli, test_bench,
                    test_plot, test_app, test_app_search (app_helpers.py holds the fake embedder they share)
bench/              benchmark harness (datasets.py, evaluate.py, run.py, plot.py, overhead.py, optimise.py, hnsw_baseline.py, dynamic.py, compare.py);
                    run_day3_sweeps.sh reproduces results/ (json/csv per sweep, plots/, summary.md);
                    results/before_optimisation/ keeps the earlier sweep outputs
reports/            daily study reports (not part of the library)
```

| Module | Responsibility |
|---|---|
| `metrics.py` | Cosine, Euclidean, dot distances; all "smaller is better" |
| `topk.py` | Shared top-K selection |
| `store.py` | Vector storage, validation, id mapping, per-row metadata, tombstone deletion, `mask(where)` |
| `collection.py` | `Collection`: store and index together; `add` (indexes new rows), `delete`, `search(where=...)`, `save` / `load` |
| `parallel.py` | `parallel_search(index, queries, k, workers, mask, chunk)`: the same answer as `index.search`, on a thread pool |
| `index/base.py` | `Index` interface: `build`, `sync` (index rows added later), `search(queries, k, mask=None)`, `memory_bytes` |
| `index/flat.py` | Exact brute-force baseline |
| `index/kmeans.py` | k-means++ init and Lloyd iterations |
| `index/ivf.py` | IVF-Flat approximate index |
| `index/hnsw.py` | HNSW approximate index: layered graph, level sampling, insertion, neighbour heuristic, layer search |
| `persistence.py` | `.npz` save/load for Flat, IVF, HNSW and IVF-PQ; per-index state, deletion flags and metadata |
| `cli.py` | `build` / `search` / `add` / `delete` / `info` commands |
| `bench/datasets.py` | Seeded synthetic datasets (clustered, overlapping, gaussian) |
| `bench/evaluate.py` | Recall, latency, memory, speedup for one built index; algorithm registry |
| `bench/run.py` | Parameter sweeps (IVF and HNSW), result files, benchmark CLI |
| `bench/plot_hnsw.py` | HNSW plots and `summary_hnsw.md`, with the best IVF setting alongside |
| `bench/dynamic.py` | Day 13 measurements: filtered search, deletion, incremental insert (`results/dynamic.json` / `.csv`) |
| `bench/parallel.py` | Day 14: throughput of threaded query batches against the serial runs they must be compared with (`results/parallel_<tag>.json` / `.csv`) |
| `bench/large.py` | Day 14: the 1,000,000-vector benchmark for brute force, IVF and IVF-PQ, data generated in chunks (`results/large_1000000.json` / `.csv`) |
| `bench/compare.py` | Day 15: IVF-Flat, IVF-PQ and HNSW side by side from the stored sweeps (`plots/compare_*.png`, `summary_compare.md`); measures nothing itself |
| `bench/run_day10_sweeps.sh` | Reproduces the HNSW sweeps |
| `bench/list_copy.py` | Memory/latency of IVF with and without the list-ordered copy |
| `bench/plot.py` | Plots and `summary.md` generated from the result files |
| `bench/overhead.py` | cProfile breakdown of one IVF query (small vs large N) |
| `bench/optimise.py` | Before/after timings and result-row comparison for the Day 6 optimisations |
| `bench/hnsw_baseline.py` | Diagnostic: HNSW recall vs `ef_search`, layer-0 reachability, plain rule vs heuristic (Days 8-9) |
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
| Metadata matching rules (`where`) | `VectorStore.mask` in `store.py` |
| How an index skips deleted / filtered rows or takes new rows | `search(mask=...)` and `sync()` in each `index/*.py`; `Index._allowed` in `index/base.py` |
| IVF behaviour | `index/ivf.py` |
| HNSW behaviour (neighbour choice, descent, layer search) | `index/hnsw.py` (`_select_neighbours`, `_descend`, `_search_layer`) |
| Clustering | `index/kmeans.py` |
| File format | `persistence.py` (HNSW graph <-> arrays: `to_arrays` / `restore` in `index/hnsw.py`) |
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
- `vector_stats(name, vectors)` returns the per-vector quantity a metric can reuse (squared norms for
  Euclidean, norms for cosine, nothing for dot). Indexes that scan the same vectors for many queries
  compute it once and pass it as the metric's third argument instead of recomputing it per query.

### 2.2 Top-K selection (`topk.py`)
`np.argpartition` isolates the K smallest per row (introselect), then only those K are sorted.
Values are read back with plain advanced indexing rather than `np.take_along_axis` (same result,
6.4 µs instead of 11.1 µs per call on one 800-candidate row, measured), because IVF calls it per query.

### 2.3 Brute force (`FlatIndex`)
Compute all distances from each query to every vector (queries in blocks of 256), select top-K.
Exact by construction; it is the ground truth for recall.

### 2.4 k-means (`index/kmeans.py`)
k-means++ initialisation (D² sampling), then Lloyd iterations until the largest centroid
movement is below `tol` or `max_iter` (default 25). Empty clusters are re-seeded on the point
farthest from its centroid.

Two details matter for speed (both measured, Day 6). `assign` ranks centroids by ‖c‖² − 2 p·c: ‖p‖² is
the same for every centroid and sqrt is monotonic, so neither changes the argmin. Per-cluster sums use
a sort by label and one `np.add.reduceat` instead of `np.add.at`, whose unbuffered scatter-add took
74% of the build at 50,000 points and 512 clusters. On the structured inputs tried the output was
bit-identical to the earlier version; on structureless (Gaussian) data it is not, because rounding-level
differences send the run to a different but equally good local minimum (section 8.4).

### 2.5 IVF-Flat (`index/ivf.py`)
- Build: k-means (on up to `max_train_points` = 50,000 sampled vectors) gives L centroids; every
  vector is assigned to its nearest centroid. Lists are stored as `order` (rows grouped by list)
  and `offsets` (list boundaries). A copy of the vectors grouped by list (`list_vectors`) and their
  norms (`list_stats`) is kept next to them, so scanning a list is a contiguous read. This copy is
  derived data: it is not saved and `prepare_layout()` rebuilds it on load. `list_copy=False` (CLI `--no-list-copy`;
  default `True`) drops the copy: candidates are then gathered from the store through `order`, only the norms stay
  precomputed, and answers are unchanged. The setting is saved with the index (section 8.6).
- Search: rank the L centroids for the query, take the P nearest, compute exact distances to all
  vectors in those lists, return top-K. Two scan paths give the same answers:
  one-query-at-a-time (join the P contiguous list slices, one distance computation) and, when
  `queries * P / L >= 4`, a list-major batch path (each probed list is scored once for all queries that
  probe it, one matrix multiply per list; each (query, list) pair keeps a top-K in its own slot and a final
  top-K over the P·K slots gives the answer). The threshold of 4 is the measured break-even: at a ratio of
  about 2 the batch path ties or loses, at 8 it is 1.7-2.7x faster.
- P = L reproduces exact search (verified by test); smaller P trades recall for speed.
- Cosine: clustering uses L2-normalised vectors. Centroids are ranked with the index metric.

### 2.6 HNSW (`index/hnsw.py`)
Graph index (Malkov & Yashunin 2016). Every vector is a node on layer 0; a node also appears on layers
1..l, where l = floor(-ln U / ln M) for U uniform in (0, 1], so P(l >= i) = M^-i and each layer holds about
1/M of the one below (skip-list style). Each node keeps a neighbour list per layer it is on: at most M
links on layers >= 1 and 2M on layer 0.

- **Insert (`_insert`)**: draw the level, walk greedily from the entry point down to the node's level
  (`_descend`, one candidate per layer), then on each layer from there to 0 run `_search_layer` with
  `ef_construction` candidates, link the new node to the M chosen (`_select_neighbours`), add the reverse
  links, and trim any neighbour that now exceeds its cap to its closest `cap` (`_shrink`). A node above the
  current top layer becomes the entry point.
- **`_search_layer(q, entries, ef, layer)`**: best-first search. A min-heap of nodes to expand and a max-heap of
  the `ef` best found; neighbour distances are computed in one metric call per expanded node; it stops when the
  nearest unexpanded node is already farther than the worst kept result.
- **Search**: `_descend` to layer 1, then `_search_layer` on layer 0 with `ef = max(ef_search, k)`, return the k nearest.
  `ef_search` is the recall/speed dial. Missing results are padded with row -1 / distance inf, as in IVF.
- **Neighbour choice (`_select_neighbours`)**: with `heuristic=True` (default) the paper's Algorithm 4. Candidates are
  walked nearest-first and one is kept only if it is nearer to the new node than to every neighbour already kept, so
  a candidate "shadowed" by a chosen one is skipped; `keep_pruned=True` (default) then tops the list up to M with
  the nearest skipped candidates. One metric call gives all candidate-to-candidate distances (a c x c matrix). The same
  rule trims an overfull neighbour list (`_shrink`). `heuristic=False` is the plain "M closest" rule (the Day 8 version),
  kept for comparison. The paper's `extendCandidates` option is not implemented.
- Seeded: the same seed gives the same levels and the same graph.
- **Saving**: `to_arrays()` flattens the graph into three int64 arrays (`levels`; `link_counts`, one per (row, layer) pair
  in row order and layer order; `link_data`, all neighbour rows concatenated). `persistence.py` writes them next to the
  vectors and the parameters (M, ef_construction, ef_search, seed, heuristic, keep_pruned, entry row, top layer);
  `restore()` rebuilds the lists, checks that the counts agree with the levels and with the data length, and recomputes
  the norms (derived data, not saved). The random generator is not saved: it is only used while inserting, and re-seeded
  from `seed` on load.

### 2.7 Benchmark protocol (`bench/`)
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
| IVF keeps a list-ordered copy of the vectors (`list_vectors`) and their norms, rebuilt on load, not saved; `list_copy=False` turns the copy off (default on) | Candidate access was about half of query time at N=100,000 (91 µs of the gather vs 1.5 µs for views, 13 µs as one sequential copy, 200 varied queries): scattered rows miss the cache | Index memory roughly doubles (a second copy of the vectors); a little extra time at load |
| Two IVF scan paths chosen by `queries·nprobe/nlist` | Batch path amortises Python overhead and matmul setup when lists are shared; it loses when they are not | Two code paths to keep equal (a test asserts same rows) |
| Per-vector norms precomputed once (`vector_stats`) | Recomputing candidate norms was 12 of 22 µs per query distance step | 4 bytes per vector |
| HNSW neighbour lists are Python lists during build (`links[row][layer]`) | Insert appends and trims constantly; lists are the simplest correct structure | Larger than packed arrays; `memory_bytes()` reports the packed size, not the Python-object size |
| HNSW neighbour choice by the paper's heuristic (default), plain "M closest" kept behind `heuristic=False` | The plain rule left nodes unreachable and lost recall on clustered data; keeping both makes the effect measurable (section 11) | Build is about 2.3x slower (9.2 s vs 4.0 s at 5,000 x 128) and, on structureless data at small `ef_search`, recall was slightly lower (0.444 vs 0.493 at ef 10) |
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
| HNSW insert / search | about O(ef · M · D · log N) per operation | expected, from the paper; not fitted to our measurements. The number of layers is about log_M N |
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
| IVF `list_vectors` (list-ordered copy) | 4·N·D (same as the vectors themselves); 0 with `list_copy=False` |
| IVF `list_stats` (norms in list order) | 4·N (none for dot) |
| HNSW links, levels, norms | 8 per link (at most 2M per node on layer 0, at most M on each upper layer the node is on), 8 per node for its level, 4 per vector for norms; packed size reported by `memory_bytes()` (mean layer-0 degree measured at 22-25 for M = 16) |
| Search scratch | Flat: 4·block·N for the distance block; IVF: candidates of P lists per query |

## 5. Limitations

- **float32 precision:** Euclidean distance of a vector to itself comes out near 0.004, not 0
  (observed on random 64-D data). Rankings are fine; do not rely on `distance == 0` to detect
  exact duplicates.
- **IVF with dot product:** clusters are built with L2 distance, which does not match maximum
  inner-product ordering. Measured: recall@10 at nprobe=1 was 0.759 for `dot` against 0.973 for
  Euclidean (section 6.5).
- **Insert and delete (Day 13, section 15):** `sync()` adds rows to a built index without retraining. IVF and IVF-PQ keep their
  centroids and codebooks, so data from a new distribution is indexed badly (recall 0.72 against 1.00 for a rebuild in the
  one shifted-data test, section 15.2). Deletion is a tombstone: nothing is reclaimed, `len(store)` still counts dead rows,
  and there is no compaction (rebuild from the live rows instead).
- **Python-level search loop:** single IVF queries are still processed in a Python loop (the batch path loops
  over lists instead); Flat is vectorised. The library's own code is single-threaded (NumPy's BLAS may use threads); `parallel_search` (section 16) adds an optional thread pool on top. The
  per-call NumPy overhead is why IVF gives little speedup at N = 1,000 (section 6.3, and section 8 for what
  the Day 6 work changed).
- **IVF memory:** because of the list-ordered copy (section 2.5), an `IVFIndex` costs about as much memory as
  the vectors it indexes, not the 1.6-8% measured on Day 3, unless it is built with `list_copy=False`
  (about 3% of the vector memory, at the price of slower single-query search; section 8.6).
- **Ties:** when several vectors are at exactly the same distance, which of them fill the last top-K places
  depends on scan order, so two correct searches can return different ids. Tests that compare ids use data
  without ties.
- **List imbalance:** IVF latency depends on how evenly k-means splits the data.
- **Everything in RAM:** store and index are loaded fully into memory; no memory-mapping.
- **Ids** must be JSON-serialisable (int or str) to be saved.
- **Concurrency:** concurrent *searches* are safe (nothing in `search` changes shared state; tested with many threads on one index); adding, deleting or syncing while a search runs is not, and nothing locks against it.
- **Section 6 benchmarks use synthetic data only:** results will not transfer unchanged to real embeddings.
  Even the `overlapping` set is easier than typical embeddings; `gaussian` is the worst case. Real-embedding behaviour is
  measured in section 7 (held-out queries): it needs much more probing than the synthetic clustered data.
- **Application:** the model truncates each post to its first 256 tokens, so long posts are searched by
  their opening only; the corpus is 1990s English newsgroup text and quoted replies/signatures were
  stripped by the loader, not by us.
- **Timing noise:** reported latencies reproduce to about 5-12% (median) between independent runs, with
  occasional outliers; speedup differences below roughly 20-30% between configurations are not
  meaningful (section 6.4).
- **HNSW:** insert and search are Python loops, so a build takes 152-468 s at 100,000
  vectors (section 12) against about 1 s for IVF, and HNSW is slower than IVF at every size tested. With
  `heuristic=False` the graph can leave nodes unreachable (section 11). The random generator is not saved (it is re-seeded on
  load), so vectors inserted into a LOADED index draw different levels than they would have in the original process; the
  graph is valid, but it is not the graph a single uninterrupted run would have produced. Deleted nodes stay in the graph as
  waypoints. A selective filter makes a search walk much of the graph (section 15.1). With the `dot` metric the graph leaves 1.5-21% of the nodes unreachable from the entry point
  (9-20 of 600, 330-420 of 2,000; none for Euclidean or cosine), which unfiltered search does not notice but a filter can expose (section 17.3).
- **IVF-PQ** (section 14): without re-ranking its recall stays at or below 0.60 at 100,000 vectors; with re-ranking it needs the full vectors in memory, so its memory saving is real only for the approximate mode. It is slower than IVF-Flat at every size tested. Re-ranking values above 100 and `nbits` other than 8 were not benchmarked. The combined memory-versus-accuracy plots are `plots/ivfpq_memory_vs_recall_<N>.png`
  (IVF-Flat's index is about as large as the vectors, 102-109%, whatever the setting; HNSW's is 20-80% depending on M).

## 6. Experimental results: IVF-Flat vs brute force

Setup: D = 128, Euclidean, K = 10, 200 queries per dataset, one query per call, seed 0, single machine
(Python 3.14.6, NumPy 2.5.5, 8 CPUs, macOS arm64). Raw rows: `bench/results/ivf_<kind>_<N>.json/.csv`;
every number below is copied from `bench/results/summary.md` (generated by `python -m bench.plot`).
Reproduce everything with `sh bench/run_day3_sweeps.sh && python -m bench.plot`.
Grid per N: nlist in {8..64} (1k), {16..256} (10k), {64..1024} (100k); nprobe in powers of two up to nlist.

These are the results **after the Day 6 optimisations** (section 8). The Day 3 results, measured with the earlier
code, are kept in `bench/results/before_optimisation/` (same file names, plus its own `summary.md` and plots).

### 6.1 Speedup at a recall floor (best configuration in the grid)

| Data | N | brute force ms/query | speedup at recall >= 0.90 | speedup at recall >= 0.95 | (Day 3, before: >= 0.95) |
|---|---|---|---|---|---|
| clustered | 1,000 | 0.059 | 1.74x | 1.74x | 1.02x |
| clustered | 10,000 | 0.287 | 7.19x | 7.19x | 4.01x |
| clustered | 100,000 | 3.199 | 40.18x | 40.18x | 15.67x |
| overlapping | 1,000 | 0.053 | 1.56x | 1.56x | 1.01x |
| overlapping | 10,000 | 0.284 | 7.59x | 7.36x | 4.02x |
| overlapping | 100,000 | 2.951 | 37.19x | 37.19x | 11.94x |
| gaussian | 1,000 | 0.052 | 0.73x | 0.72x | 0.56x |
| gaussian | 10,000 | 0.285 | 1.05x | 1.05x | 0.38x |
| gaussian | 100,000 | 3.056 | 0.99x | 0.99x | 0.23x |

Plots: `bench/results/plots/` (`recall_vs_latency_*.png`, `recall_vs_nprobe_*.png`,
`build_and_memory_vs_nlist.png`, `speedup_at_recall_0.90.png`). In most 100,000-vector rows (all
clustered rows, and overlapping at recall 0.90 and 0.95) the best setting is the smallest `nlist` in the grid
(64) with `nprobe = 1`, i.e. at the edge of the grid, so a smaller `nlist` might do better still; it was not run.

### 6.2 What the results show

- **Speedup grows with N and depends on structure.** On clustered and overlapping data IVF reaches
  recall >= 0.95 with 37-40x lower latency at 100,000 vectors, 7x at 10,000, and 1.6-1.7x at 1,000.
- **`nprobe` is the accuracy/speed dial:** recall rises steeply over the first few probes and
  saturates near 1.0 (`recall_vs_nprobe_*.png`); beyond that more probing only adds latency.
- **Without cluster structure IVF does not win.** On isotropic Gaussian data in 128-D, recall stays low until
  a large share of the lists is scanned (N = 100,000, nlist = 256: scanning 6% of the lists gave recall
  0.26, 25% gave 0.64, 50% gave 0.87). The only settings that reach recall 0.9 probe (nearly) every list, so
  they are brute force in disguise and the speedup is about 1.0x (0.72-1.05x; the 1.05x at N = 10,000 is
  within measurement noise). Before the optimisation the corresponding settings were 1.8-4.3x slower than brute force.
  This is the expected limit of partition-based ANN in high dimensions, not a bug (probing every list returns
  exact results).
- **Build time and memory:** at 100,000 vectors the index builds in 0.8-4.5 s across the grid (Day 3: 5-9 s for
  the settings that were best then). The index is now about as large as the vectors it indexes (102-109% of
  the vector memory; it was 1.6-8% on Day 3) because of the list-ordered vector copy (section 2.5). Build time
  is not monotonic in nlist (the number of k-means iterations until convergence varies).

### 6.3 Where the time went before the optimisation (Day 3 diagnosis, old code)

`python -m bench.overhead` profiles single-query IVF search (cProfile; shares, not absolute times, are
meaningful, and profiling inflates call-heavy code). With the Day 3 code, at N = 1,000 (nlist 16, nprobe 2) a
query scans about 125 vectors instead of 1,000, yet roughly a third of the time was NumPy call bookkeeping
(`take_along_axis` and helpers inside `smallest_k`, `issubdtype`), a fixed cost per call that does not
shrink with the data. At N = 100,000 (nlist 512, nprobe 4) the idealised work drops about 77x
(100,000 / (512 + 4 x 195)) but measured latency dropped 17x; 44% of the time was inside `IVFIndex.search`
itself, which was suspected to be the candidate gather. Section 8 measures that suspicion (it was right: the
gather was 91 µs of a roughly 190 µs query) and what was done about it.

### 6.4 Measurement reliability

Day 3 (old code, two independent full runs): recall is deterministic, identical to the last digit. Latency is
not: comparing the reported latency of every configuration across the two runs, median change 5% (N=1k),
12% (10k), 5% (100k); 90th percentile 31%, 38%, 20%; worst case 378% (a 0.02 ms measurement at N=1k).
The post-optimisation sweeps were run once, so their run-to-run spread was not measured; 35 of 315 rows
(11%) show a >50% spread between their fastest and slowest pass (the median reported is robust to a single bad
pass), and the median spread is 9%. "Best speedup" picks the maximum over many noisy configurations and is
therefore biased slightly upward. Treat differences under roughly 20-30% as noise.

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

Exact search takes 1.60 ms per query. Numbers below are from the run after the Day 6 optimisations; the last
column is the same configuration measured on Day 5 with the earlier IVF (recall did not change).

| nprobe | lists scanned | recall@10 | same-topic@10 | ms/query | speedup | ms/query on Day 5 |
|---|---|---|---|---|---|---|
| 1 | 0.8% | 0.540 | 0.649 | 0.054 | 29.9x | 0.113 |
| 2 | 1.5% | 0.700 | 0.665 | 0.073 | 21.9x | 0.152 |
| 4 | 3.0% | 0.831 | 0.676 | 0.097 | 16.5x | 0.228 |
| 8 | 6.1% | 0.923 | 0.683 | 0.130 | 12.3x | 0.382 |
| 16 | 12.1% | 0.970 | 0.680 | 0.201 | 8.0x | 0.696 |
| 32 | 24.2% | 0.990 | 0.680 | 0.346 | 4.6x (spread 19%) | 1.442 |
| 64 | 48.5% | 0.998 | 0.680 | 0.592 | 2.7x (spread 48%) | 2.850 |

### 7.1 What the results show

- **Recall is reproducible, latency is not exactly.** Recall was identical in all three full runs (two on Day 5, one
  after the Day 6 optimisation, which is the evidence that the optimisation did not change answers on real
  embeddings). On Day 5 the `nprobe = 8` row measured 0.509 ms with a 75% spread between passes in one run and
  0.382 ms with 8% in the next. Treat latency differences under roughly 30% as noise, as in section 6.4.
- **The best useful setting.** The best speedup with recall@10 >= 0.95 is 8.0x (`nprobe = 16`; 2.4x on Day 5).
  Synthetic data at N = 10,000 gave about 7x and at 100,000 about 37-40x (section 6.1), so the gain here is smaller;
  the likely causes are the small corpus (17k) and embeddings that are less cleanly clustered than the synthetic
  data, but neither was isolated by an experiment. No attempt was made to tune `nlist` for this data; only `nlist` = 132 was run.
- **IVF is faster than exact search at every probe count tried**, but the advantage shrinks as more lists are
  scanned (2.7x at 48% of the lists). On Day 5 IVF was no faster than exact search beyond about 25% of the lists;
  the optimisation moved that crossover out of the tested range.
- **Same-topic@10 barely moves** (0.649 at nprobe 1, 0.680 from nprobe 16 on, the same as exact search): missing
  true neighbours costs little in newsgroup terms (a plausible reason, not tested: the missed posts are
  near-ties from the same group). Exact search itself reaches only 0.680 because many groups overlap in subject (for example the three
  religion groups, or the PC and Mac hardware groups); it is a proxy, not a relevance score.
- **Text queries (14 hand-written, K = 5, nprobe = 8, real model).** Mean fraction of results in an on-topic
  newsgroup: IVF 0.957, exact 0.943 (a difference of one or two results among 70; not meaningful). Overlap of IVF
  with exact: 0.971. The accepted newsgroups for each query were fixed before running.
- **End-to-end, the model dominates.** Median per query: embedding 5.7 ms, IVF search 0.52 ms, exact search
  1.62 ms. Replacing exact search by IVF saves about 1.1 ms of roughly 7.3 ms, so at this corpus size the
  application would feel about the same with brute force; the index matters as the corpus grows (section 6: 37-40x at
  100k vectors). These text-query timings are one call per query, not repeated passes, which probably explains
  why the IVF search shows 0.52 ms here against 0.13 ms in the table above (cold caches; not tested). A few queries
  had embedding times of 100-600 ms on Day 5 (outliers, cause not investigated), which is why the report quotes medians.

Limitations of this evaluation: one dataset, one seed, one `nlist`; same-topic is a proxy; the 500 held-out queries are
whole posts, which are longer than typical search queries (the 14 text queries are the short-query check).

## 8. Optimising IVF (Day 6): what was measured, what changed, what it cost

Method: capture a baseline with the old code (`python -m bench.optimise --label before`), change one thing at a
time, check answers did not change, then measure again (`--label after`, `--compare`). Data: `overlapping`,
D = 128, Euclidean, K = 10, 1,000 queries (200 for the single-query timing), seed 0.
Files: `bench/results/optimise_{before,after}.json/.npz`, `optimise_summary.md`.

### 8.1 Where the time was (each item measured before it was changed)

| Suspect (Day 3 plan) | Measurement | Verdict |
|---|---|---|
| k-means centroid update | `np.add.at` = 5.72 s of 7.73 s (74%) at 50,000 points, 512 clusters | Dominant cost of the build |
| k-means distance work | `euclidean_distance` 1.46 s: recomputes point norms and takes sqrt although only the argmin is needed | Secondary |
| Candidate gather in search | With 200 varied queries at N = 100,000, nprobe 4: gather 91.5 µs vs 13.4 µs as one sequential copy vs 1.5 µs as views of a list-ordered copy. A single repeated query showed only 17 µs (cache-hot), which is why the test uses varied queries | About half of query time |
| Candidate norms | 22.4 µs per distance call, 10.4 µs with norms precomputed | Worth fixing |
| Top-K helper overhead | 11.1 µs vs 6.4 µs per call on one 800-candidate row | Small but per query |
| Batched queries | One-query-at-a-time loop: batch mode gave no per-query gain | Needs a different algorithm, not tuning |

### 8.2 Changes

1. k-means: sort-and-`reduceat` for per-cluster sums; argmin without `||p||^2` or sqrt; point norms hoisted out of the k-means++ loop.
2. `smallest_k`: advanced indexing instead of `np.take_along_axis`.
3. `vector_stats` in `metrics.py` and an optional third argument on the metrics, so per-vector norms are computed once.
4. IVF keeps `list_vectors` / `list_stats` (grouped by list), rebuilt on load, not saved (file format unchanged).
5. List-major batch scan, used when `queries * nprobe / nlist >= 4` (break-even measured: ratio 2 ties or loses; ratio 8 is 1.7-2.7x faster).

### 8.3 Result (measured; `python -m bench.optimise --compare`)

| N | nlist | nprobe | build before -> after | single-query ms | batch ms/query | recall before -> after | same result rows |
|---|---|---|---|---|---|---|---|
| 1,000 | 16 | 2 | 0.02s -> 0.00s (10.6x) | 0.060 -> 0.038 (1.57x) | 0.033 -> 0.003 (10.61x) | 1.000 -> 1.000 | 100.0% of entries |
| 10,000 | 128 | 4 | 0.38s -> 0.05s (7.1x) | 0.086 -> 0.063 (1.36x) | 0.064 -> 0.013 (5.05x) | 1.000 -> 1.000 | 100.0% of entries |
| 100,000 | 512 | 4 | 7.35s -> 1.81s (4.1x) | 0.193 -> 0.087 (2.21x) | 0.148 -> 0.031 (4.84x) | 0.917 -> 0.917 | 100.0% of entries |
| 100,000 | 512 | 16 | 7.35s -> 1.81s (4.1x) | 0.483 -> 0.162 (2.99x) | 0.490 -> 0.066 (7.47x) | 1.000 -> 1.000 | 100.0% of entries |

Build times at 1,000 and 10,000 vectors are a few milliseconds to tens of milliseconds, so their ratios are rough.
Single-query latency improved 1.4-3.0x and batch throughput 4.8-10.6x per query. Distances differ from the old
ones by at most about 1e-5 (float32 rounding from the precomputed norms).
Each timing is a median of repeated passes on one run; differences under roughly 20-30% would be noise
(section 6.4), the gains here are larger than that.

### 8.4 Correctness evidence, and one place where the answers do change

- On these four configurations every result row is identical to the old code's.
- Across the 315 rows of the full re-run sweeps, recall equals the Day 3 value in 281 rows and differs in 34,
  by at most 0.0145 (31 of the 34 are Gaussian data, 3 are clustered at 100,000). The search code is not the
  cause: on identical lists the new search returns the same top-10 sets as the old algorithm for 200 of 200
  queries, on both scan paths. The cause is k-means: on structureless data rounding-level differences in the
  centroid choice send the new and old runs to different local minima (agreement 86.5% of training labels at
  N = 100,000, nlist = 128, Gaussian). The two clusterings are equally good: final inertia differs by 0.008%,
  less than the roughly 0.04% spread the old code itself shows between seeds. On the structured inputs tried,
  k-means output was bit-identical.
- Tests (`tests/test_optimisations.py`): cluster sums vs a scatter-add reference; `assign` vs full distances;
  `smallest_k` vs a full sort; precomputed norms vs recomputed; one-at-a-time vs batch scan return the same rows
  for all three metrics; both paths exact at full probe and padded identically; layout matches the store and is
  rebuilt on load; k-means quality vs a naive float64 Lloyd. Four deliberate breakages of the new code were each
  caught by a test (a fifth change was an equivalent mutant).

### 8.5 Cost and remaining profile

- **Memory:** index memory rose from 1.6-8% to 102-109% of the vector memory (section 6.2). With the copy on, an
  `IVFIndex` over 1,000,000 x 128 vectors adds about 0.5 GB on top of the 0.5 GB of vectors; `list_copy=False`
  removes that (section 8.6).
- **Remaining single-query profile** (`python -m bench.overhead`, shares): at N = 100,000, 23% in `_scan_each`,
  22% in `euclidean_distance`, 16% in `argpartition`; at N = 1,000, 25% `euclidean_distance`, 16% `smallest_k`,
  16% `_scan_each`. The per-call NumPy overhead has shrunk, not disappeared.
- **Not done:** a smaller `nlist` at 100,000 (the grid edge). Multithreading was tried on Day 14 (section 16) and reducing the scan
  work by quantisation was done on Days 11-12 (sections 13-14).

## 9. Requirements coverage

How each project requirement maps to code, a test and a recorded result. "Test" names the file that
checks it (`pytest` runs all of them: 342 tests when this was last updated, Day 15).

| Requirement | Where | Test | Recorded evidence |
|---|---|---|---|
| FR1 store vectors, unique ids, configurable dimension | `store.py` (`VectorStore(dim)`, int or str ids, duplicate ids rejected) | `test_core.py` (store add/get/growth/validation) | - |
| FR2 cosine, Euclidean, dot from scratch | `metrics.py` | `test_core.py` (each metric against a naive reference; zero-vector and self-distance cases) | section 2.1; metric comparison in 6.5 |
| FR3 brute-force search | `index/flat.py` | `test_core.py` (equals a full sort, 3 metrics) | exact baseline for every recall figure |
| FR4 at least one ANN algorithm from scratch | `index/ivf.py` with `index/kmeans.py` (own k-means++ and Lloyd); `index/hnsw.py`; `index/ivfpq.py` (IVF with product-quantized lists) | `test_ivf.py`, `test_optimisations.py`, `test_hnsw.py`, `test_ivfpq.py` | section 6 (IVF, synthetic), section 7 (IVF, real embeddings), section 12 (HNSW), section 14 (IVF-PQ) |
| FR5 configurable top-K | `k` argument on every `search`; `-k` on the CLI; `topk.py` | `test_core.py`, `test_ivf.py`, `test_cli.py` | - |
| FR6 bulk insert and index build | `VectorStore.add_batch`, `Index.build(store)`, `build` CLI command; later inserts through `Index.sync()`, `Collection.add`, `add` CLI command | `test_core.py`, `test_cli.py`, `test_dynamic.py` | build times in section 6 and 8; insert in section 15.2 |
| FR7 save and load | `persistence.py` (`.npz`, no pickle, atomic write) for Flat, IVF, HNSW and IVF-PQ | `test_persistence.py`, `test_hnsw_integration.py`, `test_ivfpq.py` (identical graph and results after a round trip; layout rebuilt on load in `test_optimisations.py`) | - |
| FR8 CLI / API / library | `python -m vectorforge {build,search,add,delete,info}`; the Python API in the README; `python -m app` | `test_cli.py`, `test_hnsw_integration.py`, `test_app_search.py`, `test_integration_all.py` (runs the README's Python and CLI examples as written) | section 17.4 |
| FR9 benchmark ANN against brute force | `bench/` | `test_bench.py`, `test_plot.py`, `test_hnsw_integration.py` | sections 6, 12, 14 and 17: 1k / 10k / 100k vectors, D = 128, recall@10, latency, build time, memory, speedup, nlist/nprobe, M/ef_construction/ef_search and M/rerank sweeps, plots; the three ANN indexes side by side in section 17 |
| FR10 practical application | `app/` semantic search over 20 Newsgroups | `test_app.py`, `test_app_search.py` (fake embedder, no torch needed) | section 7 (held-out recall and latency on real embeddings) |

Library restriction: `vectorforge/` imports only NumPy and the standard library, and a search of
`vectorforge/` and `bench/` finds no reference to FAISS, ChromaDB, Pinecone, Milvus, Annoy, hnswlib, scikit-learn or
SciPy. `app/` uses sentence-transformers (embeddings) and scikit-learn only to download the dataset; neither touches
the index code.

Benchmark scope against the required minimum: sizes 1,000 / 10,000 / 100,000 and D = 128 are covered for IVF-Flat on
synthetic data (section 6), and D = 384 on real embeddings at 17,325 vectors (section 7). The 1,000,000-vector
benchmark (brute force, IVF and IVF-PQ; section 16) uses one synthetic dataset; HNSW is not run at that size. Multithreaded query
batches exist and were measured (section 16). Dynamic insert/delete and metadata filtering exist for all four indexes
(section 15), measured at 10,000 vectors only. Product quantization is a
quantizer (section 13) and a searchable, saved IVF-PQ index (section 14). HNSW is a
second ANN algorithm (`index/hnsw.py`), saved, exposed in the CLI and benchmarked against brute force (section 12). All three ANN indexes are compared
side by side, and the whole life cycle is tested end to end, in section 17.

## 10. Reproducing the results

```bash
.venv/bin/python -m pytest                          # tests
sh bench/run_day3_sweeps.sh && .venv/bin/python -m bench.plot     # section 6 (about 2.5 minutes on the machine above)
sh bench/run_day10_sweeps.sh && .venv/bin/python -m bench.plot_hnsw   # section 12 (about 45 minutes: the 100,000-vector builds take 2.5-8 minutes each)
.venv/bin/python -m bench.pq_quantizer              # section 13 (about 7 minutes)
sh bench/run_day12_sweeps.sh && .venv/bin/python -m bench.plot_ivfpq   # section 14 (about 15 minutes)
.venv/bin/python -m bench.dynamic                   # section 15 (about 4 minutes: the HNSW builds dominate)
.venv/bin/python -m bench.parallel --tag default    # section 16.2 (about 4 minutes); repeat with VECLIB_MAXIMUM_THREADS=1 ... --tag blas1
.venv/bin/python -m bench.large                     # section 16.3 (about 3 minutes, peak memory about 1.6 GB)
.venv/bin/python -m bench.compare                   # section 17 (seconds; re-plots and re-summarises the stored sweeps, measures nothing)
.venv/bin/python -m bench.optimise --compare        # section 8.3 (needs both --label before and after runs on disk)
.venv/bin/python -m app.ingest && .venv/bin/python -m app evaluate --text-queries   # section 7 (downloads the dataset and model)
```

Recall figures reproduce exactly for a given seed on the same NumPy version; latency figures vary by roughly
5-12% (section 6.4). The `before` half of section 8.3 was measured with the earlier code and cannot be re-created
from the current code; it is stored in `bench/results/optimise_before.json`.

## 11. HNSW: the plain neighbour rule (Day 8) against the heuristic (Day 9)

Source: `python -m bench.hnsw_baseline` (a diagnostic; the parameter sweeps against brute force come with Day 10).
Setup: Euclidean, K = 10, M = 16, `ef_construction` = 100, 5,000 vectors of D = 128 from `bench.datasets`
(seed 0), 100 queries, exact search as ground truth, one machine (see section 6). Recall is deterministic for the seed
(identical in two runs); build times vary run to run. "Simple" is `heuristic=False` (the Day 8 rule: link the M closest);
"heuristic" is the default (section 2.6).

| ef_search | overlapping, simple | overlapping, heuristic | gaussian, simple | gaussian, heuristic |
|---|---|---|---|---|
| 10 | 0.781 | 0.985 | 0.493 | 0.444 |
| 20 | 0.850 | 1.000 | 0.628 | 0.619 |
| 50 | 0.941 | 1.000 | 0.824 | 0.837 |
| 100 | 0.961 | 1.000 | 0.925 | 0.945 |
| 200 | 0.991 | 1.000 | 0.972 | 0.992 |

| | build, simple | build, heuristic | unreachable from entry on layer 0 (simple / heuristic) |
|---|---|---|---|
| overlapping | 4.0 s | 9.2 s | 0 / 0 |
| gaussian | 6.4 s | 10.5 s | 19 / 0 |

Both graphs have 3 layers. 12 well-separated clusters (N = 2,000, D = 32, M = 8, `ef_construction` = 64, 60 queries):

| | reachable from entry | clusters reached | recall@10 at ef_search = 200 |
|---|---|---|---|
| simple | 1,649 / 2,000 | 11 / 12 | 0.930 |
| heuristic | 2,000 / 2,000 | 12 / 12 | 1.000 |

### 11.1 What this shows

- **`ef_search` is the dial**: recall rises with it for both rules, and the structureless (Gaussian) data needs a larger
  `ef_search` for the same recall, as with IVF's `nprobe`.
- **The heuristic removed the disconnection.** With the plain rule 19 of 5,000 Gaussian nodes and a whole cluster of
  the clustered set (351 of 2,000) could not be reached from the entry point; with the heuristic every node was
  reachable in all three datasets. On the overlapping data it raised recall at `ef_search` = 10 from 0.781 to 0.985 and
  reached 1.000 from `ef_search` = 20; on the clustered set recall at `ef_search` = 200 went from 0.930 to 1.000.
- **Why (supported, not proven):** the plain rule links a node only inside its dense neighbourhood, and trimming then
  drops what bridged neighbourhoods. The heuristic's change fixes exactly the symptom this predicts (unreachable nodes
  disappear). No experiment isolated the mechanism (for example by counting bridge links before and after trimming).
- **It is not a win everywhere.** On the Gaussian data the heuristic was slightly worse at the smallest `ef_search`
  (0.444 against 0.493 at 10; 0.619 against 0.628 at 20) and better from 50 up (0.992 against 0.972 at 200). These
  differences come from one dataset and one seed, so the small-`ef_search` loss is a measurement, not an established effect.
- **It costs build time.** 9.2 s against 4.0 s (overlapping) and 10.5 s against 6.4 s (Gaussian). The first
  implementation took about 20 s: it called the metric once per candidate and spent 71% of the build in
  `_select_neighbours` (profile at N = 2,000, 842,000 distance calls). Computing the candidate-to-candidate
  distances as one matrix per selection halved the build time; the chosen links are the same as the per-candidate version
  (a test compares both).
- Not measured: `keep_pruned=False`. Latency, speedup, build time at 10k-100k, M, `ef_construction` and memory: section 12.

### 11.2 Tests (`tests/test_hnsw.py`, 37 tests)

Day 8 (24): graph invariants (degree caps, no self-loops or duplicates, neighbours exist on their layer, entry point on the
top layer), geometric level sampling (P(level >= i) = M^-i within 0.01), thinner upper layers, seeded determinism,
`_search_layer` output (sorted, unique, true distances, never more than `ef`), the greedy descent (never ends farther than it
started; `search` uses it), exactness on a complete graph, recall vs `FlatIndex` for three metrics (measured 0.996 / 1.0 /
0.996 with the Day 8 rule, asserted at >= 0.98; the same assertion passes with the heuristic), monotone recall in `ef_search`,
padding for `k > N`, and error cases.
Day 9 (13): the heuristic equals a plain pair-by-pair transcription of the paper (3 metrics, with and without `keep_pruned`);
a hand-built case where a shadowed candidate is skipped and then appended last; selection properties (size, uniqueness,
nearest always kept); `_shrink` with both rules, including a hand-built case where they disagree; the clustered dataset
(heuristic reaches all nodes and recall >= 0.99, plain rule does not: reachable < N and recall < 0.96); degree and layer
invariants for both rules.

Deliberate breakages of the code in a scratch copy: Day 8, seven (each caught; "no descent" was missed at first, which led to
`_descend` and its tests). Day 9, eight (inverted or `max` comparison, no top-up, skipped candidates never used, heuristic
ignored, trimming that bypasses the heuristic, no limit of M, wrong matrix row); the first run missed "trimming that bypasses
the heuristic", which led to the hand-built `_shrink` test, after which all eight were caught.

### 8.6 Switching the copy off (`list_copy=False`)

Added at the owner's request after Day 6; the copy stays on by default. With the switch off `IVFIndex` keeps
`centroids`, `order`, `offsets` and the per-vector norms (`list_stats`, 4 bytes per vector) and gathers candidates from
the store at query time, which is the scattered read that section 8.1 measured as slow. Source:
`python -m bench.list_copy` (overlapping data, D = 128, Euclidean, K = 10, 1,000 queries, 200 for the single-query column,
medians of repeated passes, one run; the 100,000-vector build is one build per setting):

| N | nlist | nprobe | copy | index MB (vectors MB) | single-query ms | batch ms/query | recall |
|---|---|---|---|---|---|---|---|
| 10,000 | 128 | 4 | on | 5.06 (4.9) | 0.058 | 0.013 | 1.000 |
| 10,000 | 128 | 4 | off | 0.18 (4.9) | 0.069 | 0.014 | 1.000 |
| 100,000 | 512 | 4 | on | 50.23 (48.8) | 0.087 | 0.031 | 0.917 |
| 100,000 | 512 | 4 | off | 1.40 (48.8) | 0.163 | 0.042 | 0.917 |
| 100,000 | 512 | 16 | on | 50.23 (48.8) | 0.171 | 0.065 | 1.000 |
| 100,000 | 512 | 16 | off | 1.40 (48.8) | 0.425 | 0.073 | 1.000 |

- Result rows are identical with the copy on and off in every row above (and in `tests/test_list_copy.py`, for three metrics
  on both scan paths).
- At 100,000 vectors, turning the copy off cuts index memory from 103% to 3% of the vector memory, and makes a
  single query 1.9x (nprobe 4) to 2.5x (nprobe 16) slower and batch throughput 1.1-1.35x slower. At 10,000 vectors the
  single-query penalty is 1.2x. Build time is unchanged within noise (1.90 s vs 1.74 s at 100,000, one build each).
- The penalty grows with the number of vectors scanned per query because the gather reads more scattered rows. No
  measurement beyond 100,000 vectors was made; the effect at 1,000,000 is expected to be larger but is not measured.
- Persistence: the setting is saved in the file's parameters; files written before it existed load with the copy on.

## 12. HNSW vs brute force and vs IVF (Day 10)

Setup as in section 6: D = 128, Euclidean, K = 10, 200 queries, one query per call, seed 0, same machine (Python 3.14.6,
NumPy 2.5.5, 8 CPUs), latency = median of repeated passes (7 for N <= 10,000, 5 for 100,000), speedup against brute force
measured in the same sweep. Grids: N = 1,000 and 10,000: M in {8, 16, 32} x `ef_construction` in {50, 100, 200} x
`ef_search` in {10, 20, 50, 100, 200, 400}; N = 100,000: M in {16, 32}, `ef_construction` = 100, same `ef_search` values
(a full grid would take hours: one 100,000-vector build is 2.5-8 minutes). Heuristic neighbour rule, defaults otherwise.
Raw rows: `bench/results/hnsw_<kind>_<N>.json/.csv` (360 HNSW rows plus the brute-force rows). Tables:
`bench/results/summary_hnsw.md`; plots: `bench/results/plots/hnsw_*.png`. Reproduce with `sh bench/run_day10_sweeps.sh &&
python -m bench.plot_hnsw`. Every number below is from those files.

### 12.1 Best speedup at recall >= 0.95 (best HNSW setting in the grid, against the best IVF setting from section 6.1)

| Data | N | brute force ms/query | HNSW speedup | setting (M, ef_construction, ef_search) | recall | HNSW build | IVF speedup | IVF build |
|---|---|---|---|---|---|---|---|---|
| clustered | 1,000 | 0.054 | 0.37x | 32, 100, 10 | 1.000 | 1.4 s | 1.74x | 0.00 s |
| clustered | 10,000 | 0.283 | 1.51x | 32, 50, 10 | 0.960 | 14.3 s | 7.19x | 0.03 s |
| clustered | 100,000 | 3.333 | 6.65x | 32, 100, 20 | 0.963 | 225.5 s | 40.18x | 0.94 s |
| overlapping | 1,000 | 0.054 | 0.35x | 32, 50, 10 | 1.000 | 1.3 s | 1.56x | 0.00 s |
| overlapping | 10,000 | 0.286 | 1.46x | 32, 50, 10 | 0.975 | 15.6 s | 7.36x | 0.04 s |
| overlapping | 100,000 | 3.150 | 3.51x | 32, 100, 50 | 0.984 | 240.1 s | 37.19x | 0.79 s |
| gaussian | 1,000 | 0.052 | 0.14x | 32, 50, 20 | 0.970 | 1.7 s | 0.72x | 0.01 s |
| gaussian | 10,000 | 0.288 | 0.15x | 32, 200, 100 | 0.975 | 40.9 s | 1.05x | 0.07 s |
| gaussian | 100,000 | 3.179 | none reached 0.95 | best recall 0.945 (32, 100, 400) at 0.33x | 0.945 | 467.5 s | 0.99x | 0.83 s |

Index memory at 100,000 vectors (vectors take 48.8 MB): HNSW 20.7 MB (M = 16, 42%) and 38.8 MB (M = 32, 80%) as packed
arrays; IVF 50.0 MB with the list-ordered copy (103%) or 1.4 MB without it (3%, section 8.6). Latency of brute force is the
same machine and protocol as section 6; IVF numbers are the Day 6 sweeps.

### 12.2 What the results show

- **In this implementation HNSW is slower than IVF at every size and data kind tested, and slower than brute force below
  10,000 vectors.** Speedups at recall >= 0.95 are 0.35-0.37x at N = 1,000 (no row of the 54 per dataset beat brute
  force), about 1.5x at 10,000 (11-15 of 54 rows faster than brute force on clustered/overlapping data), and 3.5-6.7x at
  100,000, against IVF's 37-40x at 100,000. The 100,000-vector builds took 152-468 s against under 1.3 s for IVF.
- **Why (hypothesis, not profiled):** each query is a Python loop that makes one NumPy distance call per expanded node,
  so even `ef_search` = 10 costs 0.15-0.50 ms across all sweeps while IVF scans a few contiguous lists with a few
  matrix multiplications. HNSW's advantage, far fewer distance computations, would need a larger N, or compiled code, to
  outweigh that fixed cost. This is a statement about this implementation, not about the algorithm. The search path was not profiled on Day 10.
- **`ef_search` is the dial, `M` the capacity.** Recall never decreased as `ef_search` grew, in all 60 (dataset, N, M, `ef_construction`) groups (`hnsw_recall_vs_ef_*.png`).
  At 100,000 clustered vectors M = 16 needs `ef_search` = 50 for recall 0.969 (1.32 ms, 2.5x), M = 32 reaches 0.963 at
  `ef_search` = 20 (0.50 ms, 6.7x); the larger M gave the best result at every size, and M = 32 is the largest tried.
- **`ef_construction` barely mattered in the tested range, and costs build time.** At N = 10,000, M = 16, `ef_search` = 10,
  recall for `ef_construction` 50 / 100 / 200 was 0.955 / 0.984 / 0.971 (overlapping), 0.970 / 0.994 / 0.994 (clustered) and
  0.37 for all three (Gaussian); build time rose from 9.4 to 25.7 s (overlapping) over the same range. Single builds, so
  differences of a few hundredths are within what one extra build might change.
- **Structureless data defeats the graph.** On Gaussian data at 100,000 vectors recall reached only 0.945 even at
  `ef_search` = 400 with M = 32, at 9.6 ms per query (3x slower than brute force); at M = 16 the best was 0.812.
  IVF also gains nothing here, but it degrades to brute force (0.99x) instead of getting slower than it.
- **Index size** grows linearly with M (about 0.2 MB per 1,000 vectors at M = 16, 0.4 MB at M = 32, from the table
  of build sizes in `summary_hnsw.md`).
- **Grid-edge caveat.** On clustered and overlapping data at N = 1,000 and 10,000 the best setting is `ef_search` = 10, the
  smallest tried, with M = 32, the largest tried, so smaller `ef_search` and larger M might do better; neither was run. At 100,000 only
  `ef_construction` = 100 was run.
- **Timing noise.** 37 of 360 HNSW rows (10%) have a spread above 50% between their fastest and slowest pass; the median
  spread is 11%. Each setting was built and timed once; treat speedup differences below roughly 30% as noise (section 6.4).

### 12.3 Tests (`tests/test_hnsw_integration.py`, 15 tests)

Round trip for three metrics (identical graph, entry point, results, memory), every parameter surviving save/load, string ids
and a one-vector index, the array layout, rejection of inconsistent arrays, no pickled objects in the file, the CLI
(`build --index hnsw`, `info`, `search --ef-search`, defaults, and that the override reaches the loaded index) and the
benchmark harness (row layout, one build per `ef_search` sweep, parameter-name check, `bench.run` options reaching the index).
Ten deliberate breakages in a scratch copy: eight were caught at once; two survived (the CLI `--ef-search` override and the
`bench.run --M` option were never checked for taking effect), tests were added, and all ten are now caught.


## 13. Product quantization (Day 11): the quantizer on its own

`vectorforge/quantization.py` holds `ProductQuantizer`, the building block for compressed indexes. The IVF-PQ index built on it is section 14; this section measures the quantizer alone: how much it compresses, how
much accuracy it keeps, and what an exhaustive scan over the codes costs.

### 13.1 How it works

A D-dimensional float32 vector takes 4D bytes. PQ cuts it into M contiguous sub-vectors of D/M dimensions and replaces each
by the number of its nearest centroid in a codebook of 2^nbits entries (256 for nbits = 8) trained for that subspace. A
vector becomes M `uint8` numbers: with D = 128 and M = 16, 512 bytes become 16 (32x).

- **Train** (`train`): one `kmeans` run (the same from-scratch k-means IVF uses, k-means++ start) per subspace, on at most
  `max_train_points` = 50,000 sampled vectors; the subspace gets seed `seed + m` so the runs are independent. Result:
  `codebooks` of shape (M, 256, D/M). Needs at least 2^nbits training vectors.
- **Encode / decode** (`encode`, `decode`): encode runs `kmeans.assign` once per subspace, in blocks of 65,536 vectors;
  decode gathers the chosen centroids and concatenates them (the "reconstruction").
- **Asymmetric distance computation, ADC** (`distance_table`, `distances`): the query stays exact. For one query, a table
  of shape (M, 256) holds each centroid's contribution to the distance; the distance to a stored code is then M lookups and
  a sum, with no D-dimensional arithmetic per stored vector. Euclidean: sum of squared sub-distances, then square root
  (valid because subspaces are orthogonal). Dot: minus the sum of sub-inner-products. Cosine: vectors are L2-normalised
  first (as IVF does for clustering) and the distance is 1 - q.x_hat / |x_hat|, where |x_hat|^2 is the sum of the chosen
  centroids' squared norms, taken from a small table, so nothing extra is stored per vector. ADC equals the exact
  distance between the query and the *reconstruction* of the stored vector (tested for all three metrics), so the only
  error is the quantization of stored vectors, never of the query.
- **Size**: codes cost n x M bytes; the codebooks cost 256 x D x 4 bytes = 128 KiB at D = 128, whatever n and M are.
  Compression is 4D/M per vector, codebooks not counted.

### 13.2 Measurements (`python -m bench.pq_quantizer`, results in `bench/results/pq_quantizer.json` / `.csv`)

D = 128, Euclidean, K = 10, nbits = 8, 200 queries, seed 0, one run per cell. The quantizer is trained on the same base
vectors that are then encoded (as when building an index). "rel. error" is mean ||x - x_hat||^2 divided by mean
||x - mean||^2, so 1.0 means no better than storing the mean vector. "Re-ranked": take the 100 best codes by ADC and sort
them by exact distance (this needs the original vectors, so it does not save memory; it shows what is lost in ranking).
Scan times are the median of 5 passes of single queries (the protocol of section 2.7); the ADC time includes building the
query's table. Shown for N = 100,000 (vectors: 48.8 MiB; codes 1.5 MiB at M = 16, 3.1 MiB at M = 32); the N = 10,000
rows are in the CSV and agree in shape.

| data | M | compression | rel. error | Recall@10 (ADC) | Recall@10 (ADC top-100, re-ranked) | ADC scan ms | exact scan ms | train s |
|---|---|---|---|---|---|---|---|---|
| clustered | 4 | 128x | 0.098 | 0.015 | 0.170 | 0.62 | 3.06 | 2.5 |
| clustered | 8 | 64x | 0.096 | 0.029 | 0.229 | 1.25 | 3.12 | 4.8 |
| clustered | 16 | 32x | 0.089 | 0.045 | 0.308 | 2.43 | 3.10 | 7.8 |
| clustered | 32 | 16x | 0.055 | 0.195 | 0.691 | 5.00 | 3.09 | 15.3 |
| clustered | 64 | 8x | 0.006 | 0.677 | 1.000 | 12.22 | 3.07 | 30.0 |
| overlapping | 4 | 128x | 0.488 | 0.019 | 0.165 | 0.63 | 2.97 | 2.5 |
| overlapping | 8 | 64x | 0.446 | 0.048 | 0.303 | 1.22 | 2.96 | 4.5 |
| overlapping | 16 | 32x | 0.292 | 0.189 | 0.664 | 2.44 | 2.95 | 7.8 |
| overlapping | 32 | 16x | 0.093 | 0.467 | 0.975 | 4.97 | 3.27 | 15.1 |
| overlapping | 64 | 8x | 0.008 | 0.826 | 1.000 | 12.84 | 3.00 | 31.7 |
| gaussian | 4 | 128x | 0.757 | 0.011 | 0.060 | 0.62 | 3.06 | 2.7 |
| gaussian | 8 | 64x | 0.571 | 0.042 | 0.159 | 1.27 | 3.37 | 4.7 |
| gaussian | 16 | 32x | 0.319 | 0.136 | 0.446 | 2.48 | 3.30 | 8.0 |
| gaussian | 32 | 16x | 0.097 | 0.429 | 0.924 | 4.99 | 3.36 | 15.1 |
| gaussian | 64 | 8x | 0.008 | 0.812 | 1.000 | 11.86 | 3.20 | 29.4 |

### 13.3 What the results show

- **Accuracy rises steeply with M; compression falls with it.** At 100,000 vectors, ranking by ADC alone gives Recall@10
  between 0.01 and 0.05 at 64-128x compression and 0.43-0.83 at 8-16x (M = 32 and 64, except clustered at M = 32: 0.195).
  Pure ADC ranking is not a competitive search at high compression on this data.
- **Re-ranking recovers most of it, at a memory cost.** Re-ranking the ADC top-100 gives 0.92-0.98 at M = 32 on overlapping
  and gaussian data and 1.000 at M = 64 on every kind, but it needs the original vectors, which is what PQ was meant to avoid.
  The usual route to keep both is IVF to narrow the candidates, which is IVF-PQ (section 14).
- **The relative error understates how hard the data is for `clustered`.** Most of its variance is the distance between
  cluster centres, which even 4 subspaces capture (rel. error 0.098 at M = 4), yet Recall@10 is only 0.015: the neighbours
  of a query are all in one cluster, where the within-cluster detail is what the ranking depends on, and that detail is
  what quantization removes. Reconstruction error alone does not predict search quality.
- **Gaussian data is the hardest, as for the other indexes**: the highest reconstruction error for M <= 32 (equal to overlapping at M = 64) and the lowest re-ranked recall at M = 4 and 8.
- **In this NumPy implementation, an ADC scan is slower than the exact brute-force scan once M >= 32 at 100,000 vectors**
  (5.0-12.8 ms against 3.1-3.4 ms); at M = 16 it is slightly faster (2.4-2.5 ms against 3.0-3.3 ms) and at M = 4-8 clearly
  faster (0.6-1.3 ms). The exact scan is one BLAS matrix multiply; the ADC scan does M separate gathers over the 100,000 codes. This explanation is untested (the scan was not
  profiled). So here PQ is a memory technique, not a speed technique; that is a statement about this implementation, not
  about PQ in compiled code with SIMD lookup tables.
- **Training is the main cost**: 2.5 s at M = 4 to about 30 s at M = 64 (100,000 vectors, 50,000 used), roughly linear in M
  because there is one k-means run per subspace.

Caveats: one run per cell (timings carry the 5-12% noise of section 6.4; recall is deterministic for the seed); synthetic data
only, Euclidean only, nbits = 8 only; the quantizer is evaluated on the vectors it was trained on, which flatters M = 64
(2-dimensional subspaces with 256 centroids each nearly memorise the data: rel. error 0.006-0.008); the re-ranking step is
not timed; no real-embedding measurement yet.

### 13.4 Tests (`tests/test_quantization.py`, 21 tests)

Parameter validation (M must divide D, nbits 1-8, unknown metric, too few training vectors, untrained use, shapes); codebook
shape and determinism; each subspace trained on its own columns only; `encode` equals a naive nearest-centroid search per
subspace (also across block sizes) and goes through `kmeans.assign`; `decode` gathers the chosen centroids; reconstruction error
falls with more subspaces and centroids; a quantizer with one centroid per training vector reproduces it exactly; the training
sample cap is honoured; ADC equals the exact distance to the reconstruction for euclidean, cosine and dot; the table
layout; single-vector queries; cosine independent of vector length; ADC ranking finds most true neighbours and more
subspaces give higher recall. Twelve deliberate breakages in a scratch copy (wrong sub-vector slice, same seed in every
subspace, dropped cross term, missing square root, flipped dot sign, missing cosine norm, missing normalisation, wrong decode
gather, wrong centroid norms, encoding only the first block, ignored sample cap, summing only one subspace): ten were caught at
once; two survived (the sample cap and the per-subspace seed were never checked), tests were added, and all twelve are now caught.

## 14. IVF-PQ: product quantization inside an inverted file (Day 12)

`vectorforge/index/ivfpq.py` (`IVFPQIndex`) combines section 2.5 (inverted lists) with section 13 (product quantizer):
the lists store M-byte codes instead of full vectors. It is saved and loaded (`persistence.py`), available in the CLI
(`build --index ivfpq --nlist 64 --pq-m 16 --nbits 8 --rerank 100`, `search --nprobe --rerank`) and in the benchmark harness
(`bench.run --algo ivfpq --nlist .. --M .. --nprobe .. --rerank ..`).

### 14.1 How it works

- **Build**: k-means gives `nlist` coarse centroids (same code and training-sample cap as IVF-Flat). Each vector is replaced by
  its *residual*, the vector minus the centroid of its list, and a `ProductQuantizer` is trained on the residuals and encodes
  them. Residuals are smaller and more alike than raw vectors, so the same 256 centroids per subspace describe them better.
  Codes are stored list by list (`order` as int32, `offsets`, `codes` (n, M) uint8), so a list is one contiguous slice.
- **Search**: rank the centroids, take the `nprobe` best lists. The ADC table (section 13.1) now depends on the list: it is built
  from the query's residual `q - c` for each probed list (shape (nprobe, M, 256)). All probed lists' codes are concatenated and
  scored in one fancy-indexed gather and a sum. Then either the best k by approximate distance are returned, or, with
  `rerank = R > k`, the best R by approximate distance are re-scored with exact distances from the full vectors in the store
  and the best k of those are returned.
- **Metrics**: euclidean uses the residual tables directly. Cosine normalises vectors first (as IVF-Flat does), so
  ||q - x||^2 = 2 - 2 cos, and the reported approximate distance is the summed squared distance / 2. Dot uses q.x = q.c + q.r:
  the table (minus q.r contributions) does not depend on the list and the term -q.c is added per list.
- **Memory** (`memory_bytes`, store excluded): centroids, order (4 bytes per vector), offsets, codes (M bytes per vector) and
  codebooks (128 KiB at D = 128). The full vectors stay in the store and are only read when `rerank` is set.
- **File**: `centroids`, `order`, `offsets`, `codes`, `codebooks` arrays plus the parameters in the JSON meta; no pickle. Loading
  checks that sizes, offsets and the order permutation are consistent (`ValueError` otherwise). `FORMAT_VERSION` stays 1.

### 14.2 Measurements (`sh bench/run_day12_sweeps.sh && python -m bench.plot_ivfpq`)

1,116 IVF-PQ rows plus brute force, in nine sweeps (three dataset kinds x N = 1,000 / 10,000 / 100,000, D = 128, Euclidean,
K = 10, 8 bits per code): nlist {8,16,32} / {32,64,128} / {256,512}, M {8,16,32} / {8,16,32} / {16,32}, nprobe 1-16 / 1-32 / 1-64,
rerank {0, 20, 100}. Same protocol as sections 2.7 and 12 (one query per call, median of repeated passes, speedup against brute
force in the same sweep). Full tables: `bench/results/summary_ivfpq.md`; plots: `plots/ivfpq_recall_vs_latency_<kind>.png`,
`plots/ivfpq_memory_vs_recall_<N>.png`.

**Best speedup at recall >= 0.95** (best setting in each grid; `-` = no setting reached it). IVF-PQ here is the best setting
*with* re-ranking, because no setting without re-ranking reached 0.90 (below). Index MB excludes the stored vectors (48.83 MB at
100,000); re-ranking needs them.

| data | N | IVF-PQ speedup (index MB) | IVF-Flat speedup (index MB) | HNSW speedup (index MB) |
|---|---|---|---|---|
| clustered | 1,000 | 0.44x (0.14) | 1.74x (0.50) | 0.37x (0.41) |
| clustered | 10,000 | 2.34x (0.27) | 7.19x (5.03) | 1.51x (4.10) |
| clustered | 100,000 | 6.04x (3.69) | 40.18x (50.00) | 6.65x (38.83) |
| overlapping | 1,000 | 0.44x (0.14) | 1.56x (0.50) | 0.35x (0.41) |
| overlapping | 10,000 | 2.05x (0.27) | 7.36x (5.03) | 1.46x (4.09) |
| overlapping | 100,000 | 5.15x (3.69) | 37.19x (50.00) | 3.51x (38.82) |
| gaussian | 1,000 | 0.17x (0.15) | 0.72x (0.50) | 0.14x (0.38) |
| gaussian | 10,000 | 0.12x (0.48) | 1.05x (5.01) | 0.15x (3.88) |
| gaussian | 100,000 | - (best recall 0.633) | 0.99x (50.00) | - (best recall 0.945) |

**Highest recall reached without re-ranking** (any nlist, M, nprobe in the grid): 0.71-0.80 at N = 1,000, 0.54-0.72 at 10,000,
0.38-0.60 at 100,000 (gaussian lowest, clustered/overlapping highest). The highest values are at M = 32, the largest M tried.

**Memory at N = 100,000** (48.83 MB of vectors): index 2.2-2.3 MB at M = 16 (4.4-4.7%) and 3.7-3.8 MB at M = 32 (7.6-7.8%),
against 50.0 MB for IVF-Flat (its list-ordered copy, section 2.5) and 20.7 / 38.8 MB for HNSW (M = 16 / 32). Build time at that size:
9.4-10.4 s (M = 16), 17-19 s (M = 32).

**What re-ranking does** (100,000 vectors, nlist 256, M 32, nprobe 8): recall at rerank 0 / 20 / 100 is 0.599 / 0.798 / 0.996
(clustered) and 0.595 / 0.816 / 1.000 (overlapping), at 0.83-0.89 ms per query in all three cases, so re-scoring 100 candidates
costs little time here. On gaussian data it does not help (0.147 / 0.160 / 0.162): the true neighbours are not among the 100 best
by approximate distance. Larger `rerank` values were not tried.

**Residuals**: at 100,000 overlapping vectors with M = 32, the plain quantizer scanning every code reaches Recall@10 0.467
(section 13.2), while IVF-PQ probing at most 64 of 256 lists reaches 0.595 without re-ranking. This is consistent with residual
encoding being more accurate, but the two differ in two ways (residuals and list structure) and I did not separate them.

### 14.3 What the results show

- **No setting here is both small and accurate.** Without re-ranking the index is 13-23x smaller than IVF-Flat's at 100,000
  vectors, but recall stays at or below 0.60 (0.38 on gaussian). With re-ranking recall reaches 0.99+, but the full vectors
  (48.83 MB) must stay in memory, so the memory in use is the vectors plus 2-4 MB, not less than IVF-Flat's 50 MB. PQ's
  memory saving is real only if the application accepts the low approximate recall, or can fetch full vectors from slower storage
  (not implemented or measured here).
- **IVF-PQ is slower than IVF-Flat in this implementation**: 5-6x against 37-40x over brute force at 100,000 vectors (clustered
  and overlapping, recall >= 0.95), and below IVF-Flat at every other size too. It is comparable to HNSW at 100,000 (6.04x vs 6.65x
  clustered; 5.15x vs 3.51x overlapping) while building in 9-19 s instead of 152-468 s. Why it is slower than IVF-Flat is not
  profiled; a likely factor is per-query NumPy overhead (list concatenation, building one table per probed list, the gather over
  candidates x M), the same kind of cost as in section 12.
- **Hard data stays hard**: on gaussian data exactly one IVF-PQ setting reached 0.95 at 10,000 vectors (nlist 32, M 32, nprobe 32 = every list, `rerank` 100: recall 0.978, but
  0.12x, eight times slower than brute force), and none did at 100,000 with `rerank` <= 100, where the highest recall was 0.633. (This sentence first said none at 10,000 either;
  the Day 15 comparison in section 17 found the one row.) A larger `rerank` or `nprobe` might change the 100,000 result; not measured.
- **Smaller N does not suit PQ**: at 1,000 vectors the best setting is slower than brute force (0.44x), and 256 centroids per
  subspace nearly memorise 1,000 vectors, so the recall numbers there say little about PQ at scale.
- **Monotonicity**: recall never decreased when `rerank` was raised (0 of 372 groups). It dipped by at most 0.001 (2 of 2,000
  neighbours) when `nprobe` was raised, in 13 of 198 groups: extra lists add candidates whose approximate distances are wrong.
- **Noise**: median pass-to-pass latency spread 6.5%; 10.6% of rows have a spread above 50%. Differences under 20-30% are not
  meaningful (section 6.4).

Caveats: one build per setting; the grids differ between algorithms (IVF-Flat's went to nlist 1024 and nprobe 128, HNSW's and
IVF-PQ's are smaller), so "best in the grid" is not "best possible"; the best 1,000 / 10,000 settings are at grid edges (nprobe = 1,
M = 8, rerank = 100); `nbits` = 8 only; Euclidean only for the sweeps (cosine and dot are tested for correctness, not benchmarked); synthetic
data only; the index is trained on the vectors it encodes; re-ranking relies on the store keeping full vectors.

### 14.4 Tests (`tests/test_ivfpq.py`, 27 tests; `tests/test_plot_ivfpq.py`, 4 tests)

Index: validation (M must divide D, rerank >= 0, empty store, unbuilt index, k >= 1); every row in exactly one list and each
stored code equal to the encoding of its own residual; memory equals the sum of its arrays and is far below the raw vectors;
probing every list and re-ranking every candidate gives exactly the brute-force rows and distances for all three metrics; without
re-ranking, the reported distance equals the metric between the query and `centroid + decoded code` (three metrics); re-ranked
distances are true metric distances; `rerank <= k` changes nothing; recall rises with `nprobe` and with `rerank` on structureless
data (each with the other fixed); padding with -1 / inf; batch equals one query at a time; `nprobe > nlist` is clamped; save/load
round trip for three metrics (identical rows and distances, all parameters kept), no pickled objects, rejection of inconsistent
arrays; CLI build/info/search, flag defaults and the `--nprobe` / `--rerank` overrides reaching the loaded index; sweep rows and
`bench.run` options for `ivfpq`; the training-sample cap; skipping `nprobe` > `nlist` rows. Plot script: `best()`, file prefixes
(`ivfpq_` files are not read as `ivf_`), summary numbers and column count.
Twenty-three deliberate breakages of the index, persistence, CLI and harness in a scratch copy: twenty were caught at once;
three survived: the training-sample cap and the sweep's skip of `nprobe` > `nlist` (tests added, now caught) and removing the
`nprobe` clamp, which is an equivalent change because `smallest_k` already limits itself to the number of lists. The plot test
also found a real bug in my first summary table (a missing-value cell had one separator too many, shifting every later column).


## 15. Inserting, deleting and filtering (Day 13)

### 15.1 How it works

One mechanism serves deletion and metadata filtering: **a boolean `mask` over store rows**. `Index.search(queries, k, mask=None)`
may only return rows where the mask is True, and rows that were deleted are always excluded (`Index._allowed` combines the
two; with no deletion and no mask it returns `None` and the search code runs exactly as before).

**Store (`store.py`).** Every row can carry a metadata dict. `delete` is a **tombstone**: the row keeps its position (so every
index's row numbers stay valid), is flagged dead, and its id is released, so the id may be added again and then gets a new row.
Consequently `len(store)` counts rows including dead ones and `store.n_alive` counts live ones. `store.mask(where)` makes the
boolean array in one Python pass over the metadata (O(rows)); `where` is `{field: value}` (equality), `{field: [values]}`
(membership), `{field: function}`, or a function of the whole dict, and a row lacking the field never matches.

**Search with a mask, per index.**

| Index | What happens to forbidden rows |
|---|---|
| Flat | the search runs on the permitted rows only (a gather of `vectors[permitted]`), so it stays exact |
| IVF | forbidden candidates are dropped from each probed list before scoring (both the one-query and the list-major batch path) |
| IVF-PQ | dropped before the top-k and before the re-rank shortlist, so the shortlist is filled with permitted rows |
| HNSW | the walk still passes **through** forbidden nodes (they keep the graph connected) but only permitted nodes enter the result set; the walk cannot stop until `ef` permitted nodes were found |

The same `nprobe` lists are probed under a filter, so a selective filter can leave fewer than `k` candidates; the result is
then padded with row -1 / distance inf as before (Flat returns fewer columns). Raise `nprobe` or `ef_search`, or filter first
and search exactly.

**Insert.** `store.add_batch` appends rows; `index.sync()` indexes every row appended since the last `build` / `sync`.
Nothing is retrained.
- IVF: each new row joins the list of its nearest (cosine: normalised) centroid; the CSR arrays and the list-ordered copy are
  repacked, an O(N) pass per call, so add rows in batches.
- IVF-PQ: the residual to the nearest centroid is encoded with the existing codebooks and the codes are merged into the lists
  with the same permutation as the row ids.
- HNSW: the same `_insert` that `build` uses, one row at a time. With the same seed, building on the first half and syncing the
  second half gives exactly the graph that a single build over everything gives (tested link for link).
- Flat: nothing to do.
`Collection` (`collection.py`) wires this together: `add` stores the vectors and calls `sync()` once the index is built,
`search(..., where=...)` computes the mask and returns `(id, distance)` pairs.

**Persistence.** The `.npz` file gains an optional `alive` array and a `metadata` list (JSON, so metadata must be
JSON-serialisable). Both are written only when there is a deletion or any metadata, so files without them hold the same entries as
before Day 13, and files written before Day 13 load unchanged. `FORMAT_VERSION` stays 1. Dead rows are saved (their ids may
repeat a live id), so row numbers survive a round trip.

**CLI.** `build --metadata file.json`, `add --index idx.npz --vectors more.npy [--ids ...] [--metadata ...]`,
`delete --index idx.npz --id X [--id Y ...]`, `search ... --where field=value` (repeatable, value read as JSON when it parses).
`add` and `delete` rewrite the index file.

### 15.2 Measurements (`python -m bench.dynamic`, results in `bench/results/dynamic.json` / `.csv`)

Setup: `overlapping` data, N = 10,000, D = 128, Euclidean, K = 10, 200 queries, one build per index
(IVF/IVF-PQ `nlist` = 100, IVF-PQ M = 16 with `rerank` 100, HNSW M = 16, `ef_construction` = 100). Recall is against exact
search over the same permitted rows. Latency is one query per call, median of three passes, and **does not include building the
mask**, which cost 3.1-5.3 ms per 10,000 rows here (one measurement per selectivity). The metadata is a random integer 0-99 per row,
unrelated to where the vector lies; "1%" is bucket 0, which happened to hold 0.8% of the rows. Single run; latency differences
under about 20-30% are not meaningful (section 6.4).

**Filtered search** (recall@10 / ms per query; "ret" = share of the 10 result slots that were filled when below 1):

| Rows kept | Flat (exact) | IVF nprobe 2 / 8 / 32 | IVF-PQ (rerank 100) nprobe 2 / 8 / 32 | HNSW ef 10 / 50 / 200 |
|---|---|---|---|---|
| 100% (no filter) | 1.000 / 0.276 | 0.994 / 0.052, 1.000 / 0.092, 1.000 / 0.174 | 0.994 / 0.219, 1.000 / 0.410, 1.000 / 0.839 | 0.984 / 0.280, 1.000 / 0.724, 1.000 / 2.405 |
| 50% | 1.000 / 0.332 | 0.994 / 0.069, 1.000 / 0.131, 1.000 / 0.294 | 0.994 / 0.194, 1.000 / 0.361, 1.000 / 0.665 | 0.998 / 0.347, 1.000 / 1.080, 1.000 / 4.680 |
| 10% | 1.000 / 0.092 | 0.906 (ret 0.98) / 0.057, 0.953 / 0.093, 0.995 / 0.237 | 0.906 (ret 0.98) / 0.198, 0.953 / 0.289, 0.993 / 0.477 | 0.978 / 0.907, 1.000 / 4.614, 1.000 / 14.250 |
| 0.8% | 1.000 / 0.029 | 0.147 (ret 0.29) / 0.051, 0.372 (ret 0.98) / 0.077, 0.803 / 0.227 | 0.147 (ret 0.29) / 0.152, 0.372 (ret 0.98) / 0.240, 0.803 / 0.408 | 0.995 / 10.453, 1.000 / 23.102, 1.000 / 26.440 |

**Deletion** (20% of the ids deleted at random, recall against exact search over the live rows): Flat 1.000 / 0.468 ms; IVF
0.995 / 0.070, 1.000 / 0.144, 1.000 / 0.320; IVF-PQ 0.995 / 0.212, 1.000 / 0.377, 1.000 / 0.764; HNSW 0.994 / 0.258, 1.000 / 0.669,
1.000 / 2.587 (settings as above).

**Insert** (`sync()` of the second 5,000 vectors against a fresh build on all 10,000; recall at the two lowest-effort settings):

| Data | Index | recall after sync / after rebuild | time: build first half + sync second half / build all |
|---|---|---|---|
| second half from the same distribution | IVF nprobe 2, 8 | 0.993 / 0.994, 1.000 / 1.000 | 0.030 s + 0.002 s / 0.053 s |
| | IVF-PQ nprobe 2, 8 | 0.993 / 0.994, 1.000 / 1.000 | 0.77 s + 0.018 s / 1.64 s |
| | HNSW ef 10, 50 | 0.984 / 0.984, 1.000 / 1.000 | 7.6 s + 7.9 s / 15.7 s |
| second half from different cluster centres, queries from them | IVF nprobe 2, 8 | **0.416 / 1.000, 0.719 / 1.000** | 0.030 s + 0.002 s / 0.045 s |
| | IVF-PQ nprobe 2, 8 | **0.416 / 1.000, 0.719 / 1.000** | 0.96 s + 0.022 s / 1.62 s |
| | HNSW ef 10, 50 | 0.989 / 0.989, 1.000 / 1.000 | 7.0 s + 7.9 s / 15.6 s |

### 15.3 What the results show

- **Deleting costs almost nothing in recall.** With 20% of the rows dead, every index stayed within 0.01 of its no-deletion recall
  (the largest difference: HNSW `ef` 10, 0.994 against 0.984; IVF and IVF-PQ at `nprobe` 2, 0.995 against 0.994; the other settings
  are identical to three decimals; compare the 100% row above). Dead candidates are simply skipped. Flat got slower (0.468 ms against 0.276 ms, same run of the script), most likely
  because it now gathers the live rows before each scan (not profiled).
- **Selective filters hurt the partitioned indexes, not the graph.** At 0.8% of the rows kept, IVF and IVF-PQ at `nprobe` 8 find 0.372 of the true neighbours and
  at `nprobe` 2 fill only 29% of the result slots: the probed lists simply hold too few permitted rows. Probing more lists repairs it
  (0.803 at 32), at the price of scanning more. HNSW stays at 0.995-1.000 but takes 10-26 ms per query (11-37x the unfiltered time at the same `ef`),
  consistent with a walk that cannot stop before it has seen `ef` permitted nodes; I did not profile the walk to confirm that.
- **At this size, exact search over the permitted rows beat every approximate index once at most 10% of the rows were kept.** At 10%,
  Flat was exact and 0.092 ms; the only approximate settings with recall at or above 0.99 were slower or equal (IVF nprobe 32:
  0.237 ms). At 0.8%, Flat was exact at 0.029 ms. This is N = 10,000, where a full scan costs 0.28 ms; at larger N the full scan of the
  permitted rows grows with N times the fraction kept, and the cost of building the mask (a Python pass over all rows) also grows
  linearly. I did not measure either at 100,000.
- **Insert from the same distribution loses nothing measurable; insert from a new distribution breaks IVF and IVF-PQ.** After syncing
  data from different cluster centres, recall at `nprobe` 8 was 0.719 against 1.000 for a rebuild, and 0.416 against 1.000 at `nprobe` 2:
  the new points were assigned to centroids that were trained on the old data. HNSW was unaffected in this test (0.989 and 1.000 either way),
  as expected for a method that does not depend on trained partitions. This is one pair of distributions, not a general statement about drift.
- **Insert is much cheaper than rebuilding for IVF and IVF-PQ** (2 ms and 18-22 ms for 5,000 vectors, against 45-53 ms and 1.6 s), since only
  assignment (and encoding) is done. HNSW has no such advantage: inserting 5,000 vectors took 7.9 s, about the same as building the first 5,000 (7.0-7.6 s), so
  the cost per inserted vector did not grow between 5,000 and 10,000 vectors.
- **Limits of the evidence.** The data is easy: unfiltered recall is 0.994-1.000 for every index at `nprobe` >= 2 / `ef` >= 50, so differences at
  the ceiling are invisible; the filter is random and unrelated to vector position (a filter aligned with the query's region behaves differently
  and was not measured); 10,000 vectors only; one run.

### 15.4 Tests (`tests/test_dynamic.py`, 49 tests; `tests/test_bench_dynamic.py`, 3 tests)

Store: metadata validation and that a rejected batch changes nothing; delete semantics (an unknown id deletes nothing, duplicates, `len` vs `n_alive`, an id
can be added again and gets a new row); dead flags survive store growth; every `where` form, "missing field never matches", dead rows excluded; `from_state`.
Search, for all four indexes with parameters that make each exact: a mask gives exactly the independently computed brute force over the permitted rows; deleted
rows are never returned, even when each query's true nearest neighbour is deleted; mask and deletion combine; an empty permission set returns nothing (Flat: no
columns, ANN: padding); a wrong-length mask is rejected; IVF on both scan paths with and without `list_copy`; IVF padding under a filter; cosine. Without
re-ranking, a mask does not change the approximate score of the rows it keeps. Sync: idempotent; IVF rows sit in their nearest list, old rows keep their order, the
list-ordered copy is refreshed, cosine uses the normalised geometry (norms spanning six orders of magnitude); IVF-PQ keeps its codebooks and each stored code is the
encoding of its own row; HNSW sync equals a full build link for link (also for `dot`, which has no norms); every synced row is found as its own nearest
neighbour; sync before build is an error. Persistence for all four indexes with deletions, a re-used id and metadata, and that a file without them is in the earlier
format. `Collection` end to end, CLI `add` / `delete` / `search --where` / `info`, text ids.
Forty-one deliberate breakages in a scratch copy: thirty-eight were caught at once. Three survived: one equivalent change (re-marking appended rows as alive, which
they already are; the line was removed), and two real gaps that I closed with tests: cosine `sync` without normalising (the first attempt used norms between 0.1 and 10,
which did not change any assignment on well-separated clusters, so it still passed; six orders of magnitude does), and IVF-PQ filtering that misaligned the per-list lookup
tables (hidden because my first tests re-ranked every candidate exactly, so approximate scores never mattered). While wiring this in, `test_hnsw.py`'s spy on `_search_layer`
needed the new optional argument in its signature, and `info` had to keep its original output text (`vectors=N dim=D ...`), which an existing test pins down.


## 16. Parallel queries and a 1,000,000-vector benchmark (Day 14)

### 16.1 How it works

`parallel_search(index, queries, k, workers, mask, chunk)` (`parallel.py`) cuts the query batch into chunks, runs `index.search`
on each chunk in a `ThreadPoolExecutor`, and stacks the answers back in query order. It returns the same rows as
`index.search(queries, k, mask)` (tested for all four indexes, several worker counts and chunk sizes, with masks and deletions);
the distances agree to float32 rounding (about 4e-6), because a smaller chunk reaches the matrix multiply with a different shape
and BLAS then sums in a different order. Searches only read the index, so concurrent searches are safe (tested with six
threads hammering one index repeatedly). Adding, deleting or syncing while a search runs is not.

Threads do not run Python code at the same time (the GIL), so they can only overlap the parts where NumPy releases it: matrix
multiplies, sorts, partitions. The per-query Python code of IVF and IVF-PQ and the whole graph walk of HNSW stay serialised. That is
why this is measured instead of assumed (16.2).

`FlatIndex` also got a cap on the block it scores at once (`MAX_CELLS` = 2^26 query-vector pairs, so at most 256 MB of float32
distances). Below 262,144 vectors nothing changes (`QUERY_BLOCK` = 256 rules, tested); at 1,000,000 vectors a block is 67
queries instead of 256, which would have needed about 1 GB of distances and 2 GB of indices.

### 16.2 Threads: measurements (`python -m bench.parallel`, results in `bench/results/parallel_default.json` / `.csv` and `parallel_blas1.json`)

1,000 queries, K = 10, D = 128, Euclidean; 100,000 vectors for Flat, IVF (`nlist` 256, `nprobe` 8) and IVF-PQ (`nlist` 256, M = 16,
`nprobe` 8, `rerank` 100), 10,000 for HNSW (M 16, `ef_search` 50). Throughput in queries per second, median of 3 passes. Every
threaded answer was compared with the serial one: all rows identical. The number that matters is the last column, threaded
against the **same chunks run one after another**, because chunking alone changes the speed of IVF: 1,000 queries in one call
ran at 21,771 qps, in chunks of 250 at 14,054, in chunks of 125 at 9,115, one at a time at 7,471 (a separate check, not stored; IVF's
batch path shares work among the queries of a call). Comparing with the whole batch would have blamed the threads for that.

Default BLAS threading (the second run, with `VECLIB_MAXIMUM_THREADS=1`, agrees within about 5% for IVF and IVF-PQ and within 13% for HNSW, and is stored in `parallel_blas1.json`):

| Index | serial, whole batch | serial, one query per call | threads: 2 / 4 / 8 workers, threaded qps (x the same chunks serial) | one query per task: 2 / 4 / 8 (x serial one-per-call) |
|---|---|---|---|---|
| Flat | 1,240 | 335 | 1,923 (1.69x) / 1,276 (1.07x) / 2,015 (1.62x) | 513 (1.53x) / 703 (2.09x) / 633 (1.89x) |
| IVF-Flat | 20,901 | 7,264 | 25,100 (1.39x) / 11,158 (0.85x) / 5,863 (0.67x) | 7,016 (0.97x) / 5,599 (0.77x) / 4,346 (0.60x) |
| IVF-PQ | 2,063 | 1,916 | 2,536 (1.25x) / 1,860 (0.90x) / 1,427 (0.69x) | 2,112 (1.10x) / 1,584 (0.83x) / 1,305 (0.68x) |
| HNSW (10,000 vectors) | 1,786 | 1,588 | 1,365 (0.77x) / 1,336 (0.75x) / 1,166 (0.65x) | 1,308 (0.82x) / 1,309 (0.82x) / 1,288 (0.81x) |

### 16.3 What the thread measurements show

- **Two workers help IVF and IVF-PQ a little; more workers hurt.** Against the same chunks run serially: IVF 1.37-1.39x and IVF-PQ 1.21-1.25x at 2
  workers (both runs), 0.79-0.85x and 0.90-0.93x at 4, 0.65-0.67x and 0.68-0.69x at 8. Against the whole batch run serially, the best threaded IVF
  figure is 25,100 against 20,901 qps (1.2x). So for these indexes the honest headline is "about 1.2x at best", not a scaling curve.
- **HNSW gets slower with threads, at every worker count (0.65-0.82x in both runs).** Its search is Python from start to end, so
  there is little for a second thread to overlap and the threads only add contention. This is the expected effect of the GIL; I did not profile it.
- **Flat is the only index where threads scaled, and that result is noisy.** One query per task gave 1.5-3.5x over one query per call in both runs, and splitting the batch
  gave 1.07-2.3x over serial chunks, but not monotonically in the worker count (4 workers was slower than 2 and 8 in the default run) and the
  numbers moved by tens of percent between runs (earlier runs of this script, not stored, gave 2,086 / 1,723 / 3,153 and 2,315 / 1,298 / 1,377 for the three split settings; the stored run has 1,923 / 1,276 / 2,015). With BLAS limited to one thread, single-query Flat was 185 qps against 335, so the BLAS library does use several threads for it, and
  Python threads on top compete with them. The trend is "more throughput than serial, by an amount I cannot pin down".
- **Threads are not a way to make one query faster.** Everything here is throughput for a batch; per-query latency was not reduced.
- **Why IVF and IVF-PQ lose beyond two workers is a hypothesis:** most of the per-query work is short Python and NumPy calls that need the GIL, so more
  threads mostly wait for each other. It was not profiled, and processes instead of threads were not tried (they would avoid the GIL at the cost of
  copying or sharing the index between processes).
- **Limits of the evidence:** one machine (8 cores, Apple silicon, Accelerate BLAS), one dataset per size, HNSW only at 10,000 vectors, one query batch size.

### 16.4 1,000,000 vectors (`python -m bench.large`, results in `bench/results/large_1000000.json` / `.csv`)

D = 128, Euclidean, K = 10, 200 queries, 100 cluster centres with spread 1 (the `overlapping` recipe), generated in float32 chunks, so it is **not the same random
stream** as the sweeps of section 6 and only the trend is comparable. The machine has 8 GB; the process's peak resident memory over the whole run was 1,614 MB. HNSW was not run: its
pure-Python build took 152-468 s at 100,000 vectors (section 12), so 1,000,000 would take hours (an extrapolation, not a measurement).

Brute force: 30.14 ms per query (vectors 488 MB). IVF-Flat (`nlist` 1024): build 4.4 s, index 500 MB (it includes the list-ordered copy of the vectors, so total memory is 989 MB).

| IVF-Flat `nprobe` | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| recall@10 | 0.260 | 0.444 | 0.721 | 0.966 | 1.000 | 1.000 | 1.000 |
| ms per query | 0.093 | 0.145 | 0.226 | 0.338 | 0.551 | 1.183 | 2.712 |
| speedup | 325.7x | 207.6x | 133.3x | 89.3x | 54.7x | 25.5x | 11.1x |

IVF-PQ (`nlist` 1024, 8-bit codes): M = 16 build 17.4 s, index 19.7 MB (4.0% of the vectors); M = 32 build 27.0 s, index 35.0 MB (7.2%). Recall@10 / speedup, by `nprobe` and `rerank`:

| | rerank 0 | 100 | 500 | 2000 |
|---|---|---|---|---|
| M 16, nprobe 8 | 0.194 / 29.1x | 0.608 / 28.1x | 0.891 / 26.3x | 0.962 / 20.7x |
| M 16, nprobe 16 | 0.197 / 17.3x | 0.622 / 17.2x | 0.917 / 16.5x | 0.995 / 14.4x |
| M 32, nprobe 8 | 0.490 / 16.6x | 0.945 / 16.6x | 0.966 / 14.4x | 0.966 / 12.9x |
| M 32, nprobe 16 | 0.500 / 9.7x | 0.977 / 9.6x | 1.000 / 9.1x | 1.000 / 8.4x |

Best speedup at recall >= 0.95: IVF-Flat 89.3x (`nprobe` 8, recall 0.966); IVF-PQ M = 16 20.7x (`nprobe` 8, `rerank` 2000, recall 0.962); IVF-PQ M = 32 14.4x (`nprobe` 8, `rerank` 500, recall 0.966).

### 16.5 What the 1,000,000-vector results show

- **Memory allowed it.** All of it fits: brute force, IVF-Flat and IVF-PQ ran in one process with a peak of 1.6 GB, after the block cap in `FlatIndex` (without it a 256-query block of the ground-truth step would need about 3 GB for its distance and index arrays, computed from the array sizes, not measured).
- **IVF-Flat's advantage grew with size in this data:** 89.3x at recall 0.966 against 37-40x at 100,000 vectors (section 6, different generator and a smaller `nlist`, so the trend is
  the claim, not the ratio). Its recall saturates at `nprobe` 16 because the data has only 100 clusters, spread over about 10 lists each.
- **IVF-PQ needs a much bigger re-rank list at this size.** Re-ranking 100 candidates, enough at 100,000 vectors (section 14), gave 0.608-0.622 for M = 16 here; 2,000 gave 0.962-0.995.
  With M = 16, recall without re-ranking stops at 0.197 from `nprobe` 16 upward: probing more lists cannot fix what the codes cannot distinguish. M = 32 reached 0.945-0.977 with 100 re-ranked candidates.
  This fills the gap noted on Day 12 (re-ranking above 100 and M above 32 were not swept there; M above 32 still is not).
- **The trade is the same as at 100,000:** the IVF-PQ index is 19.7-35.0 MB against 500 MB for IVF-Flat, but that IVF-Flat figure is mostly its optional copy of the vectors
  (`list_copy`; with `list_copy=False` it would be far smaller, not measured at this size), and re-ranking reads the full vectors (488 MB) anyway, so the saving is real only
  for the approximate mode, which is too inaccurate here. IVF-PQ is also 4.3-6.2x slower than IVF-Flat at the recall floor of 0.95.
- **Noise:** the first complete run of this script (same code, smaller re-rank grid, overwritten by the run above) gave 98.9x for IVF-Flat at `nprobe` 8; this run gave 89.3x. 3 of the 64 rows had passes
  differing by more than 50%. One dataset, one query set of 200, one machine.

### 16.6 Tests (`tests/test_parallel.py`, 36 tests; `tests/test_bench_large.py`, 4 tests)

`parallel_search`: the same rows as serial search for all four indexes across 1-8 workers and several chunk sizes, with distances equal to float32 tolerance; masks and deletions
reach every chunk; a single query and more workers than queries; argument validation (workers, chunk, wrong query shape, unbuilt index); two searches really inside `index.search`
at the same moment (a barrier that a one-thread run would time out on); an exception in a worker reaches the caller; repeated six-thread runs on one index return the same answer.
`FlatIndex`: the block is bounded by `MAX_CELLS` with the answers unchanged, never below one query, and unchanged (256) for normal sizes. Benchmark scripts on tiny inputs: chunked
generation (ids, dtype, seed), the whole `bench.large` run (row counts, `nprobe` above `nlist` skipped, re-ranking strictly improves recall on coarse codes, speedup is the
brute-force latency divided by the row's own), and the row structure of `bench.parallel` including each threaded row's serial baseline.
Eighteen deliberate breakages in a scratch copy: sixteen caught at once; two survived and are now covered: a benchmark that computed speedup against the wrong baseline, and one that
ignored `rerank` (my first smoke test only asserted that re-ranking did not lower recall, which holds when it is silently off). Two of my own results needed correcting before they
went into this section: the first IVF table blamed threads for a slowdown that chunking alone causes (hence the serial-chunks baseline), and a row labelled "one worker, one query per task"
actually ran the whole batch because `parallel_search` shortcuts a single worker to a plain call (so those rows were removed).


## 17. All three ANN indexes side by side, and an end-to-end regression pass (Day 15)

### 17.1 What was added

`bench/compare.py` reads the sweeps that already exist (`ivf_*.json`, `ivfpq_*.json`, `hnsw_*.json`) and draws the three ANN indexes on the same axes; it measures nothing itself, so
every number below is one of the Day 3-12 measurements read a second way (the 100,000-vector values agree with sections 6.1, 12.1 and 14.2). Outputs, all in `bench/results/`:
`plots/compare_recall_vs_latency_<N>.png` (for each index, the best recall reachable at each latency), `plots/compare_speedup_vs_n.png` (best speedup at recall >= 0.95 against N),
`plots/compare_cost_<kind>.png` (build time and index size of each index's fastest setting at recall >= 0.95, N = 100,000) and `summary_compare.md` (every dataset, size and
recall floor of 0.90 / 0.95 / 0.99, with the chosen setting). Each sweep file carries its own brute-force measurement, so a ratio between two indexes carries the timing noise of both
(section 6.4: differences below about 20-30% are not meaningful).

### 17.2 What the comparison shows (N = 100,000, D = 128, Euclidean, K = 10, 200 queries, best setting in each grid with recall@10 >= 0.95)

| Data | Brute force | IVF-Flat | IVF-PQ (with re-rank) | HNSW |
|---|---|---|---|---|
| clustered | 3.199 ms | 40.18x; build 0.94 s; index 50.00 MB | 6.04x; build 17.15 s; 3.69 MB | 6.65x; build 225.47 s; 38.83 MB |
| overlapping | 2.951 ms | 37.19x; build 0.79 s; index 50.00 MB | 5.15x; build 19.09 s; 3.69 MB | 3.51x; build 240.09 s; 38.82 MB |
| gaussian | 3.056 ms | 0.99x (no faster than brute force) | none reached 0.95 | none reached 0.95 |

"Index MB" excludes the stored vectors (48.8 MB); IVF-Flat's includes its optional list-ordered copy, and an IVF-PQ setting with `rerank` > 0 also reads the full vectors at query time,
so its 3.69 MB is a saving only if the vectors are kept elsewhere (for example on disk).

- **IVF-Flat is the fastest and the cheapest to build in every one of the 27 (dataset, size, recall floor) cells of the stored sweeps** (checked by script), in this implementation. The gap over HNSW and IVF-PQ grows with N
  (clustered data, recall >= 0.95: IVF-Flat 1.74x / 7.19x / 40.18x at 1,000 / 10,000 / 100,000, IVF-PQ 0.44x / 2.34x / 6.04x, HNSW 0.37x / 1.51x / 6.65x).
  The ordering comes from this code: HNSW's insert and search are Python loops (section 12), so it says nothing about HNSW in a compiled implementation.
- **HNSW and IVF-PQ end up close to each other** (6.65x against 6.04x on clustered data, 3.51x against 5.15x on overlapping); which is ahead changes with the dataset, and the
  difference on clustered data is inside the noise. Their costs differ much more than their speed: HNSW builds in 225-240 s and keeps 39 MB of links, IVF-PQ builds in 17-19 s and
  keeps 3.7 MB of codes (plus the full vectors if it re-ranks).
- **Structureless data defeats every index here.** On Gaussian vectors IVF-Flat only matches brute force (0.99x at 100,000, 1.05x at 10,000), IVF-PQ and HNSW reach 0.95 only at
  1,000 and 10,000 vectors, where they are 7-8x slower than brute force at 10,000 (0.12x and 0.15x), and neither reaches 0.95 at 100,000 in any tested setting (section 12.2, section 14.3).
- **Limits of this comparison:** three synthetic datasets, one seed, 200 queries; the grids differ (IVF: nlist 64-512 x nprobe 1-64, IVF-PQ: the same plus M and rerank, HNSW: M 16 / 32,
  ef_construction 50-200 and ef_search 10-200), so "best in its grid" is not "best possible"; section 7's real embeddings and section 16.4's 1,000,000-vector data are not in these plots
  (at 1,000,000 vectors the same ordering held: IVF-Flat 89.3x, IVF-PQ 14-21x at recall >= 0.95, HNSW not run).

### 17.3 Finding: HNSW with the `dot` metric leaves nodes unreachable

Found by the end-to-end test in 17.4 (one query in ten returned a wrong hit when a filter was combined with `dot`). Walking the bottom layer from the entry point along the stored links,
on clustered 16-D data with the test's parameters (M = 8, ef_construction = 100):

| n | unreachable nodes, Euclidean | cosine | dot |
|---|---|---|---|
| 600 (seeds 0, 1, 2) | 0, 0, 0 | 0, 0, 0 | 20, 13, 9 |
| 2,000 (seeds 0, 1) | 0, 0 | 0, 0 | 422, 329 |

With `dot` no vector is its own nearest neighbour, and the links the construction heuristic keeps point toward large-norm vectors; a node that is nobody's preferred neighbour ends up
with no link into it. That explanation is a hypothesis: I checked that the unreachable nodes are not systematically smaller (mean norm 11.84 against 12.05 for all nodes) and that the plain
rule (`heuristic=False`) is worse (707 of 2,000), but I did not test the link-direction explanation directly. The practical effect, measured on 100 queries at n = 2,000: recall@10 against
exact dot-product search is 1.000 at `ef_search` 50, 200 and 700, and none of the true top-10 hits was an unreachable node. Unfiltered search is therefore unaffected, because the nodes that
are never reached are the ones that are never near the top of a maximum-inner-product ranking. A filter changes that: with a filter keeping a third of the rows, recall@10 was 0.993-1.000
over four seeds (100 queries each, n = 600), against exactly 1.000 for Euclidean and cosine in the same runs. Nothing was changed in the code: a fix would be an
architectural choice (for example indexing `dot` through the usual maximum-inner-product-to-L2 lifting, or repairing in-links after the build), which is the owner's to decide. The test
suite pins what is true today: Euclidean and cosine graphs reach every node, unfiltered `dot` search has recall >= 0.99, and filtered `dot` search has recall >= 0.95.

### 17.4 Tests (`tests/test_integration_all.py`, 29 tests; `tests/test_compare.py`, 11 tests)

*End to end, against an independent brute force written in the test (float64, shares no code with the library).* For each of the four indexes and each of the three metrics (12 runs), one
collection goes through: build on 400 vectors; search; save and load (bit-identical rows and distances); insert 200 more into the loaded copy; delete 60 rows spread over old and new;
search with a value filter, with a predicate and a value together; save and reload (the deletions and metadata survive); the same filtered search on `parallel_search` threads (same rows as
serial, and no deleted or filtered-out row). At every stage each query must return the exact true top-10 set, nearest first, with nothing removed or filtered out (HNSW with `dot` under a filter
is held to a recall bound instead, section 17.3). Also: everything deleted or filtered away returns nothing for every index; a one-vector index works for Flat, IVF and HNSW, and IVF-PQ
refuses it with a clear error (it needs at least 2^nbits training vectors); Euclidean and cosine HNSW graphs reach every node.
*The README, as written.* The library example and the Collection example (with placeholders filled in) are executed from the text of `README.md`; the test takes every
`python -m vectorforge ...` line from the README's CLI block (11 commands, in order) and runs it on small generated files, then reloads the saved `index.npz` to check that the
filtered search, the `add` (the new vector is indexed, not just stored) and the `delete` are in the file and not only in the printout. If a README flag is renamed or a command is
added, this test fails until README and code agree. The CLI's hits for a saved index also equal `load_index(...).search` for IVF, IVF-PQ and HNSW.
*Comparison script.* `frontier` (ties, dominated points), the recall-floor rule, per-dataset and per-size selection, the summary numbers against hand-computed values (speedup, build s, index MB and
setting all in the right columns), a missing result family or an empty folder.
Seventeen deliberate breakages in a scratch copy (nine in the library and CLI, eight in `compare.py`): fourteen were caught at once and three survived. Two survived the first version of the README test, because it read the
`(N live)` count a command prints rather than the file it saved: a CLI `delete` that does not save and an `add` that does not sync. The test now reloads the file; both are caught. The third survivor, in
`compare.py` (build time and index size swapped in the table), was caught after the test asserted the whole cell. Two mistakes of mine in the first draft of the tests: a miscounted number of README
commands (11, not 12), and an assumption that IVF-PQ can build on one vector (it cannot, by design).
