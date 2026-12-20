# Architecture

## Data flow

```
vectors (.npy / arrays)
   -> VectorStore (contiguous float32 matrix + id<->row map)
   -> Index.build(store)            FlatIndex | IVFIndex
   -> Index.search(queries, k)  ->  (rows, distances)
   -> store.ids_for(rows)       ->  external ids
persistence.save_index / load_index  <->  .npz file
cli.py drives all of the above
```

## Modules

| Module | Responsibility |
|---|---|
| `metrics.py` | The three distance functions; all "smaller is better" |
| `topk.py` | Shared O(n + k log k) top-K selection |
| `store.py` | Vector storage, validation, id mapping |
| `index/base.py` | `Index` interface (build / search / memory_bytes) |
| `index/flat.py` | Exact baseline |
| `index/kmeans.py` | k-means++ / Lloyd clustering |
| `index/ivf.py` | IVF-Flat ANN index |
| `persistence.py` | `.npz` save/load, per-index state registry |
| `cli.py` | `build` / `search` / `info` commands |

## Design decisions

- **Indexes return row positions, not ids.** Keeps id types (int/str) out of index code.
- **All metrics are distances (smaller = better)**, so one top-K path serves every metric.
  Dot product is negated.
- **Euclidean via ‖q‖²+‖x‖²−2q·x** to use one BLAS matmul; clipped at 0. Costs float32 precision near zero distance.
- **Persistence uses `.npz` with `allow_pickle=False`** and atomic write-then-rename.
- **IVF cosine** clusters on normalised vectors; centroids ranked with the index metric.

## Extension points

Add an index by subclassing `Index` and registering save/load in `persistence.py`.
Add a metric in `metrics.py` (`METRICS` dict).
