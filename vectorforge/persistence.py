"""Save / load an index together with its vectors (FR7).

Format: one .npz archive (arrays + a JSON "meta" entry). Loaded with
allow_pickle=False, so a malicious file cannot execute code on load. Ids must be
JSON-serialisable (int or str). Each index type registers how to dump/restore its
state here, keeping the index classes free of file-format concerns.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vectorforge.index import FlatIndex, HNSWIndex, IVFIndex, IVFPQIndex
from vectorforge.index.base import Index
from vectorforge.store import VectorStore

FORMAT_VERSION = 1


def _ivf_params(i: IVFIndex) -> dict:
    return {"nlist": i.nlist, "nprobe": i.nprobe, "max_train_points": i.max_train_points,
            "kmeans_iters": i.kmeans_iters, "seed": i.seed, "list_copy": i.list_copy}


def _hnsw_params(i: HNSWIndex) -> dict:
    return {"M": i.M, "ef_construction": i.ef_construction, "ef_search": i.ef_search, "seed": i.seed,
            "heuristic": i.heuristic, "keep_pruned": i.keep_pruned}


def _ivfpq_params(i: IVFPQIndex) -> dict:
    return {"nlist": i.nlist, "nprobe": i.nprobe, "M": i.M, "nbits": i.nbits, "rerank": i.rerank,
            "max_train_points": i.max_train_points, "kmeans_iters": i.kmeans_iters, "seed": i.seed}


def save_index(index: Index, path: str | Path) -> None:
    if index.store is None:
        raise ValueError("cannot save an index that has not been built")
    meta = {"version": FORMAT_VERSION, "type": type(index).__name__, "metric": index.metric_name,
            "dim": index.store.dim, "ids": index.store.ids}
    arrays = {"vectors": index.store.vectors}
    if index.store.alive_mask() is not None:      # deleted rows: kept as tombstones so row numbers stay valid
        arrays["alive"] = index.store.alive_mask()
    if any(m for m in index.store.metadata):
        meta["metadata"] = index.store.metadata    # one dict (or null) per row; must be JSON-serialisable
    if isinstance(index, IVFIndex):
        meta["params"] = _ivf_params(index)
        arrays.update(centroids=index.centroids, order=index.order, offsets=index.offsets)
    elif isinstance(index, IVFPQIndex):
        meta["params"] = _ivfpq_params(index)
        arrays.update(index.to_arrays())
    elif isinstance(index, HNSWIndex):
        meta["params"] = _hnsw_params(index)
        meta["entry"], meta["max_level"] = index.entry, index.max_level
        arrays.update(index.to_arrays())
    elif not isinstance(index, FlatIndex):
        raise TypeError(f"no persistence support for {type(index).__name__}")
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")  # write-then-rename: a crash never leaves a half file
    with open(tmp, "wb") as f:
        np.savez(f, meta=json.dumps(meta), **arrays)
    tmp.replace(path)


def load_index(path: str | Path) -> Index:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported index file version {meta.get('version')}")
        # "alive" and "metadata" are absent in files written before Day 13: all rows live, no metadata.
        store = VectorStore.from_state(meta["dim"], meta["ids"], z["vectors"],
                                       z["alive"] if "alive" in z.files else None, meta.get("metadata"))
        if meta["type"] == "FlatIndex":
            return FlatIndex(meta["metric"]).build(store)
        if meta["type"] == "IVFIndex":
            index = IVFIndex(meta["metric"], **meta["params"])
            index.store = store
            index.centroids, index.order, index.offsets = z["centroids"], z["order"], z["offsets"]
            index.prepare_layout()  # the list-ordered vector copy is derived, so it is not stored
            return index
        if meta["type"] == "IVFPQIndex":
            return IVFPQIndex(meta["metric"], **meta["params"]).restore(
                store, z["centroids"], z["order"], z["offsets"], z["codes"], z["codebooks"])
        if meta["type"] == "HNSWIndex":
            return HNSWIndex(meta["metric"], **meta["params"]).restore(
                store, z["levels"], z["link_counts"], z["link_data"], meta["entry"], meta["max_level"])
        raise ValueError(f"unknown index type {meta['type']!r}")
