"""Command-line interface (FR8): build, search, info.

    python -m vectorforge build  --vectors data.npy --index ivf --metric cosine --out idx.npz
    python -m vectorforge build  --vectors data.npy --index ivfpq --nlist 64 --pq-m 16 --rerank 100 --out idx.npz
    python -m vectorforge build  --vectors data.npy --index hnsw --M 16 --ef-construction 100 --out idx.npz
    python -m vectorforge search --index idx.npz --id 42 -k 5
    python -m vectorforge search --index idx.npz --query q.npy -k 5
    python -m vectorforge info   --index idx.npz

`data.npy` is a float array (n, D). Ids are the row numbers unless --ids names a
text file with one id per line.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from vectorforge.index import FlatIndex, HNSWIndex, IVFIndex, IVFPQIndex
from vectorforge.persistence import load_index, save_index
from vectorforge.store import VectorStore


def _cmd_build(a: argparse.Namespace) -> None:
    vectors = np.load(a.vectors, allow_pickle=False)
    if vectors.ndim != 2:
        raise ValueError(f"{a.vectors} must hold a 2-D array, got shape {vectors.shape}")
    ids = Path(a.ids).read_text().split("\n")[: len(vectors)] if a.ids else list(range(len(vectors)))
    if a.ids and len(ids) != len(vectors):
        raise ValueError(f"{len(ids)} ids for {len(vectors)} vectors")
    store = VectorStore(vectors.shape[1], capacity=len(vectors))
    store.add_batch(ids, vectors)
    if a.index == "flat":
        index = FlatIndex(a.metric)
    elif a.index == "ivf":
        index = IVFIndex(a.metric, nlist=a.nlist, nprobe=a.nprobe, list_copy=not a.no_list_copy)
    elif a.index == "ivfpq":
        index = IVFPQIndex(a.metric, nlist=a.nlist, nprobe=a.nprobe, M=a.pq_m, nbits=a.nbits, rerank=a.rerank)
    else:
        index = HNSWIndex(a.metric, M=a.M, ef_construction=a.ef_construction, ef_search=a.ef_search)
    index.build(store)
    save_index(index, a.out)
    print(f"built {type(index).__name__} over {len(store)} vectors (dim {store.dim}) -> {a.out}")


def _cmd_search(a: argparse.Namespace) -> None:
    index = load_index(a.index)
    if (a.id is None) == (a.query is None):
        raise ValueError("give exactly one of --id or --query")
    if a.nprobe is not None and isinstance(index, (IVFIndex, IVFPQIndex)):
        index.nprobe = a.nprobe
    if a.rerank is not None and isinstance(index, IVFPQIndex):
        index.rerank = a.rerank
    if a.ef_search is not None and isinstance(index, HNSWIndex):
        index.ef_search = a.ef_search
    if a.id is not None:
        key = int(a.id) if isinstance(index.store.ids[0], int) else a.id
        query = index.store.get(key)
    else:
        query = np.load(a.query, allow_pickle=False)
    rows, dists = index.search(query, a.k)
    for rank, (r, d) in enumerate(zip(rows[0], dists[0]), 1):
        if r >= 0:
            print(f"{rank:>3}  id={index.store.ids[r]!s:<20} distance={d:.6f}")


def _cmd_info(a: argparse.Namespace) -> None:
    index = load_index(a.index)
    print(f"type={type(index).__name__} metric={index.metric_name} "
          f"vectors={len(index.store)} dim={index.store.dim} index_bytes={index.memory_bytes()}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vectorforge", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build an index from a .npy matrix")
    b.add_argument("--vectors", required=True)
    b.add_argument("--ids")
    b.add_argument("--index", choices=["flat", "ivf", "ivfpq", "hnsw"], default="ivf")
    b.add_argument("--metric", choices=["euclidean", "cosine", "dot"], default="euclidean")
    b.add_argument("--nlist", type=int, default=64)
    b.add_argument("--nprobe", type=int, default=4)
    b.add_argument("--M", type=int, default=16, help="HNSW: links per node (2*M on layer 0)")
    b.add_argument("--ef-construction", type=int, default=200, help="HNSW: candidate-list size while building")
    b.add_argument("--ef-search", type=int, default=50, help="HNSW: candidate-list size while querying")
    b.add_argument("--pq-m", type=int, default=16, help="IVF-PQ: bytes per vector (subspaces; must divide the dimension)")
    b.add_argument("--nbits", type=int, default=8, help="IVF-PQ: bits per code (1-8)")
    b.add_argument("--rerank", type=int, default=0, help="IVF-PQ: candidates re-scored with exact distances (0 = none)")
    b.add_argument("--no-list-copy", action="store_true",
                   help="IVF: do not keep the list-ordered vector copy (less memory, slower search)")
    b.add_argument("--out", required=True)
    b.set_defaults(func=_cmd_build)
    s = sub.add_parser("search", help="query a saved index")
    s.add_argument("--index", required=True)
    s.add_argument("--id")
    s.add_argument("--query")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--nprobe", type=int, help="override nprobe for IVF / IVF-PQ")
    s.add_argument("--rerank", type=int, help="override rerank for IVF-PQ")
    s.add_argument("--ef-search", type=int, help="override ef_search for HNSW")
    s.set_defaults(func=_cmd_search)
    i = sub.add_parser("info", help="describe a saved index")
    i.add_argument("--index", required=True)
    i.set_defaults(func=_cmd_info)
    args = p.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
