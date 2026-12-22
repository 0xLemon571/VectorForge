"""Where does one IVF query spend its time? (explains why small N shows no speedup)

    python -m bench.overhead

Profiles single-query IVF.search() with cProfile at a small and a large N and prints the share of
total time per function (profiling inflates absolute times; only the shares are meaningful).
"""

from __future__ import annotations

import cProfile
import pstats

from bench.datasets import make_dataset
from bench.evaluate import build_store
from vectorforge.index import FlatIndex, IVFIndex


def profile(n: int, nlist: int, nprobe: int, queries: int = 1500, dim: int = 128) -> None:
    data = make_dataset("overlapping", n, dim, queries, seed=0)
    store = build_store(data.base)
    ivf = IVFIndex("euclidean", nlist=nlist, nprobe=nprobe).build(store)
    avg = ivf.list_sizes().mean()
    print(f"\nN={n:,} nlist={nlist} nprobe={nprobe}: ~{nprobe * avg:.0f} candidate vectors scanned per query "
          f"(brute force scans {n:,})")
    prof = cProfile.Profile()
    prof.enable()
    for q in data.queries:
        ivf.search(q, 10)
    prof.disable()
    stats = pstats.Stats(prof)
    total = stats.total_tt
    rows = sorted(stats.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:7]  # by own time
    print(f"  {'function':<46}{'calls/query':>12}{'share of time':>15}")
    for (file, line, name), (cc, nc, tt, ct, _) in rows:
        label = f"{file.split('/')[-1]}:{name}"
        print(f"  {label:<46}{nc / queries:>12.1f}{100 * tt / total:>14.1f}%")


if __name__ == "__main__":
    profile(1_000, 16, 2)
    profile(100_000, 512, 4)
