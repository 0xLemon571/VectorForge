"""Plots and a summary table from the IVF-PQ sweeps (bench/results/ivfpq_<kind>_<n>.json).

    python -m bench.plot_ivfpq [--results bench/results] [--out bench/results/plots]

Writes `ivfpq_*.png` into the plots folder and `summary_ivfpq.md` next to the results. The summary sets the best IVF-PQ
setting beside the best IVF-Flat and HNSW settings from the matching ivf_*.json / hnsw_*.json files. Every number comes
from the result files; nothing is typed by hand. Styling is shared with bench.plot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench.datasets import KINDS  # noqa: E402
from bench.plot import AQUA, BLUE, INK, ORANGE, RECALL_FLOORS, _plain, _ramp, _select, _sizes, _style  # noqa: E402

RERANK_SHOWN = 100          # the re-ranked curves in the latency plot


def load_rows(results_dir: str | Path, prefix: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(Path(results_dir).glob(f"{prefix}_*.json")):
        rows += json.loads(path.read_text())["rows"]
    return rows


def best(rows: list[dict], algo: str, floor: float, **match) -> dict | None:
    """Row of `algo` with the highest speedup among those with recall >= floor (and matching `match`), or None."""
    ok = [r for r in _select(rows, algo=algo, **match) if r["recall"] >= floor]
    return max(ok, key=lambda r: r["speedup"]) if ok else None


def plot_recall_vs_latency(rows, kind, out):
    """One panel per N, at the middle nlist: a line per M for no re-ranking (dashed) and rerank=100 (solid)."""
    sizes = _sizes(rows, kind)
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.6), squeeze=False)
    for ax, n in zip(axes[0], sizes):
        sub = _select(rows, dataset=kind, n=n)
        flat = _select(sub, algo="flat")[0]
        nlists = sorted({r["nlist"] for r in sub if r["algo"] == "ivfpq"})
        nlist = nlists[len(nlists) // 2]
        ms = sorted({r["M"] for r in sub if r["algo"] == "ivfpq"})
        for color, m in zip(_ramp(len(ms)), ms):
            for rerank, style in ((0, "--"), (RERANK_SHOWN, "-")):
                pts = sorted(_select(sub, algo="ivfpq", nlist=nlist, M=m, rerank=rerank), key=lambda r: r["nprobe"])
                ax.plot([r["latency_ms_mean"] for r in pts], [r["recall"] for r in pts], style, marker="o", color=color,
                        lw=1.5, ms=3.5, label=f"M {m}, " + ("no re-rank" if rerank == 0 else f"re-rank {rerank}"))
        ax.axvline(flat["latency_ms_mean"], color=ORANGE, ls="--", lw=1.4)
        ax.text(flat["latency_ms_mean"], 0.02, " brute force", color=INK, fontsize=8, rotation=90, va="bottom", ha="right")
        ax.set_xscale("log")
        _plain(ax)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("mean query latency (ms, log)")
        ax.set_title(f"N = {n:,}, nlist {nlist}", fontsize=10, color=INK, loc="left")
        _style(ax)
        if ax is axes[0][0]:
            ax.set_ylabel("recall@10")
            ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.suptitle(f"IVF-PQ recall vs latency, {kind} data, D=128 (each point = one nprobe; dashed = no re-ranking)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_memory_vs_recall(pq_rows, ivf_rows, hnsw_rows, out, n):
    """Highest recall reached anywhere in each algorithm's grid against index memory, one panel per dataset kind."""
    kinds = [k for k in KINDS if _select(pq_rows, dataset=k, n=n)]
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 3.6), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        groups = [("IVF-Flat", _select(ivf_rows, dataset=kind, n=n, algo="ivf"), ("nlist",), BLUE, "s"),
                  ("HNSW", _select(hnsw_rows, dataset=kind, n=n, algo="hnsw"), ("M", "ef_construction"), AQUA, "^"),
                  ("IVF-PQ, no re-rank", _select(pq_rows, dataset=kind, n=n, algo="ivfpq", rerank=0), ("nlist", "M"), ORANGE, "o"),
                  (f"IVF-PQ, re-rank {RERANK_SHOWN}", _select(pq_rows, dataset=kind, n=n, algo="ivfpq", rerank=RERANK_SHOWN),
                   ("nlist", "M"), INK, "D")]
        for label, rows, keys, color, marker in groups:
            by_cfg: dict[tuple, dict] = {}
            for r in rows:
                cfg = tuple(r[k] for k in keys)
                if cfg not in by_cfg or r["recall"] > by_cfg[cfg]["recall"]:
                    by_cfg[cfg] = r
            if by_cfg:
                ax.scatter([r["index_mb"] for r in by_cfg.values()], [r["recall"] for r in by_cfg.values()],
                           color=color, marker=marker, s=22, label=label, zorder=3)
        vec_mb = _select(pq_rows, dataset=kind, n=n, algo="flat")[0]["vectors_mb"]
        ax.axvline(vec_mb, color=ORANGE, ls="--", lw=1.2)
        ax.text(vec_mb, 0.02, " raw vectors", color=INK, fontsize=8, rotation=90, va="bottom", ha="right")
        ax.set_xscale("log")
        _plain(ax)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("index memory (MB, log)")
        ax.set_title(kind, fontsize=10, color=INK, loc="left")
        _style(ax)
        if ax is axes[0][0]:
            ax.set_ylabel("highest recall@10 in the grid")
            ax.legend(fontsize=7, frameon=False, loc="center left")
    fig.suptitle(f"Index memory vs best recall reached, N = {n:,}, D=128 (one point per build setting)", x=0.01,
                 ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _cell(r: dict | None, keys: tuple[str, ...]) -> str:
    if r is None:
        return "none | | | "
    cfg = ", ".join(f"{k}={r[k]}" for k in keys)
    return f"{r['speedup']:.2f}x | {r['recall']:.3f} | {cfg} | {r['index_mb']:.2f}"


def _short(r: dict | None) -> str:
    """'speedup | index MB' for a comparison column."""
    return "none | " if r is None else f"{r['speedup']:.2f}x | {r['index_mb']:.2f}"


def write_summary(pq_rows, ivf_rows, hnsw_rows, out):
    lines = ["# IVF-PQ benchmark summary (generated by `python -m bench.plot_ivfpq`; do not edit by hand)", "",
             "Speedup = brute-force mean latency / index mean latency, same sweep, one query per call. `none` = no tested "
             "setting reached that recall. IVF-Flat and HNSW columns come from the matching `ivf_*.json` / `hnsw_*.json` "
             "sweeps (each with its own brute-force measurement, same data and seed). Index MB excludes the stored vectors; "
             "a setting with `rerank` > 0 also reads the full vectors at query time (`vectors MB` column).", ""]
    for kind in KINDS:
        if not _select(pq_rows, dataset=kind):
            continue
        lines += [f"## {kind} data", "",
                  "| N | vectors MB | brute force ms/query | recall floor | IVF-PQ no re-rank: speedup | recall | setting | index MB "
                  "| IVF-PQ with re-rank: speedup | recall | setting | index MB | IVF-Flat speedup | index MB | HNSW speedup | index MB |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in _sizes(pq_rows, kind):
            sub = _select(pq_rows, dataset=kind, n=n)
            flat = _select(sub, algo="flat")[0]
            for floor in RECALL_FLOORS:
                plain = best(sub, "ivfpq", floor, rerank=0)
                rr = max((r for r in _select(sub, algo="ivfpq") if r["rerank"] > 0 and r["recall"] >= floor),
                         key=lambda r: r["speedup"], default=None)
                i = best(_select(ivf_rows, dataset=kind, n=n), "ivf", floor)
                h = best(_select(hnsw_rows, dataset=kind, n=n), "hnsw", floor)
                lines.append(f"| {n:,} | {flat['vectors_mb']:.2f} | {flat['latency_ms_mean']:.3f} | {floor:.2f} | "
                             f"{_cell(plain, ('nlist', 'M', 'nprobe'))} | {_cell(rr, ('nlist', 'M', 'nprobe', 'rerank'))} | "
                             f"{_short(i)} | {_short(h)} |")
        lines.append("")
    lines += ["## Build time, index size and best recall by build setting (IVF-PQ)", "",
              "| dataset | N | nlist | M | build s | index MB | highest recall (no re-rank) | highest recall (any re-rank) |",
              "|---|---|---|---|---|---|---|---|"]
    seen = set()
    for r in pq_rows:
        key = (r["dataset"], r["n"], r.get("nlist"), r.get("M"))
        if r["algo"] == "ivfpq" and key not in seen:
            seen.add(key)
            same = _select(pq_rows, dataset=r["dataset"], n=r["n"], algo="ivfpq", nlist=r["nlist"], M=r["M"])
            r0 = max(x["recall"] for x in same if x["rerank"] == 0)
            r1 = max(x["recall"] for x in same)
            lines.append(f"| {r['dataset']} | {r['n']:,} | {r['nlist']} | {r['M']} | {r['build_s']:.2f} | {r['index_mb']:.2f} | "
                         f"{r0:.3f} | {r1:.3f} |")
    lines.append("")
    Path(out).write_text("\n".join(lines))


def make_all(results_dir: str | Path, out_dir: str | Path) -> list[Path]:
    pq_rows = load_rows(results_dir, "ivfpq")
    if not pq_rows:
        raise FileNotFoundError(f"no ivfpq_*.json result files in {results_dir}")
    ivf_rows, hnsw_rows = load_rows(results_dir, "ivf"), load_rows(results_dir, "hnsw")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for kind in [k for k in KINDS if _select(pq_rows, dataset=k)]:
        path = out_dir / f"ivfpq_recall_vs_latency_{kind}.png"
        plot_recall_vs_latency(pq_rows, kind, path)
        made.append(path)
    for n in sorted({r["n"] for r in pq_rows}):
        path = out_dir / f"ivfpq_memory_vs_recall_{n}.png"
        plot_memory_vs_recall(pq_rows, ivf_rows, hnsw_rows, path, n)
        made.append(path)
    summary = Path(results_dir) / "summary_ivfpq.md"
    write_summary(pq_rows, ivf_rows, hnsw_rows, summary)
    made.append(summary)
    return made


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot IVF-PQ benchmark results.")
    p.add_argument("--results", default="bench/results")
    p.add_argument("--out", default="bench/results/plots")
    a = p.parse_args(argv)
    for path in make_all(a.results, a.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
