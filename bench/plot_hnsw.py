"""Plots and a summary table from the HNSW sweeps (bench/results/hnsw_<kind>_<n>.json).

    python -m bench.plot_hnsw [--results bench/results] [--out bench/results/plots]

Writes `hnsw_*.png` into the plots folder and `summary_hnsw.md` next to the results. The summary also puts the best
IVF setting from the matching ivf_*.json files beside the best HNSW setting. Every number comes from the result
files; nothing is typed by hand. Styling is shared with bench.plot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench.datasets import KINDS  # noqa: E402
from bench.plot import (AQUA, BLUE, INK, ORANGE, RECALL_FLOORS, _plain, _ramp, _select, _sizes, _style,  # noqa: E402
                        best_speedup)

MAIN_EF_CONSTRUCTION = 100          # the value present in every grid, used for the main curves


def load_rows(results_dir: str | Path, prefix: str = "hnsw") -> list[dict]:
    rows: list[dict] = []
    for path in sorted(Path(results_dir).glob(f"{prefix}_*.json")):
        rows += json.loads(path.read_text())["rows"]
    return rows


def best_hnsw(rows: list[dict], recall_floor: float) -> dict | None:
    ok = [r for r in rows if r["algo"] == "hnsw" and r["recall"] >= recall_floor]
    return max(ok, key=lambda r: r["speedup"]) if ok else None


def plot_recall_vs_latency(rows, kind, out):
    sizes = _sizes(rows, kind)
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.6), squeeze=False)
    for ax, n in zip(axes[0], sizes):
        sub = _select(rows, dataset=kind, n=n)
        flat = _select(sub, algo="flat")[0]
        ms = sorted({r["M"] for r in sub if r["algo"] == "hnsw"})
        for color, m in zip(_ramp(len(ms)), ms):
            pts = sorted(_select(sub, algo="hnsw", M=m, ef_construction=MAIN_EF_CONSTRUCTION), key=lambda r: r["ef_search"])
            ax.plot([r["latency_ms_mean"] for r in pts], [r["recall"] for r in pts], "-o", color=color, lw=1.6,
                    ms=4, label=f"M {m}")
        ax.axvline(flat["latency_ms_mean"], color=ORANGE, ls="--", lw=1.4)
        ax.text(flat["latency_ms_mean"], 0.02, " brute force", color=INK, fontsize=8, rotation=90, va="bottom", ha="right")
        ax.set_xscale("log")
        _plain(ax)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("mean query latency (ms, log)")
        ax.set_title(f"N = {n:,}", fontsize=10, color=INK, loc="left")
        _style(ax)
        if ax is axes[0][0]:
            ax.set_ylabel("recall@10")
            ax.legend(fontsize=7, frameon=False, loc="lower right", title="darker = more links", title_fontsize=7)
    fig.suptitle(f"HNSW recall vs latency, {kind} data, D=128, ef_construction={MAIN_EF_CONSTRUCTION} "
                 "(each point = one ef_search)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_recall_vs_ef(rows, kind, out):
    sizes = _sizes(rows, kind)
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.6), squeeze=False)
    for ax, n in zip(axes[0], sizes):
        sub = _select(rows, dataset=kind, n=n, algo="hnsw", ef_construction=MAIN_EF_CONSTRUCTION)
        ms = sorted({r["M"] for r in sub})
        for color, m in zip(_ramp(len(ms)), ms):
            pts = sorted(_select(sub, M=m), key=lambda r: r["ef_search"])
            ax.plot([r["ef_search"] for r in pts], [r["recall"] for r in pts], "-o", color=color, lw=1.6, ms=4,
                    label=f"M {m}")
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("ef_search (log2)")
        ax.set_title(f"N = {n:,}", fontsize=10, color=INK, loc="left")
        _style(ax)
        if ax is axes[0][0]:
            ax.set_ylabel("recall@10")
            ax.legend(fontsize=7, frameon=False, loc="lower right", title="darker = more links", title_fontsize=7)
    fig.suptitle(f"HNSW recall vs ef_search, {kind} data, D=128, ef_construction={MAIN_EF_CONSTRUCTION}", x=0.01,
                 ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_costs(rows, out):
    """Build time and index memory against M, one line per dataset size (clustered data, ef_construction 100)."""
    sub = _select(rows, dataset="clustered", algo="hnsw", ef_construction=MAIN_EF_CONSTRUCTION)
    sizes = sorted({r["n"] for r in sub})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for color, n in zip(_ramp(len(sizes)), sizes):
        pts = sorted({r["M"]: r for r in sub if r["n"] == n}.values(), key=lambda r: r["M"])
        a1.plot([r["M"] for r in pts], [r["build_s"] for r in pts], "-o", color=color, lw=1.6, ms=4, label=f"N = {n:,}")
        a2.plot([r["M"] for r in pts], [r["index_mb"] for r in pts], "-o", color=color, lw=1.6, ms=4, label=f"N = {n:,}")
    for ax, label in ((a1, "build time (s, log)"), (a2, "index memory (MB, log; packed size)")):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        _plain(ax, "y")
        ax.set_xlabel("M (links per node)")
        ax.set_ylabel(label)
        _style(ax)
    a1.legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("HNSW build cost vs M, clustered data, D=128", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_ef_construction(rows, out):
    """recall at ef_search=10 and build time against ef_construction (N=10,000, M=16), one line per dataset kind.

    ef_search=10 is used because at larger ef_search every build is already saturated near recall 1.0 and the
    plot would be flat.
    """
    colours = {"clustered": BLUE, "overlapping": ORANGE, "gaussian": AQUA}
    sub = _select(rows, algo="hnsw", n=10_000, M=16)
    if not sub:
        return False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for kind in [k for k in KINDS if any(r["dataset"] == k for r in sub)]:
        recall = sorted(_select(sub, dataset=kind, ef_search=10), key=lambda r: r["ef_construction"])
        builds = sorted({r["ef_construction"]: r["build_s"] for r in _select(sub, dataset=kind)}.items())
        a1.plot([r["ef_construction"] for r in recall], [r["recall"] for r in recall], "-o", color=colours[kind],
                lw=1.6, ms=4, label=kind)
        a2.plot([e for e, _ in builds], [b for _, b in builds], "-o", color=colours[kind], lw=1.6, ms=4, label=kind)
    a1.set_ylabel("recall@10 at ef_search = 10")
    a1.set_ylim(0, 1.03)
    a2.set_ylabel("build time (s, log)")
    a2.set_yscale("log")
    _plain(a2, "y")
    for ax in (a1, a2):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("ef_construction (log2)")
        _style(ax)
    a1.legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("HNSW: effect of ef_construction, N = 10,000, M = 16, D = 128", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def write_summary(rows, ivf_rows, out):
    lines = ["# HNSW benchmark summary (generated by `python -m bench.plot_hnsw`; do not edit by hand)", "",
             "Speedup = brute-force mean latency / index mean latency, same sweep, one query per call. `none` = no tested "
             "setting reached that recall. The IVF columns come from the matching `ivf_*.json` sweep (its own brute-force "
             "measurement, same data and seed).", ""]
    for kind in KINDS:
        if not any(r["dataset"] == kind for r in rows):
            continue
        lines += [f"## {kind} data", "",
                  "| N | brute force ms/query | recall floor | HNSW best speedup | M | ef_construction | ef_search | recall "
                  "| HNSW ms/query | HNSW build s | HNSW index MB | IVF best speedup | IVF build s | IVF index MB |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in _sizes(rows, kind):
            sub = _select(rows, dataset=kind, n=n)
            ivf_sub = _select(ivf_rows, dataset=kind, n=n)
            flat = _select(sub, algo="flat")[0]
            for floor in RECALL_FLOORS:
                b, i = best_hnsw(sub, floor), (best_speedup(ivf_sub, floor) if ivf_sub else None)
                ivf_cols = (f"{i['speedup']:.2f}x | {i['build_s']:.2f} | {i['index_mb']:.2f}" if i else "none | | ")
                if b is None:
                    lines.append(f"| {n:,} | {flat['latency_ms_mean']:.3f} | {floor:.2f} | none | | | | | | | | {ivf_cols} |")
                else:
                    lines.append(f"| {n:,} | {flat['latency_ms_mean']:.3f} | {floor:.2f} | {b['speedup']:.2f}x | {b['M']} | "
                                 f"{b['ef_construction']} | {b['ef_search']} | {b['recall']:.3f} | {b['latency_ms_mean']:.3f} | "
                                 f"{b['build_s']:.2f} | {b['index_mb']:.2f} | {ivf_cols} |")
        lines.append("")
    lines += ["## Build time and index size by setting (HNSW)", "",
              "| dataset | N | M | ef_construction | build s | index MB (packed) |", "|---|---|---|---|---|---|"]
    seen = set()
    for r in rows:
        key = (r["dataset"], r["n"], r.get("M"), r.get("ef_construction"))
        if r["algo"] == "hnsw" and key not in seen:
            seen.add(key)
            lines.append(f"| {r['dataset']} | {r['n']:,} | {r['M']} | {r['ef_construction']} | {r['build_s']:.2f} | {r['index_mb']:.2f} |")
    lines.append("")
    Path(out).write_text("\n".join(lines))


def make_all(results_dir: str | Path, out_dir: str | Path) -> list[Path]:
    rows = load_rows(results_dir)
    if not rows:
        raise FileNotFoundError(f"no hnsw_*.json result files in {results_dir}")
    ivf_rows = load_rows(results_dir, "ivf")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for kind in [k for k in KINDS if any(r["dataset"] == k for r in rows)]:
        for name, fn in (("hnsw_recall_vs_latency", plot_recall_vs_latency), ("hnsw_recall_vs_ef", plot_recall_vs_ef)):
            path = out_dir / f"{name}_{kind}.png"
            fn(rows, kind, path)
            made.append(path)
    if any(r["dataset"] == "clustered" for r in rows):
        made.append(out_dir / "hnsw_build_and_memory_vs_M.png")
        plot_costs(rows, made[-1])
    path = out_dir / "hnsw_ef_construction.png"
    if plot_ef_construction(rows, path):
        made.append(path)
    summary = Path(results_dir) / "summary_hnsw.md"
    write_summary(rows, ivf_rows, summary)
    made.append(summary)
    return made


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot HNSW benchmark results.")
    p.add_argument("--results", default="bench/results")
    p.add_argument("--out", default="bench/results/plots")
    a = p.parse_args(argv)
    for path in make_all(a.results, a.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
