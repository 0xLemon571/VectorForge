"""Turn sweep results (bench/results/ivf_<kind>_<n>.json) into plots and a summary table.

    python -m bench.plot [--results bench/results] [--out bench/results/plots]

Writes PNGs plus `summary.md` (best speedup that still meets a recall floor, per dataset).
Every number in plots/summary comes from the result files; nothing is typed by hand.

Colour: sequential blue ramp for ordered parameters (nlist), fixed categorical slots otherwise
(blue, orange, aqua; the first three validate for all-pairs use). Orange is below 3:1 contrast
on white, so it is always directly labelled. Aqua has not been validated against white for
contrast, so any text it carries uses the ink colour.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from bench.datasets import KINDS  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
RECALL_FLOORS = (0.90, 0.95, 0.99)


def load_rows(results_dir: str | Path) -> list[dict]:
    """All rows from every ivf_*.json in the folder (one file per dataset kind and size)."""
    rows: list[dict] = []
    for path in sorted(Path(results_dir).glob("ivf_*.json")):
        rows += json.loads(path.read_text())["rows"]
    return rows


def _select(rows, **match):
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]


def best_speedup(rows: list[dict], recall_floor: float) -> dict | None:
    """IVF row with the highest speedup among those with recall >= floor, or None."""
    ok = [r for r in rows if r["algo"] == "ivf" and r["recall"] >= recall_floor]
    return max(ok, key=lambda r: r["speedup"]) if ok else None


def _plain(ax, axis="x"):
    """Readable numbers on a log axis (0.1, 1, 10 rather than 10^-1)."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    # Label the 2 and 5 minor ticks too: when the data spans less than a decade (fast queries on small N)
    # the major ticks alone leave one or no label.
    a.set_minor_formatter(FuncFormatter(
        lambda v, _: f"{v:g}" if v > 0 and round(v / 10 ** np.floor(np.log10(v))) in (2, 5) else ""))
    ax.tick_params(axis=axis, which="both", labelsize=8, labelcolor=MUTED)


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _ramp(n: int):
    return plt.cm.Blues(np.linspace(0.45, 0.95, n))


def _sizes(rows, kind):
    return sorted({r["n"] for r in rows if r["dataset"] == kind})


def plot_recall_vs_latency(rows, kind, out):
    sizes = _sizes(rows, kind)
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.6), squeeze=False)
    for ax, n in zip(axes[0], sizes):
        sub = _select(rows, dataset=kind, n=n)
        flat = _select(sub, algo="flat")[0]
        nlists = sorted({r["nlist"] for r in sub if r["algo"] == "ivf"})
        for color, nl in zip(_ramp(len(nlists)), nlists):
            pts = sorted(_select(sub, algo="ivf", nlist=nl), key=lambda r: r["nprobe"])
            ax.plot([r["latency_ms_mean"] for r in pts], [r["recall"] for r in pts], "-o", color=color,
                    lw=1.6, ms=4, label=f"nlist {nl}")
        ax.axvline(flat["latency_ms_mean"], color=ORANGE, ls="--", lw=1.4)
        ax.text(flat["latency_ms_mean"], 0.02, " brute force", color=INK, fontsize=8, rotation=90,
                va="bottom", ha="right")
        ax.set_xscale("log")
        _plain(ax)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("mean query latency (ms, log)")
        ax.set_title(f"N = {n:,}", fontsize=10, color=INK, loc="left")
        _style(ax)
        if ax is axes[0][0]:
            ax.set_ylabel("recall@10")
            ax.legend(fontsize=7, frameon=False, loc="lower right", title="darker = more lists",
                      title_fontsize=7)
    fig.suptitle(f"IVF recall vs latency, {kind} data, D=128 (each point = one nprobe)", x=0.01,
                 ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_recall_vs_nprobe(rows, kind, out):
    sizes = _sizes(rows, kind)
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.6), squeeze=False)
    for ax, n in zip(axes[0], sizes):
        sub = _select(rows, dataset=kind, n=n, algo="ivf")
        nlists = sorted({r["nlist"] for r in sub})
        for color, nl in zip(_ramp(len(nlists)), nlists):
            pts = sorted(_select(sub, nlist=nl), key=lambda r: r["nprobe"])
            ax.plot([r["nprobe"] for r in pts], [r["recall"] for r in pts], "-o", color=color, lw=1.6,
                    ms=4, label=f"nlist {nl}")
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("nprobe (lists scanned, log2)")
        ax.set_title(f"N = {n:,}", fontsize=10, color=INK, loc="left")
        _style(ax)
        if ax is axes[0][0]:
            ax.set_ylabel("recall@10")
            ax.legend(fontsize=7, frameon=False, loc="lower right", title="darker = more lists",
                      title_fontsize=7)
    fig.suptitle(f"IVF recall vs nprobe, {kind} data, D=128", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_costs(rows, out):
    """Build time and index memory against nlist, one line per dataset size (clustered data)."""
    ivf = [r for r in rows if r["algo"] == "ivf" and r["dataset"] == "clustered"]
    sizes = sorted({r["n"] for r in ivf})
    colors = dict(zip(sizes, (BLUE, ORANGE, AQUA)))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, (key, label) in zip(axes, (("build_s", "build time (s)"), ("index_mb", "index memory (MB)"))):
        for n in sizes:
            by_nlist = {r["nlist"]: r[key] for r in ivf if r["n"] == n}  # one value per build
            xs = sorted(by_nlist)
            ax.plot(xs, [by_nlist[x] for x in xs], "-o", color=colors[n], lw=1.6, ms=4)
            ax.text(xs[-1], by_nlist[xs[-1]], f"  N={n:,}", color=INK, fontsize=8, va="center")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("nlist (log2)")
        ax.set_ylabel(label)
        ax.margins(x=0.25)
        _style(ax)
    fig.suptitle("IVF build time and index memory vs nlist (clustered data, D=128)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_speedup_at_recall(rows, floor, out):
    kinds = [k for k in KINDS if any(r["dataset"] == k for r in rows)]
    sizes = sorted({r["n"] for r in rows})
    colors = dict(zip(KINDS, (BLUE, ORANGE, AQUA)))  # fixed slot per dataset kind
    fig, ax = plt.subplots(figsize=(7, 3.8))
    width = 0.8 / len(kinds)
    for i, kind in enumerate(kinds):
        for j, n in enumerate(sizes):
            best = best_speedup(_select(rows, dataset=kind, n=n), floor)
            x = j + (i - (len(kinds) - 1) / 2) * width
            if best is None:
                ax.text(x, 0.05, "none", ha="center", fontsize=8, color=MUTED)
                continue
            ax.bar(x, best["speedup"], width * 0.9, color=colors[kind])
            ax.text(x, best["speedup"], f"{best['speedup']:.1f}x", ha="center", va="bottom", fontsize=8,
                    color=INK)
    ax.axhline(1.0, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(range(len(sizes)), [f"{n:,}" for n in sizes])
    ax.set_xlabel("dataset size N")
    ax.set_ylabel("speedup over brute force")
    for kind in kinds:  # direct labels (orange needs them for contrast)
        ax.bar(0, 0, color=colors[kind], label=f"{kind} data")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Best IVF speedup with recall@10 >= {floor:.2f}, D=128", loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_summary(rows, out):
    lines = ["# Benchmark summary (generated by `python -m bench.plot`; do not edit by hand)", "",
             "Speedup = brute-force mean latency / IVF mean latency, same sweep, one query per call. "
             "`none` = no tested setting reached that recall. Latency is the median of repeated passes.", ""]
    for kind in KINDS:
        if not any(r["dataset"] == kind for r in rows):
            continue
        lines += [f"## {kind} data", "",
                  "| N | brute force ms/query | recall floor | best speedup | nlist | nprobe | recall | IVF ms/query "
                  "| build s | index MB |", "|---|---|---|---|---|---|---|---|---|---|"]
        for n in _sizes(rows, kind):
            sub = _select(rows, dataset=kind, n=n)
            flat = _select(sub, algo="flat")[0]
            for floor in RECALL_FLOORS:
                b = best_speedup(sub, floor)
                if b is None:
                    lines.append(f"| {n:,} | {flat['latency_ms_mean']:.3f} | {floor:.2f} | none | | | | | | |")
                else:
                    lines.append(f"| {n:,} | {flat['latency_ms_mean']:.3f} | {floor:.2f} | {b['speedup']:.2f}x | "
                                 f"{b['nlist']} | {b['nprobe']} | {b['recall']:.3f} | {b['latency_ms_mean']:.3f} | "
                                 f"{b['build_s']:.2f} | {b['index_mb']:.2f} |")
        lines.append("")
    Path(out).write_text("\n".join(lines))


def make_all(results_dir: str | Path, out_dir: str | Path) -> list[Path]:
    rows = load_rows(results_dir)
    if not rows:
        raise FileNotFoundError(f"no ivf_*.json result files in {results_dir}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for kind in [k for k in KINDS if any(r["dataset"] == k for r in rows)]:
        for name, fn in (("recall_vs_latency", plot_recall_vs_latency), ("recall_vs_nprobe", plot_recall_vs_nprobe)):
            path = out_dir / f"{name}_{kind}.png"
            fn(rows, kind, path)
            made.append(path)
    if any(r["dataset"] == "clustered" for r in rows):
        made.append(out_dir / "build_and_memory_vs_nlist.png")
        plot_costs(rows, made[-1])
    made.append(out_dir / "speedup_at_recall_0.90.png")
    plot_speedup_at_recall(rows, 0.90, made[-1])
    summary = Path(results_dir) / "summary.md"
    write_summary(rows, summary)
    made.append(summary)
    return made


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot benchmark results.")
    p.add_argument("--results", default="bench/results")
    p.add_argument("--out", default="bench/results/plots")
    a = p.parse_args(argv)
    for path in make_all(a.results, a.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
