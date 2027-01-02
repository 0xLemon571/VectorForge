"""Side-by-side plots and a summary of all three ANN indexes against brute force, from the stored sweeps.

    python -m bench.compare [--results bench/results] [--out bench/results/plots]

Reads `ivf_*.json`, `ivfpq_*.json` and `hnsw_*.json` (one file per dataset kind and size) and writes

  * `compare_recall_vs_latency_<N>.png`  recall against latency, one panel per dataset kind, one line per index
  * `compare_speedup_vs_n.png`           best speedup at recall >= 0.95 against N, one panel per dataset kind
  * `compare_cost_<kind>.png`            build time and index size of the best setting at recall >= 0.95 (N = largest)
  * `summary_compare.md`                 best setting per index, per dataset, size and recall floor

Nothing is measured here and nothing is typed by hand: every number comes from the result files. Each result file
carries its own brute-force row (same data and seed, measured separately), so the brute-force reference in a plot or a
speedup is the one from the same sweep that produced the row. The "best setting" is chosen per sweep family: IVF-PQ
rows with any `rerank` value compete, and a setting with `rerank` > 0 needs the full vectors at query time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench.datasets import KINDS  # noqa: E402
from bench.plot import AQUA, BLUE, GRID, INK, MUTED, ORANGE, RECALL_FLOORS, _plain, _select, _sizes, _style  # noqa: E402

# (algorithm key in the rows, label, colour, marker, parameters that describe a setting)
ALGOS = (
    ("ivf", "IVF-Flat", BLUE, "o", ("nlist", "nprobe")),
    ("ivfpq", "IVF-PQ", ORANGE, "s", ("nlist", "M", "nprobe", "rerank")),
    ("hnsw", "HNSW", AQUA, "^", ("M", "ef_construction", "ef_search")),
)
FLOOR = 0.95          # recall floor used by the scaling and cost plots


def load_all(results_dir: str | Path) -> dict[str, list[dict]]:
    """Rows by algorithm key. A family with no result files gets an empty list."""
    out: dict[str, list[dict]] = {}
    for key, *_ in ALGOS:
        rows: list[dict] = []
        for path in sorted(Path(results_dir).glob(f"{key}_*.json")):
            rows += json.loads(path.read_text())["rows"]
        out[key] = rows
    return out


def brute_force(rows: list[dict], kind: str, n: int) -> dict | None:
    """The brute-force row of the sweep for this dataset and size (None if that sweep is absent)."""
    hit = _select(rows, dataset=kind, n=n, algo="flat")
    return hit[0] if hit else None


def best_at(rows: list[dict], algo: str, floor: float, kind: str, n: int) -> dict | None:
    """Row of `algo` with the highest speedup among those with recall >= floor, for this dataset and size."""
    ok = [r for r in _select(rows, dataset=kind, n=n, algo=algo) if r["recall"] >= floor]
    return max(ok, key=lambda r: r["speedup"]) if ok else None


def frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Points (latency, recall) that no other point beats on both axes: sorted by latency, recall strictly rising.

    A point survives if it has the best recall seen so far among points at or below its latency. At equal latency the
    higher recall wins.
    """
    out: list[tuple[float, float]] = []
    for lat, rec in sorted(points, key=lambda p: (p[0], -p[1])):
        if not out or rec > out[-1][1]:
            out.append((lat, rec))
    return out


def setting(row: dict, params: tuple[str, ...]) -> str:
    return ", ".join(f"{p}={row[p]}" for p in params if p in row)


def plot_recall_vs_latency(data, n, out):
    """Frontier of every index at one size, one panel per dataset kind (the best recall reachable at each latency)."""
    kinds = [k for k in KINDS if any(_select(rows, dataset=k, n=n) for rows in data.values())]
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.4 * len(kinds), 3.8), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        flat = next((f for rows in data.values() if (f := brute_force(rows, kind, n))), None)
        for key, label, color, marker, _ in ALGOS:
            sub = _select(data[key], dataset=kind, n=n, algo=key)
            if not sub:
                continue
            pts = frontier([(r["latency_ms_mean"], r["recall"]) for r in sub])
            ax.plot(*zip(*pts), "-" + marker, color=color, lw=1.6, ms=4, label=label)
        if flat:
            ax.axvline(flat["latency_ms_mean"], color=MUTED, ls="--", lw=1.3)
            ax.text(flat["latency_ms_mean"], 0.02, " brute force", color=INK, fontsize=8, rotation=90,
                    va="bottom", ha="right")
        ax.axhline(FLOOR, color=GRID, lw=1.0, zorder=0)
        ax.set_xscale("log")
        _plain(ax)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("mean query latency (ms, log)")
        ax.set_title(f"{kind} data", fontsize=10, color=INK, loc="left")
        _style(ax)
        if ax is axes[0][0]:
            ax.set_ylabel("recall@10")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(f"Best recall reachable at each latency, N = {n:,}, D=128 (one line per index; left and up is better)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_speedup_vs_n(data, out, floor=FLOOR):
    """Best speedup at recall >= floor against N. A size where no setting reached the floor has no point."""
    kinds = [k for k in KINDS if any(_select(rows, dataset=k) for rows in data.values())]
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.4 * len(kinds), 3.6), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        for key, label, color, marker, _ in ALGOS:
            xs, ys = [], []
            for n in _sizes(data[key], kind):
                r = best_at(data[key], key, floor, kind, n)
                if r:
                    xs.append(n)
                    ys.append(r["speedup"])
            if xs:
                ax.plot(xs, ys, "-" + marker, color=color, lw=1.6, ms=5, label=label)
        ax.axhline(1.0, color=MUTED, ls="--", lw=1.2, label="brute force (1x)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain(ax, "x")
        _plain(ax, "y")
        ax.set_xlabel("number of vectors N (log)")
        ax.set_title(f"{kind} data", fontsize=10, color=INK, loc="left")
        _style(ax)
        if ax is axes[0][0]:
            ax.set_ylabel(f"speedup at recall >= {floor:.2f} (log)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(f"Best speedup over brute force at recall >= {floor:.2f}; a missing point means no tested setting reached it",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_cost(data, kind, n, out, floor=FLOOR):
    """Build time and index size of each index's best setting at recall >= floor (one bar per index)."""
    fig, (ax_b, ax_m) = plt.subplots(1, 2, figsize=(8.6, 3.6))
    flat = next((f for rows in data.values() if (f := brute_force(rows, kind, n))), None)
    names, builds, mems, colors, missing = [], [], [], [], []
    for key, label, color, _, _ in ALGOS:
        r = best_at(data[key], key, floor, kind, n)
        if r is None:
            missing.append(label)
            continue
        names.append(label)
        builds.append(r["build_s"])
        mems.append(r["index_mb"])
        colors.append(color)
    for ax, vals, title in ((ax_b, builds, "build time (s, log)"), (ax_m, mems, "index size (MB, log; excludes stored vectors)")):
        bars = ax.bar(names, vals, color=colors, width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_yscale("log")
        _plain(ax, "y")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        _style(ax)
    if flat:
        ax_m.axhline(flat["vectors_mb"], color=MUTED, ls="--", lw=1.2)
        ax_m.text(ax_m.get_xlim()[1], flat["vectors_mb"], f"vectors themselves {flat['vectors_mb']:.1f} MB ", color=INK,
                  fontsize=8, ha="right", va="bottom")
    note = f"; no setting reached the floor: {', '.join(missing)}" if missing else ""
    fig.suptitle(f"Cost of each index's fastest setting at recall >= {floor:.2f}, {kind} data, N = {n:,}{note}",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_summary(data, out):
    lines = ["# All-index comparison (generated by `python -m bench.compare`; do not edit by hand)", "",
             "Best setting per index: the highest speedup among the swept settings whose recall@10 reached the floor. Speedup "
             "= brute-force mean latency / index mean latency, same sweep, one query per call. `none` = no swept setting "
             "reached the floor. Build s and index MB belong to the chosen row; index MB excludes the stored vectors "
             "(IVF-Flat's optional list-ordered copy is included). A setting with IVF-PQ `rerank` > 0 also reads the full "
             "vectors at query time. Each sweep has its own brute-force measurement, so ratios between indexes carry the "
             "timing noise of both (see DESIGN.md section 6).", ""]
    for kind in KINDS:
        sizes = sorted({r["n"] for rows in data.values() for r in rows if r["dataset"] == kind})
        if not sizes:
            continue
        lines += [f"## {kind} data", "",
                  "| N | brute force ms | recall floor | " + " | ".join(f"{label}: speedup | build s | index MB | setting"
                                                                         for _, label, *_ in ALGOS) + " |",
                  "|---|---|---|" + "---|" * (4 * len(ALGOS))]
        for n in sizes:
            flat = next((f for rows in data.values() if (f := brute_force(rows, kind, n))), None)
            ms = f"{flat['latency_ms_mean']:.3f}" if flat else "n/a"
            for floor in RECALL_FLOORS:
                cells = []
                for key, _, _, _, params in ALGOS:
                    r = best_at(data[key], key, floor, kind, n)
                    cells.append("none | | | " if r is None else
                                 f"{r['speedup']:.2f}x | {r['build_s']:.2f} | {r['index_mb']:.2f} | {setting(r, params)}")
                lines.append(f"| {n:,} | {ms} | {floor:.2f} | " + " | ".join(cells) + " |")
        lines.append("")
    Path(out).write_text("\n".join(lines))


def make_all(results_dir: str | Path, out_dir: str | Path) -> list[Path]:
    data = load_all(results_dir)
    if not any(data.values()):
        raise FileNotFoundError(f"no ivf_*, ivfpq_* or hnsw_* result files in {results_dir}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for n in sorted({r["n"] for rows in data.values() for r in rows}):
        path = out_dir / f"compare_recall_vs_latency_{n}.png"
        plot_recall_vs_latency(data, n, path)
        made.append(path)
    path = out_dir / "compare_speedup_vs_n.png"
    plot_speedup_vs_n(data, path)
    made.append(path)
    largest = max(r["n"] for rows in data.values() for r in rows)
    for kind in KINDS:
        if any(_select(rows, dataset=kind, n=largest) for rows in data.values()):
            path = out_dir / f"compare_cost_{kind}.png"
            plot_cost(data, kind, largest, path)
            made.append(path)
    summary = Path(results_dir) / "summary_compare.md"
    write_summary(data, summary)
    made.append(summary)
    return made


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare IVF-Flat, IVF-PQ and HNSW from the stored sweeps.")
    p.add_argument("--results", default="bench/results")
    p.add_argument("--out", default="bench/results/plots")
    a = p.parse_args(argv)
    for path in make_all(a.results, a.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
