"""Held-out evaluation of the application's index on real embeddings.

Why held out: querying with a post that is itself in the index lets it find itself, which flatters
recall. Here `n_heldout` posts are removed first, an index is built on the rest, and the removed
posts are the queries ("find posts related to this one").

Two quality measures, kept separate:
  recall@K          how many of the exact top-K the IVF index returns (engine quality)
  same-topic@K      how many of the returned posts are in the query post's newsgroup
                    (application quality; a proxy, since related posts can sit in other groups)

    python -m app evaluate [--n-heldout 500] [--text-queries]
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.ingest import DEFAULT_DIR, default_nlist, read_docs
from bench.evaluate import build_store, evaluate, ground_truth
from vectorforge.index.flat import FlatIndex
from vectorforge.index.ivf import IVFIndex

RESULTS_DIR = Path("app/results")

# Hand-written before looking at any result: query -> newsgroups that would count as on-topic.
TEXT_QUERIES: list[tuple[str, set[str]]] = [
    ("how do rockets reach orbit", {"sci.space"}),
    ("best way to treat a bad headache", {"sci.med"}),
    ("encrypting email with public keys", {"sci.crypt"}),
    ("which graphics card renders 3D polygons fastest",
     {"comp.graphics", "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware"}),
    ("how to fix a leaking engine on my motorcycle", {"rec.motorcycles", "rec.autos"}),
    ("who will win the hockey playoffs", {"rec.sport.hockey"}),
    ("baseball pitcher's batting average this season", {"rec.sport.baseball"}),
    ("arguments for and against the existence of god",
     {"alt.atheism", "soc.religion.christian", "talk.religion.misc"}),
    ("gun control laws and the second amendment", {"talk.politics.guns"}),
    ("conflict in the middle east and israel", {"talk.politics.mideast"}),
    ("used monitor for sale, asking price", {"misc.forsale"}),
    ("configuring X windows on unix", {"comp.windows.x"}),
    ("windows 3.1 driver installation problem", {"comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware"}),
    ("electronic circuit design with resistors and transistors", {"sci.electronics"}),
]


def split_heldout(n: int, n_heldout: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (index_positions, heldout_positions): disjoint, together covering 0..n-1."""
    if not 0 < n_heldout < n:
        raise ValueError("n_heldout must be between 1 and n-1")
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[n_heldout:]), np.sort(perm[:n_heldout])


def same_topic(rows: np.ndarray, index_labels: np.ndarray, query_labels: np.ndarray) -> float:
    """Mean fraction of result rows (padding -1 ignored, counts as a miss) in the query's category."""
    hit = (index_labels[np.clip(rows, 0, None)] == query_labels[:, None]) & (rows >= 0)
    return float(hit.mean())


def heldout_eval(embeddings: np.ndarray, categories: list[str], nprobes: list[int], k: int = 10,
                 n_heldout: int = 500, seed: int = 0, repeats: int = 3, nlist: int | None = None) -> dict:
    if len(embeddings) != len(categories):
        raise ValueError("one category per embedding is required")
    index_pos, query_pos = split_heldout(len(embeddings), n_heldout, seed)
    labels = np.asarray(categories)
    index_labels, query_labels = labels[index_pos], labels[query_pos]
    vectors, queries = embeddings[index_pos], embeddings[query_pos]
    store = build_store(vectors)
    truth = ground_truth(store, queries, k, "cosine")

    nlist = min(nlist or default_nlist(len(vectors)), len(vectors))
    index = IVFIndex("cosine", nlist=nlist, seed=seed).build(store)

    flat = FlatIndex("cosine").build(store)
    flat_row = evaluate(flat, queries, truth, k, repeats=repeats)
    flat_row["same_topic"] = same_topic(truth, index_labels, query_labels)
    rows = []
    for p in nprobes:
        if p > nlist:
            continue
        index.nprobe = p
        r = evaluate(index, queries, truth, k, flat_mean_latency_s=flat_row["latency_ms_mean"] / 1e3,
                     repeats=repeats)
        r["nprobe"] = p
        r["fraction_scanned"] = p / nlist
        r["same_topic"] = same_topic(index.search(queries, k)[0], index_labels, query_labels)
        rows.append(r)
    return {"config": {"n_index": len(vectors), "n_heldout": len(queries), "dim": int(vectors.shape[1]),
                       "k": k, "nlist": nlist, "seed": seed, "repeats": repeats, "metric": "cosine"},
            "exact": flat_row, "ivf": rows}


def text_query_eval(search, k: int = 5, nprobe: int = 8) -> dict:
    """End-to-end check with the real model: do hand-written questions land in the right groups?"""
    search.warmup()
    rows = []
    for query, accepted in TEXT_QUERIES:
        ivf = search.search(query, k=k, nprobe=nprobe)
        exact = search.search(query, k=k, exact=True)
        on_topic = lambda r: sum(h.category in accepted for h in r.hits) / len(r.hits)  # noqa: E731
        rows.append({"query": query, "accepted": sorted(accepted), "ivf_on_topic": on_topic(ivf),
                     "exact_on_topic": on_topic(exact), "overlap_with_exact": search.overlap(ivf, exact),
                     "embed_ms": ivf.embed_ms, "ivf_search_ms": ivf.search_ms, "exact_search_ms": exact.search_ms})
    mean = lambda key: float(np.mean([r[key] for r in rows]))  # noqa: E731
    median = lambda key: float(np.median([r[key] for r in rows]))  # noqa: E731  (timings have outliers)
    return {"k": k, "nprobe": nprobe, "queries": rows,
            "mean_ivf_on_topic": mean("ivf_on_topic"), "mean_exact_on_topic": mean("exact_on_topic"),
            "mean_overlap_with_exact": mean("overlap_with_exact"), "median_embed_ms": median("embed_ms"),
            "median_ivf_search_ms": median("ivf_search_ms"), "median_exact_search_ms": median("exact_search_ms")}


def plot_heldout(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"
    ivf, exact = result["ivf"], result["exact"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    x = [r["latency_ms_mean"] for r in ivf]
    y = [r["recall"] for r in ivf]
    ax.plot(x, y, "-o", color=BLUE, lw=2, ms=6, mfc=BLUE, mec="white", mew=1.5)
    for r in ivf:
        ax.annotate(f"nprobe {r['nprobe']}", (r["latency_ms_mean"], r["recall"]), textcoords="offset points",
                    xytext=(6, -13), fontsize=8, color=INK)
    ax.plot([exact["latency_ms_mean"]], [1.0], "s", color=ORANGE, ms=8, mec="white", mew=1.5)
    ax.annotate("exact search", (exact["latency_ms_mean"], 1.0), textcoords="offset points",
                xytext=(0, 10), ha="center", fontsize=9, color=INK)
    c = result["config"]
    ax.set_xlabel("mean latency per query, index search only (ms)", color=INK)
    ax.set_ylabel(f"recall@{c['k']} against exact search", color=INK)
    ax.set_title(f"IVF on real embeddings: {c['n_index']:,} posts, {c['dim']}-d, {c['n_heldout']} held-out queries",
                 fontsize=10, color=INK, loc="left")
    ax.set_ylim(0.4, 1.06)  # zoomed: the interesting part is 0.5-1.0
    ax.set_xlim(left=0)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def summary_markdown(result: dict, text: dict | None = None) -> str:
    c, e = result["config"], result["exact"]
    out = [f"# Application evaluation (real embeddings)\n",
           f"{c['n_index']:,} posts indexed, {c['n_heldout']} held-out posts as queries, D={c['dim']}, cosine, "
           f"K={c['k']}, nlist={c['nlist']}, seed {c['seed']}, latency = median of {c['repeats']} passes, "
           f"one query per call (index search only; the text-embedding step is excluded).\n",
           f"Exact search: {e['latency_ms_mean']:.3f} ms/query, same-topic@{c['k']} = {e['same_topic']:.3f}.\n",
           "| nprobe | scanned | recall@K | same-topic@K | ms/query | speedup | pass spread |", "|---|---|---|---|---|---|---|"]
    for r in result["ivf"]:
        out.append(f"| {r['nprobe']} | {r['fraction_scanned']:.1%} | {r['recall']:.3f} | {r['same_topic']:.3f} | "
                   f"{r['latency_ms_mean']:.3f} | {r['speedup']:.2f}x | {r['latency_rel_range']:.0%} |")
    out.append("\n`pass spread` = (slowest - fastest pass) / median pass; above about 50% the latency in that row is unreliable.")
    if text:
        out += ["", f"## Hand-written text queries (real model, K={text['k']}, nprobe={text['nprobe']})\n",
                f"Mean on-topic fraction: IVF {text['mean_ivf_on_topic']:.3f}, exact {text['mean_exact_on_topic']:.3f}; "
                f"mean overlap of IVF with exact {text['mean_overlap_with_exact']:.3f}. "
                f"Median per query: embedding {text['median_embed_ms']:.1f} ms, IVF search {text['median_ivf_search_ms']:.2f} ms, "
                f"exact search {text['median_exact_search_ms']:.2f} ms (medians, because a few queries are slow outliers).\n",
                "| query | IVF on-topic | exact on-topic | overlap |", "|---|---|---|---|"]
        for r in text["queries"]:
            out.append(f"| {r['query']} | {r['ivf_on_topic']:.2f} | {r['exact_on_topic']:.2f} | {r['overlap_with_exact']:.2f} |")
    return "\n".join(out) + "\n"


def run(data_dir: Path = DEFAULT_DIR, out_dir: Path = RESULTS_DIR, n_heldout: int = 500,
        nprobes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64), text_queries: bool = False, repeats: int = 5) -> dict:
    docs = read_docs(data_dir / "docs.jsonl")
    embeddings = np.load(data_dir / "embeddings.npy")
    result = heldout_eval(embeddings, [d.category for d in docs], list(nprobes), n_heldout=n_heldout, repeats=repeats)
    text = None
    if text_queries:
        from app.search import SemanticSearch

        text = text_query_eval(SemanticSearch.load(data_dir))
        result["text_queries"] = text
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "heldout.json").write_text(json.dumps(result, indent=2))
    (out_dir / "summary.md").write_text(summary_markdown(result, text))
    plot_heldout(result, out_dir / "recall_vs_latency.png")
    return result
