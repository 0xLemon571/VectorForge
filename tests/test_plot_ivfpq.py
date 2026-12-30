import json

import pytest

from bench.plot_ivfpq import best, load_rows, make_all


def row(algo, n=1000, kind="clustered", recall=1.0, speedup=1.0, **params):
    r = {"dataset": kind, "n": n, "algo": algo, "recall": recall, "speedup": speedup, "latency_ms_mean": 1.0,
         "build_s": 0.5, "index_mb": 0.25, "vectors_mb": 4.0}
    r.update(params)
    return r


def fake_results(folder):
    for kind in ("clustered", "gaussian"):
        for n in (1000, 10000):
            pq = [row("flat", n, kind, latency=2.0)]
            for nlist in (4, 8):
                for m in (8, 16):
                    for nprobe in (1, 2):
                        for rerank in (0, 100):
                            pq.append(row("ivfpq", n, kind, recall=0.25 * nprobe + 0.5 * (rerank > 0), speedup=4.0 / nprobe,
                                          nlist=nlist, M=m, nprobe=nprobe, rerank=rerank))
            ivf = [row("flat", n, kind)] + [row("ivf", n, kind, recall=0.9, speedup=2.0, nlist=4, nprobe=1)]
            hnsw = [row("flat", n, kind)] + [row("hnsw", n, kind, recall=0.9, speedup=1.5, M=16, ef_construction=100, ef_search=10)]
            for name, rows in (("ivfpq", pq), ("ivf", ivf), ("hnsw", hnsw)):
                (folder / f"{name}_{kind}_{n}.json").write_text(json.dumps({"environment": {}, "config": {}, "rows": rows}))


def test_best_respects_recall_floor_algorithm_and_filters():
    rows = [row("ivfpq", recall=0.5, speedup=9.0, rerank=0), row("ivfpq", recall=0.95, speedup=3.0, rerank=0),
            row("ivfpq", recall=1.0, speedup=1.5, rerank=100), row("ivf", recall=1.0, speedup=50.0), row("flat", speedup=1.0)]
    assert best(rows, "ivfpq", 0.9)["speedup"] == 3.0              # the 9x row is below the floor; the ivf row is another algorithm
    assert best(rows, "ivfpq", 0.99)["speedup"] == 1.5
    assert best(rows, "ivfpq", 0.9, rerank=100)["speedup"] == 1.5   # filter on a parameter
    assert best(rows, "ivfpq", 1.1) is None
    assert best(rows, "ivf", 0.9)["speedup"] == 50.0


def test_load_rows_reads_only_the_requested_prefix(tmp_path):
    fake_results(tmp_path)
    assert len(load_rows(tmp_path, "ivfpq")) == 4 * (1 + 16)
    assert {r["algo"] for r in load_rows(tmp_path, "ivf")} == {"flat", "ivf"}      # ivfpq_*.json is not an ivf_ file


def test_make_all_writes_plots_and_a_summary_with_the_right_numbers(tmp_path):
    fake_results(tmp_path)
    made = make_all(tmp_path, tmp_path / "plots")
    pngs = [p for p in made if p.suffix == ".png"]
    assert len(pngs) == 2 + 2 and all(p.stat().st_size > 1000 for p in pngs)   # a latency plot per kind, memory plot per N
    text = (tmp_path / "summary_ivfpq.md").read_text()
    assert "## clustered data" in text and "## gaussian data" in text
    # floor 0.9: no-rerank rows reach at most 0.5, so "none"; re-ranked rows reach 1.0 only at nprobe 2, where speedup is 4/2 = 2.0
    line = [l for l in text.splitlines() if l.startswith("| 1,000 |") and "| 0.90 |" in l][0]
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells[4] == "none"
    assert cells[8] == "2.00x" and cells[9] == "1.000"
    assert cells[-4] == "2.00x" and cells[-2] == "1.50x"       # the IVF-Flat and HNSW columns
    assert len(cells) == 16                                      # every row has the same number of columns


def test_make_all_without_results_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_all(tmp_path, tmp_path / "plots")
