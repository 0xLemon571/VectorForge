import json

import pytest

from bench.compare import best_at, brute_force, frontier, load_all, make_all, plot_cost, setting, write_summary, ALGOS


def row(algo, n=1000, kind="clustered", recall=1.0, speedup=1.0, latency=1.0, **params):
    r = {"dataset": kind, "n": n, "algo": algo, "recall": recall, "speedup": speedup, "latency_ms_mean": latency,
         "build_s": 0.5, "index_mb": 0.25, "vectors_mb": 4.0}
    r.update(params)
    return r


def write(folder, name, rows):
    (folder / name).write_text(json.dumps({"environment": {}, "config": {}, "rows": rows}))


def fake_results(folder, kinds=("clustered", "gaussian"), sizes=(1000, 10000)):
    for kind in kinds:
        for n in sizes:
            flat = row("flat", n, kind, latency=2.0)
            write(folder, f"ivf_{kind}_{n}.json", [flat, row("ivf", n, kind, recall=0.9, speedup=2.0, latency=1.0, nlist=4, nprobe=1),
                                                    row("ivf", n, kind, recall=0.99, speedup=1.0, latency=2.0, nlist=4, nprobe=4)])
            write(folder, f"ivfpq_{kind}_{n}.json", [flat, row("ivfpq", n, kind, recall=0.97, speedup=1.6, latency=1.25,
                                                               nlist=4, M=8, nprobe=2, rerank=100)])
            write(folder, f"hnsw_{kind}_{n}.json", [flat, row("hnsw", n, kind, recall=0.96, speedup=1.2, latency=1.6,
                                                              M=16, ef_construction=100, ef_search=20)])


def test_frontier_keeps_only_points_nothing_else_beats():
    pts = [(5.0, 0.5), (1.0, 0.2), (2.0, 0.1), (3.0, 0.6), (4.0, 0.55), (1.0, 0.3)]
    # sorted by latency: (1, .3) beats (1, .2) at equal latency; (2, .1) is beaten by (1, .3); (3, .6) rises;
    # (4, .55) and (5, .5) are slower and worse than (3, .6)
    assert frontier(pts) == [(1.0, 0.3), (3.0, 0.6)]
    assert frontier([]) == []
    assert frontier([(1.0, 0.5), (2.0, 0.5)]) == [(1.0, 0.5)]        # same recall but slower: dropped


def test_best_at_respects_floor_algorithm_dataset_and_size():
    rows = [row("ivf", recall=0.5, speedup=9.0), row("ivf", recall=0.95, speedup=3.0), row("ivf", recall=1.0, speedup=1.5),
            row("ivf", n=5000, recall=1.0, speedup=77.0), row("ivf", kind="gaussian", recall=1.0, speedup=88.0),
            row("hnsw", recall=1.0, speedup=50.0)]
    assert best_at(rows, "ivf", 0.9, "clustered", 1000)["speedup"] == 3.0
    assert best_at(rows, "ivf", 0.99, "clustered", 1000)["speedup"] == 1.5
    assert best_at(rows, "ivf", 1.1, "clustered", 1000) is None
    assert best_at(rows, "hnsw", 0.9, "clustered", 1000)["speedup"] == 50.0
    assert best_at(rows, "ivf", 0.9, "clustered", 5000)["speedup"] == 77.0


def test_brute_force_row_is_found_per_dataset_and_size():
    rows = [row("flat", latency=1.0), row("flat", n=9, latency=2.0), row("flat", kind="gaussian", latency=3.0)]
    assert brute_force(rows, "clustered", 9)["latency_ms_mean"] == 2.0
    assert brute_force(rows, "gaussian", 1000)["latency_ms_mean"] == 3.0
    assert brute_force(rows, "overlapping", 1000) is None


def test_setting_lists_only_the_parameters_the_row_has():
    r = row("ivf", nlist=4, nprobe=2)
    assert setting(r, ("nlist", "M", "nprobe")) == "nlist=4, nprobe=2"


def test_load_all_reads_each_family_and_tolerates_a_missing_one(tmp_path):
    fake_results(tmp_path, kinds=("clustered",), sizes=(1000,))
    (tmp_path / "hnsw_clustered_1000.json").unlink()
    data = load_all(tmp_path)
    assert {r["algo"] for r in data["ivf"]} == {"flat", "ivf"}
    assert {r["algo"] for r in data["ivfpq"]} == {"flat", "ivfpq"}
    assert data["hnsw"] == []


def test_make_all_writes_plots_and_a_summary_with_the_right_numbers(tmp_path):
    fake_results(tmp_path)
    out = tmp_path / "plots"
    made = make_all(tmp_path, out)
    names = {p.name for p in made}
    assert {"compare_recall_vs_latency_1000.png", "compare_recall_vs_latency_10000.png", "compare_speedup_vs_n.png",
            "compare_cost_clustered.png", "compare_cost_gaussian.png", "summary_compare.md"} <= names
    assert "compare_cost_overlapping.png" not in names                 # no overlapping data in these results
    for p in made:
        assert p.stat().st_size > 0
    text = (tmp_path / "summary_compare.md").read_text()
    assert "## clustered data" in text and "## gaussian data" in text and "## overlapping data" not in text
    # floor 0.90, N=1000: IVF 2.00x (recall 0.9), IVF-PQ 1.60x, HNSW 1.20x; brute force 2.000 ms
    line = next(l for l in text.splitlines() if l.startswith("| 1,000 | 2.000 | 0.90 |"))
    assert "2.00x | 0.50 | 0.25 | nlist=4, nprobe=1" in line          # speedup | build s (0.5) | index MB (0.25) | setting
    assert "1.60x" in line and "nlist=4, M=8, nprobe=2, rerank=100" in line
    assert "1.20x" in line and "M=16, ef_construction=100, ef_search=20" in line
    # floor 0.99: only the nprobe=4 IVF row qualifies (1.00x); IVF-PQ (0.97) and HNSW (0.96) have none
    line = next(l for l in text.splitlines() if l.startswith("| 1,000 | 2.000 | 0.99 |"))
    assert "1.00x" in line and "nlist=4, nprobe=4" in line and line.count("none") == 2


def test_summary_says_none_when_no_setting_reaches_the_floor(tmp_path):
    fake_results(tmp_path, kinds=("clustered",), sizes=(1000,))
    write_summary(load_all(tmp_path), tmp_path / "s.md")
    line = next(l for l in (tmp_path / "s.md").read_text().splitlines() if l.startswith("| 1,000 | 2.000 | 0.99 |"))
    assert line.count("none") == 2 and "x |" in line


def test_a_missing_family_is_left_out_of_plots_not_an_error(tmp_path):
    fake_results(tmp_path, kinds=("clustered",), sizes=(1000,))
    (tmp_path / "ivfpq_clustered_1000.json").unlink()
    (tmp_path / "hnsw_clustered_1000.json").unlink()
    made = make_all(tmp_path, tmp_path / "plots")
    assert (tmp_path / "plots" / "compare_speedup_vs_n.png").exists() and len(made) >= 4


def test_cost_plot_reports_indexes_that_missed_the_floor(tmp_path):
    fake_results(tmp_path, kinds=("clustered",), sizes=(1000,))
    data = load_all(tmp_path)
    plot_cost(data, "clustered", 1000, tmp_path / "c.png", floor=0.99)        # IVF-PQ (0.97) and HNSW (0.96) miss it
    assert (tmp_path / "c.png").stat().st_size > 0


def test_make_all_without_results_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_all(tmp_path, tmp_path / "plots")


def test_algos_table_is_consistent_with_the_result_families():
    assert [a[0] for a in ALGOS] == ["ivf", "ivfpq", "hnsw"]
