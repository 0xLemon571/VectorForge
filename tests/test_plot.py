import json

import pytest

from bench.plot import best_speedup, load_rows, make_all


def row(kind, n, algo, nlist=None, nprobe=None, recall=1.0, speedup=1.0, latency=1.0):
    r = {"dataset": kind, "n": n, "algo": algo, "recall": recall, "speedup": speedup,
         "latency_ms_mean": latency, "build_s": 0.5, "index_mb": 0.1}
    if algo == "ivf":
        r.update(nlist=nlist, nprobe=nprobe)
    return r


def fake_results(folder):
    for kind in ("clustered", "gaussian"):
        for n in (100, 1000):
            rows = [row(kind, n, "flat", latency=2.0)]
            for nl in (4, 8):
                for npr in (1, 2):
                    rows.append(row(kind, n, "ivf", nl, npr, recall=0.4 * npr, speedup=3.0 / npr, latency=0.5 * npr))
            (folder / f"ivf_{kind}_{n}.json").write_text(json.dumps({"environment": {}, "config": {}, "rows": rows}))


def test_best_speedup_respects_recall_floor():
    rows = [row("c", 1, "ivf", 4, 1, recall=0.5, speedup=9.0), row("c", 1, "ivf", 4, 2, recall=0.95, speedup=3.0),
            row("c", 1, "ivf", 4, 4, recall=1.0, speedup=1.5), row("c", 1, "flat", speedup=1.0)]
    assert best_speedup(rows, 0.9)["speedup"] == 3.0   # the 9x row is below the floor
    assert best_speedup(rows, 0.99)["speedup"] == 1.5
    assert best_speedup(rows[:1], 0.9) is None          # nothing qualifies
    assert best_speedup([rows[3]], 0.0) is None         # flat is never an "IVF" candidate


def test_make_all_writes_plots_and_summary(tmp_path):
    fake_results(tmp_path)
    assert len(load_rows(tmp_path)) == 4 * 5
    made = make_all(tmp_path, tmp_path / "plots")
    pngs = [p for p in made if p.suffix == ".png"]
    assert len(pngs) == 6 and all(p.stat().st_size > 1000 for p in pngs)
    summary = (tmp_path / "summary.md").read_text()
    assert "## clustered data" in summary and "## gaussian data" in summary
    assert "| 1,000 |" in summary


def test_make_all_without_results_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_all(tmp_path, tmp_path / "plots")
