import numpy as np

from vectorforge.cli import main


def test_build_info_search_roundtrip(tmp_path, capsys):
    x = np.random.default_rng(0).normal(size=(200, 8)).astype(np.float32)
    np.save(tmp_path / "d.npy", x)
    idx = str(tmp_path / "i.npz")
    assert main(["build", "--vectors", str(tmp_path / "d.npy"), "--index", "ivf",
                 "--nlist", "8", "--out", idx]) == 0
    assert main(["info", "--index", idx]) == 0
    assert "vectors=200 dim=8" in capsys.readouterr().out
    assert main(["search", "--index", idx, "--id", "17", "-k", "3", "--nprobe", "8"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert "id=17" in first  # a stored vector's nearest neighbour is itself


def test_errors_return_nonzero(tmp_path, capsys):
    assert main(["info", "--index", str(tmp_path / "missing.npz")]) == 1
    np.save(tmp_path / "bad.npy", np.zeros(5))
    assert main(["build", "--vectors", str(tmp_path / "bad.npy"), "--out", str(tmp_path / "o")]) == 1
    assert "error:" in capsys.readouterr().err
