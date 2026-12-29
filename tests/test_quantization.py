"""Product quantizer: training, encode/decode, and asymmetric distances (Day 11)."""

import numpy as np
import pytest

from vectorforge.metrics import METRICS
from vectorforge.quantization import ProductQuantizer


def _data(n=1500, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, (12, dim))
    return (centres[rng.integers(12, size=n)] + rng.normal(0, 1, (n, dim))).astype(np.float32)


@pytest.fixture(scope="module")
def trained():
    x = _data()
    return x, ProductQuantizer(32, M=8, nbits=5, seed=1).train(x)  # 32 centroids per subspace


# ----- construction and validation ------------------------------------------------------------
def test_sizes_and_validation():
    pq = ProductQuantizer(128, M=16, nbits=8)
    assert (pq.dsub, pq.ksub) == (8, 256)
    assert pq.compression_ratio() == 32.0       # 512 bytes -> 16 bytes
    assert pq.code_bytes(1000) == 16_000
    assert pq.codebook_bytes() == 256 * 128 * 4  # ksub * D * 4, whatever M is
    with pytest.raises(ValueError, match="divide"):
        ProductQuantizer(30, M=8)
    with pytest.raises(ValueError, match="nbits"):
        ProductQuantizer(32, M=4, nbits=9)
    with pytest.raises(ValueError, match="nbits"):
        ProductQuantizer(32, M=4, nbits=0)
    with pytest.raises(ValueError, match="Unknown metric"):
        ProductQuantizer(32, M=4, metric="manhattan")


def test_untrained_and_bad_shapes(trained):
    x, pq = trained
    fresh = ProductQuantizer(32, M=8, nbits=5)
    for call in (lambda: fresh.encode(x), lambda: fresh.decode(np.zeros((1, 8), np.uint8)),
                 lambda: fresh.distance_table(x[:1])):
        with pytest.raises(RuntimeError, match="not trained"):
            call()
    with pytest.raises(ValueError, match="at least 32"):
        ProductQuantizer(32, M=8, nbits=5).train(x[:31])
    with pytest.raises(ValueError, match="shape"):
        pq.encode(np.zeros((3, 31), np.float32))
    with pytest.raises(ValueError, match="codes"):
        pq.decode(np.zeros((3, 7), np.uint8))
    with pytest.raises(ValueError, match="codebooks"):
        pq.set_codebooks(np.zeros((8, 16, 4), np.float32))


# ----- training and encoding -------------------------------------------------------------------
def test_codebook_shape_and_determinism(trained):
    x, pq = trained
    assert pq.codebooks.shape == (8, 32, 4) and pq.codebooks.dtype == np.float32
    again = ProductQuantizer(32, M=8, nbits=5, seed=1).train(x)
    assert np.array_equal(pq.codebooks, again.codebooks)
    other = ProductQuantizer(32, M=8, nbits=5, seed=2).train(x)
    assert not np.array_equal(pq.codebooks, other.codebooks)


def test_each_subspace_is_trained_on_its_own_columns():
    # Subspace 0 has structure, subspace 1 is constant: the second codebook must be all that constant.
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(0, 5, (400, 2)), np.full((400, 2), 7.0)], axis=1).astype(np.float32)
    pq = ProductQuantizer(4, M=2, nbits=3).train(x)
    assert np.allclose(pq.codebooks[1], 7.0)
    assert pq.codebooks[0].std() > 1.0


def test_encode_is_the_nearest_centroid_per_subspace(trained):
    x, pq = trained
    codes = pq.encode(x[:200])
    assert codes.shape == (200, 8) and codes.dtype == np.uint8
    for m in range(8):
        sub = x[:200, m * 4 : (m + 1) * 4]
        naive = ((sub[:, None, :] - pq.codebooks[m][None]) ** 2).sum(-1).argmin(1)
        assert np.array_equal(codes[:, m], naive)


def test_encode_blocks_do_not_change_codes(trained):
    x, pq = trained
    assert np.array_equal(pq.encode(x[:300], block=64), pq.encode(x[:300]))


def test_decode_gathers_the_chosen_centroids(trained):
    x, pq = trained
    codes = pq.encode(x[:50])
    rec = pq.decode(codes)
    assert rec.shape == (50, 32) and rec.dtype == np.float32
    for m in range(8):
        assert np.array_equal(rec[:, m * 4 : (m + 1) * 4], pq.codebooks[m][codes[:, m]])


def test_reconstruction_beats_the_mean_and_improves_with_more_codes():
    x = _data(2000)
    mean_err = ((x - x.mean(0)) ** 2).sum(1).mean()
    errs = []
    for M, nbits in [(2, 4), (8, 4), (8, 7)]:
        pq = ProductQuantizer(32, M=M, nbits=nbits).train(x)
        errs.append(((x - pq.decode(pq.encode(x))) ** 2).sum(1).mean())
    assert errs[0] < mean_err
    assert errs[0] > errs[1] > errs[2]  # more subspaces, then more centroids, each lower the error


def test_exact_when_every_vector_has_its_own_centroid():
    # 16 distinct vectors and 16 centroids per subspace: each vector can be stored exactly.
    x = np.random.default_rng(5).normal(size=(16, 8)).astype(np.float32)
    pq = ProductQuantizer(8, M=2, nbits=4).train(x)
    assert np.allclose(pq.decode(pq.encode(x)), x, atol=1e-5)


def test_training_subsample_is_used_but_all_vectors_are_encoded():
    x = _data(3000)
    pq = ProductQuantizer(32, M=4, nbits=4, max_train_points=500).train(x)
    assert pq.encode(x).shape == (3000, 4)


# ----- asymmetric distances --------------------------------------------------------------------
@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_adc_equals_the_exact_distance_to_the_reconstruction(metric):
    x = _data(1200)
    pq = ProductQuantizer(32, M=8, nbits=5, metric=metric).train(x)
    codes = pq.encode(x)
    queries = _data(20, seed=9)
    adc = pq.distances(queries, codes)
    exact_to_reconstruction = METRICS[metric](queries, pq.decode(codes))
    assert adc.shape == (20, 1200)
    assert np.allclose(adc, exact_to_reconstruction, rtol=1e-3, atol=1e-3)


def test_table_shape_and_sum_over_subspaces(trained):
    x, pq = trained
    table = pq.distance_table(x[:3])
    assert table.shape == (3, 8, 32)
    code = pq.encode(x[:1])
    manual = sum(table[1, m, code[0, m]] for m in range(8))
    assert np.isclose(np.sqrt(manual), pq.distances(x[1], code)[0, 0], rtol=1e-4)


def test_single_query_vector_is_accepted(trained):
    x, pq = trained
    codes = pq.encode(x[:40])
    assert pq.distances(x[0], codes).shape == (1, 40)


def test_cosine_ignores_the_length_of_the_data_and_query():
    x = _data(1000)
    pq = ProductQuantizer(32, M=8, nbits=5, metric="cosine").train(x)
    scale = np.random.default_rng(2).uniform(0.2, 5.0, (1000, 1)).astype(np.float32)
    assert np.array_equal(pq.encode(x), pq.encode(x * scale))
    q = _data(4, seed=7)
    codes = pq.encode(x)
    assert np.allclose(pq.distances(q, codes), pq.distances(q * 3.0, codes), atol=1e-4)


def test_adc_ranking_finds_most_true_neighbours():
    # Top-10 by ADC overlaps strongly with the exact top-10; ranking by a random guess would give ~0.7%.
    x = _data(1500)
    pq = ProductQuantizer(32, M=16, nbits=6).train(x)
    codes = pq.encode(x)
    queries = x[:30] + np.random.default_rng(4).normal(0, 0.3, (30, 32)).astype(np.float32)
    exact = METRICS["euclidean"](queries, x).argsort(1)[:, :10]
    approx = pq.distances(queries, codes).argsort(1)[:, :10]
    recall = np.mean([len(set(e) & set(a)) / 10 for e, a in zip(exact, approx)])
    assert recall > 0.6


def test_more_subspaces_give_higher_recall():
    x = _data(1500)
    queries = x[:30] + np.random.default_rng(4).normal(0, 0.3, (30, 32)).astype(np.float32)
    exact = METRICS["euclidean"](queries, x).argsort(1)[:, :10]
    recalls = []
    for M in (1, 16):
        pq = ProductQuantizer(32, M=M, nbits=6).train(x)
        approx = pq.distances(queries, pq.encode(x)).argsort(1)[:, :10]
        recalls.append(np.mean([len(set(e) & set(a)) / 10 for e, a in zip(exact, approx)]))
    assert recalls[1] > recalls[0] + 0.1


def test_assign_is_what_encode_uses(monkeypatch, trained):
    # The encoder must go through the shared nearest-centroid routine, once per subspace.
    x, pq = trained
    calls = []
    import vectorforge.quantization as q
    real = q.assign
    monkeypatch.setattr(q, "assign", lambda p, c, *a, **k: (calls.append(1), real(p, c, *a, **k))[1])
    pq.encode(x[:10])
    assert len(calls) == 8


def test_training_sees_only_the_capped_sample(monkeypatch):
    import vectorforge.quantization as q
    sizes = []
    real = q.kmeans
    monkeypatch.setattr(q, "kmeans", lambda p, k, **kw: (sizes.append(len(p)), real(p, k, **kw))[1])
    ProductQuantizer(32, M=4, nbits=4, max_train_points=500).train(_data(3000))
    assert sizes == [500] * 4


def test_identical_subspaces_still_get_different_starting_points():
    # Both halves hold the same columns; different per-subspace seeds make the k-means runs independent.
    rng = np.random.default_rng(8)
    half = rng.normal(size=(600, 4)).astype(np.float32)
    pq = ProductQuantizer(8, M=2, nbits=4).train(np.hstack([half, half]))
    assert not np.array_equal(pq.codebooks[0], pq.codebooks[1])
