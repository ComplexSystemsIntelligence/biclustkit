import numpy as np
import pytest

import biclustkit as bk
from biclustkit.core import Block, BlockSet


def test_threshold_per_column_and_global():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    B = bk.Threshold("median", axis=0).fit_transform(X)
    assert B.tolist() == [[0, 0], [1, 1], [1, 1]]
    G = bk.Threshold("absolute", value=2.5).fit_transform(X)
    assert G[:, 1].all() and G[:, 0].tolist() == [0, 0, 1]


def test_tristate_and_split():
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    T = bk.TriState(0.25, 0.75).fit_transform(X)
    assert T.ravel().tolist() == [-1, -1, 0, 1, 1]
    up, down = bk.TriState.split(T)
    assert up.sum() == 2 and down.sum() == 2


def test_threshold_stack_adds_dimension():
    X = np.random.default_rng(0).random((10, 6))
    S = bk.ThresholdStack((0.5, 0.7, 0.9)).fit_transform(X)
    assert S.shape == (10, 6, 3)
    assert np.all(S[..., 0] >= S[..., 2])


def test_threshold_sensitivity_runs():
    X, truth = bk.datasets.make_planted_blocks((60, 30), 2, kind="constant", noise=0.2, overlap=False,
                                               random_state=1)
    df = bk.threshold_sensitivity(X, bk.Bimax(4, 3, max_biclusters=50), (0.7, 0.8), reference=truth)
    assert list(df.columns) >= ["quantile", "density", "n_blocks", "coverage"]
    assert len(df.attrs["blocks"]) == 2


def test_external_measures_perfect_and_empty():
    _, t = bk.datasets.make_planted_blocks((40, 20), 3, random_state=0)
    rep = bk.metrics.external_report(t, t)
    for k in ("recovery", "relevance", "consensus", "ce", "rnia", "cell_f1"):
        assert rep[k] == pytest.approx(1.0)
    empty = BlockSet([], t.data_shape)
    assert bk.metrics.recovery(empty, t) == 0.0


def test_external_measures_partial():
    shape = (10, 10)
    ref = BlockSet([Block.from_indices(shape, [range(0, 4), range(0, 4)])], shape)
    half = BlockSet([Block.from_indices(shape, [range(0, 2), range(0, 4)])], shape)
    assert bk.metrics.recovery(half, ref) == pytest.approx(0.5)
    assert bk.metrics.rnia(half, ref) == pytest.approx(0.5)
    assert bk.metrics.clustering_error(half, ref) == pytest.approx(0.5)


def test_internal_measures():
    a, b = np.arange(5.0), np.arange(4.0)
    X = a[:, None] + b[None, :]  # perfect additive pattern
    blk = Block.from_indices(X.shape, [range(5), range(4)])
    assert bk.metrics.msr(blk, X) == pytest.approx(0.0, abs=1e-12)
    Xm = np.outer(a + 1, b + 1)
    assert bk.metrics.scaling_msr(blk, Xm) == pytest.approx(0.0, abs=1e-12)
    assert bk.metrics.order_score(blk, X) == 1.0
    T = np.ones((3, 3, 3)) + np.arange(3)[:, None, None]
    assert bk.metrics.msr(Block.from_indices(T.shape, [range(3)] * 3), T) == pytest.approx(0.0)


def test_select_functions():
    X, truth = bk.datasets.make_toy()
    allc = bk.ClosedBiclusters(1, 1).fit(X).blocks_
    rc = bk.select.remove_contained(allc)
    assert all(not any(k.contains(b) and k != b for k in rc) for b in rc)
    tiles = bk.select.greedy_tiling(allc, k=2)
    assert {b.shape for b in tiles} == {(4, 3)}
    mdl = bk.select.mdl_tiling(allc, X)
    assert len(mdl) >= 2 and np.isfinite(mdl.description_length)
    merged = bk.select.merge_similar(truth, threshold=0.05)  # Jaccard(A, B) = 2/22
    assert len(merged) == 1
