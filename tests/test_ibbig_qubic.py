"""IBBiG and QUBIC against the published algorithms and on planted blocks."""

import numpy as np
import pytest

import biclustkit as bk

KW = dict(block_size=[(20, 20), (10, 10)], overlap=False)


def test_ibbig_recovers_noisy_modules():
    rec = []
    for s in range(10):
        X, t = bk.datasets.make_planted_blocks((100, 50), 3, kind="binary", noise=0.1, background=0.1,
                                               random_state=s, **KW)
        rec.append(bk.metrics.recovery(bk.IBBiG(3, random_state=s).fit(X).blocks_, t))
    assert np.mean(rec) >= 0.95


def test_qubic_recovers_noisy_blocks():
    rec = []
    for s in range(10):
        X, t = bk.datasets.make_planted_blocks((100, 50), 3, kind="constant", signal=3.0, noise=1.0,
                                               random_state=s, **KW)
        rec.append(bk.metrics.recovery(bk.QUBIC(3, q=0.2, consistency=0.85).fit(X).blocks_, t))
    assert np.mean(rec) >= 0.85


def test_ibbig_score_by_hand():
    # rows with 4/4, 3/4 and 2/4 ones; the last one does not exceed the threshold of 0.5
    W = np.array([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0.0]])
    score, rows = bk.IBBiG(alpha=0.3, min_rows=1)._scores(np.ones((1, 4), dtype=bool), W)
    H = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    assert rows[:, 0].tolist() == [True, True, False]
    assert score[0] == pytest.approx(4 + 3 * (1 - H) ** 0.3)


def test_ibbig_removes_only_the_used_signal():
    # two perfect modules that share rows: the second is found after the first
    X = np.zeros((30, 12))
    X[:15, :6] = 1
    X[10:25, 6:] = 1
    bs = bk.IBBiG(2, random_state=0).fit(X).blocks_
    found = {(tuple(np.flatnonzero(b.masks[0])), tuple(np.flatnonzero(b.masks[1]))) for b in bs}
    assert (tuple(range(15)), tuple(range(6))) in found
    assert (tuple(range(10, 25)), tuple(range(6, 12))) in found


def test_qubic_cutoffs_are_symmetric_about_the_median():
    # a block of high values stretches the upper side only; ordinary low values stay 0
    x = np.r_[np.linspace(-1, 1, 16), np.full(4, 10.0)][None, :]
    D = bk.QUBIC.qualitative(x, 0.2)[0]
    lo, med = np.quantile(x, [0.2, 0.5])
    assert (D[-4:] == 1).all()
    np.testing.assert_array_equal(D == 1, x[0] >= 2 * med - lo - 1e-9)
    np.testing.assert_array_equal(D == -1, x[0] <= lo + 1e-9)
    assert (bk.QUBIC.qualitative(-x, 0.2)[0] == -D).all()


def test_qubic_reverse_rows_and_order_by_size():
    r = np.random.default_rng(0)
    X = 0.3 * r.normal(size=(60, 30))
    X[:12, :8] += 5
    X[12:18, :8] -= 5  # the same columns with the opposite sign
    X[30:38, 15:21] += 5
    b = bk.QUBIC(2, q=0.3, include_reverse=True).fit(X).blocks_
    assert np.flatnonzero(b[0].masks[0]).tolist() == list(range(18))
    signs = b[0].info["row_signs"]
    assert abs(signs[:12].sum()) == 12 and (signs[12:] == -signs[0]).all()
    assert b[0].size >= b[1].size
    plain = bk.QUBIC(3, q=0.3).fit(X).blocks_
    assert all(set(np.flatnonzero(p.masks[0])) != set(range(18)) for p in plain)
