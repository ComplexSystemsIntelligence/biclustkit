"""Two-way estimators: exactness of the enumerators and recovery of planted blocks."""
import numpy as np
import pytest

import biclustkit as bk
from biclustkit.metrics import recovery, relevance


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_enumerators_agree(seed):
    R = (np.random.default_rng(seed).random((22, 14)) < 0.35).astype(int)
    a = set(bk.Bimax(2, 2).fit(R).blocks_)
    b = set(bk.ClosedBiclusters(2, 2).fit(R).blocks_)
    c = set(bk.BitTable(2, 2).fit(R).blocks_)
    d = set(bk.ClosedNSets((2, 2)).fit(R).blocks_)
    assert a == b == c == d


def test_bimax_blocks_are_maximal_all_ones():
    R = (np.random.default_rng(5).random((20, 12)) < 0.4).astype(int)
    for blk in bk.Bimax(2, 2).fit(R).blocks_:
        assert blk.submatrix(R).all()
        for d in range(2):
            for e in np.flatnonzero(~blk.masks[d]):
                m = [x.copy() for x in blk.masks]
                m[d][e] = True
                assert not R[np.ix_(*[np.flatnonzero(x) for x in m])].all()


def test_bibit_subset_of_concepts():
    R = (np.random.default_rng(3).random((15, 10)) < 0.4).astype(int)
    concepts = set(bk.ClosedBiclusters(2, 2).fit(R).blocks_)
    assert set(bk.BiBit(2, 2).fit(R).blocks_) <= concepts


def test_toy_example():
    X, truth = bk.datasets.make_toy()
    bs = bk.Bimax(3, 3).fit(X).blocks_
    assert set(bs) == set(truth)


def test_fcpminer_opposite_signs():
    Z = np.zeros((10, 6))
    Z[:5, :3] = 1
    Z[:5, 3] = -1
    b = bk.FCPMiner(3, 2).fit(Z).blocks_[0]
    assert b.shape == (5, 4)
    assert sorted(b.info["signs"].tolist()) == [-1, 1, 1, 1]


def test_ibbig_finds_modules():
    X, t = bk.datasets.make_planted_blocks((100, 40), 3, kind="binary", noise=0.05, background=0.05,
                                           overlap=False, random_state=2)
    bs = bk.IBBiG(3, random_state=0, n_generations=30).fit(X).blocks_
    assert relevance(bs, t) > 0.5


@pytest.fixture(scope="module")
def constant_data():
    return bk.datasets.make_planted_blocks((150, 60), 3, kind="constant", noise=0.3, signal=3,
                                           overlap=False, random_state=3)


@pytest.mark.parametrize("est,minrec", [
    (bk.ISA(random_state=0), 0.9),
    (bk.Plaid(3, random_state=0), 0.9),
    (bk.LAS(3, random_state=0), 0.6),
    (bk.FABIA(3, random_state=0), 0.9),
    (bk.SpectralBiclustering((4, 4), random_state=0), 0.9),
])
def test_numeric_recovery(constant_data, est, minrec):
    X, t = constant_data
    if isinstance(est, bk.SpectralBiclustering):
        X = X - X.min()
    assert recovery(est.fit(X).blocks_, t) >= minrec


def test_ssvd_recovers_disjoint_blocks(constant_data):
    X, t = constant_data
    plain = bk.SSVD(3, random_state=0).fit(X).blocks_
    stab = bk.SSVD(3, stability=True, n_subsamples=10, random_state=0).fit(X).blocks_
    assert relevance(plain, t) >= 0.9
    assert relevance(stab, t) >= 0.7


def test_qubic_with_matching_q():
    X, t = bk.datasets.make_planted_blocks((150, 60), 3, kind="constant", noise=0.3, signal=3,
                                           overlap=False, block_size=[(20, 30), (9, 10)], random_state=3)
    assert recovery(bk.QUBIC(3, q=0.15).fit(X).blocks_, t) > 0.6


def test_unibic_order_preserving():
    X, t = bk.datasets.make_planted_blocks((100, 40), 3, kind="order", noise=0.1, signal=3,
                                           overlap=False, random_state=5)
    assert recovery(bk.UniBic(3, random_state=0).fit(X).blocks_, t) > 0.5


def test_cheng_church_removes_noise_rows():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 2, 30), rng.normal(0, 2, 20)
    X = a[:, None] + b[None, :] + 0.05 * rng.standard_normal((30, 20))
    X[:6] += rng.normal(0, 3, (6, 20))
    X[:, :4] += rng.normal(0, 3, (30, 4))
    blk = bk.ChengChurch(1, delta=0.01).fit(X).blocks_[0]
    assert blk.masks[0][:6].sum() == 0 and blk.masks[1][:4].sum() == 0


def test_xmotifs_runs():
    X, t = bk.datasets.make_planted_blocks((100, 40), 3, kind="constant", noise=0.2, signal=3,
                                           overlap=False, random_state=3)
    D = bk.Discretizer(3).fit_transform(X)
    bs = bk.XMotifs(3, random_state=0).fit(D).blocks_
    assert len(bs) >= 1
    for b in bs:  # every motif row keeps one state over the motif columns
        S = b.submatrix(D)
        assert np.all(S == S[:, :1])


@pytest.mark.parametrize("family", ["bernoulli", "poisson", "gaussian"])
def test_latent_block_model(family):
    from sklearn.metrics import adjusted_rand_score as ari

    rng = np.random.default_rng(0)
    n, m = 150, 60
    zr, zc = rng.integers(0, 3, n), rng.integers(0, 3, m)
    A = np.array([[0.1, 0.8, 0.3], [0.7, 0.2, 0.5], [0.4, 0.5, 0.9]])
    P = A[zr][:, zc]
    if family == "bernoulli":
        X = (rng.random((n, m)) < P).astype(float)
    elif family == "poisson":
        X = rng.poisson(P * 5).astype(float)
    else:
        X = P * 3 + 0.4 * rng.standard_normal((n, m))
    lbm = bk.LatentBlockModel(3, 3, family, random_state=0).fit(X)
    assert ari(zr, lbm.row_labels_) > 0.9 and ari(zc, lbm.column_labels_) > 0.9


def test_lbm_icl_selects_clusters():
    rng = np.random.default_rng(1)
    zr, zc = rng.integers(0, 2, 120), rng.integers(0, 3, 50)
    A = np.array([[0.1, 0.8, 0.4], [0.7, 0.2, 0.9]])
    X = (rng.random((120, 50)) < A[zr][:, zc]).astype(float)
    lbm = bk.LatentBlockModel([1, 2, 3], [2, 3, 4], random_state=0).fit(X)
    assert lbm.params_.shape == (2, 3)


def test_sparse_biclustering_zeroes_background(constant_data):
    X, t = constant_data
    sb = bk.SparseBiclustering(4, 4, lam=300, center="median", random_state=0).fit(X)
    assert recovery(sb.blocks_, t) > 0.9


def test_boolean_mf_exact_cover():
    X, t = bk.datasets.make_planted_blocks((80, 40), 3, kind="binary", background=0.0, random_state=1)
    bmf = bk.BooleanMF().fit(X)
    assert bmf.reconstruction_error_ == 0
    assert recovery(bmf.blocks_, t) == pytest.approx(1.0)


def test_native_coclust():
    from sklearn.metrics import adjusted_rand_score as ari
    rng = np.random.default_rng(0)
    zr, zc = rng.integers(0, 3, 90), rng.integers(0, 3, 50)
    X = rng.poisson(np.where(zr[:, None] == zc[None, :], 3.0, 0.3)).astype(float)
    m = bk.CoclustMod(3, random_state=0).fit(X)
    assert ari(zr, m.row_labels_) > 0.95 and ari(zc, m.column_labels_) > 0.95
    i = bk.CoclustInfo(3, 3, random_state=0).fit(X)
    assert ari(zr, i.row_labels_) > 0.95 and i.information_loss_ >= 0
