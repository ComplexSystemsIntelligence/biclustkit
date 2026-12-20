"""scikit-learn compatibility of the two-way estimators and the cocross bridge."""
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.utils.estimator_checks import check_estimator

import biclustkit as bk

TWO_WAY = [bk.ClosedBiclusters(), bk.Bimax(), bk.BiBit(), bk.BitTable(), bk.ChengChurch(random_state=0),
           bk.ISA(random_state=0), bk.Plaid(random_state=0), bk.LAS(random_state=0),
           bk.UniBic(random_state=0), bk.QUBIC(), bk.SpectralCoclustering(random_state=0),
           bk.SpectralBiclustering(random_state=0), bk.CoclustMod(random_state=0),
           bk.CoclustInfo(random_state=0), bk.LatentBlockModel(random_state=0, n_init=2),
           bk.SparseBiclustering(random_state=0), bk.BooleanMF(), bk.FABIA(random_state=0),
           bk.SSVD(random_state=0), bk.FCCM(random_state=0), bk.MDMBC(random_state=0)]


@pytest.mark.parametrize("est", TWO_WAY, ids=lambda e: type(e).__name__)
def test_check_estimator(est):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = check_estimator(est, on_fail=None)
    failed = [r["check_name"] for r in res if r["status"] == "failed"]
    assert not failed, failed


def test_bicluster_mixin_and_clone():
    X, _ = bk.datasets.make_planted_blocks((40, 20), 2, random_state=0)
    m = clone(bk.ISA(random_state=0)).fit(X)
    rows, cols = m.biclusters_
    assert rows.shape[1] == 40 and cols.shape[1] == 20
    assert m.n_features_in_ == 20


cocross = pytest.importorskip("cocross")


def test_seriation_coclustering():
    from sklearn.metrics import adjusted_rand_score as ari

    rng = np.random.default_rng(0)
    zr, zc = rng.integers(0, 4, 120), rng.integers(0, 4, 60)
    X = (rng.random((120, 60)) < np.where(zr[:, None] == zc[None, :], 0.7, 0.08)).astype(float)
    m = bk.SeriationCoclustering(random_state=0).fit(X)
    assert ari(zr, m.row_labels_) > 0.9 and ari(zc, m.column_labels_) > 0.9
    assert 0 < m.efficacy_ <= 1


def test_schema_roundtrip_and_linked_blocks():
    lt, truth = bk.datasets.make_linked_tables(random_state=0)
    s = bk.ordering.to_schema(lt)
    back = bk.ordering.from_schema(s)
    assert set(back.entities) == set(lt.entities)
    blocks = bk.LinkedBlocks(min_purity=0.8, random_state=0).fit(s).blocks_
    assert blocks[0].shape["alarm"] >= 10


def test_block_order_keeps_blocks_contiguous():
    X, truth = bk.datasets.make_planted_blocks((50, 30), 3, overlap=False, random_state=1)
    ro, co = bk.ordering.block_order(X, truth)
    for b in truth:
        pos = np.flatnonzero(b.masks[0][ro])
        assert pos.max() - pos.min() + 1 == len(pos)


def test_otsu_and_discretizer_strategies():
    import numpy as np

    from biclustkit.binarize import Discretizer, Threshold, otsu_threshold

    x = np.r_[np.zeros(30), np.full(10, 5.0)]
    assert 0 < otsu_threshold(x) < 5
    X = np.c_[x, x[::-1]]
    B = Threshold("otsu", axis=0).fit_transform(X)
    assert B.sum() == 20
    Z = Threshold("zscore", k=1.0, axis=0).fit_transform(X)
    assert Z.shape == X.shape
    skew = np.array([[98], [30], [35], [40], [32], [38], [45], [94.0]])
    lv = {s: Discretizer(3, strategy=s).fit_transform(skew)[:, 0].tolist()
          for s in ("quantile", "uniform", "kmeans")}
    assert lv["uniform"] == [2, 0, 0, 0, 0, 0, 0, 2]
    assert lv["kmeans"][0] == 2 and lv["kmeans"][-1] == 2
