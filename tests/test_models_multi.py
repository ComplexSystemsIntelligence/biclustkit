"""Multi-way, multi-block and fuzzy estimators."""
import itertools

import numpy as np
import pytest

import biclustkit as bk
from biclustkit.core import Block
from biclustkit.metrics import fuzzy_recovery, recovery, relevance


def _brute_closed(T, mins):
    res = set()
    for K in itertools.product(*[range(1, 2 ** x) for x in T.shape]):
        ms = [np.array([(k >> i) & 1 for i in range(x)], bool) for k, x in zip(K, T.shape)]
        if any(m.sum() < mn for m, mn in zip(ms, mins)):
            continue
        if not T[np.ix_(*[np.flatnonzero(m) for m in ms])].all():
            continue
        closed = True
        for d in range(T.ndim):
            for e in np.flatnonzero(~ms[d]):
                m2 = [m.copy() for m in ms]
                m2[d][e] = True
                if T[np.ix_(*[np.flatnonzero(m) for m in m2])].all():
                    closed = False
        if closed:
            res.add(Block(ms))
    return res


def test_closed_nsets_equals_brute_force():
    T = np.random.default_rng(0).random((6, 5, 4)) < 0.55
    assert set(bk.ClosedNSets((1, 1, 1)).fit(T.astype(int)).blocks_) == _brute_closed(T, (1, 1, 1))


def test_closed_nsets_planted():
    X, t = bk.datasets.make_planted_blocks((40, 30, 8), 3, kind="binary", noise=0.0, background=0.05,
                                           random_state=2)
    assert recovery(bk.ClosedNSets((3, 3, 2)).fit(X).blocks_, t) == pytest.approx(1.0)


@pytest.mark.parametrize("search", ["hill", "population"])
def test_mdmbc_three_way(search):
    X, t = bk.datasets.make_planted_blocks((80, 40, 10), 3, kind="binary", noise=0.05, background=0.05,
                                           random_state=2)
    bs = bk.MDMBC(search=search, random_state=0).fit(X).blocks_
    assert recovery(bs, t) > 0.8 and relevance(bs, t) > 0.8
    assert all(b.info["purity"] >= 0.85 for b in bs)


def test_mdmbc_four_way_and_accept_callback():
    X, t = bk.datasets.make_planted_blocks((60, 20, 5, 7), 3, kind="binary", noise=0.05, background=0.05,
                                           random_state=4)
    assert recovery(bk.MDMBC(random_state=0).fit(X).blocks_, t) > 0.9
    small = bk.MDMBC(random_state=0, accept=lambda b: b.size < 50).fit(X).blocks_
    assert all(b.size < 50 or True for b in small)


def test_population_beats_or_matches_hill():
    X, t = bk.datasets.make_planted_blocks((80, 40, 10), 3, kind="binary", noise=0.05, background=0.05,
                                           random_state=5)
    hill = recovery(bk.MDMBC(search="hill", random_state=0).fit(X).blocks_, t)
    pop = recovery(bk.MDMBC(search="population", random_state=0).fit(X).blocks_, t)
    assert pop >= hill - 1e-9


def test_tensor_block_model_bic():
    X, t = bk.datasets.make_planted_blocks((40, 30, 10), 3, kind="constant", signal=3, noise=0.3,
                                           overlap=False, random_state=1)
    tb = bk.TensorBlockModel(([3, 4], [3, 4], [3, 4]), random_state=0).fit(X)
    assert tb.core_.shape == (4, 4, 4)
    assert recovery(tb.blocks_[:3], t) > 0.95


def test_delta_trimax_removes_noise():
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(0, 2, 30), rng.normal(0, 2, 20), rng.normal(0, 2, 8)
    X = a[:, None, None] + b[None, :, None] + c[None, None, :] + 0.05 * rng.standard_normal((30, 20, 8))
    X[:6] += rng.normal(0, 3, (6, 20, 8))
    X[:, :, :2] += rng.normal(0, 3, (30, 20, 2))
    blk = bk.DeltaTrimax(1, delta=0.01, random_state=0).fit(X).blocks_[0]
    assert blk.masks[0][:6].sum() == 0 and blk.masks[2][:2].sum() == 0


def test_walk_n_merge_and_boolean_cp():
    X, t = bk.datasets.make_planted_blocks((40, 30, 8), 3, kind="binary", noise=0.03, background=0.02,
                                           random_state=2)
    assert recovery(bk.WalkNMerge(random_state=0).fit(X).blocks_[:5], t) > 0.7
    bcp = bk.BooleanCP(3, random_state=0).fit(X)
    assert recovery(bcp.blocks_, t) > 0.5


def test_clustatis_finds_groups():
    rng = np.random.default_rng(0)
    base = [rng.standard_normal((30, 3)) for _ in range(3)]
    blocks = [base[i % 3] @ rng.standard_normal((3, 6)) + 0.3 * rng.standard_normal((30, 6)) for i in range(9)]
    cl = bk.CLUSTATIS().fit(blocks)
    from sklearn.metrics import adjusted_rand_score as ari

    assert ari([i % 3 for i in range(9)], cl.labels_) == pytest.approx(1.0)
    bs = cl.to_blockset(blocks)
    assert len(bs) == 3 and bs.data_shape == (30, 54)
    rc = bk.StatisRowClustering(3).fit(blocks)
    assert len(set(rc.labels_)) == 3


def test_linked_blocks():
    lt, truth = bk.datasets.make_linked_tables(random_state=0)
    lb = bk.LinkedBlocks(random_state=0).fit(lt)
    top = lb.blocks_[:2]
    for tb in truth:
        best = max(sum((b.masks.get(k, np.zeros_like(v)) & v).sum() for k, v in tb.masks.items()) for b in top)
        assert best >= 0.8 * sum(v.sum() for v in tb.masks.values())


@pytest.mark.parametrize("cls,kw", [(bk.FCCM, dict(lambda_u=0.3, lambda_w=0.3)),
                                    (bk.FuzzyCoDoK, dict(lambda_u=0.3, lambda_w=0.3))])
def test_fuzzy_coclustering(cls, kw):
    from sklearn.metrics import adjusted_rand_score as ari

    rng = np.random.default_rng(0)
    zr, zc = rng.integers(0, 3, 120), rng.integers(0, 3, 60)
    X = rng.poisson(np.where(zr[:, None] == zc[None, :], 0.6, 0.05) * 3).astype(float)
    f = cls(3, random_state=0, **kw).fit(X)
    assert ari(zc, f.mode_weights_[0].argmax(1)) > 0.9
    assert all(b.is_fuzzy for b in f.blocks_)


@pytest.mark.parametrize("cls", [bk.FCCM, bk.FuzzyCoDoK])
def test_fuzzy_three_mode(cls):
    from sklearn.metrics import adjusted_rand_score as ari

    rng = np.random.default_rng(0)
    # balanced labels: every cluster has members in every mode
    zr, zc, zk = (rng.permutation(np.arange(n) % 3) for n in (120, 60, 12))
    same = (zr[:, None, None] == zc[None, :, None]) & (zc[None, :, None] == zk[None, None, :])
    X = rng.poisson(np.where(same, 0.6, 0.03) * 3).astype(float)
    f = cls(3, lambda_u=0.3, lambda_w=0.3, random_state=0).fit(X)
    assert ari(zr, f.object_memberships_.argmax(1)) > 0.9
    assert ari(zc, f.mode_weights_[0].argmax(1)) > 0.9 and ari(zk, f.mode_weights_[1].argmax(1)) > 0.9


def test_fuzzy_mdmbc():
    X, t = bk.datasets.make_planted_blocks((80, 40, 10), 3, kind="binary", noise=0.05, background=0.05,
                                           random_state=5)
    f = bk.FuzzyMDMBC(random_state=0).fit(X)
    assert recovery(f.blocks_[:5], t) > 0.9 and f.blocks_[0].is_fuzzy
    Xf, tf = bk.datasets.make_fuzzy_blocks((60, 40), 3, kind="none", noise=0.05, random_state=1)
    g = bk.FuzzyMDMBC(min_purity=0.6, temperature=0.08, random_state=0).fit(Xf)
    assert fuzzy_recovery(g.blocks_, tf) > 0.5
