import numpy as np
import pytest

import biclustkit as bk


@pytest.fixture(scope="module")
def tensor():
    return bk.datasets.make_planted_blocks((80, 40, 10), 3, kind="binary", noise=0.05, background=0.05,
                                           random_state=5)


def test_dimension_tests(tensor):
    X, t = tensor
    df, sig = bk.significance.dimension_tests(t, X, alternative="greater")
    assert len(df) == 9 and len(sig) == 3
    # a random block is not significant
    rng = np.random.default_rng(0)
    rb = bk.Block.from_indices(X.shape, [rng.choice(n, 5, replace=False) for n in X.shape])
    _, sig2 = bk.significance.dimension_tests(bk.BlockSet([rb], X.shape), X, alternative="greater")
    assert len(sig2) == 0


def test_adjust_pvalues():
    p = np.array([0.01, 0.02, 0.03, 0.5])
    assert np.allclose(bk.significance.adjust_pvalues(p, "bonferroni"), [0.04, 0.08, 0.12, 1.0])
    bh = bk.significance.adjust_pvalues(p, "fdr_bh")
    assert np.all(bh >= p) and bh[0] == pytest.approx(0.04)


def test_permutation_and_stability(tensor):
    X, t = tensor
    obs, p = bk.significance.permutation_test(t[0], X, "purity", n_perm=99, random_state=0)
    assert obs > 0.9 and p <= 0.02
    Xc, _ = bk.datasets.make_planted_blocks((100, 40), 3, kind="constant", noise=0.3, signal=3,
                                            overlap=False, random_state=3)
    st = bk.significance.bootstrap_stability(bk.ISA(random_state=0), Xc, n_boot=3, random_state=0)
    assert st.min() > 0.8


def test_benchmark_and_srd():
    ds = bk.benchmark.benchmark_suite(kinds=("constant",), noise_levels=(0.1, 0.3), overlap=(False,))
    res = bk.benchmark.run_benchmark({"ISA": bk.ISA(random_state=0), "LAS": bk.LAS(3, random_state=0)}, ds)
    assert set(res["method"]) == {"ISA", "LAS"}
    r = bk.benchmark.srd_ranking(res)
    assert "method" in r.columns
    s = bk.benchmark.srd(res[res.measure.isin(["recovery", "rnia"])].pivot_table(
        index=["dataset", "measure"], columns="method", values="value"))
    assert set(s.columns) >= {"method", "SRD", "SRD_norm", "p_random"}


def test_viz_smoke(tensor, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, t = bk.datasets.make_toy()
    bs = bk.Bimax(2, 2).fit(X).blocks_
    bk.viz.plot_blocks(X, bs)
    bk.viz.plot_overlap(bs)
    bk.viz.plot_profiles(X, bs[0])
    bk.viz.plot_lattice(bk.ClosedBiclusters(1, 1).fit(X).blocks_)
    Xt, tt = tensor
    bk.viz.plot_tensor_block(Xt, tt[0])
    f = bk.FuzzyMDMBC(random_state=0).fit(Xt)
    bk.viz.plot_memberships(f.blocks_[0])
    hg = bk.viz.to_hypergraph(bs)
    assert hg is not None
    plt.savefig(tmp_path / "x.png")
    plt.close("all")


def test_io_roundtrips(tmp_path):
    X, t = bk.datasets.make_toy()
    rn, cn = [f"r{i}" for i in range(8)], [f"c{j}" for j in range(6)]
    bk.io.write_biclust(tmp_path / "b.txt", t, rn, cn)
    assert list(bk.io.read_biclust(tmp_path / "b.txt", rn, cn)) == list(t)
    bk.io.write_fimi(tmp_path / "f.txt", X)
    assert (bk.io.read_fimi(tmp_path / "f.txt", 6) == X).all()
    fz, tf = bk.datasets.make_fuzzy_blocks((20, 10), 2, random_state=0)
    back = bk.io.blocks_from_json(bk.io.blocks_to_json(tf))
    assert list(back) == list(tf) and back[0].is_fuzzy
    df = bk.io.blocks_to_frame(t)
    assert set(df["block"]) == {0, 1}


def test_loaders():
    pytest.importorskip("networkx")
    sw = bk.datasets.load_southern_women()
    assert sw.shape == (18, 14)
    est = bk.ClosedBiclusters(3, 3).fit(sw)
    assert len(est.blocks_) > 0 and est.labels_ is not None
    import pandas as pd

    long = pd.DataFrame({"u": ["a", "a", "b"], "i": ["x", "y", "x"], "f": ["p", "p", "q"], "v": [1.0, 2.0, 3.0]})
    T, labels = bk.datasets.long_to_tensor(long, ["u", "i", "f"], "v")
    assert T.shape == (2, 2, 2) and labels[0] == ["a", "b"]
