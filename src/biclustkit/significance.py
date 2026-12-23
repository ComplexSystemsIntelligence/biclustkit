"""Statistical significance and stability of blocks.

* :func:`dimension_tests` - the test of MDMBC (Kosztyán, Telcs and Abonyi,
  2022): in every dimension the cells of the block are compared with those
  of its *dimensional negation* (same categories in the other dimensions,
  the complement in the tested one) by a two-sample t-test and an F-test.
  A block is significant only if it is significant in every dimension.
  Multiple-testing correction across all tests is applied.
* :func:`permutation_test` - p-value of a block statistic against random
  blocks of the same shape.
* :func:`bootstrap_stability` - how reproducible each block is when the
  estimator is refitted on subsamples.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .core.base import check_random_state
from .core.block import Block, BlockSet

__all__ = ["dimension_tests", "permutation_test", "bootstrap_stability", "adjust_pvalues"]


def adjust_pvalues(p, method="fdr_bh"):
    """Bonferroni or Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    if method is None:
        return p
    n = p.size
    if method == "bonferroni":
        return np.minimum(p * n, 1.0)
    if method == "fdr_bh":
        order = np.argsort(p)
        ranked = p[order] * n / (np.arange(n) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty(n)
        out[order] = np.minimum(ranked, 1.0)
        return out
    raise ValueError("method must be 'fdr_bh', 'bonferroni' or None")


def _negation_cells(block: Block, X, d):
    idx = [np.flatnonzero(m) for m in block.masks]
    idx[d] = np.flatnonzero(~block.masks[d])
    if len(idx[d]) == 0:
        return np.array([])
    return np.asarray(X)[np.ix_(*idx)].ravel()


def dimension_tests(blocks, X, alpha=0.05, correction="fdr_bh", alternative="two-sided"):
    """Dimension-wise t- and F-tests of every block.

    Parameters
    ----------
    blocks : BlockSet
    X : array
        The values to test (the original, not the binarized data, when available).
    alternative : {'two-sided', 'greater', 'less'}
        Direction of the t-test of the block mean against its negation.

    Returns
    -------
    table : DataFrame with one row per (block, dimension): sizes, means,
        t statistic, F statistic, raw and adjusted p-values.
    significant : BlockSet of the blocks significant in every testable
        dimension (each block gets ``info['p_values']``). A dimension in which
        the block contains every category has no negation and is not tested
        (``testable`` is False in the table).

    Notes
    -----
    The p-values are valid for blocks fixed before looking at ``X``. A block
    that was *searched for* on the same data is selected for being unusual,
    and blocks found in pure noise pass this test as well. Test on data that
    the search has not seen, or repeat the whole search on shuffled data and
    compare the scores.
    """
    import pandas as pd

    X = np.asarray(X, float)
    rows = []
    for k, b in enumerate(blocks):
        inside = b.submatrix(X).ravel()
        for d in range(X.ndim):
            out = _negation_cells(b, X, d)
            r = {"block": k, "dim": d, "n_in": inside.size, "n_out": out.size,
                 "mean_in": float(inside.mean()) if inside.size else np.nan,
                 "mean_out": float(out.mean()) if out.size else np.nan}
            if inside.size > 1 and out.size > 1:
                t = stats.ttest_ind(inside, out, equal_var=True, alternative=alternative)
                v_in, v_out = inside.var(ddof=1), out.var(ddof=1)
                if v_in > 0 and v_out > 0:
                    F = v_in / v_out
                    pf = 2 * min(stats.f.cdf(F, inside.size - 1, out.size - 1),
                                 stats.f.sf(F, inside.size - 1, out.size - 1))
                else:
                    F, pf = np.nan, np.nan
                r.update({"t": float(t.statistic), "p_t": float(t.pvalue), "F": F, "p_F": pf})
            else:
                r.update({"t": np.nan, "p_t": np.nan, "F": np.nan, "p_F": np.nan})
            rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        ok = df["p_t"].notna()
        df["p_t_adj"] = np.nan
        df.loc[ok, "p_t_adj"] = adjust_pvalues(df.loc[ok, "p_t"].values, correction)
        df["significant"] = df["p_t_adj"] < alpha
        # a dimension in which the block takes every category has no negation
        # and cannot be tested; it neither supports nor rejects the block
        df["testable"] = df["n_out"] > 1
    sig = []
    for k, b in enumerate(blocks):
        sub = df[(df["block"] == k) & df["testable"]] if len(df) else df
        if len(sub) and bool(sub["significant"].all()):
            sig.append(Block(b.masks, b.memberships, b.score,
                             {**b.info, "p_values": sub["p_t_adj"].values}))
    return df, BlockSet(sig, blocks.data_shape)


def permutation_test(block: Block, X, statistic="mean", n_perm=999, random_state=None):
    """Permutation p-value of a block statistic.

    The null distribution comes from random blocks with the same number of
    categories in every dimension.  ``statistic`` is 'mean', 'purity'
    (share of non-zeros), 'msr' (lower is better) or a callable of the
    sub-array.

    The test compares the block with *random* blocks, not with the best blocks
    that a search finds in shuffled data, so for a block found on the same
    ``X`` the p-value is far too small (see the notes of
    :func:`dimension_tests`).
    """
    from .metrics.internal import _additive_residual

    X = np.asarray(X, float)
    rng = check_random_state(random_state)
    if callable(statistic):
        f, larger = statistic, True
    elif statistic == "mean":
        f, larger = np.mean, True
    elif statistic == "purity":
        f, larger = (lambda S: np.mean(S != 0)), True
    elif statistic == "msr":
        f, larger = (lambda S: np.mean(_additive_residual(S) ** 2)), False
    else:
        raise ValueError("unknown statistic")
    obs = f(block.submatrix(X))
    null = np.empty(n_perm)
    for i in range(n_perm):
        idx = [rng.choice(n, k, replace=False) for n, k in zip(X.shape, block.shape)]
        null[i] = f(X[np.ix_(*idx)])
    if larger:
        p = (1 + np.sum(null >= obs)) / (n_perm + 1)
    else:
        p = (1 + np.sum(null <= obs)) / (n_perm + 1)
    return float(obs), float(p)


def bootstrap_stability(estimator, X, n_boot=20, fraction=0.8, dim=0, random_state=None):
    """Average best Jaccard match of every block across refits on subsamples.

    Categories of dimension ``dim`` (default: rows) are subsampled without
    replacement; the blocks of each refit are mapped back to the full index
    space and compared with the blocks of the full fit, restricted to the
    subsample.  Returns an array with one stability value per block.
    """
    from sklearn.base import clone

    X = np.asarray(X)
    rng = check_random_state(random_state)
    full = clone(estimator).fit(X).blocks_
    if not len(full):
        return np.array([])
    scores = np.zeros((n_boot, len(full)))
    n = X.shape[dim]
    for bi in range(n_boot):
        keep = np.sort(rng.choice(n, max(2, int(fraction * n)), replace=False))
        Xs = np.take(X, keep, axis=dim)
        try:
            sub = clone(estimator).fit(Xs).blocks_
        except Exception:  # pragma: no cover - estimator failure counts as instability
            continue
        mapped = []
        for b in sub:
            masks = list(b.masks)
            m = np.zeros(n, bool)
            m[keep[masks[dim]]] = True
            masks[dim] = m
            mapped.append(Block(masks))
        for k, fb in enumerate(full):
            masks = list(fb.masks)
            r = np.zeros(n, bool)
            r[keep] = True
            masks[dim] = masks[dim] & r
            ref = Block(masks)
            scores[bi, k] = max((ref.jaccard(mb) for mb in mapped), default=0.0)
    return scores.mean(axis=0)
