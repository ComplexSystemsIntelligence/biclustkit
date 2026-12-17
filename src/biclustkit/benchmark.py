"""Reproducible comparison of block-discovery methods.

:func:`run_benchmark` fits every estimator on every data set (with planted
ground truth) and returns a tidy table of external measures and run times.
:func:`srd_ranking` ranks the methods by the *sum of ranking differences*
(Héberger, 2010) over all data sets and measures at once; if the *srdkit*
package is installed its implementation and validation are used, otherwise
a compact internal version with the randomization test is applied.
"""
from __future__ import annotations

import time

import numpy as np

from .metrics.external import external_report

__all__ = ["run_benchmark", "srd", "srd_ranking", "benchmark_suite"]


def benchmark_suite(kinds=("binary", "constant", "additive"), shapes=((100, 50),), n_blocks=3,
                    noise_levels=(0.0, 0.1), overlap=(False, True), random_state=0):
    """A list of (name, X, truth) synthetic data sets with planted blocks."""
    from .datasets.generators import make_planted_blocks

    out = []
    seed = random_state
    for kind in kinds:
        for shape in shapes:
            for nz in noise_levels:
                for ov in overlap:
                    X, t = make_planted_blocks(shape, n_blocks, kind=kind, overlap=ov, noise=nz,
                                               background=0.05, random_state=seed)
                    seed += 1
                    out.append((f"{kind}-{'x'.join(map(str, shape))}-noise{nz}-{'ov' if ov else 'disj'}", X, t))
    return out


def run_benchmark(estimators: dict, datasets, binarize=None, n_top=None, verbose=False):
    """Fit every estimator on every data set.

    Parameters
    ----------
    estimators : dict name -> estimator (fresh clones are fitted)
    datasets : list of (name, X, truth)
    binarize : dict name -> transformer, optional
        Per-estimator transformation of X (e.g. a Threshold for binary methods).
    n_top : int or None
        Evaluate only the first ``n_top`` blocks of each result.

    Returns
    -------
    DataFrame with columns dataset, method, measure, value (tidy) and the run time.
    """
    import pandas as pd
    from sklearn.base import clone

    rows = []
    for dname, X, truth in datasets:
        for mname, est in estimators.items():
            Xin = X
            if binarize and mname in binarize:
                Xin = binarize[mname].fit_transform(X)
            t0 = time.perf_counter()
            try:
                bs = clone(est).fit(Xin).blocks_
                err = None
            except Exception as e:  # keep going, record the failure
                bs, err = None, repr(e)
            dt = time.perf_counter() - t0
            if bs is not None:
                if n_top:
                    bs = bs[:n_top]
                rep = external_report(bs, truth)
            else:
                rep = {}
            rep["seconds"] = dt
            for k, v in rep.items():
                rows.append({"dataset": dname, "method": mname, "measure": k, "value": v, "error": err})
            if verbose:
                print(f"{dname:40s} {mname:20s} {rep.get('recovery', np.nan):.3f} {dt:.2f}s")
    return pd.DataFrame(rows)


def srd(table, reference="max", n_random=10000, random_state=0):
    """Sum of ranking differences.

    Parameters
    ----------
    table : DataFrame, rows = cases (data set x measure), columns = methods,
        larger values better.
    reference : 'max', 'mean', 'median' or a column name.

    Returns
    -------
    DataFrame: method, SRD, normalised SRD (% of the maximum) and the
    probability of reaching the same or a smaller SRD with a random ranking.
    """
    import pandas as pd

    T = table.copy()
    if reference in ("max", "mean", "median"):
        ref = getattr(T, reference)(axis=1)
    else:
        ref = T.pop(reference)
    r_ref = ref.rank(method="average").values
    n = len(T)
    out = []
    # maximal SRD for normalisation (reverse ranking)
    max_srd = float(np.abs(np.arange(1, n + 1) - np.arange(n, 0, -1)).sum()) or 1.0
    rng = np.random.default_rng(random_state)
    rand = np.array([np.abs(rng.permutation(n) + 1 - np.arange(1, n + 1)).sum() for _ in range(n_random)])
    for c in T.columns:
        r = T[c].rank(method="average").values
        s = float(np.abs(r - r_ref).sum())
        out.append({"method": c, "SRD": s, "SRD_norm": 100 * s / max_srd,
                    "p_random": float(np.mean(rand <= s))})
    return pd.DataFrame(out).sort_values("SRD").reset_index(drop=True)


def srd_ranking(results, measures=("recovery", "relevance", "consensus", "ce", "rnia"), reference="max"):
    """SRD ranking of the methods from a :func:`run_benchmark` table."""
    sub = results[results["measure"].isin(measures)]
    wide = sub.pivot_table(index=["dataset", "measure"], columns="method", values="value")
    wide = wide.fillna(0.0)
    try:  # prefer the validated implementation of srdkit (CRRN validation)
        import srdkit
    except ImportError:
        return srd(wide, reference=reference)
    model = srdkit.SRD(reference=reference).fit(wide)
    table = model.validate().table.reset_index()
    return table.rename(columns={table.columns[0]: "method"})
