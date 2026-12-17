"""Internal measures: quality of a block judged from the data alone.

* :func:`msr` - mean squared residue (Cheng and Church, 2000), generalised to
  n dimensions: residual of the additive model built from the marginal means.
* :func:`variance`, :func:`purity`, :func:`entropy` - homogeneity of the cells.
* :func:`scaling_msr` - residue of the multiplicative (scaling) model.
* :func:`order_score` - share of row pairs that agree on the column order.
* :func:`internal_report` - a table of all measures for a BlockSet.
"""
from __future__ import annotations

import numpy as np

from ..core.block import Block, BlockSet

__all__ = ["msr", "scaling_msr", "variance", "purity", "entropy", "order_score",
           "coverage", "internal_report"]


def _sub(block, X):
    return np.asarray(block.submatrix(X), dtype=float)


def _additive_residual(S):
    nd = S.ndim
    R = S.copy()
    g = S.mean()
    for d in range(nd):
        axes = tuple(a for a in range(nd) if a != d)
        R = R - S.mean(axis=axes, keepdims=True)
    return R + (nd - 1) * g


def msr(block: Block, X) -> float:
    """Mean squared residue of the additive model (0 for a perfect shift pattern)."""
    S = _sub(block, X)
    if S.size == 0:
        return np.nan
    return float(np.mean(_additive_residual(S) ** 2))


def scaling_msr(block: Block, X, eps=1e-12) -> float:
    """MSR on the log scale: 0 for a perfect multiplicative (scaling) pattern."""
    S = _sub(block, X)
    if np.any(S <= 0):
        S = S - S.min() + 1.0
    return float(np.mean(_additive_residual(np.log(S + eps)) ** 2))


def variance(block: Block, X) -> float:
    S = _sub(block, X)
    return float(S.var()) if S.size else np.nan


def purity(block: Block, X, value=1) -> float:
    """Share of block cells equal to ``value`` (binary data: density of ones)."""
    S = _sub(block, X)
    return float(np.mean(S == value)) if S.size else np.nan


def entropy(block: Block, X) -> float:
    """Shannon entropy (bits) of the cell values of a discrete block."""
    S = _sub(block, X).ravel()
    if not S.size:
        return np.nan
    _, cnt = np.unique(S, return_counts=True)
    p = cnt / cnt.sum()
    return float(-(p * np.log2(p)).sum())


def order_score(block: Block, X) -> float:
    """Average Kendall-type agreement of row orderings with the consensus order (2-D)."""
    S = _sub(block, X)
    if S.shape[1] < 2:
        return 1.0
    ref = np.argsort(np.argsort(S.mean(axis=0)))
    ranks = np.argsort(np.argsort(S, axis=1), axis=1)
    i, j = np.triu_indices(S.shape[1], 1)
    agree = np.sign(ranks[:, i] - ranks[:, j]) == np.sign(ref[i] - ref[j])
    return float(agree.mean())


def coverage(blocks: BlockSet) -> float:
    return blocks.coverage()


def internal_report(blocks, X):
    """DataFrame of internal measures, one row per block."""
    import pandas as pd

    X = np.asarray(X, dtype=float)
    binary = np.isin(np.unique(X), [0, 1]).all()
    rows = []
    for k, b in enumerate(blocks):
        r = {"block": k, "cells": b.size, "shape": b.shape, "msr": msr(b, X),
             "variance": variance(b, X), "mean": float(_sub(b, X).mean()) if b.size else np.nan}
        if binary:
            r["purity"] = purity(b, X)
        if X.ndim == 2:
            r["order_score"] = order_score(b, X)
        rows.append(r)
    return pd.DataFrame(rows)
