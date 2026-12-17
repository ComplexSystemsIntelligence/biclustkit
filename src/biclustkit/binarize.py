"""Binarization as an explicit, recorded modelling step.

Most block-discovery methods for binary data are only as good as the
thresholds that produced the bits.  The transformers here keep the
thresholds they used (``thresholds_``), so every block can be traced back
to them, and :func:`threshold_sensitivity` shows how the blocks change with
the threshold.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .core.base import check_array_nd

__all__ = ["Threshold", "TriState", "Discretizer", "ThresholdStack", "threshold_sensitivity"]


def _stat(X, method, q, axis):
    if method == "median":
        return np.median(X, axis=axis, keepdims=axis is not None)
    if method == "mean":
        return np.mean(X, axis=axis, keepdims=axis is not None)
    if method == "quantile":
        return np.quantile(X, q, axis=axis, keepdims=axis is not None)
    raise ValueError(f"unknown method {method!r}")


class Threshold(BaseEstimator, TransformerMixin):
    """Binarize by a threshold.

    Parameters
    ----------
    method : {'median', 'mean', 'quantile', 'absolute'}
    q : float
        Quantile for ``method='quantile'``.
    value : float
        Threshold for ``method='absolute'``.
    axis : int or None
        ``None`` uses one global threshold; an integer computes one threshold
        per slice along all *other* axes (``axis=0``: one per column of a matrix).
    direction : {'above', 'below'}
        Which side becomes 1.
    strict : bool
        Use ``>`` instead of ``>=``.
    """

    def __init__(self, method="median", q=0.5, value=0.0, axis=0, direction="above", strict=False):
        self.method = method
        self.q = q
        self.value = value
        self.axis = axis
        self.direction = direction
        self.strict = strict

    def fit(self, X, y=None):
        X = check_array_nd(X, min_ndim=1)
        if self.method == "absolute":
            self.thresholds_ = np.asarray(self.value, dtype=float)
        else:
            self.thresholds_ = _stat(X, self.method, self.q, self.axis)
        return self

    def transform(self, X):
        X = check_array_nd(X, min_ndim=1)
        t = self.thresholds_
        if self.direction == "above":
            B = X > t if self.strict else X >= t
        elif self.direction == "below":
            B = X < t if self.strict else X <= t
        else:
            raise ValueError("direction must be 'above' or 'below'")
        return B.astype(np.int8)


class TriState(BaseEstimator, TransformerMixin):
    """Three-state coding: +1 above the upper, -1 below the lower threshold, 0 between.

    This is the coding used by FCPMiner to find oppositely changing patterns
    (e.g. up- and down-regulated genes).  Thresholds are quantiles along
    ``axis`` (default: per column) unless ``low``/``high`` are given.
    """

    def __init__(self, low_q=0.25, high_q=0.75, low=None, high=None, axis=0):
        self.low_q = low_q
        self.high_q = high_q
        self.low = low
        self.high = high
        self.axis = axis

    def fit(self, X, y=None):
        X = check_array_nd(X, min_ndim=1)
        keep = self.axis is not None
        self.low_ = (np.asarray(self.low, float) if self.low is not None
                     else np.quantile(X, self.low_q, axis=self.axis, keepdims=keep))
        self.high_ = (np.asarray(self.high, float) if self.high is not None
                      else np.quantile(X, self.high_q, axis=self.axis, keepdims=keep))
        return self

    def transform(self, X):
        X = check_array_nd(X, min_ndim=1)
        out = np.zeros(X.shape, dtype=np.int8)
        out[X >= self.high_] = 1
        out[X <= self.low_] = -1
        return out

    @staticmethod
    def split(T):
        """Split a -1/0/1 array into the binary 'up' and 'down' indicator arrays."""
        T = np.asarray(T)
        return (T > 0).astype(np.int8), (T < 0).astype(np.int8)


class Discretizer(BaseEstimator, TransformerMixin):
    """Equal-frequency discretization into ``n_bins`` ordinal levels (per column)."""

    def __init__(self, n_bins=3, axis=0):
        self.n_bins = n_bins
        self.axis = axis

    def fit(self, X, y=None):
        X = check_array_nd(X, min_ndim=1)
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = np.quantile(X, qs, axis=self.axis, keepdims=self.axis is not None)
        return self

    def transform(self, X):
        X = check_array_nd(X, min_ndim=1)
        out = np.zeros(X.shape, dtype=np.int16)
        for e in self.edges_:
            out += (X > e).astype(np.int16)
        return out


class ThresholdStack(BaseEstimator, TransformerMixin):
    """Binarize at several thresholds and stack the results as a new last dimension.

    The threshold becomes a dimension of the data.  A block that extends over
    several threshold levels is robust to the choice of the threshold
    (see :class:`biclustkit.models.multiway.ClosedNSets` and Chapter 4 of the book).
    """

    def __init__(self, quantiles=(0.5, 0.6, 0.7, 0.8), axis=0, direction="above"):
        self.quantiles = quantiles
        self.axis = axis
        self.direction = direction

    def fit(self, X, y=None):
        self.binarizers_ = [Threshold("quantile", q=q, axis=self.axis, direction=self.direction).fit(X)
                            for q in self.quantiles]
        return self

    def transform(self, X):
        return np.stack([b.transform(X) for b in self.binarizers_], axis=-1)


def threshold_sensitivity(X, estimator, quantiles=(0.5, 0.6, 0.7, 0.8, 0.9), axis=0,
                          reference=None, metric=None):
    """Refit ``estimator`` on the data binarized at each quantile.

    Returns a DataFrame with the number of blocks, coverage and - if a
    ``reference`` BlockSet is given - the agreement ``metric(found, reference)``
    (default: recovery).  The fitted BlockSets are in ``df.attrs['blocks']``.
    """
    import pandas as pd
    from sklearn.base import clone

    from .metrics import recovery

    metric = metric or recovery
    rows, found = [], []
    for q in quantiles:
        B = Threshold("quantile", q=q, axis=axis).fit_transform(X)
        est = clone(estimator).fit(B)
        bs = est.blocks_
        found.append(bs)
        r = {"quantile": q, "density": float(B.mean()), "n_blocks": len(bs), "coverage": bs.coverage()}
        if reference is not None:
            r["agreement"] = metric(bs, reference)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.attrs["blocks"] = found
    return df
