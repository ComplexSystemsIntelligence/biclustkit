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

__all__ = ["Threshold", "TriState", "Discretizer", "ThresholdStack", "threshold_sensitivity",
           "otsu_threshold"]


def otsu_threshold(x):
    """Otsu's threshold of a 1-D sample: the cut that maximises the between-class variance.

    For a cut ``t`` the sample splits into the values below and the values at or
    above ``t``, with shares ``w0, w1`` and means ``m0, m1``; Otsu (1979) chooses
    the ``t`` that maximises ``w0 * w1 * (m0 - m1) ** 2``, which is the same as
    minimising the within-class variance.  The cut is placed halfway between
    two consecutive sorted values.
    """
    v = np.sort(np.asarray(x, dtype=float).ravel())
    v = v[np.isfinite(v)]
    n = v.size
    if n < 2 or v[0] == v[-1]:
        return float(v[0]) if n else 0.0
    csum = np.cumsum(v)
    k = np.arange(1, n)                       # k values below the cut
    w0, w1 = k / n, (n - k) / n
    m0 = csum[:-1] / k
    m1 = (csum[-1] - csum[:-1]) / (n - k)
    between = w0 * w1 * (m0 - m1) ** 2
    between[v[1:] == v[:-1]] = -1.0           # no cut between equal values
    best = int(np.argmax(between))
    return float((v[best] + v[best + 1]) / 2)


def _along(X, func, axis):
    if axis is None:
        return np.asarray(func(X))
    return np.expand_dims(np.apply_along_axis(func, axis, X), axis)


def _stat(X, method, q, axis, k=1.0):
    if method == "zscore":
        m = np.mean(X, axis=axis, keepdims=axis is not None)
        sd = np.std(X, axis=axis, keepdims=axis is not None)
        return m + k * sd
    if method == "otsu":
        return _along(X, otsu_threshold, axis)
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
    method : {'median', 'mean', 'quantile', 'zscore', 'otsu', 'absolute'}
        ``'zscore'`` puts the threshold ``k`` standard deviations above the
        mean; ``'otsu'`` chooses the cut that best separates two classes of
        values (Otsu's method), with no parameter.
    q : float
        Quantile for ``method='quantile'``.
    k : float
        Number of standard deviations for ``method='zscore'``.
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

    def __init__(self, method="median", q=0.5, value=0.0, axis=0, direction="above", strict=False,
                 k=1.0):
        self.method = method
        self.q = q
        self.k = k
        self.value = value
        self.axis = axis
        self.direction = direction
        self.strict = strict

    def fit(self, X, y=None):
        X = check_array_nd(X, min_ndim=1)
        if self.method == "absolute":
            self.thresholds_ = np.asarray(self.value, dtype=float)
        else:
            self.thresholds_ = _stat(X, self.method, self.q, self.axis, self.k)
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


def _kmeans_edges(x, n_bins, n_iter=100):
    """Bin edges of a 1-D k-means (Lloyd) with centres started at the quantiles."""
    v = np.sort(np.asarray(x, dtype=float).ravel())
    c = np.quantile(v, (np.arange(n_bins) + 0.5) / n_bins)
    for _ in range(n_iter):
        edges = (c[1:] + c[:-1]) / 2
        lab = np.searchsorted(edges, v, side="right")
        new = np.array([v[lab == b].mean() if np.any(lab == b) else c[b] for b in range(n_bins)])
        if np.allclose(new, c):
            break
        c = np.sort(new)
    return (c[1:] + c[:-1]) / 2


class Discretizer(BaseEstimator, TransformerMixin):
    """Discretization into ``n_bins`` ordinal levels 0, ..., n_bins-1 (per column by default).

    Parameters
    ----------
    n_bins : int
    strategy : {'quantile', 'uniform', 'kmeans'}
        ``'quantile'``: equal-frequency bins (every level holds the same share
        of the values); ``'uniform'``: equal-width bins between the minimum and
        the maximum; ``'kmeans'``: the bins of a one-dimensional k-means, whose
        edges lie halfway between neighbouring centres.
    axis : int or None
    """

    def __init__(self, n_bins=3, axis=0, strategy="quantile"):
        self.n_bins = n_bins
        self.axis = axis
        self.strategy = strategy

    def fit(self, X, y=None):
        X = check_array_nd(X, min_ndim=1)
        keep = self.axis is not None
        if self.strategy == "quantile":
            qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
            self.edges_ = np.quantile(X, qs, axis=self.axis, keepdims=keep)
        elif self.strategy == "uniform":
            lo = np.min(X, axis=self.axis, keepdims=keep)
            hi = np.max(X, axis=self.axis, keepdims=keep)
            fr = np.linspace(0, 1, self.n_bins + 1)[1:-1]
            self.edges_ = np.stack([lo + f * (hi - lo) for f in fr])
        elif self.strategy == "kmeans":
            if self.axis is None:
                self.edges_ = _kmeans_edges(X, self.n_bins).reshape(-1, *([1] * X.ndim))
            else:
                e = np.apply_along_axis(lambda x: _kmeans_edges(x, self.n_bins), self.axis, X)
                self.edges_ = np.moveaxis(np.expand_dims(e, self.axis + 1), self.axis, 0)
        else:
            raise ValueError(f"unknown strategy {self.strategy!r}")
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
