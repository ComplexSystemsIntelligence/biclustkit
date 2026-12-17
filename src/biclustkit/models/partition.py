"""Partitional co-clustering: wrappers around scikit-learn and CoClust.

These methods partition rows and columns at the same time (diagonal or
checkerboard structure).  They serve as the baseline of Chapter 5 of the
book; the wrappers only translate their output into a :class:`BlockSet`.
"""
from __future__ import annotations

import numpy as np

from ..core.base import BaseBlockEstimator
from ..core.block import Block, BlockSet

__all__ = ["SpectralCoclustering", "SpectralBiclustering", "CoclustMod", "CoclustInfo"]


class SpectralCoclustering(BaseBlockEstimator):
    """Dhillon (2001) spectral co-clustering (diagonal structure), via scikit-learn."""

    def __init__(self, n_clusters=3, svd_method="randomized", random_state=None):
        self.n_clusters = n_clusters
        self.svd_method = svd_method
        self.random_state = random_state

    def fit(self, X, y=None):
        from sklearn.cluster import SpectralCoclustering as _SC

        X = self._validate(X)
        m = _SC(n_clusters=self.n_clusters, svd_method=self.svd_method,
                random_state=self.random_state).fit(X)
        self.row_labels_, self.column_labels_ = m.row_labels_, m.column_labels_
        blocks = [Block((r, c), score=float(X[np.ix_(r, c)].mean()))
                  for r, c in zip(m.rows_, m.columns_) if r.any() and c.any()]
        return self._set_blocks(BlockSet(blocks, X.shape))


class SpectralBiclustering(BaseBlockEstimator):
    """Kluger et al. (2003) spectral biclustering (checkerboard), via scikit-learn."""

    def __init__(self, n_clusters=(3, 3), method="bistochastic", random_state=None):
        self.n_clusters = n_clusters
        self.method = method
        self.random_state = random_state

    def fit(self, X, y=None):
        from sklearn.cluster import SpectralBiclustering as _SB

        X = self._validate(X)
        m = _SB(n_clusters=self.n_clusters, method=self.method, random_state=self.random_state).fit(X)
        self.row_labels_, self.column_labels_ = m.row_labels_, m.column_labels_
        blocks = [Block((r, c), score=float(X[np.ix_(r, c)].mean()))
                  for r, c in zip(m.rows_, m.columns_) if r.any() and c.any()]
        return self._set_blocks(BlockSet(blocks, X.shape).sorted("score"))


class _CoclustWrapper(BaseBlockEstimator):
    _cls = None

    def __init__(self, n_clusters=3, n_init=10, random_state=None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.random_state = random_state

    def fit(self, X, y=None):
        try:
            import coclust.coclustering as cc
        except ImportError as e:  # pragma: no cover
            raise ImportError("install the optional dependency: pip install coclust") from e
        X = self._validate(X)
        cls = getattr(cc, self._cls)
        m = cls(n_clusters=self.n_clusters, n_init=self.n_init, random_state=self.random_state)
        m.fit(X)
        r, c = np.asarray(m.row_labels_), np.asarray(m.column_labels_)
        self.row_labels_, self.column_labels_ = r, c
        blocks = [Block((r == k, c == k), score=float(X[np.ix_(r == k, c == k)].mean()))
                  for k in range(self.n_clusters) if (r == k).any() and (c == k).any()]
        return self._set_blocks(BlockSet(blocks, X.shape))


class CoclustMod(_CoclustWrapper):
    """Modularity-based diagonal co-clustering (Ailem, Role and Nadif), via CoClust."""

    _cls = "CoclustMod"


class CoclustInfo(_CoclustWrapper):
    """Information-theoretic co-clustering (Govaert and Nadif), via CoClust."""

    _cls = "CoclustInfo"

    def __init__(self, n_row_clusters=3, n_col_clusters=3, n_init=10, random_state=None):
        self.n_row_clusters = n_row_clusters
        self.n_col_clusters = n_col_clusters
        self.n_init = n_init
        self.random_state = random_state

    def fit(self, X, y=None):
        try:
            import coclust.coclustering as cc
        except ImportError as e:  # pragma: no cover
            raise ImportError("install the optional dependency: pip install coclust") from e
        X = self._validate(X)
        m = cc.CoclustInfo(n_row_clusters=self.n_row_clusters, n_col_clusters=self.n_col_clusters,
                           n_init=self.n_init, random_state=self.random_state).fit(X)
        r, c = np.asarray(m.row_labels_), np.asarray(m.column_labels_)
        self.row_labels_, self.column_labels_ = r, c
        blocks = []
        for k in range(self.n_row_clusters):
            for l in range(self.n_col_clusters):
                rm, cm = r == k, c == l
                if rm.any() and cm.any():
                    blocks.append(Block((rm, cm), score=float(X[np.ix_(rm, cm)].mean())))
        return self._set_blocks(BlockSet(blocks, X.shape).sorted("score"))
