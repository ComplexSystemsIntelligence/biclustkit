"""Partitional co-clustering: spectral (scikit-learn) and native modularity and information-theoretic methods.

These methods partition rows and columns at the same time (diagonal or
checkerboard structure).  They serve as the baseline of Chapter 5 of the
book; the wrappers only translate their output into a :class:`BlockSet`.
"""
from __future__ import annotations

import numpy as np

from ..core.base import BaseBlockEstimator, check_random_state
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


def _onehot(labels, k):
    Z = np.zeros((len(labels), k))
    Z[np.arange(len(labels)), labels] = 1.0
    return Z


class CoclustMod(BaseBlockEstimator):
    """Modularity-based diagonal co-clustering (Ailem, Role and Nadif 2016).

    The matrix is read as a weighted bipartite graph. With row sums
    :math:`a_{i.}`, column sums :math:`a_{.j}` and total :math:`N`, the
    modularity of a diagonal co-clustering ``(z, w)`` is
    :math:`Q=\\frac1N\\sum_{ij}(a_{ij}-a_{i.}a_{.j}/N)[z_i=w_j]`; rows and
    columns are reassigned in turn to the group that increases ``Q`` most.
    A native re-implementation of the method of the CoClust package.

    Attributes
    ----------
    row_labels_, column_labels_ : ndarray
    modularity_ : float
    """

    def __init__(self, n_clusters=3, n_init=10, max_iter=100, random_state=None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        X = self._validate(X)
        if (X < 0).any():
            raise ValueError("CoclustMod needs non-negative data")
        rng = check_random_state(self.random_state)
        g = self.n_clusters
        N = X.sum()
        B = X - np.outer(X.sum(1), X.sum(0)) / N
        best = (-np.inf, None, None)
        for _ in range(self.n_init):
            w = rng.integers(0, g, X.shape[1])
            z = np.zeros(X.shape[0], int)
            q_old = -np.inf
            for _ in range(self.max_iter):
                z = np.argmax(B @ _onehot(w, g), axis=1)
                w = np.argmax(_onehot(z, g).T @ B, axis=0)
                q = float((_onehot(z, g).T @ B @ _onehot(w, g)).trace() / N)
                if q <= q_old + 1e-12:
                    break
                q_old = q
            if q > best[0]:
                best = (q, z, w)
        self.modularity_, r, c = best
        self.row_labels_, self.column_labels_ = r, c
        blocks = [Block((r == k, c == k), score=float(X[np.ix_(r == k, c == k)].mean()))
                  for k in range(g) if (r == k).any() and (c == k).any()]
        return self._set_blocks(BlockSet(blocks, X.shape))


class CoclustInfo(BaseBlockEstimator):
    """Information-theoretic co-clustering (Dhillon, Mallela and Modha 2003).

    The non-negative matrix, normalised to a joint distribution ``p(x, y)``,
    is approximated by ``q(x, y) = p(xh, yh) p(x|xh) p(y|yh)`` of the row
    and column groups ``xh``, ``yh``; the loss of mutual information
    ``I(X;Y) - I(Xh;Yh)`` equals the Kullback--Leibler divergence of ``q``
    from ``p`` and decreases monotonically when rows and columns are
    reassigned in turn to the group with the smallest divergence.

    Attributes
    ----------
    row_labels_, column_labels_ : ndarray
    information_loss_ : float
    """

    def __init__(self, n_row_clusters=3, n_col_clusters=3, n_init=10, max_iter=50, random_state=None):
        self.n_row_clusters = n_row_clusters
        self.n_col_clusters = n_col_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

    def _loss(self, P, r, c):
        g, m = self.n_row_clusters, self.n_col_clusters
        Zr, Zc = _onehot(r, g), _onehot(c, m)
        Phat = Zr.T @ P @ Zc
        px, py = P.sum(1), P.sum(0)
        pxh, pyh = Zr.T @ px, Zc.T @ py
        Q = (Zr @ (Phat / np.maximum(np.outer(pxh, pyh), 1e-300)) @ Zc.T) * np.outer(px, py)
        nz = P > 0
        return float((P[nz] * np.log(P[nz] / np.maximum(Q[nz], 1e-300))).sum())

    def _update(self, P, own, other, k_own, k_other):
        eps = 1e-300
        Zo = _onehot(other, k_other)
        Phat = _onehot(own, k_own).T @ P @ Zo                 # p(xh, yh)
        p_yh_given_xh = Phat / np.maximum(Phat.sum(1, keepdims=True), eps)
        py = P.sum(0)
        pyh = Zo.T @ py
        p_y_given_yh = py / np.maximum(pyh[other], eps)       # p(y | yh(y))
        q = p_yh_given_xh[:, other] * p_y_given_yh[None, :]   # q(y | xh)
        px = P.sum(1, keepdims=True)
        cond = P / np.maximum(px, eps)                        # p(y | x)
        # argmin_xh KL(p(.|x) || q(.|xh)) = argmax_xh sum_y p(y|x) log q(y|xh)
        score = cond @ np.log(np.maximum(q, eps)).T
        return np.argmax(score, axis=1)

    def fit(self, X, y=None):
        X = self._validate(X)
        if (X < 0).any():
            raise ValueError("CoclustInfo needs non-negative data")
        rng = check_random_state(self.random_state)
        P = X / X.sum()
        g, m = self.n_row_clusters, self.n_col_clusters
        best = (np.inf, None, None)
        for _ in range(self.n_init):
            r, c = rng.integers(0, g, X.shape[0]), rng.integers(0, m, X.shape[1])
            loss_old = np.inf
            for _ in range(self.max_iter):
                r = self._update(P, r, c, g, m)
                c = self._update(P.T, c, r, m, g)
                loss = self._loss(P, r, c)
                if loss >= loss_old - 1e-12:
                    break
                loss_old = loss
            if loss < best[0]:
                best = (loss, r, c)
        self.information_loss_, r, c = best
        self.row_labels_, self.column_labels_ = r, c
        blocks = []
        for k in range(g):
            for l in range(m):
                rm, cm = r == k, c == l
                if rm.any() and cm.any():
                    blocks.append(Block((rm, cm), score=float(X[np.ix_(rm, cm)].mean())))
        return self._set_blocks(BlockSet(blocks, X.shape).sorted("score"))
