"""Partitional co-clustering: spectral (scikit-learn) and native modularity and information-theoretic methods.

These methods partition rows and columns at the same time (diagonal or
checkerboard structure).  They serve as the baseline of Chapter 5 of the
book; the wrappers only translate their output into a :class:`BlockSet`.
"""
from __future__ import annotations

import numpy as np

from ..core.base import BaseBlockEstimator, check_random_state
from ..core.block import Block, BlockSet

__all__ = ["SpectralCoclustering", "SpectralBiclustering", "CoclustMod", "CoclustInfo",
           "SeriationCoclustering"]


class SpectralCoclustering(BaseBlockEstimator):
    """Dhillon (2001) spectral co-clustering (diagonal structure), via scikit-learn.

    Needs non-negative data; rows and columns without weight are assigned to
    the group of their nearest neighbour after the fit.
    """

    _positive_only = True

    def __init__(self, n_clusters=3, svd_method="randomized", random_state=None):
        self.n_clusters = n_clusters
        self.svd_method = svd_method
        self.random_state = random_state

    def fit(self, X, y=None):
        from sklearn.cluster import SpectralCoclustering as _SC

        X = self._validate(X)
        k = self._cap(self.n_clusters, min(X.shape))
        # empty rows or columns have no degree; a tiny uniform weight keeps them
        if (X.sum(0) == 0).any() or (X.sum(1) == 0).any():
            X = X + 1e-9 * max(X.max(), 1.0)
        if k == 1:
            self.row_labels_ = np.zeros(X.shape[0], int)
            self.column_labels_ = np.zeros(X.shape[1], int)
            full = Block((np.ones(X.shape[0], bool), np.ones(X.shape[1], bool)), score=float(X.mean()))
            return self._set_blocks(BlockSet([full], X.shape))
        m = _SC(n_clusters=k, svd_method=self.svd_method, random_state=self.random_state).fit(X)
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
        nc = self.n_clusters
        nc = (nc, nc) if np.isscalar(nc) else tuple(nc)
        nc = (self._cap(nc[0], X.shape[0]), self._cap(nc[1], X.shape[1]))
        # scikit-learn shifts the data to be non-negative for "log" and "bistochastic"
        if self.method != "log" and ((np.abs(X).sum(0) == 0).any() or (np.abs(X).sum(1) == 0).any()):
            X = X + 1e-9 * max(np.abs(X).max(), 1.0)     # empty rows or columns cannot be scaled
        m = _SB(n_clusters=nc, method=self.method, random_state=self.random_state).fit(X)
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

    _positive_only = True

    def __init__(self, n_clusters=3, n_init=10, max_iter=100, random_state=None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        g = self.n_clusters
        g = self._cap(g, min(X.shape))
        N = X.sum() if X.sum() > 0 else 1.0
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

    _positive_only = True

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
        rng = check_random_state(self.random_state)
        P = X / X.sum() if X.sum() > 0 else np.full(X.shape, 1.0 / X.size)
        g, m = self._cap(self.n_row_clusters, X.shape[0]), self._cap(self.n_col_clusters, X.shape[1])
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


class SeriationCoclustering(BaseBlockEstimator):
    """Co-clustering by ordering and cutting (cocross).

    The rows and columns are first ordered by a cocross seriation (by default
    ``"sifting"``: barycentric crossing minimisation refined by moving every
    element to its best slot), so that related rows and columns
    become neighbours; the row order is then cut into contiguous cells by
    dynamic programming, and every column joins the cell of its strongest
    links (``cocross.cells.segment``).  The result is a block-diagonal
    co-clustering whose blocks are contiguous in the found orders: the
    reordering that a reader of the matrix sees and the groups coincide.
    This is Hartigan's and the bond energy algorithm's idea of clustering a
    matrix through its order, with cocross doing the ordering.

    Parameters
    ----------
    n_clusters : int or "auto"
        Number of cells; ``"auto"`` lets the objective choose it.
    method : str
        cocross seriation method (``"barycenter"``, ``"spectral"``, ``"bea"``,
        ``"roc"``, ``"olo"``, ...; see ``cocross.seriate.METHODS``).
    objective : {"efficacy", "density", "modularity", "msr"}
        Criterion of the cutting (cocross); grouping efficacy by default.
    max_clusters : int
        Largest number of cells tried with ``n_clusters="auto"``.

    Attributes
    ----------
    row_order_, column_order_ : ndarray
    row_labels_, column_labels_ : ndarray (-1: element without links)
    efficacy_ : float
        Grouping efficacy of the cells.
    cells_ : cocross ``Cells`` object
    """

    _positive_only = True

    def __init__(self, n_clusters="auto", method="sifting", objective="efficacy",
                 max_clusters=20, random_state=None):
        self.n_clusters = n_clusters
        self.method = method
        self.objective = objective
        self.max_clusters = max_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        from ..ordering import _need, seriate

        X = self._validate(X)
        _need()
        from cocross.cells import segment

        ro, co = seriate(X, self.method, random_state=self.random_state)
        Xo = X[np.ix_(ro, co)]
        k = self.n_clusters if self.n_clusters == "auto" else self._cap(self.n_clusters, X.shape[0])
        if Xo.sum() == 0:
            rl, cl = np.zeros(X.shape[0], int), np.zeros(X.shape[1], int)
            self.cells_, self.efficacy_ = None, 0.0
        else:
            cells = segment(Xo, objective=self.objective, n_cells=k,
                            max_cells=min(self.max_clusters, X.shape[0]))
            rows_lab, cols_lab = cells.labels["rows"], cells.labels["cols"]
            rl, cl = np.empty(X.shape[0], int), np.empty(X.shape[1], int)
            rl[ro], cl[co] = rows_lab, cols_lab
            self.cells_, self.efficacy_ = cells, float(cells.efficacy)
        self.row_order_, self.column_order_ = np.asarray(ro), np.asarray(co)
        self.row_labels_, self.column_labels_ = rl, cl
        blocks = []
        for g in np.unique(rl[rl >= 0]):
            r, c = rl == g, cl == g
            if r.any() and c.any():
                blocks.append(Block((r, c), score=float(X[np.ix_(r, c)].mean()), info={"cell": int(g)}))
        return self._set_blocks(BlockSet(blocks, X.shape))
