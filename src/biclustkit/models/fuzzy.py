"""Fuzzy co-clustering and fuzzy multi-way blocks.

* :class:`FCCM` - Fuzzy Clustering for Co-occurrence Matrix (Oh, Honda and
  Ichihashi, 2001) with entropy regularisation; for n-way arrays it is the
  3FCCM model of Honda, Suzuki, Ubukata and Notsu (2017) generalised to any
  number of modes.
* :class:`FuzzyCoDoK` - fuzzy co-clustering of documents and keywords with
  quadratic (Gini) regularisation (Kummamuru, Dhawale and Krishnapuram,
  2003), likewise generalised to n modes.
* :class:`FuzzyMDMBC` - fuzzy multidimensional multiblock clustering (new
  method of this package): the MDMBC dimension vectors become graded
  memberships.

In FCCM-type models the first mode (objects) is *partitioned* (memberships
of an object sum to one over the clusters), while every other mode carries
*typicality* weights that sum to one within a cluster.  For the returned
blocks the typicalities are rescaled to [0, 1] by their maximum.
"""
from __future__ import annotations

import numpy as np

from ..core.base import BaseBlockEstimator, check_random_state
from ..core.block import Block, BlockSet

__all__ = ["FCCM", "FuzzyCoDoK", "FuzzyMDMBC"]


def _aggregation(R, U, W):
    """Per-cluster aggregation degree sum_{i,j,..} u_ci w_cj ... r_ij..."""
    nd = R.ndim
    C = U.shape[0]
    vals = np.zeros((C, R.shape[0]))
    weights = [U] + W
    for c in range(C):
        T = R
        for d in range(nd - 1, 0, -1):
            T = np.tensordot(T, weights[d][c], axes=([d], [0]))
        vals[c] = T
    return vals  # C x n_objects (sum over other modes)


class _FuzzyCoBase(BaseBlockEstimator):
    _ndim = None

    def __init__(self, n_clusters=3, lambda_u=0.1, lambda_w=0.1, max_iter=200, tol=1e-6,
                 n_init=5, init="kmeans", scale_lambda=True, membership_threshold=0.5,
                 random_state=None):
        self.init = init
        self.scale_lambda = scale_lambda
        self.n_clusters = n_clusters
        self.lambda_u = lambda_u
        self.lambda_w = lambda_w
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.membership_threshold = membership_threshold
        self.random_state = random_state

    def _mode_scores(self, R, U, W, d):
        """For mode d >= 1: C x n_d matrix sum over other modes of u * w * r."""
        nd = R.ndim
        C = U.shape[0]
        weights = [U] + W
        out = np.zeros((C, R.shape[d]))
        for c in range(C):
            T = R
            for a in range(nd - 1, -1, -1):
                if a == d:
                    continue
                T = np.tensordot(T, weights[a][c], axes=([a], [0]))
            out[c] = T
        return out

    def _objective(self, R, U, W):
        return float(np.sum(_aggregation(R, U, W) * U))

    def fit(self, X, y=None):
        X = self._validate(X)
        if np.any(X < 0):
            raise ValueError("co-occurrence data must be non-negative")
        R = X / (X.max() + 1e-12)
        rng = check_random_state(self.random_state)
        nd, C = R.ndim, self.n_clusters
        best = None
        for it_init in range(self.n_init):
            if self.init == "kmeans":
                from sklearn.cluster import KMeans

                unf = R.reshape(R.shape[0], -1)
                lab = KMeans(C, n_init=1, random_state=int(rng.integers(1 << 30))).fit_predict(unf)
                U = np.full((C, R.shape[0]), 0.1 / max(C - 1, 1))
                U[lab, np.arange(R.shape[0])] = 0.9
                W = []
                for d in range(1, nd):
                    axes = tuple(a for a in range(1, nd) if a != d)
                    marg = R.sum(axis=axes) if axes else R  # n x n_d
                    Wd = np.vstack([marg[lab == c].mean(axis=0) if (lab == c).any() else np.ones(R.shape[d])
                                    for c in range(C)]) + 1e-6
                    W.append(Wd / Wd.sum(axis=1, keepdims=True))
            else:
                U = rng.dirichlet(np.ones(C), size=R.shape[0]).T  # C x n
                W = [rng.dirichlet(np.ones(R.shape[d]), size=C) for d in range(1, nd)]  # C x n_d
            prev = -np.inf
            for _it in range(self.max_iter):
                for d in range(1, nd):
                    S = self._mode_scores(R, U, W, d)
                    W[d - 1] = self._update_w(S)
                S0 = _aggregation(R, U, W)
                U = self._update_u(S0)
                obj = self._objective(R, U, W)
                if abs(obj - prev) < self.tol * max(1.0, abs(obj)):
                    break
                prev = obj
            if best is None or obj > best[0]:
                best = (obj, U, W)
        self.objective_, U, W = best
        self.object_memberships_, self.mode_weights_ = U.T, [w.T for w in W]
        blocks = []
        for c in range(C):
            mem = [U[c]] + [w[c] / (w[c].max() + 1e-12) for w in W]
            masks = [U[c] == U.max(axis=0)] + [m >= self.membership_threshold for m in mem[1:]]
            if all(m.any() for m in masks):
                blocks.append(Block(masks, memberships=mem, score=float(np.sum(_aggregation(R, U, W)[c] * U[c])),
                                    info={"cluster": c}))
        return self._set_blocks(BlockSet(blocks, X.shape).sorted("score"))


class FCCM(_FuzzyCoBase):
    """Fuzzy co-clustering with entropy regularisation (FCCM / 3FCCM).

    Maximises ``sum_c sum u_ci w_cj ... r_ij.. - lambda_u sum u log u - lambda_w sum w log w``;
    the updates are softmax functions of the aggregation degrees, the
    temperatures being ``lambda_u`` (objects) and ``lambda_w`` (other modes).
    Smaller lambdas give crisper memberships.  With ``scale_lambda=True``
    (default) the temperatures are relative to the standard deviation of the
    scores, so the same lambdas work for two- and n-mode data of any scale;
    ``scale_lambda=False`` gives the original absolute parametrisation.
    """

    def _scale(self, S):
        return (S.std() + 1e-12) if self.scale_lambda else 1.0

    def _update_w(self, S):
        Z = S / (self.lambda_w * self._scale(S))
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def _update_u(self, S0):
        Z = S0 / (self.lambda_u * self._scale(S0))
        Z = Z - Z.max(axis=0, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=0, keepdims=True)


class FuzzyCoDoK(_FuzzyCoBase):
    """Fuzzy co-clustering with quadratic regularisation (Fuzzy CoDoK, 3Fuzzy CoDoK).

    The closed-form updates can produce negative values, which are clipped
    to zero and renormalised (the usual remedy).
    """

    def _scale(self, S):
        return (S.std() * S.shape[1] + 1e-12) if self.scale_lambda else 1.0

    def _update_w(self, S):
        m = S.shape[1]
        W = 1.0 / m + (S - S.mean(axis=1, keepdims=True)) / (2 * self.lambda_w * self._scale(S))
        W = np.clip(W, 0, None)
        return W / (W.sum(axis=1, keepdims=True) + 1e-12)

    def _update_u(self, S0):
        C = S0.shape[0]
        sc = (S0.std() * C + 1e-12) if self.scale_lambda else 1.0
        U = 1.0 / C + (S0 - S0.mean(axis=0, keepdims=True)) / (2 * self.lambda_u * sc)
        U = np.clip(U, 0, None)
        return U / (U.sum(axis=0, keepdims=True) + 1e-12)


class FuzzyMDMBC(BaseBlockEstimator):
    """Fuzzy multidimensional multiblock clustering (new method).

    MDMBC codes a block by one binary vector per dimension and admits
    category ``i`` of dimension ``d`` if its slice density reaches
    ``min_purity``.  Here the vectors become memberships in [0, 1]: the
    weighted slice density

        p_di = sum(w * z over the slice) / sum(w over the slice),

    with ``w`` the product of the memberships of the other dimensions, is
    mapped to a membership by the logistic function
    ``u_di = 1 / (1 + exp(-(p_di - min_purity) / temperature))``.
    The updates are iterated per dimension until the memberships settle;
    ``temperature -> 0`` gives back crisp MDMBC.  Works on binary data and on
    intensities in [0, 1] (e.g. normalised counts), where the graded
    memberships also express the uncertainty of a binarization.

    Parameters
    ----------
    temperature : float
    min_purity : float
    crisp_threshold : float
        Membership at which a category counts as a crisp member.
    """

    _ndim = None

    def __init__(self, n_cores=20, min_purity=0.8, temperature=0.05, crisp_threshold=0.5,
                 min_categories=2, merge_threshold=0.5, max_iter=50, n_init=2, random_state=None):
        self.n_cores = n_cores
        self.min_purity = min_purity
        self.temperature = temperature
        self.crisp_threshold = crisp_threshold
        self.min_categories = min_categories
        self.merge_threshold = merge_threshold
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state

    def _density(self, Z, U, d):
        nd = Z.ndim
        num, den = Z, np.ones_like(Z)
        for a in range(nd - 1, -1, -1):
            if a == d:
                continue
            num = np.tensordot(num, U[a], axes=([a], [0]))
            den = np.tensordot(den, U[a], axes=([a], [0]))
        return num / (den + 1e-12)

    def _climb(self, Z, U):
        nd = Z.ndim
        for _ in range(self.max_iter):
            delta = 0.0
            for d in range(nd):
                p = self._density(Z, U, d)
                new = 1.0 / (1.0 + np.exp(-(p - self.min_purity) / max(self.temperature, 1e-6)))
                delta = max(delta, float(np.abs(new - U[d]).max()))
                U[d] = new
                if U[d].max() < 1e-6:
                    return None
            if delta < 1e-4:
                break
        return U

    def fit(self, X, y=None):
        X = self._validate(X)
        Z = X.astype(float)
        if Z.max() > 1 or Z.min() < 0:
            Z = (Z - Z.min()) / (Z.max() - Z.min() + 1e-12)
        rng = check_random_state(self.random_state)
        nd = Z.ndim
        mc = tuple(self.min_categories) if np.iterable(self.min_categories) else (self.min_categories,) * nd
        hot = np.argwhere(Z >= max(self.min_purity, 0.5))
        found = []
        for _ in range(self.n_init):
            for _c in range(self.n_cores):
                if not len(hot):
                    break
                c = hot[rng.integers(len(hot))]
                U = []
                for d, n in enumerate(Z.shape):
                    u = np.full(n, 0.01)
                    u[c[d]] = 1.0
                    U.append(u)
                U = self._climb(Z, U)
                if U is None:
                    continue
                b = Block.from_memberships(U, threshold=self.crisp_threshold)
                if all(s >= k for s, k in zip(b.shape, mc)):
                    found.append(b)
        # merge by fuzzy Jaccard (keep the larger)
        from ..metrics.external import fuzzy_jaccard

        found.sort(key=lambda b: -float(b.weights().sum()))
        kept = []
        for b in found:
            if all(fuzzy_jaccard(b, k) < self.merge_threshold for k in kept):
                kept.append(b)
        out = []
        for b in kept:
            w = b.weights()
            pur = float((w * Z).sum() / (w.sum() + 1e-12))
            out.append(Block(b.masks, memberships=b.memberships, score=float(w.sum() * pur),
                             info={"fuzzy_purity": pur}))
        return self._set_blocks(BlockSet(out, Z.shape).sorted("score"))
