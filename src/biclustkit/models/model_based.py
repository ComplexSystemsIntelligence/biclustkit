"""Model-based co-clustering.

* :class:`LatentBlockModel` - latent block model (Govaert and Nadif, 2003)
  for binary (Bernoulli), count (Poisson) and continuous (Gaussian) data,
  estimated by the variational EM algorithm; the numbers of row and column
  clusters can be chosen by the ICL criterion.  Re-implements the core of the
  R packages *blockcluster* (Bhatia, Iovleff and Govaert, 2017) and
  *blockmodels* (Leger, 2016).
* :class:`BipartiteSBM` - the same model read as a stochastic block model of
  a bipartite network (rows and columns are the two node sets).
* :class:`SparseBiclustering` - sparse biclustering of transposable data
  (Tan and Witten, 2014; R package *sparseBC*): a checkerboard of means with a
  lasso penalty, so that only the informative blocks keep a non-zero mean.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.special import gammaln, logsumexp

from ..core.base import BaseBlockEstimator, check_random_state
from ..core.block import Block, BlockSet

__all__ = ["LatentBlockModel", "BipartiteSBM", "SparseBiclustering"]

_EPS = 1e-10


def _onehot(labels, k):
    Z = np.zeros((len(labels), k))
    Z[np.arange(len(labels)), labels] = 1
    return Z


class LatentBlockModel(BaseBlockEstimator):
    """Latent block model estimated by variational EM.

    Parameters
    ----------
    n_row_clusters, n_col_clusters : int or sequence of int
        Numbers of clusters; sequences are searched and the pair with the
        highest ICL is kept.
    family : {'auto', 'bernoulli', 'poisson', 'gaussian'}
        ``'auto'`` (default) chooses Bernoulli for 0/1 data, Poisson for
        non-negative integers and Gaussian otherwise; the choice is stored in
        ``family_``.
    n_init : int
        Random initialisations per (K, L) pair.
    max_iter, tol : int, float
        EM stopping rules.

    Attributes
    ----------
    row_labels_, column_labels_ : arrays of cluster indices (MAP).
    row_proba_, column_proba_ : variational posteriors.
    params_ : (K, L) block parameters (probability, rate or mean).
    icl_ : ICL of the chosen model; ``icl_table_`` lists every (K, L) tried.
    blocks_ : one block per (row cluster, column cluster), sorted by parameter.
    """

    def __init__(self, n_row_clusters=3, n_col_clusters=3, family="auto", n_init=10,
                 max_iter=200, tol=1e-6, random_state=None):
        self.n_row_clusters = n_row_clusters
        self.n_col_clusters = n_col_clusters
        self.family = family
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    # log-densities as matrices: logp(x | theta_kl) summed through the posteriors
    def _loglik_terms(self, X, theta, sigma2):
        """Return functions of the sufficient statistics for the E-step."""
        f = self.family_
        if f == "bernoulli":
            a = np.clip(theta, _EPS, 1 - _EPS)
            return np.log(a), np.log(1 - a)
        if f == "poisson":
            lam = np.clip(theta, _EPS, None)
            return np.log(lam), lam
        if f == "gaussian":
            return theta, sigma2
        raise ValueError(f"unknown family {f!r}")

    def _row_logpost(self, X, nu, theta, sigma2, logpi):
        f = self.family_
        if f == "bernoulli":
            la, l1a = self._loglik_terms(X, theta, sigma2)
            return logpi + X @ nu @ la.T + (1 - X) @ nu @ l1a.T
        if f == "poisson":
            ll, lam = self._loglik_terms(X, theta, sigma2)
            return logpi + X @ nu @ ll.T - (nu.sum(axis=0)[None, :] @ lam.T)
        mu = theta
        S1 = X @ nu  # n x L
        return logpi + (S1 @ mu.T - 0.5 * (nu.sum(axis=0)[None, :] @ (mu ** 2).T)) / sigma2

    def _m_step(self, X, tau, nu):
        nk, nl = tau.sum(axis=0) + _EPS, nu.sum(axis=0) + _EPS
        S = tau.T @ X @ nu
        theta = S / np.outer(nk, nl)
        sigma2 = 1.0
        if self.family_ == "gaussian":
            fitted = tau @ theta @ nu.T
            sigma2 = max(float(np.mean(X ** 2) - 2 * np.mean(X * fitted)
                               + np.mean(tau @ (theta ** 2) @ nu.T)), 1e-8)
        if self.family_ == "bernoulli":
            theta = np.clip(theta, _EPS, 1 - _EPS)
        return np.log(nk / nk.sum()), np.log(nl / nl.sum()), theta, sigma2

    def _complete_loglik(self, X, zr, zc, theta, sigma2):
        K, L = theta.shape
        R, C = _onehot(zr, K), _onehot(zc, L)
        T = R @ theta @ C.T
        if self.family_ == "bernoulli":
            T = np.clip(T, _EPS, 1 - _EPS)
            ll = np.sum(X * np.log(T) + (1 - X) * np.log(1 - T))
        elif self.family_ == "poisson":
            T = np.clip(T, _EPS, None)
            ll = np.sum(X * np.log(T) - T - gammaln(X + 1))
        else:
            ll = np.sum(-0.5 * np.log(2 * np.pi * sigma2) - (X - T) ** 2 / (2 * sigma2))
        nk = np.bincount(zr, minlength=K) + _EPS
        nl = np.bincount(zc, minlength=L) + _EPS
        ll += np.sum(nk * np.log(nk / nk.sum())) + np.sum(nl * np.log(nl / nl.sum()))
        return ll

    def _fit_kl(self, X, K, L, rng):
        n, m = X.shape
        best = None
        for _ in range(self.n_init):
            tau = _onehot(rng.integers(0, K, n), K) * 0.9 + 0.1 / K
            nu = _onehot(rng.integers(0, L, m), L) * 0.9 + 0.1 / L
            logpi, logrho, theta, sigma2 = self._m_step(X, tau, nu)
            prev = -np.inf
            for it in range(self.max_iter):
                lt = self._row_logpost(X, nu, theta, sigma2, logpi)
                tau = np.exp(lt - logsumexp(lt, axis=1, keepdims=True))
                logpi, logrho, theta, sigma2 = self._m_step(X, tau, nu)
                ln = self._row_logpost(X.T, tau, theta.T, sigma2, logrho)
                nu = np.exp(ln - logsumexp(ln, axis=1, keepdims=True))
                logpi, logrho, theta, sigma2 = self._m_step(X, tau, nu)
                crit = self._complete_loglik(X, tau.argmax(1), nu.argmax(1), theta, sigma2)
                if abs(crit - prev) < self.tol * max(1.0, abs(crit)):
                    break
                prev = crit
            if best is None or crit > best[0]:
                best = (crit, tau, nu, theta, sigma2)
        crit, tau, nu, theta, sigma2 = best
        zr, zc = tau.argmax(1), nu.argmax(1)
        n_par = K * L * (1 if self.family_ != "gaussian" else 1) + (1 if self.family_ == "gaussian" else 0)
        icl = (self._complete_loglik(X, zr, zc, theta, sigma2) - (K - 1) / 2 * np.log(n)
               - (L - 1) / 2 * np.log(m) - n_par / 2 * np.log(n * m))
        return icl, tau, nu, theta, sigma2

    def fit(self, X, y=None):
        X = self._validate(X)
        fam = self.family
        if fam == "auto":
            if np.isin(X, [0, 1]).all():
                fam = "bernoulli"
            elif (X >= 0).all() and np.allclose(X, np.round(X)):
                fam = "poisson"
            else:
                fam = "gaussian"
        self.family_ = fam
        if fam == "bernoulli" and not np.isin(X, [0, 1]).all():
            raise ValueError("family='bernoulli' needs 0/1 data")
        if fam == "poisson" and (X < 0).any():
            raise ValueError("family='poisson' needs non-negative counts")
        rng = check_random_state(self.random_state)
        Ks = np.atleast_1d(self.n_row_clusters)
        Ls = np.atleast_1d(self.n_col_clusters)
        table, best = [], None
        for K, L in itertools.product(Ks, Ls):
            res = self._fit_kl(X, int(K), int(L), rng)
            table.append({"K": int(K), "L": int(L), "icl": res[0]})
            if best is None or res[0] > best[0]:
                best = res
        import pandas as pd

        self.icl_table_ = pd.DataFrame(table)
        self.icl_, tau, nu, self.params_, self.sigma2_ = best
        self.row_proba_, self.column_proba_ = tau, nu
        self.row_labels_, self.column_labels_ = tau.argmax(1), nu.argmax(1)
        K, L = self.params_.shape
        blocks = []
        for k in range(K):
            for l in range(L):
                rm, cm = self.row_labels_ == k, self.column_labels_ == l
                if rm.any() and cm.any():
                    blocks.append(Block((rm, cm), memberships=(tau[:, k], nu[:, l]),
                                        score=float(self.params_[k, l]),
                                        info={"row_cluster": k, "col_cluster": l}))
        return self._set_blocks(BlockSet(blocks, X.shape).sorted("score"))

    def active_blocks(self, threshold=None):
        """Blocks whose parameter exceeds ``threshold`` (default: the overall data mean)."""
        thr = threshold if threshold is not None else float(np.mean(self.params_))
        return BlockSet([b for b in self.blocks_ if b.score > thr], self.data_shape_)


class BipartiteSBM(LatentBlockModel):
    """Stochastic block model of a bipartite network (the latent block model on its biadjacency matrix)."""


class SparseBiclustering(BaseBlockEstimator):
    """Sparse biclustering (Tan and Witten, 2014).

    Minimises ``||X - M||^2 + lambda * sum |mu_kr|`` where ``M`` is the
    checkerboard of block means of K row and R column clusters.  The block
    means are soft-thresholded, so uninformative blocks get mean 0 and only
    blocks with a non-zero mean are reported.  ``center=True`` subtracts the
    overall mean; ``center='median'`` subtracts the median, which keeps the
    background of sparse signals at zero so that a small penalty suffices.
    """

    def __init__(self, n_row_clusters=3, n_col_clusters=3, lam=0.0, center=True, n_init=10,
                 max_iter=100, random_state=None):
        self.n_row_clusters = n_row_clusters
        self.n_col_clusters = n_col_clusters
        self.lam = lam
        self.center = center
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

    def _means(self, X, r, c, K, R):
        mu = np.zeros((K, R))
        for k in range(K):
            for q in range(R):
                S = X[np.ix_(r == k, c == q)]
                if S.size:
                    m = S.mean()
                    shrink = self.lam / (2 * S.size)
                    mu[k, q] = np.sign(m) * max(abs(m) - shrink, 0.0)
        return mu

    def fit(self, X, y=None):
        X = self._validate(X)
        if self.center == "median":
            X = X - np.median(X)
        elif self.center:
            X = X - X.mean()
        rng = check_random_state(self.random_state)
        from sklearn.cluster import KMeans

        K, R = self._cap(self.n_row_clusters, X.shape[0]), self._cap(self.n_col_clusters, X.shape[1])
        best = None
        for it in range(self.n_init):
            seed = int(rng.integers(1 << 30))
            r = KMeans(K, n_init=1, random_state=seed).fit_predict(X)
            c = KMeans(R, n_init=1, random_state=seed + 1).fit_predict(X.T)
            for _ in range(self.max_iter):
                mu = self._means(X, r, c, K, R)
                M = mu[:, c]  # K x m
                cost_r = ((X[:, None, :] - M[None, :, :]) ** 2).sum(axis=2)
                r_new = cost_r.argmin(axis=1)
                mu = self._means(X, r_new, c, K, R)
                Mc = mu[r_new, :]  # n x R
                cost_c = ((X.T[:, None, :] - Mc.T[None, :, :]) ** 2).sum(axis=2)
                c_new = cost_c.argmin(axis=1)
                if np.array_equal(r_new, r) and np.array_equal(c_new, c):
                    break
                r, c = r_new, c_new
            mu = self._means(X, r, c, K, R)
            obj = float(((X - mu[r][:, c]) ** 2).sum() + self.lam * np.abs(mu).sum())
            if best is None or obj < best[0]:
                best = (obj, r, c, mu)
        self.objective_, self.row_labels_, self.column_labels_, self.means_ = best
        blocks = []
        for k in range(K):
            for q in range(R):
                if self.means_[k, q] != 0:
                    blocks.append(Block((self.row_labels_ == k, self.column_labels_ == q),
                                        score=float(abs(self.means_[k, q])),
                                        info={"mean": float(self.means_[k, q])}))
        return self._set_blocks(BlockSet(blocks, X.shape).sorted("score"))
