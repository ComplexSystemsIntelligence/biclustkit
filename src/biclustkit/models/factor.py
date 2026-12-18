"""Factor models whose factors are blocks.

* :class:`BooleanMF` - Boolean matrix factorization by the GreConD algorithm
  (Belohlavek and Vychodil, 2010): every factor is a formal concept chosen
  greedily by the number of still uncovered ones.
* :class:`FABIA` - Factor Analysis for Bicluster Acquisition (Hochreiter et al.,
  2010; Bioconductor package *fabia*): sparse factor analysis with Laplace
  priors estimated by variational EM.
* :class:`SSVD` - biclustering by sparse singular value decomposition (Lee,
  Shen, Huang and Marron, 2010) with optional stability selection (Sill et al.,
  2011; R package *s4vd*).
* :class:`BooleanCP` - Boolean CP decomposition of a binary tensor by
  alternating least squares on the Boolean semiring (Miettinen, 2011).
* :class:`WalkNMerge` - dense rank-one sub-tensors found by random walks and
  merging (Erdos and Miettinen, 2013).
"""
from __future__ import annotations

import numpy as np

from ..core.base import BaseBlockEstimator, check_random_state
from ..core.block import Block, BlockSet

__all__ = ["BooleanMF", "FABIA", "SSVD", "BooleanCP", "WalkNMerge"]


# ----------------------------------------------------------------------
class BooleanMF(BaseBlockEstimator):
    """Boolean matrix factorization X ~ A o B by GreConD.

    Parameters
    ----------
    n_components : int or None
        Maximum number of factors; ``None`` = until all ones are covered or
        ``coverage`` is reached.
    coverage : float
        Stop when this share of the ones is covered.

    Attributes
    ----------
    A_ (n x k), B_ (k x m) : Boolean factor matrices; ``reconstruction_error_``.
    """

    def __init__(self, n_components=None, coverage=1.0):
        self.n_components = n_components
        self.coverage = coverage

    def fit(self, X, y=None):
        X = self._validate(X)
        E = X != 0
        n, m = E.shape
        U = E.copy()
        total = E.sum()
        blocks = []
        while U.sum() > 0 and (self.n_components is None or len(blocks) < self.n_components):
            if total and 1 - U.sum() / total >= self.coverage:
                break
            D = np.zeros(m, bool)
            best_v = 0
            ext = np.ones(n, bool)
            while True:
                best = None
                for j in np.flatnonzero(~D):
                    rows = ext & E[:, j]
                    if not rows.any():
                        continue
                    cols = E[rows].all(axis=0)
                    v = U[np.ix_(rows, cols)].sum()
                    if v > best_v:
                        best_v, best = v, (rows, cols)
                if best is None:
                    break
                ext, D = best
            if not D.any() or not ext.any():
                break
            blocks.append(Block((ext.copy(), D.copy()), score=float(best_v)))
            U[np.ix_(ext, D)] = False
        self._set_blocks(BlockSet(blocks, X.shape))
        self.A_ = self.blocks_.masks(0).T if blocks else np.zeros((n, 0), bool)
        self.B_ = self.blocks_.masks(1) if blocks else np.zeros((0, m), bool)
        R = (self.A_.astype(int) @ self.B_.astype(int)) > 0
        self.reconstruction_error_ = int(np.sum(R ^ E))
        return self


# ----------------------------------------------------------------------
class FABIA(BaseBlockEstimator):
    """Factor Analysis for Bicluster Acquisition.

    The data (rows = features, columns = samples) are modelled as
    ``X = Lambda Z + noise`` with Laplace priors on both the loadings and the
    factors, which makes both sparse.  Each factor ``i`` gives a bicluster:
    the rows with ``|lambda_i| > thresL`` and the columns with
    ``|z_i| > thresZ`` after scaling ``z_i`` to unit variance.  Biclusters
    are ranked by their information content (here: the explained variance
    of the factor).

    Parameters
    ----------
    n_components : int
        Number of factors (upper bound on the biclusters).
    alpha : float
        Sparseness of the loadings (Laplace prior weight).
    n_iter : int
    thresZ : float
    thresL : float or None
        ``None``: rows whose loading exceeds half of the largest absolute loading.
    center : bool
        Center rows before fitting.
    strategy : {'sequential', 'joint'}
        'joint' fits all factors together as in the original method;
        'sequential' extracts one factor at a time and deflates the data,
        which avoids factors that duplicate each other on small data.
    """

    def __init__(self, n_components=5, alpha=0.1, n_iter=300, thresZ=1.0, thresL=None,
                 center=True, strategy="joint", random_state=None):
        self.strategy = strategy
        self.n_components = n_components
        self.alpha = alpha
        self.n_iter = n_iter
        self.thresZ = thresZ
        self.thresL = thresL
        self.center = center
        self.random_state = random_state

    def _vem(self, Y, p, rng):
        n, l = Y.shape
        L = rng.standard_normal((n, p)) * 0.1
        Psi = np.maximum(Y.var(axis=1), 1e-6)
        xi = np.ones((l, p))
        XX = (Y ** 2).sum(axis=1) / l
        for _ in range(self.n_iter):
            LPsi = (L / Psi[:, None]).T  # p x n
            LPL = LPsi @ L
            Ez = np.zeros((p, l))
            Ezz = np.zeros((p, p))
            for j in range(l):
                M = np.linalg.pinv(LPL + np.diag(1.0 / np.maximum(xi[j], 1e-8)))
                ez = M @ (LPsi @ Y[:, j])
                Ez[:, j] = ez
                Ejj = M + np.outer(ez, ez)
                Ezz += Ejj
                xi[j] = np.sqrt(np.maximum(np.diag(Ejj), 1e-12))
            sxez = Y @ Ez.T / l
            Ezz /= l
            L_new = (sxez - self.alpha * Psi[:, None] * np.sign(L)) @ np.linalg.pinv(Ezz + 1e-8 * np.eye(p))
            # the Laplace prior can push a loading across zero: clip it at zero instead
            L_new[np.sign(L_new) * np.sign(L) < 0] = 0.0
            L = L_new
            Psi = np.maximum(XX - np.sum(L * sxez, axis=1), 1e-6)
        return L, Ez, Psi

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        Y = X - X.mean(axis=1, keepdims=True) if self.center else X.copy()
        n, l = Y.shape
        p = self.n_components
        if self.strategy == "joint":
            L, Ez, Psi = self._vem(Y, p, rng)
        else:  # one factor at a time, deflating the data
            L, Ez = np.zeros((n, p)), np.zeros((p, l))
            R = Y.copy()
            for i in range(p):
                li, zi, Psi = self._vem(R, 1, rng)
                L[:, i], Ez[i] = li[:, 0], zi[0]
                R = R - np.outer(li[:, 0], zi[0])
        sd = Ez.std(axis=1) + 1e-12
        Z = Ez / sd[:, None]
        L = L * sd[None, :]
        self.loadings_, self.factors_, self.noise_var_ = L, Z, Psi
        blocks = []
        for i in range(p):
            thrL = self.thresL if self.thresL is not None else 0.5 * np.abs(L[:, i]).max()
            rows = np.abs(L[:, i]) > thrL
            cols = np.abs(Z[i]) > self.thresZ
            if rows.sum() >= 2 and cols.sum() >= 2:
                info = float((np.outer(L[:, i], Z[i]) ** 2).sum())
                blocks.append(Block((rows, cols), score=info, info={"factor": i}))
        from ..select import remove_contained

        return self._set_blocks(remove_contained(BlockSet(blocks, X.shape)).sorted("score"))


# ----------------------------------------------------------------------
def _soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def _sparse_vec(Xu, w, n_other, sigma2, n_grid=300):
    """Adaptive-lasso update of one singular vector with the lambda chosen by BIC.

    The candidate penalties are the points at which one more entry becomes
    zero (``2|Xu_i|/w_i``), so that the BIC is evaluated at every distinct
    sparsity pattern (a grid of ``n_grid`` of them for long vectors).
    """
    zero_at = np.unique(2 * np.abs(Xu) / np.maximum(w, 1e-12))
    cands = np.concatenate([[0.0], zero_at[:-1] * (1 + 1e-9)])
    if len(cands) > n_grid:
        cands = cands[np.unique(np.linspace(0, len(cands) - 1, n_grid).astype(int))]
    best = None
    for lam in cands:
        v = _soft(Xu, lam * w / 2)
        df = np.count_nonzero(v)
        rss = np.sum((Xu - v) ** 2)
        bic = rss / (n_other * len(Xu) * sigma2) + np.log(n_other * len(Xu)) / (n_other * len(Xu)) * df
        if best is None or bic < best[0]:
            best = (bic, v)
    return best[1]


def _ssvd_layer(X, gamma=2.0, max_iter=50):
    n, m = X.shape
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    u, v = U[:, 0], Vt[0] * s[0]
    dof = max(n * m - n - m, 1)
    sigma2 = max(np.sum((X - s[0] * np.outer(U[:, 0], Vt[0])) ** 2) / dof, 1e-8)
    tiny = 1e-12 * max(s[0], 1e-12)
    wv = np.maximum(np.abs(v), tiny) ** -gamma
    wu = np.maximum(np.abs(u * s[0]), tiny) ** -gamma
    for _ in range(max_iter):
        v_new = _sparse_vec(X.T @ u, wv, n, sigma2)
        if not v_new.any():
            break
        vn = v_new / np.linalg.norm(v_new)
        u_new = _sparse_vec(X @ vn, wu, m, sigma2)
        if not u_new.any():
            break
        un = u_new / np.linalg.norm(u_new)
        if np.allclose(un, u, atol=1e-6) and np.allclose(vn, v / (np.linalg.norm(v) + 1e-12), atol=1e-6):
            u, v = un, v_new
            break
        u, v = un, v_new
    vn = v / (np.linalg.norm(v) + 1e-12)
    d = float(u @ X @ vn)
    return u, vn, d


class SSVD(BaseBlockEstimator):
    """Sparse SVD biclustering, layer by layer.

    Each layer is a rank-one sparse approximation ``d u v^T`` whose
    non-zero entries give the bicluster; the layer is subtracted before the
    next one.  With ``stability=True`` rows and columns are kept only if they
    are selected in at least ``stability_threshold`` of ``n_subsamples``
    random half-subsamples (stability selection as in *s4vd*).
    """

    def __init__(self, n_blocks=3, gamma=2.0, stability=False, n_subsamples=30,
                 stability_threshold=0.6, random_state=None):
        self.n_blocks = n_blocks
        self.gamma = gamma
        self.stability = stability
        self.n_subsamples = n_subsamples
        self.stability_threshold = stability_threshold
        self.random_state = random_state

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        R = X.copy()
        n, m = X.shape
        blocks = []
        for _ in range(self.n_blocks):
            u, v, d = _ssvd_layer(R, self.gamma)
            rows, cols = u != 0, v != 0
            if self.stability:
                pr, pc = np.zeros(n), np.zeros(m)
                cr, cc = np.zeros(n), np.zeros(m)
                for _s in range(self.n_subsamples):
                    si = rng.random(n) < 0.5
                    sj = rng.random(m) < 0.5
                    uu, vv, _ = _ssvd_layer(R[np.ix_(si, sj)], self.gamma)
                    pr[si] += uu != 0
                    cr[si] += 1
                    pc[sj] += vv != 0
                    cc[sj] += 1
                rows = pr / np.maximum(cr, 1) >= self.stability_threshold
                cols = pc / np.maximum(cc, 1) >= self.stability_threshold
            if rows.sum() < 2 or cols.sum() < 2:
                break
            blocks.append(Block((rows, cols), score=abs(d), info={"u": u, "v": v, "d": d}))
            R = R - d * np.outer(u, v)
        return self._set_blocks(BlockSet(blocks, X.shape))


# ----------------------------------------------------------------------
def _bool_prod(factors, shape):
    out = np.zeros(shape, bool)
    for r in range(factors[0].shape[1]):
        t = factors[0][:, r]
        for F in factors[1:]:
            t = np.multiply.outer(t, F[:, r])
        out |= t.astype(bool)
    return out


class BooleanCP(BaseBlockEstimator):
    """Boolean CP decomposition of a binary n-way tensor.

    ``X ~ OR_r (a_r o b_r o c_r ...)``: every rank-one component is a block.
    Factors are updated one entry at a time (Boolean alternating least
    squares): an entry flips if it lowers the number of disagreements.
    Initialised from :class:`WalkNMerge` blocks or randomly.
    """

    _ndim = None

    def __init__(self, rank=3, n_iter=20, init="walk", random_state=None):
        self.rank = rank
        self.n_iter = n_iter
        self.init = init
        self.random_state = random_state

    def fit(self, X, y=None):
        X = self._validate(X)
        T = X != 0
        rng = check_random_state(self.random_state)
        nd = T.ndim
        if self.init == "walk":
            wm = WalkNMerge(random_state=rng.integers(1 << 30)).fit(T)
            init_blocks = list(wm.blocks_.sorted("size"))[: self.rank]
        else:
            init_blocks = []
        F = [np.zeros((n, self.rank), bool) for n in T.shape]
        for r in range(self.rank):
            if r < len(init_blocks):
                for d in range(nd):
                    F[d][:, r] = init_blocks[r].masks[d]
            else:
                for d in range(nd):
                    F[d][:, r] = rng.random(T.shape[d]) < 0.1
        err = np.sum(_bool_prod(F, T.shape) ^ T)
        for _ in range(self.n_iter):
            changed = False
            for d in range(nd):
                for r in range(self.rank):
                    for i in range(T.shape[d]):
                        F[d][i, r] = ~F[d][i, r]
                        e2 = np.sum(_bool_prod(F, T.shape) ^ T)
                        if e2 < err:
                            err, changed = e2, True
                        else:
                            F[d][i, r] = ~F[d][i, r]
            if not changed:
                break
        self.factors_ = F
        self.reconstruction_error_ = int(err)
        blocks = [Block(tuple(F[d][:, r].copy() for d in range(nd)), info={"component": r})
                  for r in range(self.rank) if all(F[d][:, r].any() for d in range(nd))]
        return self._set_blocks(BlockSet(blocks, T.shape))


class WalkNMerge(BaseBlockEstimator):
    """Dense rank-one sub-tensors of a binary tensor by random walks and merging.

    Erdos and Miettinen (2013).  The ones of the tensor are the nodes of a
    graph in which two ones are adjacent if they differ in exactly one
    coordinate.  Random walks from random ones visit dense regions; the
    coordinates visited define a candidate block, which is trimmed to the
    sub-block with density at least ``min_density``.  Candidates are then
    merged while the merged block stays dense enough.
    """

    _ndim = None

    def __init__(self, n_walks=200, walk_length=20, min_density=0.8, min_shape=2,
                 random_state=None):
        self.n_walks = n_walks
        self.walk_length = walk_length
        self.min_density = min_density
        self.min_shape = min_shape
        self.random_state = random_state

    def _trim(self, T, masks):
        masks = [m.copy() for m in masks]
        while True:
            sub = T[np.ix_(*[np.flatnonzero(m) for m in masks])]
            if sub.size == 0:
                return None
            if sub.mean() >= self.min_density:
                return masks
            worst = None
            for d in range(T.ndim):
                if masks[d].sum() <= self.min_shape:
                    continue
                axes = tuple(a for a in range(T.ndim) if a != d)
                dens = sub.mean(axis=axes)
                k = int(np.argmin(dens))
                if worst is None or dens[k] < worst[0]:
                    worst = (dens[k], d, np.flatnonzero(masks[d])[k])
            if worst is None:
                return None
            masks[worst[1]][worst[2]] = False

    def fit(self, X, y=None):
        X = self._validate(X)
        T = X != 0
        rng = check_random_state(self.random_state)
        ones = np.argwhere(T)
        nd = T.ndim
        cands = []
        if len(ones) == 0:
            return self._set_blocks(BlockSet([], T.shape))
        for _ in range(self.n_walks):
            cur = ones[rng.integers(len(ones))].copy()
            visited = [set([c]) for c in cur]
            for _s in range(self.walk_length):
                d = int(rng.integers(nd))
                line = [slice(None) if a == d else cur[a] for a in range(nd)]
                nz = np.flatnonzero(T[tuple(line)])
                if len(nz) == 0:
                    continue
                cur[d] = nz[rng.integers(len(nz))]
                visited[d].add(int(cur[d]))
            masks = []
            for d in range(nd):
                m = np.zeros(T.shape[d], bool)
                m[list(visited[d])] = True
                masks.append(m)
            if any(m.sum() < self.min_shape for m in masks):
                continue
            tm = self._trim(T, masks)
            if tm is not None and all(m.sum() >= self.min_shape for m in tm):
                cands.append(Block(tm))
        cands = list(dict.fromkeys(cands))
        # merge phase
        merged = True
        while merged:
            merged = False
            cands.sort(key=lambda b: -b.size)
            for i in range(len(cands)):
                for j in range(i + 1, len(cands)):
                    u = [a | b for a, b in zip(cands[i].masks, cands[j].masks)]
                    sub = T[np.ix_(*[np.flatnonzero(m) for m in u])]
                    if sub.mean() >= self.min_density:
                        cands[i] = Block(u)
                        cands.pop(j)
                        merged = True
                        break
                if merged:
                    break
        from ..select import remove_contained

        blocks = []
        for b in cands:
            dens = float(T[b.ix()].mean())
            blocks.append(Block(b.masks, score=b.size * dens, info={"density": dens}))
        return self._set_blocks(remove_contained(BlockSet(blocks, T.shape)).sorted("score"))
