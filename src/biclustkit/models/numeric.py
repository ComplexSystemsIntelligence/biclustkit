"""Biclustering of real-valued matrices.

* :class:`ChengChurch` - mean-squared-residue biclusters (Cheng and Church, 2000).
* :class:`ISA` - Iterative Signature Algorithm (Bergmann, Ihmels and Barkai, 2003).
* :class:`Plaid` - plaid model by binary least squares (Lazzeroni and Owen, 2002;
  Turner, Bailey and Krzanowski, 2005).
* :class:`XMotifs` - conserved gene expression motifs (Murali and Kasif, 2003).
* :class:`LAS` - large average submatrices (Shabalin et al., 2009).
* :class:`UniBic` - trend-preserving biclusters via longest common subsequences
  (Wang et al., 2016; R package *runibic*).
* :class:`QUBIC` - qualitative biclustering (Li et al., 2009).

All are Python re-implementations from the published descriptions.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm

from ..core.base import BaseBlockEstimator, check_random_state
from ..core.block import Block, BlockSet

__all__ = ["ChengChurch", "ISA", "Plaid", "XMotifs", "LAS", "UniBic", "QUBIC"]


def _mask(idx, n):
    m = np.zeros(n, bool)
    m[idx] = True
    return m


# ----------------------------------------------------------------------
class ChengChurch(BaseBlockEstimator):
    """Cheng and Church (2000): biclusters with mean squared residue below ``delta``.

    Multiple node deletion (factor ``alpha``), single node deletion and node
    addition are applied in turn; found biclusters are masked with random
    values before the next search.

    Parameters
    ----------
    n_blocks : int
    delta : float
        Maximum mean squared residue.
    alpha : float
        Multiple-deletion factor (>1).
    inverted_rows : bool
        Also add rows that follow the pattern with inverted sign.
    """

    def __init__(self, n_blocks=5, delta=0.5, alpha=1.2, inverted_rows=False, random_state=None):
        self.n_blocks = n_blocks
        self.delta = delta
        self.alpha = alpha
        self.inverted_rows = inverted_rows
        self.random_state = random_state

    @staticmethod
    def _scores(A, rows, cols):
        S = A[np.ix_(rows, cols)]
        rm = S.mean(axis=1, keepdims=True)
        cm = S.mean(axis=0, keepdims=True)
        g = S.mean()
        R = (S - rm - cm + g) ** 2
        return R.mean(), R.mean(axis=1), R.mean(axis=0)

    def _one(self, A):
        n, m = A.shape
        rows, cols = np.ones(n, bool), np.ones(m, bool)
        # multiple node deletion
        while True:
            H, dr, dc = self._scores(A, rows, cols)
            if H <= self.delta:
                break
            changed = False
            ri = np.flatnonzero(rows)
            if rows.sum() > 100:
                drop = dr > self.alpha * H
                if drop.any() and drop.sum() < len(ri):
                    rows[ri[drop]] = False
                    changed = True
            H, dr, dc = self._scores(A, rows, cols)
            ci = np.flatnonzero(cols)
            if cols.sum() > 100:
                drop = dc > self.alpha * H
                if drop.any() and drop.sum() < len(ci):
                    cols[ci[drop]] = False
                    changed = True
            if not changed:
                break
        # single node deletion
        while True:
            H, dr, dc = self._scores(A, rows, cols)
            if H <= self.delta or (rows.sum() <= 2 and cols.sum() <= 2):
                break
            ri, ci = np.flatnonzero(rows), np.flatnonzero(cols)
            if dr.max() >= dc.max() and rows.sum() > 2:
                rows[ri[np.argmax(dr)]] = False
            elif cols.sum() > 2:
                cols[ci[np.argmax(dc)]] = False
            else:
                rows[ri[np.argmax(dr)]] = False
        # node addition
        while True:
            added = False
            S = A[np.ix_(rows, cols)]
            rm = S.mean(axis=1)
            cm = S.mean(axis=0)
            g = S.mean()
            H = np.mean((S - rm[:, None] - cm[None, :] + g) ** 2)
            # columns
            Ac = A[rows]
            cmean_all = Ac.mean(axis=0)
            res_c = ((Ac - rm[:, None] - cmean_all[None, :] + g) ** 2).mean(axis=0)
            add_c = (~cols) & (res_c <= H)
            if add_c.any():
                cols |= add_c
                added = True
                S = A[np.ix_(rows, cols)]
                cm = S.mean(axis=0)
                rm = S.mean(axis=1)
                g = S.mean()
                H = np.mean((S - rm[:, None] - cm[None, :] + g) ** 2)
            Ar = A[:, cols]
            rmean_all = Ar.mean(axis=1)
            res_r = ((Ar - rmean_all[:, None] - cm[None, :] + g) ** 2).mean(axis=1)
            add_r = (~rows) & (res_r <= H)
            if self.inverted_rows:
                res_i = ((-Ar + rmean_all[:, None] - cm[None, :] + g) ** 2).mean(axis=1)
                add_r |= (~rows) & (res_i <= H)
            if add_r.any():
                rows |= add_r
                added = True
            if not added:
                break
        H, _, _ = self._scores(A, rows, cols)
        return rows, cols, H

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        A = X.copy()
        lo, hi = X.min(), X.max()
        blocks = []
        for _ in range(self.n_blocks):
            rows, cols, H = self._one(A)
            if rows.sum() < 2 or cols.sum() < 2:
                break
            blocks.append(Block((rows.copy(), cols.copy()), score=float(H)))
            A[np.ix_(rows, cols)] = rng.uniform(lo, hi, (rows.sum(), cols.sum()))
        return self._set_blocks(BlockSet(blocks, X.shape))


# ----------------------------------------------------------------------
class ISA(BaseBlockEstimator):
    """Iterative Signature Algorithm.

    Rows and columns are standardised separately (``Er``, ``Ec``).  From a
    random row seed the column scores ``Er.T @ r`` and row scores
    ``Ec @ c`` are thresholded alternately at ``thr_col`` and ``thr_row``
    standard deviations until a fixed point (module) is reached.  Modules
    found from many seeds are de-duplicated.
    """

    def __init__(self, thr_row=1.5, thr_col=1.5, n_seeds=100, max_iter=50, direction="up",
                 min_rows=3, min_cols=2, merge_threshold=0.8, random_state=None):
        self.thr_row = thr_row
        self.thr_col = thr_col
        self.n_seeds = n_seeds
        self.max_iter = max_iter
        self.direction = direction
        self.min_rows = min_rows
        self.min_cols = min_cols
        self.merge_threshold = merge_threshold
        self.random_state = random_state

    @staticmethod
    def _thr(v, t, direction):
        z = (v - v.mean()) / (v.std() + 1e-12)
        if direction == "up":
            keep = z > t
        elif direction == "down":
            keep = z < -t
        else:
            keep = np.abs(z) > t
        return np.where(keep, z, 0.0)

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        Er = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-12)
        Ec = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-12)
        n, m = X.shape
        found = []
        for _ in range(self.n_seeds):
            r = (rng.random(n) < max(self.min_rows, 0.05 * n) / n).astype(float)
            prev = None
            for _ in range(self.max_iter):
                c = self._thr(Er.T @ r, self.thr_col, self.direction)
                r = self._thr(Ec @ c, self.thr_row, self.direction)
                key = (r != 0).tobytes() + (c != 0).tobytes()
                if key == prev:
                    break
                prev = key
            rows, cols = r != 0, c != 0
            if rows.sum() >= self.min_rows and cols.sum() >= self.min_cols:
                found.append(Block((rows, cols), score=float(np.abs(X[np.ix_(rows, cols)]).mean())))
        from ..select import merge_similar, remove_contained

        bs = BlockSet(list(dict.fromkeys(found)), X.shape)
        bs = remove_contained(merge_similar(bs, self.merge_threshold)) if len(bs) else bs
        return self._set_blocks(bs)


# ----------------------------------------------------------------------
class Plaid(BaseBlockEstimator):
    """Plaid model: the data as a sum of overlapping layers ``mu + alpha_i + beta_j``.

    Layers are added one at a time (binary least squares of Turner et al.,
    2005).  A layer is kept only if its sum of squares exceeds that of the
    best layer fitted to ``n_shuffles`` row-wise permutations of the
    residual (the significance test of the original method).  Rows and
    columns whose share of variance explained by the layer is below
    ``release`` are released from it.
    """

    def __init__(self, n_blocks=5, fit_background=True, row_effects=True, col_effects=True,
                 n_iter=20, n_shuffles=3, min_rows=2, min_cols=2, release=0.5, random_state=None):
        self.n_blocks = n_blocks
        self.fit_background = fit_background
        self.row_effects = row_effects
        self.col_effects = col_effects
        self.n_iter = n_iter
        self.n_shuffles = n_shuffles
        self.min_rows = min_rows
        self.min_cols = min_cols
        self.release = release
        self.random_state = random_state

    def _layer_params(self, Z, rows, cols):
        S = Z[np.ix_(rows, cols)]
        mu = S.mean()
        a = S.mean(axis=1) - mu if self.row_effects else np.zeros(rows.sum())
        b = S.mean(axis=0) - mu if self.col_effects else np.zeros(cols.sum())
        return mu, a, b

    def _iterate(self, Z, rows, cols):
        n, m = Z.shape
        for _ in range(self.n_iter):
            if rows.sum() < self.min_rows or cols.sum() < self.min_cols:
                return None
            mu, a, b = self._layer_params(Z, rows, cols)
            A = np.zeros(n)
            A[rows] = a
            B = np.zeros(m)
            B[cols] = b
            theta = mu + A[:, None] + B[None, :]
            gain = 2 * Z * theta - theta ** 2
            new_rows = gain[:, cols].sum(axis=1) > 0
            new_cols = gain[new_rows].sum(axis=0) > 0 if new_rows.any() else cols.copy()
            if new_rows.sum() < self.min_rows or new_cols.sum() < self.min_cols:
                return None
            # release rows / columns poorly explained by the layer
            mu, a, b = self._layer_params(Z, new_rows, new_cols)
            S = Z[np.ix_(new_rows, new_cols)]
            th = mu + a[:, None] + b[None, :]
            r2r = 1 - ((S - th) ** 2).sum(axis=1) / ((S ** 2).sum(axis=1) + 1e-12)
            r2c = 1 - ((S - th) ** 2).sum(axis=0) / ((S ** 2).sum(axis=0) + 1e-12)
            ri, ci = np.flatnonzero(new_rows), np.flatnonzero(new_cols)
            new_rows[ri[r2r < self.release]] = False
            new_cols[ci[r2c < self.release]] = False
            if np.array_equal(new_rows, rows) and np.array_equal(new_cols, cols):
                break
            rows, cols = new_rows, new_cols
        if rows.sum() < self.min_rows or cols.sum() < self.min_cols:
            return None
        mu, a, b = self._layer_params(Z, rows, cols)
        theta = mu + a[:, None] + b[None, :]
        return rows, cols, mu, a, b, float((theta ** 2).sum())

    def _fit_layer(self, Z, rng):
        n, m = Z.shape
        starts = []
        try:
            u, s, vt = np.linalg.svd(Z, full_matrices=False)
            for comp in range(min(3, len(s))):
                for sign in (1, -1):
                    uu, vv = sign * u[:, comp], sign * vt[comp]
                    starts.append((uu >= np.quantile(uu, 0.85), vv >= np.quantile(vv, 0.85)))
        except np.linalg.LinAlgError:  # pragma: no cover
            pass
        for _ in range(2):
            starts.append((rng.random(n) < 0.15, rng.random(m) < 0.15))
        best = None
        for rows, cols in starts:
            res = self._iterate(Z, rows.copy(), cols.copy())
            if res is not None and (best is None or res[5] > best[5]):
                best = res
        return best

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        Z = X - X.mean() if self.fit_background else X.copy()
        blocks = []
        for _ in range(self.n_blocks):
            res = self._fit_layer(Z, rng)
            if res is None:
                break
            rows, cols, mu, a, b, ss = res
            # significance by shuffles
            null = []
            for _s in range(self.n_shuffles):
                Zs = np.apply_along_axis(rng.permutation, 1, Z)
                r = self._fit_layer(Zs, rng)
                null.append(r[5] if r is not None else 0.0)
            if null and ss <= max(null):
                break
            blocks.append(Block((rows, cols), score=ss, info={"mu": mu, "alpha": a, "beta": b}))
            Z[np.ix_(rows, cols)] -= mu + a[:, None] + b[None, :]
        return self._set_blocks(BlockSet(blocks, X.shape))


# ----------------------------------------------------------------------
class XMotifs(BaseBlockEstimator):
    """xMOTIFs: rows (genes) with a conserved state over a subset of columns (samples).

    Input should be discretized (e.g. :class:`biclustkit.binarize.Discretizer`).
    For ``n_seeds`` seed columns and ``n_sets`` random discriminating sets of
    ``set_size`` columns, rows whose state is identical on the seed and the
    set are selected; the motif columns are those where all selected rows
    keep that state.  The largest motif is reported and its rows removed.
    """

    def __init__(self, n_blocks=5, n_seeds=10, n_sets=100, set_size=3, alpha=0.05, min_rows=2,
                 random_state=None):
        self.n_blocks = n_blocks
        self.n_seeds = n_seeds
        self.n_sets = n_sets
        self.set_size = set_size
        self.alpha = alpha
        self.min_rows = min_rows
        self.random_state = random_state

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        n, m = X.shape
        active = np.ones(n, bool)
        blocks = []
        for _ in range(self.n_blocks):
            best = None
            for c in rng.choice(m, min(self.n_seeds, m), replace=False):
                for _s in range(self.n_sets):
                    D = rng.choice(m, min(self.set_size, m), replace=False)
                    rows = active & np.all(X[:, D] == X[:, [c]], axis=1)
                    if rows.sum() < self.min_rows:
                        continue
                    cols = np.all(X[rows] == X[rows, c][:, None], axis=0)
                    if cols.sum() < self.alpha * m:
                        continue
                    sz = rows.sum() * cols.sum()
                    if best is None or sz > best[2]:
                        best = (rows.copy(), cols.copy(), sz)
            if best is None:
                break
            blocks.append(Block((best[0], best[1]), score=float(best[2])))
            active &= ~best[0]
            if active.sum() < self.min_rows:
                break
        return self._set_blocks(BlockSet(blocks, X.shape))


# ----------------------------------------------------------------------
def _las_score(k, l, avg, n, m):
    lc = (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
          + gammaln(m + 1) - gammaln(l + 1) - gammaln(m - l + 1))
    return -(lc + norm.logsf(avg * np.sqrt(k * l)))


class LAS(BaseBlockEstimator):
    """Large Average Submatrices: blocks whose average is improbably large.

    Shabalin, Weigman, Perou and Nobel (2009), Annals of Applied Statistics.
    The score is minus the log of a Bonferroni-corrected Gaussian tail
    probability; rows and columns are updated alternately, the block is
    subtracted and the search repeated.  Standardize the data first.
    """

    def __init__(self, n_blocks=5, n_starts=20, max_iter=50, random_state=None):
        self.n_blocks = n_blocks
        self.n_starts = n_starts
        self.max_iter = max_iter
        self.random_state = random_state

    def _search(self, Y, rng):
        n, m = Y.shape
        best = (-np.inf, None, None)
        for _ in range(self.n_starts):
            k, l = int(rng.integers(2, max(3, n // 4))), int(rng.integers(2, max(3, m // 4)))
            cols = rng.choice(m, l, replace=False)
            rows = None
            for _it in range(self.max_iter):
                rs = Y[:, cols].sum(axis=1)
                order = np.argsort(-rs)
                cum = np.cumsum(rs[order])
                ks = np.arange(1, n + 1)
                sc = _las_score(ks, len(cols), cum / (ks * len(cols)), n, m)
                k = int(np.argmax(sc[1:]) + 2)
                new_rows = order[:k]
                cs = Y[new_rows].sum(axis=0)
                order = np.argsort(-cs)
                cum = np.cumsum(cs[order])
                ls = np.arange(1, m + 1)
                sc = _las_score(len(new_rows), ls, cum / (len(new_rows) * ls), n, m)
                l = int(np.argmax(sc[1:]) + 2)
                new_cols = order[:l]
                if rows is not None and set(new_rows) == set(rows) and set(new_cols) == set(cols):
                    break
                rows, cols = new_rows, new_cols
            avg = Y[np.ix_(rows, cols)].mean()
            s = _las_score(len(rows), len(cols), avg, n, m)
            if s > best[0]:
                best = (s, rows, cols)
        return best

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        Y = X.copy()
        n, m = X.shape
        blocks = []
        for _ in range(self.n_blocks):
            s, rows, cols = self._search(Y, rng)
            if rows is None or s <= 0:
                break
            avg = Y[np.ix_(rows, cols)].mean()
            blocks.append(Block((_mask(rows, n), _mask(cols, m)), score=float(s), info={"average": avg}))
            Y[np.ix_(rows, cols)] -= avg
        return self._set_blocks(BlockSet(blocks, X.shape))


# ----------------------------------------------------------------------
def _lis(seq):
    """Indices of one longest strictly increasing subsequence (patience sorting)."""
    import bisect

    tails, tails_idx, prev = [], [], [-1] * len(seq)
    for i, x in enumerate(seq):
        k = bisect.bisect_left(tails, x)
        if k == len(tails):
            tails.append(x)
            tails_idx.append(i)
        else:
            tails[k] = x
            tails_idx[k] = i
        prev[i] = tails_idx[k - 1] if k else -1
    out, i = [], tails_idx[-1] if tails_idx else -1
    while i >= 0:
        out.append(i)
        i = prev[i]
    return out[::-1]


def lcs_order(pattern, pos_row):
    """Longest common subsequence of a column ``pattern`` and a row ordering.

    Row orderings are permutations, so the LCS equals the longest increasing
    subsequence of the positions of the pattern columns in that row.
    """
    pattern = np.asarray(pattern)
    idx = _lis(list(pos_row[pattern]))
    return pattern[idx]


class UniBic(BaseBlockEstimator):
    """Trend-preserving biclusters from the longest common subsequence of row orderings.

    Wang, Li, Robinson and Huang (2016), Scientific Reports; R/Bioconductor
    package *runibic*.  Every row is represented by the order of its column
    ranks.  For seed row pairs the longest common subsequence (LCS) gives a
    column pattern; the bicluster collects the rows that follow the pattern
    on at least ``consistency`` of its columns.  Rows following the reversed
    pattern can be included (negative correlation).
    """

    def __init__(self, n_blocks=5, n_seeds=30, min_cols=4, min_rows=3, consistency=0.9,
                 include_reverse=False, random_state=None):
        self.n_blocks = n_blocks
        self.n_seeds = n_seeds
        self.min_cols = min_cols
        self.min_rows = min_rows
        self.consistency = consistency
        self.include_reverse = include_reverse
        self.random_state = random_state

    def _extend(self, pat, rows, pos, m):
        """Add columns whose order relative to the pattern is consistent in the rows."""
        pat = list(pat)
        P = pos[np.asarray(rows)]
        changed = True
        while changed:
            changed = False
            for c in range(m):
                if c in pat:
                    continue
                d = np.sign(P[:, [c]] - P[:, pat])  # rows x pattern
                agree = np.maximum((d > 0).mean(axis=0), (d < 0).mean(axis=0))
                if agree.min() >= self.consistency:
                    pat.append(c)
                    changed = True
            if changed:  # re-sort the pattern by the mean position in the rows
                pat = sorted(pat, key=lambda c: P[:, c].mean())
        return np.asarray(pat)

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        n, m = X.shape
        orders = np.argsort(X, axis=1, kind="stable")
        pos = np.argsort(orders, axis=1)
        # seed pairs ranked by the length of their LCS
        all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if len(all_pairs) > 20000:
            sel = rng.choice(len(all_pairs), 20000, replace=False)
            all_pairs = [all_pairs[k] for k in sel]
        lens = np.array([len(lcs_order(orders[i], pos[j])) for i, j in all_pairs])
        seeds = np.argsort(-lens)[: self.n_seeds]
        cands = []
        for s_ in seeds:
            i, j = all_pairs[s_]
            pat = lcs_order(orders[i], pos[j])
            rows = [i, j]
            states = []
            while True:
                if len(rows) >= self.min_rows:
                    states.append((len(rows) * len(pat), list(rows), pat))
                rest = np.setdiff1d(np.arange(n), rows)
                if not len(rest):
                    break
                ls = np.array([len(lcs_order(pat, pos[r])) for r in rest])
                k = int(np.argmax(ls))
                new_pat = lcs_order(pat, pos[rest[k]])
                if len(new_pat) < self.min_cols:
                    break
                rows.append(int(rest[k]))
                pat = new_pat
            if not states:
                continue
            _, rows, pat = max(states, key=lambda t: t[0])
            pat = self._extend(pat, rows, pos, m)
            if len(pat) < self.min_cols:
                continue
            ok = None
            for _ in range(5):
                lis = [set(lcs_order(pat, pos[r]).tolist()) for r in range(n)]
                if self.include_reverse:
                    rev = [set(lcs_order(pat[::-1], pos[r]).tolist()) for r in range(n)]
                    lis = [a if len(a) >= len(b) else b for a, b in zip(lis, rev)]
                ok = np.array([len(l) >= self.consistency * len(pat) for l in lis])
                if ok.sum() < self.min_rows:
                    break
                frac = np.array([np.mean([c in lis[r] for r in np.flatnonzero(ok)]) for c in pat])
                new_pat = pat[frac >= self.consistency]
                if len(new_pat) == len(pat) or len(new_pat) < self.min_cols:
                    break
                pat = new_pat
            if ok is not None and ok.sum() >= self.min_rows and len(pat) >= self.min_cols:
                cands.append(Block((ok, _mask(pat, m)), score=float(ok.sum() * len(pat)),
                                   info={"pattern": pat}))
        from ..select import greedy_tiling

        bs = BlockSet(list(dict.fromkeys(cands)), X.shape).sorted("score")
        bs = greedy_tiling(bs, k=self.n_blocks) if len(bs) else bs
        return self._set_blocks(bs)


# ----------------------------------------------------------------------
class QUBIC(BaseBlockEstimator):
    """Qualitative biclustering.

    Li, Ma, Tang, Paterson and Xu (2009), Nucleic Acids Research; R package
    *QUBIC*.  Each row is coded qualitatively: values in its lowest
    ``q`` quantile are -1, in its highest ``q`` quantile +1, the rest 0.
    Seeds are row pairs sharing many equal non-zero labels; a seed grows by
    adding the row that keeps the block largest while at least
    ``consistency`` of the cells of every column agree with the seed label.
    """

    def __init__(self, n_blocks=5, q=0.06, consistency=0.95, min_rows=3, min_cols=3,
                 n_seeds=None, overlap=0.5):
        self.n_blocks = n_blocks
        self.q = q
        self.consistency = consistency
        self.min_rows = min_rows
        self.min_cols = min_cols
        self.n_seeds = n_seeds
        self.overlap = overlap

    @staticmethod
    def qualitative(X, q):
        lo = np.quantile(X, q, axis=1, keepdims=True)
        hi = np.quantile(X, 1 - q, axis=1, keepdims=True)
        D = np.zeros(X.shape, dtype=np.int8)
        D[X <= lo] = -1
        D[X >= hi] = 1
        return D

    def fit(self, X, y=None):
        X = self._validate(X)
        D = self.qualitative(X, self.q)
        n, m = D.shape
        # edge weights: number of equal non-zero labels
        P, N = (D > 0).astype(np.int32), (D < 0).astype(np.int32)
        Wt = P @ P.T + N @ N.T
        np.fill_diagonal(Wt, 0)
        iu = np.triu_indices(n, 1)
        order = np.argsort(-Wt[iu])
        n_seeds = self.n_seeds or min(len(order), 10 * n)
        blocks, covered = [], np.zeros(n, int)
        for e in order[:n_seeds]:
            if len(blocks) >= self.n_blocks:
                break
            i, j = iu[0][e], iu[1][e]
            if covered[i] and covered[j]:
                continue
            cols = (D[i] != 0) & (D[i] == D[j])
            if cols.sum() < self.min_cols:
                continue
            rows = [i, j]
            label = D[i]
            while True:
                rest = np.setdiff1d(np.arange(n), rows)
                if not len(rest):
                    break
                agree = (D[np.ix_(rest, np.flatnonzero(cols))] == label[cols])
                best_r, best_keep, best_cols = None, -1, None
                cur_val = min(len(rows), cols.sum())
                ci = np.flatnonzero(cols)
                base = np.array([(D[rows, c] == label[c]).sum() for c in ci])
                for k, r in enumerate(rest):
                    cnt = base + agree[k]
                    newc = cols.copy()
                    newc[ci] = cnt >= self.consistency * (len(rows) + 1)
                    keep = newc.sum()
                    if keep > best_keep:
                        best_r, best_keep, best_cols = r, keep, newc
                if best_r is not None and (best_keep < self.min_cols or
                                           min(len(rows) + 1, best_keep) < cur_val):
                    best_r = None
                if best_r is None:
                    break
                rows.append(best_r)
                cols = best_cols
            if len(rows) >= self.min_rows and cols.sum() >= self.min_cols:
                rm = _mask(rows, n)
                if any(rm[b.masks[0]].sum() > self.overlap * rm.sum() and
                       (b.masks[1] & cols).sum() > self.overlap * cols.sum() for b in blocks):
                    continue
                blocks.append(Block((rm, cols.copy()), score=float(min(rm.sum(), cols.sum()))))
                covered[rm] += 1
        return self._set_blocks(BlockSet(blocks, X.shape))
