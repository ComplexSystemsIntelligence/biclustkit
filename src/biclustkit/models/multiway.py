"""Blocks in n-dimensional arrays (multi-way data).

* :class:`MDMBC` - multidimensional multiblock clustering (Kosztyán, Telcs
  and Abonyi, 2022, Expert Systems with Applications 191:116219), with the
  original hill-climbing search and a population-based (memetic) variant.
* :class:`ClosedNSets` - all closed n-sets (maximal all-ones sub-tensors) with
  minimum sizes, by the enumeration principle of Data-Peeler (Cerf, Besson,
  Robardet and Boulicaut, 2009).
* :class:`TensorBlockModel` - Tucker-type block model with sparse core
  (after Wang and Zeng, 2019, NeurIPS; R package *tensorsparse*).
* :class:`DeltaTrimax` - mean-squared-residue n-clusters (Bhar et al., 2012),
  the n-way extension of Cheng and Church.
"""
from __future__ import annotations

import itertools

import numpy as np

from ..core.base import BaseBlockEstimator, check_random_state
from ..core.block import Block, BlockSet

__all__ = ["MDMBC", "ClosedNSets", "TensorBlockModel", "DeltaTrimax", "slice_density"]


def slice_density(Z, masks, d):
    """Density of ones of every category of dimension ``d`` over the other masks.

    For category ``i`` of dimension ``d`` this is the share of ones in the
    sub-array selected by the masks of all other dimensions with dimension
    ``d`` fixed to ``i``.
    """
    idx = [np.flatnonzero(m) if a != d else np.arange(Z.shape[d]) for a, m in enumerate(masks)]
    if any(len(i) == 0 for a, i in enumerate(idx) if a != d):
        return np.zeros(Z.shape[d])
    sub = Z[np.ix_(*idx)]
    axes = tuple(a for a in range(Z.ndim) if a != d)
    return sub.mean(axis=axes)


def _block_purity(Z, masks):
    sub = Z[np.ix_(*[np.flatnonzero(m) for m in masks])]
    return float(sub.mean()) if sub.size else 0.0


# ======================================================================
class MDMBC(BaseBlockEstimator):
    """Multidimensional multiblock clustering of binary or binarized arrays.

    A block is coded by one binary vector per dimension, the compact
    representation of the original paper.  Starting from random cores, the
    vector of every dimension is re-estimated in random order given the
    others: category ``i`` enters the block if its slice over the rest of the
    block has at least ``min_purity`` ones.  The steps repeat until no vector
    changes; similar blocks are merged (cell Jaccard >= ``merge_threshold``
    and the merged block still pure), small blocks are discarded as noise.

    Parameters
    ----------
    n_cores : int
        Random cores (seeds) per restart.
    min_purity : float
        Minimum share of ones in every slice of a block (``t_r``).
    min_categories : int or tuple
        Minimum number of selected categories per dimension (``n_min``).
    min_size : int
        Minimum number of cells (``N_min``).
    merge_threshold : float
    search : {'hill', 'population'}
        'hill' - the hill-climbing search of the paper; 'population' -
        a memetic search: a population of blocks evolves by per-dimension
        uniform crossover and mutation, every child refined by hill climbing.
    n_init : int
        Restarts; all blocks are pooled before merging.
    value : scalar
        Cells equal to ``value`` count as ones (default 1, or non-zero).
    accept : callable or None
        ``accept(block) -> bool``; lets an expert (or a rule) reject blocks
        during the search, as in interactive evolutionary computation.

    Attributes
    ----------
    blocks_ : BlockSet sorted by size x purity; each block has
        ``info['purity']``.
    """

    _ndim = None

    def __init__(self, n_cores=20, min_purity=0.85, min_categories=2, min_size=4,
                 merge_threshold=0.5, search="hill", n_init=3, max_iter=50,
                 pop_size=30, n_generations=30, mutation_rate=0.02, value=None,
                 accept=None, random_state=None):
        self.n_cores = n_cores
        self.min_purity = min_purity
        self.min_categories = min_categories
        self.min_size = min_size
        self.merge_threshold = merge_threshold
        self.search = search
        self.n_init = n_init
        self.max_iter = max_iter
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.value = value
        self.accept = accept
        self.random_state = random_state

    # --- helpers --------------------------------------------------------
    def _min_cat(self, nd):
        mc = self.min_categories
        return tuple(mc) if np.iterable(mc) else (mc,) * nd

    def _climb(self, Z, masks, rng):
        """Hill climbing: re-estimate each dimension vector until stable."""
        nd = Z.ndim
        masks = [m.copy() for m in masks]
        for _ in range(self.max_iter):
            changed = False
            for d in rng.permutation(nd):
                dens = slice_density(Z, masks, d)
                new = dens >= self.min_purity
                if not new.any():
                    return None
                if not np.array_equal(new, masks[d]):
                    masks[d] = new
                    changed = True
            if not changed:
                break
        return masks

    def _valid(self, Z, masks, mc):
        if masks is None:
            return False
        if any(m.sum() < k for m, k in zip(masks, mc)):
            return False
        if int(np.prod([m.sum() for m in masks])) < self.min_size:
            return False
        return _block_purity(Z, masks) >= self.min_purity

    def _core(self, Z, ones, rng):
        c = ones[rng.integers(len(ones))]
        masks = []
        for d, n in enumerate(Z.shape):
            m = np.zeros(n, bool)
            m[c[d]] = True
            masks.append(m)
        return masks

    def _fitness(self, Z, masks, mc):
        return float(np.prod([m.sum() for m in masks])) if self._valid(Z, masks, mc) else -1.0

    def _population(self, Z, ones, rng, mc):
        nd = Z.ndim
        pop = []
        while len(pop) < self.pop_size:
            m = self._climb(Z, self._core(Z, ones, rng), rng)
            if m is not None:
                pop.append(m)
        fit = np.array([self._fitness(Z, m, mc) for m in pop])
        archive = {}  # every valid block met during the search (keeps diversity)
        for m, f in zip(pop, fit):
            if f > 0:
                archive[Block(m)] = m
        for _ in range(self.n_generations):
            order = np.argsort(-fit)
            parents = [pop[i] for i in order[: max(2, self.pop_size // 2)]]
            children = [[m.copy() for m in p] for p in parents]
            while len(children) < self.pop_size:
                a = parents[rng.integers(len(parents))]
                b = parents[rng.integers(len(parents))]
                child = []
                for d in range(nd):
                    # per-dimension crossover: take the vector of one parent or their union
                    r = rng.random()
                    v = a[d] if r < 0.4 else (b[d] if r < 0.8 else a[d] | b[d])
                    v = v ^ (rng.random(len(v)) < self.mutation_rate)
                    child.append(v)
                child = self._climb(Z, child, rng)
                if child is not None:
                    children.append(child)
                else:
                    children.append(self._climb(Z, self._core(Z, ones, rng), rng) or a)
            pop = children
            fit = np.array([self._fitness(Z, m, mc) for m in pop])
            for m, f in zip(pop, fit):
                if f > 0:
                    archive[Block(m)] = m
        return list(archive.values())

    def fit(self, X, y=None):
        X = self._validate(X)
        Z = (X == self.value) if self.value is not None else (X != 0)
        Z = Z.astype(float)
        rng = check_random_state(self.random_state)
        mc = self._min_cat(Z.ndim)
        ones = np.argwhere(Z > 0)
        cands = []
        if len(ones):
            for _ in range(self.n_init):
                if self.search == "population":
                    cands += self._population(Z, ones, rng, mc)
                else:
                    for _c in range(self.n_cores):
                        m = self._climb(Z, self._core(Z, ones, rng), rng)
                        if self._valid(Z, m, mc):
                            cands.append(m)
        blocks = []
        for m in cands:
            b = Block(m)
            if self.accept is not None and not self.accept(b):
                continue
            blocks.append(b)
        blocks = list(dict.fromkeys(blocks))
        merged = self._merge(Z, blocks)
        out = []
        for b in merged:
            pur = _block_purity(Z, b.masks)
            out.append(Block(b.masks, score=b.size * pur, info={"purity": pur}))
        from ..select import remove_contained

        self.n_candidates_ = len(cands)
        return self._set_blocks(remove_contained(BlockSet(out, Z.shape)).sorted("score"))

    def _merge(self, Z, blocks):
        blocks = sorted(blocks, key=lambda b: -b.size)
        merged = True
        while merged:
            merged = False
            for i in range(len(blocks)):
                for j in range(i + 1, len(blocks)):
                    if blocks[i].jaccard(blocks[j]) >= self.merge_threshold:
                        u = [a | b for a, b in zip(blocks[i].masks, blocks[j].masks)]
                        if _block_purity(Z, u) >= self.min_purity:
                            blocks[i] = Block(u)
                            blocks.pop(j)
                            merged = True
                            break
                if merged:
                    break
        return blocks


# ======================================================================
class ClosedNSets(BaseBlockEstimator):
    """All closed n-sets of a binary n-way array (Data-Peeler principle).

    A closed n-set is an all-ones sub-array that cannot be extended in any
    dimension.  The search keeps, per dimension, the elements already in the
    set (U), the candidates that may still be added (V) and the excluded ones
    (S); a branch is cut when it cannot reach the minimum sizes or when an
    excluded element would extend every set of the branch (closedness test).

    Parameters
    ----------
    min_sizes : int or tuple
        Minimum number of elements per dimension.
    max_patterns : int or None

    Notes
    -----
    Binarize a numeric array with :class:`biclustkit.binarize.ThresholdStack`
    and require several threshold levels in ``min_sizes`` to obtain blocks
    that are robust to the choice of the threshold.
    """

    _ndim = None

    def __init__(self, min_sizes=2, max_patterns=None):
        self.min_sizes = min_sizes
        self.max_patterns = max_patterns

    def fit(self, X, y=None):
        X = self._validate(X)
        T = X != 0
        nd = T.ndim
        mins = tuple(self.min_sizes) if np.iterable(self.min_sizes) else (self.min_sizes,) * nd
        self._count = 0
        found = self._closed(T, list(range(nd)), mins)
        blocks = [Block(m, score=float(np.prod([x.sum() for x in m]))) for m in found]
        return self._set_blocks(BlockSet(list(dict.fromkeys(blocks)), T.shape).sorted("size"))

    def _closed(self, T, dims, mins):
        """Closed n-sets of ``T`` (axes = ``dims`` of the original array)."""
        from .binary import enumerate_concepts

        nd = T.ndim
        if nd == 1:
            m = T.copy()
            return [[m]] if m.sum() >= mins[0] else []
        if nd == 2:
            return [[r, c] for r, c in enumerate_concepts(T, mins[0], mins[1], self.max_patterns)]
        # peel the smallest dimension: enumerate its subsets K, AND the slices
        d = int(np.argmin(T.shape))
        rest = [a for a in range(nd) if a != d]
        sub_mins = [mins[a] for a in rest]
        n_d = T.shape[d]
        out = []

        def closure_d(masks_rest):
            idx = [None] * nd
            for k, a in enumerate(rest):
                idx[a] = np.flatnonzero(masks_rest[k])
            idx[d] = np.arange(n_d)
            sub = T[np.ix_(*idx)]
            return sub.all(axis=tuple(rest))

        def dfs(K, start, TK):
            if self.max_patterns and len(out) >= self.max_patterns:
                return
            if K:
                if TK.sum() == 0:
                    return
                subs = self._closed(TK, rest, sub_mins)
                if not subs:
                    return  # no superset of K can do better (anti-monotone)
                if len(K) >= mins[d]:
                    Km = np.zeros(n_d, bool)
                    Km[K] = True
                    for sm in subs:
                        if np.array_equal(closure_d(sm), Km):
                            masks = [None] * nd
                            for k, a in enumerate(rest):
                                masks[a] = sm[k]
                            masks[d] = Km
                            out.append(masks)
            for k in range(start, n_d):
                slab = np.take(T, k, axis=d)
                dfs(K + [k], k + 1, slab if TK is None else (TK & slab))

        dfs([], 0, None)
        return out


# ======================================================================
class TensorBlockModel(BaseBlockEstimator):
    """Tensor block model: every mode is partitioned, the core holds block means.

    ``X = C x_1 M_1 x_2 M_2 ... + noise`` with membership matrices ``M_d``
    (after Wang and Zeng, 2019).  Estimated by alternating assignment: each
    mode is reassigned given the others, block means are recomputed and
    soft-thresholded by ``lam`` (sparse core).  ``n_clusters`` may be one
    number for every mode, or per mode a number or
    a list of candidates; the combination with the lowest BIC is kept.
    """

    _ndim = None

    def __init__(self, n_clusters=3, lam=0.0, n_init=5, max_iter=50, center=True,
                 random_state=None):
        self.n_clusters = n_clusters
        self.lam = lam
        self.n_init = n_init
        self.max_iter = max_iter
        self.center = center
        self.random_state = random_state

    def _core(self, X, labels, ks):
        nd = X.ndim
        C = np.zeros(ks)
        cnt = np.zeros(ks)
        for idx in itertools.product(*[range(k) for k in ks]):
            sel = [labels[d] == idx[d] for d in range(nd)]
            if all(s.any() for s in sel):
                sub = X[np.ix_(*[np.flatnonzero(s) for s in sel])]
                m = sub.mean()
                shrink = self.lam / (2 * sub.size)
                C[idx] = np.sign(m) * max(abs(m) - shrink, 0.0)
                cnt[idx] = sub.size
        return C, cnt

    def _fit_ks(self, X, ks, rng):
        from sklearn.cluster import KMeans

        nd = X.ndim
        best = None
        for _ in range(self.n_init):
            labels = []
            for d in range(nd):
                unf = np.moveaxis(X, d, 0).reshape(X.shape[d], -1)
                labels.append(KMeans(ks[d], n_init=1, random_state=int(rng.integers(1 << 30))).fit_predict(unf))
            for _it in range(self.max_iter):
                changed = False
                for d in range(nd):
                    C, _ = self._core(X, labels, ks)
                    # expand the core along the other modes
                    E = C
                    for a in range(nd):
                        if a != d:
                            E = np.take(E, labels[a], axis=a)
                    # E has shape ks[d] along d, full along the others
                    Xd = np.moveaxis(X, d, 0).reshape(X.shape[d], -1)
                    Ed = np.moveaxis(E, d, 0).reshape(ks[d], -1)
                    cost = ((Xd[:, None, :] - Ed[None, :, :]) ** 2).sum(axis=2)
                    new = cost.argmin(axis=1)
                    if not np.array_equal(new, labels[d]):
                        labels[d] = new
                        changed = True
                if not changed:
                    break
            C, _ = self._core(X, labels, ks)
            fitted = C
            for a in range(nd):
                fitted = np.take(fitted, labels[a], axis=a)
            rss = float(((X - fitted) ** 2).sum())
            if best is None or rss < best[0]:
                best = (rss, [l.copy() for l in labels], C)
        rss, labels, C = best
        N = X.size
        df = np.count_nonzero(C)
        bic = N * np.log(rss / N + 1e-12) + df * np.log(N)
        return bic, labels, C

    def fit(self, X, y=None):
        X = self._validate(X)
        if self.center:
            X = X - X.mean()
        rng = check_random_state(self.random_state)
        nc = self.n_clusters
        if np.isscalar(nc):
            nc = [nc] * X.ndim
        opts = [np.minimum(np.atleast_1d(k), n) for k, n in zip(nc, X.shape)]
        if len(nc) != X.ndim:
            raise ValueError("n_clusters needs one entry per dimension")
        best = None
        table = []
        for ks in itertools.product(*opts):
            ks = tuple(int(k) for k in ks)
            bic, labels, C = self._fit_ks(X, ks, rng)
            table.append({"clusters": ks, "bic": bic})
            if best is None or bic < best[0]:
                best = (bic, labels, C)
        import pandas as pd

        self.bic_table_ = pd.DataFrame(table)
        self.bic_, self.labels_per_mode_, self.core_ = best
        blocks = []
        for idx in itertools.product(*[range(k) for k in self.core_.shape]):
            if self.core_[idx] != 0:
                masks = [self.labels_per_mode_[d] == idx[d] for d in range(X.ndim)]
                if all(m.any() for m in masks):
                    blocks.append(Block(masks, score=float(abs(self.core_[idx])),
                                        info={"mean": float(self.core_[idx]), "cluster": idx}))
        return self._set_blocks(BlockSet(blocks, X.shape).sorted("score"))


# ======================================================================
def _residue_nd(S):
    nd = S.ndim
    R = S.copy()
    g = S.mean()
    for d in range(nd):
        axes = tuple(a for a in range(nd) if a != d)
        R = R - S.mean(axis=axes, keepdims=True)
    return R + (nd - 1) * g


class DeltaTrimax(BaseBlockEstimator):
    """delta-Trimax: n-clusters with mean squared residue below ``delta``.

    Bhar, Haubrock, Mukhopadhyay, Maulik, Bandyopadhyay and Wingender
    (2012), WABI.  The residue is that of the additive model in every
    dimension (the n-way form of Cheng and Church); multiple node deletion
    (factor ``lam``), single node deletion and node addition are applied in
    every dimension; found n-clusters are masked with random values.
    """

    _ndim = None

    def __init__(self, n_blocks=3, delta=0.5, lam=1.2, min_sizes=2, random_state=None):
        self.n_blocks = n_blocks
        self.delta = delta
        self.lam = lam
        self.min_sizes = min_sizes
        self.random_state = random_state

    def _scores(self, A, masks):
        S = A[np.ix_(*[np.flatnonzero(m) for m in masks])]
        R2 = _residue_nd(S) ** 2
        H = R2.mean()
        per = [R2.mean(axis=tuple(a for a in range(A.ndim) if a != d)) for d in range(A.ndim)]
        return H, per

    def _one(self, A, mins):
        nd = A.ndim
        masks = [np.ones(n, bool) for n in A.shape]
        # multiple node deletion
        for _ in range(1000):
            H, per = self._scores(A, masks)
            if H <= self.delta:
                break
            changed = False
            for d in range(nd):
                idx = np.flatnonzero(masks[d])
                drop = per[d] > self.lam * H
                if drop.any() and (len(idx) - drop.sum()) >= mins[d] and len(idx) > 50:
                    masks[d][idx[drop]] = False
                    changed = True
                    H, per = self._scores(A, masks)
            if not changed:
                break
        # single node deletion
        while True:
            H, per = self._scores(A, masks)
            if H <= self.delta:
                break
            cand = [(per[d].max(), d) for d in range(nd) if masks[d].sum() > mins[d]]
            if not cand:
                break
            _, d = max(cand)
            idx = np.flatnonzero(masks[d])
            masks[d][idx[np.argmax(per[d])]] = False
        # node addition
        for _ in range(100):
            added = False
            H, _ = self._scores(A, masks)
            for d in range(nd):
                for e in np.flatnonzero(~masks[d]):
                    trial = [m.copy() for m in masks]
                    trial[d][e] = True
                    h2, _ = self._scores(A, trial)
                    if h2 <= max(H, self.delta):
                        masks = trial
                        H = h2
                        added = True
            if not added:
                break
        H, _ = self._scores(A, masks)
        return masks, H

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        nd = X.ndim
        mins = tuple(self.min_sizes) if np.iterable(self.min_sizes) else (self.min_sizes,) * nd
        A = X.copy()
        lo, hi = X.min(), X.max()
        blocks = []
        for _ in range(self.n_blocks):
            masks, H = self._one(A, mins)
            if any(m.sum() < k for m, k in zip(masks, mins)):
                break
            blocks.append(Block(masks, score=float(H)))
            ix = np.ix_(*[np.flatnonzero(m) for m in masks])
            A[ix] = rng.uniform(lo, hi, A[ix].shape)
        return self._set_blocks(BlockSet(blocks, X.shape))
