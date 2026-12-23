"""Block discovery in binary data: exact enumeration and binary-specific heuristics.

On a 0/1 matrix an all-ones bicluster that cannot be extended is at the
same time a *closed itemset* (its columns), a *formal concept* (rows =
extent, columns = intent) and a *rank-one Boolean factor*.  Király et al.
(2014) used this equivalence to unify biclustering and closed pattern
mining; the estimators below share one enumeration engine.

* :class:`ClosedBiclusters` - all inclusion-maximal all-ones biclusters
  (formal concepts) with minimum sizes, by the Close-by-One scheme.
* :class:`Bimax` - the divide-and-conquer algorithm of Prelic et al. (2006).
* :class:`BiBit` - bit-pattern biclustering (Rodriguez-Baena et al., 2011).
* :class:`BitTable` - frequent closed itemsets by bit-table matrix products
  (Király, Gyenesei and Abonyi, 2014).
* :class:`FCPMiner` - closed patterns in -1/0/1 data with oppositely changing
  values and pattern aggregation (Király, Laiho, Abonyi and Gyenesei, 2014).
* :class:`IBBiG` - iterative binary biclustering with an entropy-weighted
  score and a genetic search (after Gusenleitner et al., 2012).
"""
from __future__ import annotations

import numpy as np

from ..core.base import BaseBlockEstimator, check_random_state
from ..core.block import Block, BlockSet

__all__ = ["ClosedBiclusters", "Bimax", "BiBit", "BitTable", "FCPMiner", "IBBiG", "enumerate_concepts"]


def _popcount(x: int) -> int:
    return bin(x).count("1")


def _bits_to_mask(x: int, n: int) -> np.ndarray:
    return np.array([(x >> i) & 1 for i in range(n)], dtype=bool)


def enumerate_concepts(B, min_rows=1, min_cols=1, max_patterns=None):
    """Close-by-One enumeration of the formal concepts of a binary matrix.

    Returns a list of (row_mask, col_mask) for every concept whose extent
    has at least ``min_rows`` rows and whose intent at least ``min_cols``
    columns.  Rows and columns are encoded as Python integers (bit sets),
    which keeps the closure test a handful of integer operations.
    """
    B = np.asarray(B).astype(bool)
    n, m = B.shape
    ext = [int("".join("1" if v else "0" for v in B[::-1, j]), 2) if n else 0 for j in range(m)]
    full = (1 << n) - 1

    def closure(extent):
        intent = 0
        for j in range(m):
            if ext[j] & extent == extent:
                intent |= 1 << j
        return intent

    out = []
    stack = [(full, closure(full), 0)]
    while stack:
        extent, intent, start = stack.pop()
        if _popcount(intent) >= min_cols and _popcount(extent) >= min_rows:
            out.append((extent, intent))
            if max_patterns and len(out) >= max_patterns:
                break
        children = []
        for j in range(start, m):
            if (intent >> j) & 1:
                continue
            new_ext = extent & ext[j]
            if _popcount(new_ext) < min_rows:
                continue
            new_int = closure(new_ext)
            low = (1 << j) - 1
            if (new_int & low) == (intent & low):
                children.append((new_ext, new_int, j + 1))
        stack.extend(reversed(children))
    return [(_bits_to_mask(e, n), _bits_to_mask(i, m)) for e, i in out]


class ClosedBiclusters(BaseBlockEstimator):
    """All maximal all-ones biclusters (formal concepts) with minimum sizes.

    Parameters
    ----------
    min_rows, min_cols : int
        Minimum extent (support) and intent size.
    max_biclusters : int or None
        Stop after this many patterns.
    """

    def __init__(self, min_rows=2, min_cols=2, max_biclusters=None):
        self.min_rows = min_rows
        self.min_cols = min_cols
        self.max_biclusters = max_biclusters

    def fit(self, X, y=None):
        X = self._validate(X)
        pats = enumerate_concepts(X != 0, self.min_rows, self.min_cols, self.max_biclusters)
        blocks = [Block((r, c), score=float(r.sum() * c.sum())) for r, c in pats]
        return self._set_blocks(BlockSet(blocks, X.shape).sorted("size"))


class Bimax(BaseBlockEstimator):
    """Bimax: divide-and-conquer search for inclusion-maximal all-ones biclusters.

    Prelic et al. (2006), Bioinformatics 22(9):1122-1129.  The result is the
    set of maximal biclusters with at least ``min_rows`` rows and ``min_cols``
    columns (identical to :class:`ClosedBiclusters` with the same limits).
    """

    def __init__(self, min_rows=2, min_cols=2, max_biclusters=None):
        self.min_rows = min_rows
        self.min_cols = min_cols
        self.max_biclusters = max_biclusters

    def fit(self, X, y=None):
        X = self._validate(X)
        E = X != 0
        n, m = E.shape
        found = []
        seen = set()
        # stack of (row index array, column index array, mandatory column sets)
        stack = [(np.arange(n), np.arange(m), [])]
        while stack:
            if self.max_biclusters and len(found) >= self.max_biclusters:
                break
            R, C, Z = stack.pop()
            if len(R) < self.min_rows or len(C) < self.min_cols:
                continue
            sub = E[np.ix_(R, C)]
            # reduce: rows with at least one 1 and touching every mandatory set
            keep = sub.any(axis=1)
            for Zs in Z:
                zc = np.isin(C, Zs)
                keep &= sub[:, zc].any(axis=1)
            R, sub = R[keep], sub[keep]
            if len(R) < self.min_rows:
                continue
            if sub.all():
                key = (R.tobytes(), C.tobytes())
                if key not in seen:
                    seen.add(key)
                    found.append((R, C))
                continue
            counts = sub.sum(axis=1)
            cand = np.flatnonzero((counts > 0) & (counts < len(C)))
            r = cand[0] if len(cand) else int(np.argmax(counts))
            cu_mask = sub[r]
            CU, CV = C[cu_mask], C[~cu_mask]
            in_u = sub[:, cu_mask].any(axis=1)
            in_v = sub[:, ~cu_mask].any(axis=1)
            RU, RS, RV = R[in_u & ~in_v], R[in_u & in_v], R[~in_u & in_v]
            # V part
            if len(RS) == 0 and len(RV):
                stack.append((RV, CV, Z))
            elif len(RS):
                stack.append((np.concatenate([RS, RV]), C, Z + [CV]))
            # U part
            if len(RU):
                stack.append((np.concatenate([RU, RS]), CU, Z))
        blocks = []
        for R, C in found:
            rm = np.zeros(n, bool)
            rm[R] = True
            cm = np.zeros(m, bool)
            cm[C] = True
            blocks.append(Block((rm, cm), score=float(len(R) * len(C))))
        return self._set_blocks(BlockSet(blocks, X.shape).sorted("size"))


class BiBit(BaseBlockEstimator):
    """BiBit: biclusters generated from the AND-pattern of every pair of rows.

    Rodriguez-Baena, Perez-Pulido and Aguilar-Ruiz (2011), Bioinformatics
    27(19):2738-2745.  Each pair of rows defines a column pattern; all rows
    containing the pattern form the bicluster.
    """

    def __init__(self, min_rows=2, min_cols=2):
        self.min_rows = min_rows
        self.min_cols = min_cols

    def fit(self, X, y=None):
        X = self._validate(X)
        E = X != 0
        n, m = E.shape
        seen, blocks = set(), []
        for i in range(n):
            for j in range(i + 1, n):
                p = E[i] & E[j]
                if p.sum() < self.min_cols:
                    continue
                key = p.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                rows = (E[:, p]).all(axis=1)
                if rows.sum() >= self.min_rows:
                    blocks.append(Block((rows, p.copy()), score=float(rows.sum() * p.sum())))
        # keep unique biclusters
        uniq = list(dict.fromkeys(blocks))
        return self._set_blocks(BlockSet(uniq, X.shape).sorted("size"))


class BitTable(BaseBlockEstimator):
    """Frequent closed itemsets / biclusters by bit-table matrix products.

    Király, Gyenesei and Abonyi (2014), The Scientific World Journal,
    870406.  Candidate itemsets of a level are the rows of a 0/1 matrix ``P``;
    their supports are obtained at once from the product ``B @ P.T``, and an
    itemset is closed when the AND of its supporting transactions adds no
    item.  Rows of the data are transactions, columns are items.
    """

    def __init__(self, min_support=2, min_items=2, max_len=None):
        self.min_support = min_support
        self.min_items = min_items
        self.max_len = max_len

    def fit(self, X, y=None):
        X = self._validate(X)
        Bt = (X != 0).astype(np.int32)
        n, m = Bt.shape
        supp1 = Bt.sum(axis=0)
        items = np.flatnonzero(supp1 >= self.min_support)
        level = [np.array([j]) for j in items]
        closed = {}
        k = 1
        while level:
            P = np.zeros((len(level), m), dtype=np.int32)
            for r, its in enumerate(level):
                P[r, its] = 1
            hits = (Bt @ P.T) == P.sum(axis=1)  # n x n_cand: transaction contains itemset
            supp = hits.sum(axis=0)
            frequent = [(its, hits[:, c]) for c, its in enumerate(level) if supp[c] >= self.min_support]
            for its, rows in frequent:
                clo = Bt[rows].all(axis=0)
                if clo.sum() >= self.min_items:
                    closed[clo.tobytes()] = (rows, clo)
            if self.max_len and k >= self.max_len:
                break
            # Apriori join on prefix
            freq_sets = [tuple(its) for its, _ in frequent]
            fs = set(freq_sets)
            nxt = []
            for a in range(len(freq_sets)):
                for b in range(a + 1, len(freq_sets)):
                    x, y_ = freq_sets[a], freq_sets[b]
                    if x[:-1] == y_[:-1]:
                        cand = tuple(sorted(set(x) | set(y_)))
                        if all(tuple(c for c in cand if c != d) in fs for d in cand):
                            nxt.append(np.array(cand))
            level = nxt
            k += 1
        blocks = [Block((rows.astype(bool), clo.astype(bool)), score=float(rows.sum() * clo.sum()))
                  for rows, clo in closed.values()]
        return self._set_blocks(BlockSet(blocks, X.shape).sorted("size"))


class FCPMiner(BaseBlockEstimator):
    """Closed patterns in -1/0/1 data with oppositely changing values.

    Follows Király, Laiho, Abonyi and Gyenesei (2014), Expert Systems with
    Applications 41:5105-5114.  Every column ``j`` yields two items, ``j+``
    (value +1) and ``j-`` (value -1); a closed pattern may combine both, so
    a block can contain columns that change in opposite directions.  The
    enumerated patterns are then *aggregated*: highly overlapping patterns
    are merged and the most informative, non-redundant ones are kept.

    Parameters
    ----------
    min_rows, min_cols : int
        Minimum support and pattern length.
    aggregate : bool
        Merge patterns whose cell-level Jaccard similarity exceeds
        ``merge_threshold`` and drop patterns contained in a kept one.
    max_patterns : int or None
        Upper bound on the enumerated patterns.

    Notes
    -----
    Binary 0/1 input is treated as +1/0.  After fitting, every block carries
    ``info['signs']``: +1/-1 per selected column.
    """

    def __init__(self, min_rows=3, min_cols=2, aggregate=True, merge_threshold=0.7,
                 max_patterns=None):
        self.min_rows = min_rows
        self.min_cols = min_cols
        self.aggregate = aggregate
        self.merge_threshold = merge_threshold
        self.max_patterns = max_patterns

    def fit(self, X, y=None):
        X = self._validate(X)
        n, m = X.shape
        items = np.hstack([X > 0, X < 0])  # j+ then j-
        pats = enumerate_concepts(items, self.min_rows, self.min_cols, self.max_patterns)
        blocks = []
        for r, c in pats:
            up, down = c[:m], c[m:]
            if np.any(up & down):
                continue
            cols = up | down
            if cols.sum() < self.min_cols:
                continue
            signs = np.where(up[cols], 1, -1)
            blocks.append(Block((r, cols), score=float(r.sum() * cols.sum()),
                                info={"signs": signs}))
        bs = BlockSet(blocks, X.shape).sorted("size")
        if self.aggregate and len(bs):
            from ..select import aggregate_patterns

            bs = aggregate_patterns(bs, X, threshold=self.merge_threshold)
        self.n_patterns_ = len(pats)
        return self._set_blocks(bs)


class IBBiG(BaseBlockEstimator):
    r"""Iterative binary biclustering with an entropy-weighted score.

    After Gusenleitner, Howe, Bentink, Quackenbush and Culhane (2012),
    Bioinformatics 28(19):2484-2492 (R/Bioconductor package *iBBiG*).
    A module is a set of columns :math:`C` with the rows that are mostly one
    on them.  With the weights :math:`W` of the ones (all 1 at the start) and
    :math:`p_i=\sum_{j\in C}W_{ij}/|C|`, the score of the module is

    .. math::
        \sum_{i:\,p_i>0.5}\Bigl(\sum_{j\in C}W_{ij}\Bigr)\,(1-H(p_i))^{\alpha},

    where :math:`H` is the binary entropy: a row counts by its number of
    ones and by how consistently it is one.  After a module is accepted, the
    weights of its cells are multiplied by :math:`1-(1-H(p_i))^{\alpha}`, so
    only the part of the signal that entered the score is removed and later
    modules may overlap.

    Parameters
    ----------
    n_blocks : int
        Number of modules to extract.
    alpha : float
        Exponent of the homogeneity :math:`1-H(p_i)`, between 0 and 1.  A
        larger value demands more homogeneous rows; 0 counts the ones only.
    row_threshold : float
        A row belongs to the module if :math:`p_i` exceeds this share.
    min_rows, min_cols : int
        Smallest module that is reported.
    pop_size, n_generations, mutation_rate
        Genetic search over the column sets.

    Notes
    -----
    Written from the published description, not from the R code.  The score
    and the removal of the signal follow the paper.  The search differs: the
    genetic algorithm keeps the best fifth of the population, uses uniform
    crossover and a fixed number of generations, and a greedy exchange of
    single columns refines its result; the paper uses linear ranking,
    single-point crossover, offspring selection and a stagnation limit.
    The ranking of the modules by the weighted score of the paper is not
    implemented; modules are reported in the order in which they are found.

    Up to version 0.2.0 the entropy was taken per column, ``alpha`` was the
    factor of the weights of the used cells, and ``row_threshold`` was 0.75.
    """

    def __init__(self, n_blocks=5, alpha=0.3, row_threshold=0.5, min_rows=3, min_cols=2,
                 pop_size=60, n_generations=60, mutation_rate=0.02, random_state=None):
        self.n_blocks = n_blocks
        self.alpha = alpha
        self.row_threshold = row_threshold
        self.min_rows = min_rows
        self.min_cols = min_cols
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.random_state = random_state

    def _row_homogeneity(self, p):
        """(1 - H(p))^alpha of the rows, with H the binary entropy in bits."""
        q = np.clip(p, 1e-12, 1 - 1e-12)
        h = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
        return np.clip(1 - h, 0.0, 1.0) ** self.alpha

    def _scores(self, pop, W):
        """Scores of the column sets in the rows of ``pop`` and the rows of every module."""
        size = pop.sum(axis=1)
        ones = W @ pop.T.astype(float)  # weighted number of ones: rows x column sets
        p = ones / np.maximum(size, 1)
        rows = p > self.row_threshold
        score = np.where(rows, ones * self._row_homogeneity(p), 0.0).sum(axis=0)
        score[(size < self.min_cols) | (rows.sum(axis=0) < self.min_rows)] = -np.inf
        return score, rows

    def fit(self, X, y=None):
        X = self._validate(X)
        rng = check_random_state(self.random_state)
        W = (X != 0).astype(float)
        m = W.shape[1]
        p0 = np.clip(W.mean(axis=0) * 0.5, 0.02, 0.5)
        blocks = []
        for _ in range(self.n_blocks):
            pop = rng.random((self.pop_size, m)) < p0
            fit = self._scores(pop, W)[0]
            for _g in range(self.n_generations):
                elite = pop[np.argsort(-fit, kind="stable")[: max(2, self.pop_size // 5)]]
                k = max(self.pop_size - len(elite), 0)
                a, b = elite[rng.integers(len(elite), size=(2, k))]
                children = np.where(rng.random((k, m)) < 0.5, a, b)
                children ^= rng.random((k, m)) < self.mutation_rate
                pop = np.vstack([elite, children])
                fit = self._scores(pop, W)[0]
            best, score = pop[np.argmax(fit)], fit.max()
            while np.isfinite(score):  # exchange single columns while the score grows
                trial = best ^ np.eye(m, dtype=bool)
                s = self._scores(trial, W)[0]
                if s.max() <= score:
                    break
                best, score = trial[np.argmax(s)], s.max()
            if not np.isfinite(score) or score <= 0:
                break
            rows = self._scores(best[None, :], W)[1][:, 0]
            blocks.append(Block((rows, best.copy()), score=float(score)))
            p = W[np.ix_(rows, best)].mean(axis=1)
            W[np.ix_(rows, best)] *= (1 - self._row_homogeneity(p))[:, None]
        return self._set_blocks(BlockSet(blocks, X.shape))
