"""Multi-block data: several tables measured on the same objects, or linked tables.

* :class:`CLUSTATIS` - clustering of blocks of variables (data sets) measured
  on the same objects, each cluster summarised by a STATIS compromise, with
  an optional noise cluster for atypical blocks (Llobell, Cariou, Vigneau,
  Labenne and Qannari, 2019, 2020; R package *ClustBlock*).
* :class:`StatisRowClustering` - clustering of the objects on the STATIS
  compromise of all blocks.
* :class:`LinkedBlocks` - blocks that span several linked tables sharing
  entity sets (new method of this package; the multi-table counterpart of
  MDMBC, built on the schema idea of *cocross*).
"""
from __future__ import annotations

import numpy as np

from ..core.base import check_random_state
from ..core.block import Block, BlockSet
from ..core.linked import LinkedBlock, LinkedTables

__all__ = ["CLUSTATIS", "StatisRowClustering", "LinkedBlocks", "rv_coefficient", "statis_compromise"]


def _config(Xb, scale=False):
    Xb = np.asarray(Xb, float)
    Xb = Xb - Xb.mean(axis=0, keepdims=True)
    if scale:
        Xb = Xb / (Xb.std(axis=0, keepdims=True) + 1e-12)
    W = Xb @ Xb.T
    return W / (np.linalg.norm(W) + 1e-12)


def _as_config(A):
    A = np.asarray(A, float)
    if A.ndim == 2 and A.shape[0] == A.shape[1] and np.allclose(A, A.T):
        return A
    return _config(A)


def rv_coefficient(W1, W2):
    """RV coefficient of two tables of the same objects (Escoufier 1973).

    Either argument may be a data table (objects x variables), which is
    centred and turned into its configuration matrix ``X X^T``, or a
    configuration matrix itself.
    """
    W1, W2 = _as_config(W1), _as_config(W2)
    return float(np.sum(W1 * W2) / (np.linalg.norm(W1) * np.linalg.norm(W2) + 1e-12))


def statis_compromise(Ws):
    """STATIS compromise: weights = first eigenvector of the RV matrix."""
    k = len(Ws)
    RV = np.array([[rv_coefficient(Ws[i], Ws[j]) for j in range(k)] for i in range(k)])
    vals, vecs = np.linalg.eigh(RV)
    a = np.abs(vecs[:, -1])
    a = a / a.sum()
    W = sum(ai * Wi for ai, Wi in zip(a, Ws))
    return W, a


def _criterion(Ws, members):
    """CLUSTATIS loss of a cluster: sum ||W_b - alpha_b C||^2 with optimal alpha_b."""
    sub = [Ws[b] for b in members]
    C, _ = statis_compromise(sub)
    C = C / (np.linalg.norm(C) + 1e-12)
    return sum(np.linalg.norm(W - np.sum(W * C) * C) ** 2 for W in sub), C


class CLUSTATIS:
    """Cluster blocks of variables measured on the same objects.

    Parameters
    ----------
    n_clusters : int or None
        Number of clusters of blocks; ``None`` picks the number at the
        largest jump of the hierarchical criterion.
    noise_threshold : float or None
        Blocks whose RV with their cluster compromise is below this value go
        to the noise cluster (label -1).
    scale : bool
        Standardise the variables within each block.

    Attributes
    ----------
    labels_ : cluster label of each block; ``compromises_`` : one
        configuration matrix per cluster; ``rv_`` : RV of every block with
        its compromise; ``merge_history_`` : agglomeration steps.
    """

    def __init__(self, n_clusters=None, noise_threshold=None, scale=False, max_iter=30):
        self.n_clusters = n_clusters
        self.noise_threshold = noise_threshold
        self.scale = scale
        self.max_iter = max_iter

    def fit(self, blocks):
        """``blocks`` is a list of arrays (n_objects x p_b) or a LinkedTables entity name list."""
        Ws = [_config(B, self.scale) for B in blocks]
        k = len(Ws)
        clusters = [[i] for i in range(k)]
        history = []
        # agglomerative step: merge the pair with the smallest increase of the loss
        while len(clusters) > 1:
            best = None
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    members = clusters[i] + clusters[j]
                    L, _ = _criterion(Ws, members)
                    inc = L - _criterion(Ws, clusters[i])[0] - _criterion(Ws, clusters[j])[0]
                    if best is None or inc < best[0]:
                        best = (inc, i, j)
            inc, i, j = best
            history.append({"n_clusters": len(clusters) - 1, "increase": inc,
                            "merged": (list(clusters[i]), list(clusters[j]))})
            clusters[i] = clusters[i] + clusters[j]
            clusters.pop(j)
            if self.n_clusters is not None and len(clusters) == self.n_clusters:
                snapshot = [list(c) for c in clusters]
        import pandas as pd

        self.merge_history_ = pd.DataFrame(history)
        if self.n_clusters is None:
            incs = self.merge_history_["increase"].values
            # largest jump between consecutive merges (scree rule)
            K = int(k - np.argmax(np.diff(np.concatenate([[0], incs])))) if len(incs) else 1
            K = max(1, min(K, k))
            self.n_clusters_ = K
            part = self._cut(Ws, K)
        else:
            self.n_clusters_ = self.n_clusters
            part = snapshot if self.n_clusters < k else [[i] for i in range(k)]
        labels = np.empty(k, int)
        for c, members in enumerate(part):
            labels[members] = c
        # consolidation: reassign each block to the compromise it agrees with most
        for _ in range(self.max_iter):
            comps = [ _criterion(Ws, list(np.flatnonzero(labels == c)))[1]
                      for c in range(self.n_clusters_) if (labels == c).any()]
            rv = np.array([[rv_coefficient(W, C) for C in comps] for W in Ws])
            new = rv.argmax(axis=1)
            if np.array_equal(new, labels):
                break
            labels = new
        self.compromises_ = comps
        self.rv_ = rv[np.arange(k), labels]
        if self.noise_threshold is not None:
            labels = np.where(self.rv_ < self.noise_threshold, -1, labels)
        self.labels_ = labels
        return self

    def _cut(self, Ws, K):
        clusters = [[i] for i in range(len(Ws))]
        while len(clusters) > K:
            best = None
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    inc = (_criterion(Ws, clusters[i] + clusters[j])[0] - _criterion(Ws, clusters[i])[0]
                           - _criterion(Ws, clusters[j])[0])
                    if best is None or inc < best[0]:
                        best = (inc, i, j)
            _, i, j = best
            clusters[i] = clusters[i] + clusters[j]
            clusters.pop(j)
        return clusters

    def to_blockset(self, blocks):
        """Express the clusters as blocks of the column-stacked data (all rows x member variables)."""
        sizes = [np.asarray(B).shape[1] for B in blocks]
        n = np.asarray(blocks[0]).shape[0]
        offs = np.concatenate([[0], np.cumsum(sizes)])
        out = []
        for c in sorted(set(self.labels_) - {-1}):
            cols = np.zeros(offs[-1], bool)
            for b in np.flatnonzero(self.labels_ == c):
                cols[offs[b]:offs[b + 1]] = True
            out.append(Block((np.ones(n, bool), cols), info={"cluster": int(c)}))
        return BlockSet(out, (n, offs[-1]))


class StatisRowClustering:
    """Cluster the objects on the STATIS compromise of all blocks (Ward linkage)."""

    def __init__(self, n_clusters=3, n_components=None, scale=False):
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.scale = scale

    def fit(self, blocks):
        from scipy.cluster.hierarchy import fcluster, linkage

        Ws = [_config(B, self.scale) for B in blocks]
        C, a = statis_compromise(Ws)
        vals, vecs = np.linalg.eigh(C)
        order = np.argsort(vals)[::-1]
        r = self.n_components or int(np.sum(vals > 1e-10))
        scores = vecs[:, order[:r]] * np.sqrt(np.maximum(vals[order[:r]], 0))
        self.weights_, self.compromise_, self.scores_ = a, C, scores
        self.labels_ = fcluster(linkage(scores, "ward"), self.n_clusters, "maxclust") - 1
        return self


class LinkedBlocks:
    """Blocks spanning several linked tables (multi-block biclustering).

    A linked block selects members of several entity sets so that every
    relation between two selected sets is dense (share of ones at least
    ``min_purity``) on the selected members.  The search follows MDMBC: a
    random one-cell of a relation is the core; the member vector of every
    entity set is re-estimated in turn given the others until stable;
    similar blocks are merged.

    Parameters
    ----------
    min_purity : float
    min_members : int
        Minimum selected members of an entity set for it to be part of the block.
    n_cores, n_init : int
    """

    def __init__(self, min_purity=0.8, min_members=2, n_cores=30, max_iter=30,
                 merge_threshold=0.5, random_state=None):
        self.min_purity = min_purity
        self.min_members = min_members
        self.n_cores = n_cores
        self.max_iter = max_iter
        self.merge_threshold = merge_threshold
        self.random_state = random_state

    def _climb(self, lt: LinkedTables, masks, rng):
        names = list(lt.entities)
        for _ in range(self.max_iter):
            changed = False
            for name in rng.permutation(names):
                dens_list = []
                for other, T in lt.relations_of(name):
                    if masks[other].sum() >= self.min_members:
                        dens_list.append(T[:, masks[other]].mean(axis=1))
                if not dens_list:
                    continue
                dens = np.min(np.vstack(dens_list), axis=0)
                new = dens >= self.min_purity
                if new.sum() < self.min_members:
                    new = np.zeros_like(new)
                if not np.array_equal(new, masks[name]):
                    masks[name] = new
                    changed = True
            if not changed:
                break
        return masks

    def _purity(self, lt, masks):
        vals = []
        for (a, b), T in lt.relations.items():
            if masks[a].sum() >= self.min_members and masks[b].sum() >= self.min_members:
                vals.append(T[np.ix_(masks[a], masks[b])].mean())
        return min(vals) if vals else 0.0, len(vals)

    def fit(self, lt: LinkedTables, y=None):
        """``lt``: :class:`LinkedTables`, or a cocross ``Schema`` (converted)."""
        if not isinstance(lt, LinkedTables) and hasattr(lt, "relations") and hasattr(lt, "sets"):
            from ..ordering import from_schema

            lt = from_schema(lt)
        rng = check_random_state(self.random_state)
        rels = list(lt.relations.items())
        found = []
        for _ in range(self.n_cores):
            (a, b), T = rels[rng.integers(len(rels))]
            ones = np.argwhere(T > 0)
            if not len(ones):
                continue
            i, j = ones[rng.integers(len(ones))]
            masks = {k: np.zeros(len(v), bool) for k, v in lt.entities.items()}
            masks[a][i] = True
            # start the first growth step from the full row / column of the seed cell
            masks[b] = T[i] > 0
            masks = self._climb(lt, masks, rng)
            pur, n_rel = self._purity(lt, masks)
            if n_rel and pur >= self.min_purity:
                found.append(masks)
        # merge similar linked blocks
        def jac(m1, m2):
            inter = union = 0
            for k in m1:
                inter += np.sum(m1[k] & m2[k])
                union += np.sum(m1[k] | m2[k])
            return inter / union if union else 0.0

        blocks = []
        for m in sorted(found, key=lambda m: -sum(v.sum() for v in m.values())):
            dup = False
            for i, kept in enumerate(blocks):
                if jac(kept, m) >= self.merge_threshold:
                    u = {k: kept[k] | m[k] for k in m}
                    if self._purity(lt, u)[0] >= self.min_purity:
                        blocks[i] = u
                    dup = True
                    break
            if not dup:
                blocks.append(m)
        self.blocks_ = []
        for m in blocks:
            pur, n_rel = self._purity(lt, m)
            used = {k: v for k, v in m.items() if v.sum() >= self.min_members}
            self.blocks_.append(LinkedBlock(used, score=float(sum(v.sum() for v in used.values()) * pur),
                                            info={"purity": pur, "relations": n_rel}))
        self.blocks_.sort(key=lambda b: -b.score)
        return self
