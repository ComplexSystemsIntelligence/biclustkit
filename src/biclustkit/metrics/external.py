"""External measures: agreement of a found BlockSet with a reference (ground truth).

All measures work for blocks of any dimensionality and return values in
[0, 1], larger meaning better agreement.

* :func:`recovery` / :func:`relevance` - average best cell-level Jaccard
  match of the reference blocks among the found ones and vice versa
  (Prelic et al., 2006, generalised from rows to cells).
* :func:`consensus` - one-to-one matching by the Hungarian method, as
  :func:`sklearn.metrics.consensus_score`.
* :func:`clustering_error` - 1 - CE of Patrikainen and Meila (2006).
* :func:`rnia` - 1 - relative non-intersecting area (Bozdag et al., 2009).
* :func:`fuzzy_recovery` - recovery with fuzzy (min/max) Jaccard.

Padilha and Campello (2017) recommend CE and RNIA because they satisfy
the most desirable properties of biclustering external measures.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core.block import BlockSet

__all__ = ["jaccard_matrix", "match_score", "recovery", "relevance", "consensus",
           "clustering_error", "rnia", "cell_precision_recall", "fuzzy_jaccard", "fuzzy_recovery",
           "external_report"]


def _bs(x):
    return x if isinstance(x, BlockSet) else BlockSet(list(x))


def jaccard_matrix(A, B) -> np.ndarray:
    """|A| x |B| cell-level Jaccard similarities."""
    A, B = _bs(A), _bs(B)
    J = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            J[i, j] = a.jaccard(b)
    return J


def match_score(A, B) -> float:
    """Average over the blocks of A of the best Jaccard match in B."""
    A, B = _bs(A), _bs(B)
    if len(A) == 0:
        return 0.0
    if len(B) == 0:
        return 0.0
    return float(jaccard_matrix(A, B).max(axis=1).mean())


def recovery(found, reference) -> float:
    """How well the reference blocks are recovered by the found ones."""
    return match_score(reference, found)


def relevance(found, reference) -> float:
    """How relevant the found blocks are (do they match some reference block?)."""
    return match_score(found, reference)


def consensus(found, reference) -> float:
    """Hungarian-matched average Jaccard; penalises extra or missing blocks."""
    A, B = _bs(found), _bs(reference)
    if len(A) == 0 or len(B) == 0:
        return 0.0
    J = jaccard_matrix(A, B)
    r, c = linear_sum_assignment(-J)
    return float(J[r, c].sum() / max(len(A), len(B)))


def _cover_counts(bs: BlockSet, shape) -> np.ndarray:
    cnt = np.zeros(shape, dtype=np.int32)
    for b in bs:
        cnt += b.cell_mask()
    return cnt


def clustering_error(found, reference) -> float:
    """1 - CE: matched intersection over the union with multiplicities."""
    A, B = _bs(found), _bs(reference)
    shape = (A.data_shape or B.data_shape)
    if not len(A) or not len(B):
        return 0.0
    U = np.maximum(_cover_counts(A, shape), _cover_counts(B, shape)).sum()
    inter = np.array([[a.intersection_size(b) for b in B] for a in A], float)
    r, c = linear_sum_assignment(-inter)
    return float(inter[r, c].sum() / U) if U else 1.0


def rnia(found, reference) -> float:
    """1 - relative non-intersecting area."""
    A, B = _bs(found), _bs(reference)
    shape = (A.data_shape or B.data_shape)
    ca, cb = _cover_counts(A, shape), _cover_counts(B, shape)
    U = np.maximum(ca, cb).sum()
    I = np.minimum(ca, cb).sum()
    return float(I / U) if U else 1.0


def cell_precision_recall(found, reference):
    """Cell-level precision, recall and F1 of the union of the blocks."""
    A, B = _bs(found), _bs(reference)
    shape = (A.data_shape or B.data_shape)
    fa = _cover_counts(A, shape) > 0
    fb = _cover_counts(B, shape) > 0
    tp = np.sum(fa & fb)
    p = tp / fa.sum() if fa.sum() else 0.0
    r = tp / fb.sum() if fb.sum() else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return float(p), float(r), float(f)


def fuzzy_jaccard(a, b) -> float:
    """Sum-min / sum-max similarity of the cell weights of two (fuzzy) blocks."""
    wa, wb = a.weights(), b.weights()
    den = np.maximum(wa, wb).sum()
    return float(np.minimum(wa, wb).sum() / den) if den else 0.0


def fuzzy_recovery(found, reference) -> float:
    A, B = _bs(found), _bs(reference)
    if not len(A) or not len(B):
        return 0.0
    return float(np.mean([max(fuzzy_jaccard(b, a) for a in A) for b in B]))


def external_report(found, reference) -> dict:
    """All external measures in one dictionary."""
    p, r, f = cell_precision_recall(found, reference)
    return {"recovery": recovery(found, reference), "relevance": relevance(found, reference),
            "consensus": consensus(found, reference), "ce": clustering_error(found, reference),
            "rnia": rnia(found, reference), "cell_precision": p, "cell_recall": r, "cell_f1": f,
            "n_found": len(_bs(found)), "n_reference": len(_bs(reference))}
