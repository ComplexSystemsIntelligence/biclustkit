"""Orders, cells and linked tables: the bridge to *cocross*.

*cocross* (https://complexsystemsintelligence.github.io/cocross/) orders the
rows and columns of one table or of many linked tables so that their blocks
show with few crossing links, and cuts the orders into cells.  biclustkit
finds blocks; cocross orders and draws them.  This module connects the two:

* :func:`seriate` - row and column orders of a matrix (15 cocross methods),
* :func:`block_order` - orders that keep every block together and, inside
  the groups of equal block membership, follow the cocross seriation,
* :func:`to_schema` / :func:`from_schema` - :class:`LinkedTables` and the
  cocross ``Schema`` are the same idea (entity sets and the relations
  between them) and convert into each other,
* :func:`cell_measures` - the cocross catalogue of cell (block) measures,
  for example grouping efficacy, for a co-clustering,
* :func:`structure_test` - the cocross permutation test of whether a matrix
  has block structure at all,
* :func:`plot_bipartite` - the two-layer drawing of cocross, which shows a
  bicluster as a dense bundle of links between its rows and its columns.

The estimator :class:`biclustkit.SeriationCoclustering` (cocross order +
optimal cutting into cells) is built on these functions.  Everything here
needs ``pip install cocross`` except :func:`block_order`, which falls back to
a spectral order.
"""
from __future__ import annotations

import numpy as np

from .core.block import BlockSet
from .core.linked import LinkedTables

__all__ = ["seriate", "block_order", "to_schema", "from_schema", "cell_measures",
           "structure_test", "plot_bipartite", "have_cocross"]


def have_cocross():
    """True when the *cocross* package can be imported."""
    try:
        import cocross  # noqa: F401
    except ImportError:
        return False
    return True


def _need():
    try:
        import cocross
    except ImportError as e:  # pragma: no cover
        raise ImportError("this function needs the cocross package: pip install cocross") from e
    return cocross


def _spectral_orders(X):
    """Fallback seriation: rows and columns by the second singular vectors."""
    X = np.asarray(X, float)
    A = np.abs(X)
    r, c = A.sum(1), A.sum(0)
    r[r == 0], c[c == 0] = 1, 1
    S = A / np.sqrt(r)[:, None] / np.sqrt(c)[None, :]
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    k = 1 if len(s) > 1 else 0
    return np.argsort(U[:, k] / np.sqrt(r), kind="stable"), np.argsort(Vt[k] / np.sqrt(c), kind="stable")


def seriate(X, method="barycenter", random_state=0, **kw):
    """Row and column orders of a matrix by a cocross seriation method.

    ``method`` is any of ``cocross.seriate.METHODS`` (``"barycenter"`` -
    crossing minimisation, ``"spectral"``, ``"bea"`` (bond energy),
    ``"roc"`` (rank order clustering), ``"olo"`` (optimal leaf ordering), ...).  Returns ``(row_order, col_order)``: indices from
    first to last.  Without cocross a spectral order is returned.
    """
    if not have_cocross():
        return _spectral_orders(X)
    from cocross.seriate import seriate as _seriate

    X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, float)
    r = _seriate(np.abs(X) if (X < 0).any() and method == "barycenter" else X, method,
                 random_state=random_state, **kw)
    return np.asarray(r.row_order), np.asarray(r.col_order)


def block_order(X, blocks: BlockSet, dims=(0, 1), within="barycenter"):
    """Orders that bring the members of every block next to each other.

    The categories of every dimension are sorted lexicographically by their
    membership pattern (members of the first block first, among them the
    members of the second, and so on), so that disjoint blocks become
    rectangles and nested blocks nested rectangles.  Inside every group of
    equal membership, and for a matrix without blocks altogether, the order
    of the cocross seriation ``within`` is kept (``None``: input order).
    """
    X = np.asarray(X.toarray() if hasattr(X, "toarray") else X)
    if within is not None and X.ndim == 2:
        try:
            base = seriate(np.nan_to_num(X.astype(float)), within)
        except Exception:  # pragma: no cover - degenerate input
            base = (np.arange(X.shape[0]), np.arange(X.shape[1]))
    else:
        base = tuple(np.arange(n) for n in X.shape)
    orders = []
    for k, d in enumerate(dims):
        n = X.shape[d]
        pos = np.empty(n, int)
        b = base[k] if k < len(base) and X.ndim == 2 else np.arange(n)
        pos[b] = np.arange(n)
        if len(blocks):
            M = blocks.masks(d)
            keys = [tuple((~M[:, i]).astype(int)) + (pos[i],) for i in range(n)]
            orders.append(np.array(sorted(range(n), key=lambda i: keys[i])))
        else:
            orders.append(np.asarray(b))
    return orders


# --------------------------------------------------------------------- schema
def to_schema(lt: LinkedTables):
    """Convert :class:`LinkedTables` to a cocross ``Schema``."""
    cx = _need()
    s = cx.Schema()
    for name, labels in lt.entities.items():
        s.add_set(name, labels=[str(x) for x in labels])
    for (a, b), T in lt.relations.items():
        s.add_relation(a, b, np.asarray(T, float), name=f"{a}-{b}")
    return s


def from_schema(schema, relations=None):
    """Convert a cocross ``Schema`` (its two-mode relations) to :class:`LinkedTables`."""
    lt = LinkedTables()
    for name, es in schema.sets.items():
        lt.add_entity(name, es.labels if es.labels is not None else range(es.n))
    for r in schema.relations:
        if relations is not None and r.name not in relations:
            continue
        if r.source == r.target:  # one-mode relations are not linked tables
            continue
        M = r.matrix.toarray() if hasattr(r.matrix, "toarray") else np.asarray(r.matrix)
        lt.add_relation(r.source, r.target, M)
    return lt


# ------------------------------------------------------------------- measures
def cell_measures(X, row_labels, col_labels, **kw):
    """cocross catalogue of cell measures of a co-clustering.

    ``row_labels`` and ``col_labels`` give the cell of every row and column
    (diagonal cells: row cell ``k`` goes with column cell ``k``).  Returns
    the dictionary of ``cocross.cell_metrics`` (grouping efficacy, density
    inside and outside the cells, exceptional elements, voids, ...).
    """
    cx = _need()
    X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, float)
    return cx.cell_metrics(X, np.asarray(row_labels), np.asarray(col_labels), **kw)


def structure_test(X, n_perm=199, random_state=0, **kw):
    """Permutation test of block structure (cocross).

    Compares the crossing ratio of the best order of ``X`` with the ratios of
    matrices whose entries are permuted; a small p-value says that the matrix
    has more block structure than its randomised versions.
    """
    cx = _need()
    from cocross.anomaly import structure_test as _st

    X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, float)
    return _st(X, n_perm=n_perm, random_state=random_state, **kw)


def plot_bipartite(X, blocks: BlockSet | None = None, block=0, ax=None, labels=None, **kw):
    """Two-layer drawing (cocross) of a matrix in block order.

    Rows sit on one layer and columns on the other; a bicluster appears as a
    dense bundle of links between neighbouring rows and columns, and the
    links of the members of ``blocks[block]`` are emphasised.
    """
    cx = _need()
    import pandas as pd

    X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, float)
    n, m = X.shape
    rl, cl = (labels or [None, None])
    rl = [str(x) for x in (rl if rl is not None else [f"r{i}" for i in range(n)])]
    cl = [str(x) for x in (cl if cl is not None else [f"c{j}" for j in range(m)])]
    df = pd.DataFrame(X, index=rl, columns=cl)
    if blocks is not None and len(blocks):
        ro, co = block_order(X, blocks)
        b = blocks[block]
        hl = [rl[i] for i in np.flatnonzero(b.masks[0])]
    else:
        ro, co = seriate(X)
        hl = "crossings"
    kw.setdefault("orientation", "horizontal")
    return cx.viz.bipartite(df, row_order=list(ro), col_order=list(co), highlight=hl, ax=ax, **kw)
