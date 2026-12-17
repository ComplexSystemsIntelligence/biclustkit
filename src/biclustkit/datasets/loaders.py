"""Loaders for the shared example data sets of the book.

Small classic data come from :mod:`networkx` (optional dependency).  Larger
data sets (Leiden ranking, Erasmus mobility, GDELT, alarm logs) are read from
a local file the user downloads once; :func:`long_to_tensor` turns any tidy
(long) table into an n-dimensional array with axis labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["load_southern_women", "load_les_miserables", "long_to_tensor", "load_leiden",
           "load_erasmus", "load_event_log"]


def _nx():
    try:
        import networkx as nx
    except ImportError as e:  # pragma: no cover
        raise ImportError("this loader needs networkx: pip install networkx") from e
    return nx


def load_southern_women() -> pd.DataFrame:
    """Davis' Southern Women: 18 women x 14 social events (binary)."""
    nx = _nx()
    G = nx.davis_southern_women_graph()
    women = G.graph["top"]
    events = G.graph["bottom"]
    M = nx.bipartite.biadjacency_matrix(G, women, events).toarray()
    return pd.DataFrame(M.astype(int), index=women, columns=events)


def load_les_miserables() -> pd.DataFrame:
    """Co-appearance weights of the characters of Les Miserables (77 x 77)."""
    nx = _nx()
    G = nx.les_miserables_graph()
    nodes = list(G.nodes())
    A = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
    return pd.DataFrame(A, index=nodes, columns=nodes)


def long_to_tensor(df: pd.DataFrame, dims, value, fill=np.nan, agg="mean"):
    """Pivot a long table into an n-dimensional array.

    Parameters
    ----------
    df : DataFrame
        One row per observed cell.
    dims : list of column names
        The columns that become the dimensions (in this order).
    value : str
        The column holding the cell value.

    Returns
    -------
    X : ndarray of shape (n_1, ..., n_k)
    labels : list of lists of axis labels
    """
    grouped = df.groupby(list(dims), sort=True)[value].agg(agg)
    labels = [sorted(df[d].dropna().unique().tolist(), key=str) for d in dims]
    pos = [{v: i for i, v in enumerate(lab)} for lab in labels]
    X = np.full(tuple(len(l) for l in labels), fill, dtype=float)
    for key, v in grouped.items():
        key = key if isinstance(key, tuple) else (key,)
        X[tuple(p[k] for p, k in zip(pos, key))] = v
    return X, labels


def load_leiden(path, institution="University", indicator="Indicator", field="Field",
                period="Period", value="Value"):
    """Leiden Ranking as an institution x indicator x field x period tensor.

    Download the open Leiden Ranking data from https://www.leidenranking.com
    and convert it to a long table with one value per institution,
    indicator, field and period; the column names are parameters.
    The data may be used freely (see the CWTS terms).

    Returns ``(X, labels)`` as :func:`long_to_tensor`.
    """
    df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path)
    return long_to_tensor(df, [institution, indicator, field, period], value)


def load_erasmus(path, sender="sending_country", receiver="receiving_country",
                 period="academic_year", value="mobilities"):
    """Erasmus mobility network (Scientific Data, 2020) as a sender x receiver x period tensor."""
    df = pd.read_csv(path)
    if value not in df.columns:
        df = df.assign(**{value: 1.0})
        return long_to_tensor(df, [sender, receiver, period], value, fill=0.0, agg="sum")
    return long_to_tensor(df, [sender, receiver, period], value, fill=0.0, agg="sum")


def load_event_log(path, case="case", event="event", binary=True):
    """Case x event occurrence matrix from an event log (alarm, click-stream).

    Each row of the file is one occurrence; the result counts (or flags)
    the occurrences of every event type in every case (e.g. alarm flood
    episode).  Compatible with the logs used in *alarmkit* and *spmviz*.
    """
    df = pd.read_csv(path)
    M = pd.crosstab(df[case], df[event])
    return (M > 0).astype(int) if binary else M
