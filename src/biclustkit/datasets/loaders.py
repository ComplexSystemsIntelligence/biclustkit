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
           "load_erasmus", "load_event_log", "data_home", "load_yeast_tavazoie",
           "load_cancer_benchmark", "CANCER_BENCHMARK", "load_leiden_2026", "LEIDEN_INDICATORS"]

#: Indicators of the bundled Leiden Ranking extract (full counting, core publications).
LEIDEN_INDICATORS = ["MNCS", "PP_top_1", "PP_top_10", "PP_collab", "PP_int_collab", "PP_industry_collab",
                     "PP_long_dist_collab", "PP_OA", "PP_gold_OA", "PP_green_OA"]

# Public benchmark files are read from a fixed commit of the biclustlib
# repository (Padilha & Campello 2017) and cached locally; nothing is bundled.
_BICLUSTLIB = ("https://raw.githubusercontent.com/padilha/biclustlib/"
               "bfadbd6944cc3b5b297e4018dd1437ddfb1f589f/biclustlib/datasets/data/")

#: The 35 cancer gene-expression sets of de Souto et al. (2008).
CANCER_BENCHMARK = [
    "alizadeh-2000-v1", "alizadeh-2000-v2", "alizadeh-2000-v3", "armstrong-2002-v1", "armstrong-2002-v2",
    "bhattacharjee-2001", "bittner-2000", "bredel-2005", "chen-2002", "chowdary-2006", "dyrskjot-2003",
    "garber-2001", "golub-1999-v1", "golub-1999-v2", "gordon-2002", "khan-2001", "laiho-2007",
    "lapointe-2004-v1", "lapointe-2004-v2", "liang-2005", "nutt-2003-v1", "nutt-2003-v2", "nutt-2003-v3",
    "pomeroy-2002-v1", "pomeroy-2002-v2", "ramaswamy-2001", "risinger-2003", "shipp-2002-v1", "singh-2002",
    "su-2001", "tomlins-2006", "tomlins-2006-v2", "west-2001", "yeoh-2002-v1", "yeoh-2002-v2",
]


def data_home(path=None):
    """Folder of the download cache (``$BICLUSTKIT_DATA`` or ``~/biclustkit_data``)."""
    import os
    import pathlib
    p = pathlib.Path(path or os.environ.get("BICLUSTKIT_DATA", pathlib.Path.home() / "biclustkit_data"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _fetch(relpath, cache=None):
    """Download ``relpath`` of the biclustlib data folder once and return the local path."""
    import urllib.request
    target = data_home(cache) / relpath.replace("/", "__")
    if not target.exists():
        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(_BICLUSTLIB + relpath, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.replace(target)
    return target


def load_yeast_tavazoie(cache=None):
    """Yeast cell-cycle expression data of Tavazoie et al. (1999), 2884 genes x 17 conditions.

    The matrix analysed by Cheng and Church (2000): integer-scaled log
    expression ratios, with missing values coded as -1 (returned as NaN).
    Downloaded once from the biclustlib repository and cached.
    """
    X = np.loadtxt(_fetch("yeast_tavazoie/yeast_tavazoie.txt", cache), dtype=float)
    genes = np.loadtxt(_fetch("yeast_tavazoie/genes_yeast_tavazoie.txt", cache), dtype=str)
    X[X == -1] = np.nan
    return pd.DataFrame(X, index=genes, columns=[f"t{j:02d}" for j in range(X.shape[1])])


def load_cancer_benchmark(name, cache=None):
    """One of the 35 cancer expression sets of de Souto et al. (2008).

    Returns ``(X, labels)``: a genes x samples :class:`pandas.DataFrame` and
    the tissue class of every sample.  See :data:`CANCER_BENCHMARK`.
    """
    if name not in CANCER_BENCHMARK:
        raise ValueError(f"unknown data set {name!r}; see CANCER_BENCHMARK")
    path = _fetch(f"cancer_benchmark/{name}_database.txt", cache)
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
    df = pd.read_csv(path, sep="\t", skiprows=1, header=None, index_col=0)
    labels = np.array(header[1:1 + df.shape[1]])
    df.columns = [f"s{j:03d}" for j in range(df.shape[1])]
    df.index.name = "gene"
    return df, labels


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


def load_leiden_2026(indicators=None, fields=None, periods=None, min_publications=0, as_frame=False):
    """CWTS Leiden Ranking Open Edition 2026, bundled extract (CC0).

    3049 universities, the five main fields, the periods 2009-2012,
    2015-2018 and 2021-2024, and ten indicators of impact, collaboration and
    open access (:data:`LEIDEN_INDICATORS`), all with full counting of core
    publications; ``P`` is the number of publications. Source: CWTS Leiden
    Ranking Open Edition 2026, Zenodo, doi:10.5281/zenodo.23598718 (CC0 1.0).

    Parameters
    ----------
    indicators, fields, periods : lists, optional
        Subsets to keep (default: all).
    min_publications : int
        Keep the universities with at least this many publications in every
        kept field and period.
    as_frame : bool
        Return the tidy table (one row per university, field and period)
        instead of the tensor.

    Returns
    -------
    ``(X, labels)``: university x indicator x field x period array and the
    labels of the four dimensions; or a DataFrame when ``as_frame``.
    """
    import importlib.resources as ir

    with ir.files("biclustkit.datasets").joinpath("data/leiden_open_2026.csv.gz").open("rb") as f:
        df = pd.read_csv(f, compression="gzip")
    indicators = list(indicators or LEIDEN_INDICATORS)
    if fields is not None:
        df = df[df["Field"].isin(fields)]
    if periods is not None:
        df = df[df["Period"].isin(periods)]
    df = df.dropna(subset=indicators)
    if min_publications:
        n_cells = df["Field"].nunique() * df["Period"].nunique()
        ok = df[df["P"] >= min_publications].groupby("University").size()
        df = df[df["University"].isin(ok[ok == n_cells].index)]
    if as_frame:
        return df.reset_index(drop=True)
    long = df.melt(id_vars=["University", "Field", "Period"], value_vars=indicators,
                   var_name="Indicator", value_name="Value")
    X, labels = long_to_tensor(long, ["University", "Indicator", "Field", "Period"], "Value")
    order = [labels[1].index(i) for i in indicators]
    X = X[:, order]
    labels[1] = indicators
    return X, labels
