"""Reading and writing block results and transaction data.

* :func:`write_biclust` / :func:`read_biclust` - plain-text bicluster lists
  (one block per three lines: header, rows, columns) as written by the R
  package *biclust* (``writeBiclusterResults``), so results can be compared
  with R.
* :func:`write_fimi` / :func:`read_fimi` - FIMI / SPMF transaction format
  (one line per row with the indices of its ones).
* :func:`blocks_to_json` / :func:`blocks_from_json` - lossless storage of a
  BlockSet of any dimension.
"""
from __future__ import annotations

import json

import numpy as np

from .core.block import Block, BlockSet

__all__ = ["write_biclust", "read_biclust", "write_fimi", "read_fimi", "blocks_to_json",
           "blocks_from_json", "blocks_to_frame"]


def write_biclust(path, blocks: BlockSet, row_names=None, col_names=None, sep="\t"):
    n, m = blocks.data_shape[:2]
    rn = row_names if row_names is not None else [f"r{i}" for i in range(n)]
    cn = col_names if col_names is not None else [f"c{j}" for j in range(m)]
    with open(path, "w", encoding="utf-8") as f:
        for k, b in enumerate(blocks):
            r, c = b.indices()[:2]
            f.write(f"BC{k + 1}{sep}{len(r)}{sep}{len(c)}\n")
            f.write(sep.join(str(rn[i]) for i in r) + "\n")
            f.write(sep.join(str(cn[j]) for j in c) + "\n")


def read_biclust(path, row_names, col_names, sep="\t") -> BlockSet:
    rpos = {str(v): i for i, v in enumerate(row_names)}
    cpos = {str(v): j for j, v in enumerate(col_names)}
    with open(path, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    blocks = []
    for k in range(0, len(lines) - 2, 3):
        rows = [rpos[x] for x in lines[k + 1].split(sep) if x in rpos]
        cols = [cpos[x] for x in lines[k + 2].split(sep) if x in cpos]
        blocks.append(Block.from_indices((len(row_names), len(col_names)), [rows, cols]))
    return BlockSet(blocks, (len(row_names), len(col_names)))


def write_fimi(path, X):
    X = np.asarray(X) != 0
    with open(path, "w") as f:
        for row in X:
            f.write(" ".join(map(str, np.flatnonzero(row))) + "\n")


def read_fimi(path, n_items=None):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append([int(x) for x in line.split()])
    m = n_items or (max((max(r) for r in rows if r), default=-1) + 1)
    X = np.zeros((len(rows), m), dtype=np.int8)
    for i, r in enumerate(rows):
        X[i, r] = 1
    return X


def blocks_to_json(blocks: BlockSet, path=None):
    data = {"data_shape": list(blocks.data_shape), "blocks": []}
    for b in blocks:
        e = {"indices": [ix.tolist() for ix in b.indices()], "score": b.score}
        if b.is_fuzzy:
            e["memberships"] = [u.tolist() for u in b.memberships]
        e["info"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in b.info.items()
                     if isinstance(v, (int, float, str, list, np.ndarray, bool))}
        data["blocks"].append(e)
    s = json.dumps(data)
    if path:
        with open(path, "w") as f:
            f.write(s)
    return s


def blocks_from_json(s_or_path) -> BlockSet:
    try:
        data = json.loads(s_or_path)
    except (json.JSONDecodeError, TypeError):
        with open(s_or_path) as f:
            data = json.load(f)
    shape = tuple(data["data_shape"])
    out = []
    for e in data["blocks"]:
        b = Block.from_indices(shape, e["indices"], score=e.get("score"), info=e.get("info", {}))
        if "memberships" in e:
            b = Block(b.masks, memberships=e["memberships"], score=b.score, info=b.info)
        out.append(b)
    return BlockSet(out, shape)


def blocks_to_frame(blocks: BlockSet, labels=None):
    """Long table: one row per (block, dimension, member)."""
    import pandas as pd

    rows = []
    for k, b in enumerate(blocks):
        for d, idx in enumerate(b.indices()):
            for i in idx:
                rows.append({"block": k, "dim": d, "index": int(i),
                             "label": labels[d][i] if labels is not None else int(i),
                             "membership": float(b.memberships[d][i]) if b.is_fuzzy else 1.0})
    return pd.DataFrame(rows)
