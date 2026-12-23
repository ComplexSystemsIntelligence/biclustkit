"""
Close-by-One step by step
=========================

A plain-Python version of the Close-by-One enumeration that prints every
step on the toy matrix: the column tried, the rows that remain, the closure,
and whether the canonicity test accepts the branch. The package's
``ClosedBiclusters`` returns the same closed biclusters, much faster.
"""

import numpy as np

import biclustkit as bk

# [snippet:operators]
B, _ = bk.datasets.make_toy()
B = B.astype(bool)
n, m = B.shape


def up(rows):
    """Columns that are one in every row of ``rows``."""
    return {j for j in range(m) if all(B[i, j] for i in rows)}


def down(cols):
    """Rows that are one in every column of ``cols``."""
    return {i for i in range(n) if all(B[i, j] for j in cols)}


# [/snippet:operators]


# [snippet:cbo]
def extend(rows, cols, y, r=2, c=2, depth=0, out=None):
    pad = "  " * depth
    if len(cols) >= c:
        out.append((sorted(rows), sorted(cols)))
    for j in range(y, m):
        if j in cols:
            continue
        rows2 = rows & down({j})
        if len(rows2) < r:
            print(f"{pad}+col {j}: rows {sorted(rows2)} too few")
            continue
        cols2 = up(rows2)
        canonical = {k for k in cols2 if k < j} == {
            k for k in cols if k < j
        }
        print(
            f"{pad}+col {j}: rows {sorted(rows2)}"
            f" -> closure {sorted(cols2)}"
            f" {'accepted' if canonical else 'rejected (not canonical)'}"
        )
        if canonical:
            extend(rows2, cols2, j + 1, r, c, depth + 1, out)
    return out


found = extend(set(range(n)), up(set(range(n))), 0, out=[])
print(found)
# [/snippet:cbo]

# [snippet:check]
model = bk.ClosedBiclusters(min_rows=2, min_cols=2).fit(B.astype(int))
pkg = sorted(
    (sorted(b.indices()[0].tolist()), sorted(b.indices()[1].tolist()))
    for b in model.blocks_
)
print("same as ClosedBiclusters:", sorted(found) == pkg)
# [/snippet:check]
