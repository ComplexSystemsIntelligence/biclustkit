"""
Co-clustering a small table step by step
========================================

Nine readers of a library and the number of books they borrowed in six
genres. Three methods of the chapter are traced on this table: the
crossing-minimising order of cocross and its cells, the spectral embedding
of the bipartite graph, and the modularity of the resulting co-clustering.
"""

import cocross
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

# [snippet:data]
loans = pd.DataFrame(
    [
        [0, 5, 1, 0, 4, 0],
        [1, 0, 0, 6, 0, 3],
        [0, 4, 0, 1, 6, 0],
        [5, 0, 4, 0, 0, 1],
        [0, 1, 0, 5, 0, 4],
        [6, 0, 5, 0, 1, 0],
        [0, 6, 0, 0, 5, 1],
        [1, 0, 0, 4, 0, 5],
        [4, 1, 6, 0, 0, 0],
    ],
    index=[f"reader {i}" for i in range(9)],
    columns=[
        "crime",
        "romance",
        "thriller",
        "science",
        "drama",
        "history",
    ],
)
X = loans.to_numpy(float)
print(loans)
# [/snippet:data]

# %%
# Ordering: fewer crossings
# -------------------------

# [snippet:order]
before = cocross.crossings(X)
row_order, col_order = bk.ordering.seriate(X, method="barycenter")
after = cocross.crossings(X, row_order, col_order)
print(
    f"crossings: {before:.0f} as recorded, {after:.0f} after ordering"
)
print("rows   ", list(loans.index[row_order]))
print("columns", list(loans.columns[col_order]))
# [/snippet:order]

# [snippet:cells]
m = bk.SeriationCoclustering(
    n_clusters="auto", method="barycenter", random_state=0
).fit(X)
print(
    "cells:",
    len(m.blocks_),
    " grouping efficacy:",
    round(m.efficacy_, 2),
)
for k, b in enumerate(m.blocks_):
    r, c = b.indices()
    print(k, list(loans.index[r]), list(loans.columns[c]))
# [/snippet:cells]

# %%
# Spectral embedding
# ------------------

# [snippet:spectral]
d1, d2 = X.sum(1), X.sum(0)
Xn = X / np.sqrt(d1)[:, None] / np.sqrt(d2)[None, :]
U, s, Vt = np.linalg.svd(Xn)
print("singular values:", s.round(2))
rows_2d = (
    U[:, 1:3] / np.sqrt(d1)[:, None]
)  # skip the trivial first pair
cols_2d = Vt[1:3].T / np.sqrt(d2)[:, None]
print(
    pd.DataFrame(
        rows_2d.round(2), index=loans.index, columns=["u2", "u3"]
    )
)
print(
    pd.DataFrame(
        cols_2d.round(2), index=loans.columns, columns=["v2", "v3"]
    )
)
# [/snippet:spectral]

# %%
# Modularity of the co-clustering
# -------------------------------

# [snippet:modularity]
N = X.sum()
Bmod = X - np.outer(d1, d2) / N  # observed minus expected
z, w = m.row_labels_, m.column_labels_
Q = (Bmod * (z[:, None] == w[None, :])).sum() / N
print(
    pd.DataFrame(
        Bmod.round(1), index=loans.index, columns=loans.columns
    )
)
print("modularity of the cells:", round(Q, 3))
rng = np.random.default_rng(0)
Qr = [
    (Bmod * (rng.permutation(z)[:, None] == w[None, :])).sum() / N
    for _ in range(1000)
]
print(
    "modularity with shuffled row labels: mean",
    round(np.mean(Qr), 3),
    " max",
    round(np.max(Qr), 3),
)
# [/snippet:modularity]

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
ax[0].imshow(X, cmap="Blues", aspect="auto")
ax[0].set_title(f"as recorded ({before:.0f} crossings)")
ax[0].set_yticks(range(9), loans.index)
ax[0].set_xticks(range(6), loans.columns, rotation=40, ha="right")
Xo = X[np.ix_(row_order, col_order)]
ax[1].imshow(Xo, cmap="Blues", aspect="auto")
ax[1].set_title(f"cocross order ({after:.0f} crossings)")
ax[1].set_yticks(range(9), loans.index[row_order])
ax[1].set_xticks(
    range(6), loans.columns[col_order], rotation=40, ha="right"
)
for i in range(9):
    for j in range(6):
        if Xo[i, j]:
            ax[1].text(
                j,
                i,
                int(Xo[i, j]),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if Xo[i, j] > 3 else "k",
            )
for k in range(3):
    ax[2].scatter(
        *rows_2d[z == k].T, s=40, color=f"C{k}", label=f"readers {k}"
    )
    ax[2].scatter(
        *cols_2d[w == k].T,
        s=90,
        marker="s",
        color=f"C{k}",
        edgecolor="k",
        label=f"genres {k}",
    )
for k, (name, (x, y)) in enumerate(zip(loans.columns, cols_2d)):
    ax[2].annotate(
        name,
        (x, y),
        xytext=(6, 6 if k % 2 else -11),
        textcoords="offset points",
        fontsize=8,
    )
ax[2].set_xlabel("second singular vector")
ax[2].set_ylabel("third singular vector")
ax[2].set_title("spectral embedding")
ax[2].legend(fontsize=7, frameon=False, ncol=2)
fig.tight_layout()
