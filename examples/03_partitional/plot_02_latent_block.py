"""
The latent block model and the choice of the number of groups
=============================================================

The latent block model treats the row and column groups as hidden
variables and the cells of a block as independent draws from one
distribution. Variational EM fits it; the integrated completed likelihood
(ICL) chooses the numbers of groups.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari

import biclustkit as bk

rng = np.random.default_rng(4)

# [snippet:data]
K, L = 3, 4
pi = np.array(
    [[0.8, 0.1, 0.1, 0.5], [0.1, 0.7, 0.2, 0.1], [0.3, 0.3, 0.9, 0.1]]
)
zr, zc = rng.integers(0, K, 200), rng.integers(0, L, 120)
X = (rng.random((200, 120)) < pi[zr][:, zc]).astype(float)
# [/snippet:data]

# [snippet:fit]
lbm = bk.LatentBlockModel(
    n_row_clusters=range(2, 6),
    n_col_clusters=range(2, 6),
    family="bernoulli",
    n_init=5,
    random_state=0,
).fit(X)
print("chosen (K, L):", lbm.params_.shape, " ICL:", round(lbm.icl_, 1))
print(
    "ARI rows",
    round(ari(zr, lbm.row_labels_), 2),
    "columns",
    round(ari(zc, lbm.column_labels_), 2),
)
print(np.round(lbm.params_, 2))
# [/snippet:fit]

table = lbm.icl_table_
print(table.sort_values("icl", ascending=False).head())
grid = table.pivot(
    index=table.columns[0], columns=table.columns[1], values="icl"
)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
im = ax[0].imshow(grid.values, cmap="viridis")
ax[0].set_xticks(range(grid.shape[1]), grid.columns)
ax[0].set_yticks(range(grid.shape[0]), grid.index)
ax[0].set_xlabel("column groups L")
ax[0].set_ylabel("row groups K")
ax[0].set_title("ICL of every (K, L)")
plt.colorbar(im, ax=ax[0])
r, c = np.argsort(lbm.row_labels_, kind="stable"), np.argsort(
    lbm.column_labels_, kind="stable"
)
ax[1].imshow(
    X[r][:, c], aspect="auto", cmap="Greys", interpolation="nearest"
)
ax[1].set_title("Rows and columns ordered by the fitted groups")
ax[1].set_xticks([])
ax[1].set_yticks([])
plt.tight_layout()
