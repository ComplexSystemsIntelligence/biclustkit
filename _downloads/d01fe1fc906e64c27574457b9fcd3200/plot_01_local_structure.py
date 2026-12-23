"""
Global clusters and local blocks
================================

A clustering assigns every row to one group using all columns. When the
groups hold only on some columns, the other columns dilute the similarity,
and the groups are not found. A bicluster selects rows *and* columns.

The example plants three constant blocks in a noisy matrix and compares
k-means clustering of the rows with the blocks found by Plaid.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import biclustkit as bk

# [snippet:data]
X, truth = bk.datasets.make_planted_blocks(
    (120, 200),
    n_blocks=3,
    kind="constant",
    signal=1.5,
    noise=1.0,
    block_size=[(20, 30), (8, 12)],
    overlap=False,
    shuffle=True,
    random_state=3,
)
print(X.shape, [b.shape for b in truth])
# [/snippet:data]

# %%
# Clustering the rows on all columns
# ----------------------------------
#
# The rows of a block differ from the rest on 8--11 of 200 columns only.

# [snippet:kmeans]
row_label = np.full(X.shape[0], -1)
for k, b in enumerate(truth):
    row_label[b.masks[0]] = k
km = KMeans(4, n_init=10, random_state=0).fit(X)
print(
    "ARI of k-means rows vs planted rows:",
    round(adjusted_rand_score(row_label, km.labels_), 2),
)
# [/snippet:kmeans]

# %%
# Biclustering
# ------------

# [snippet:plaid]
plaid = bk.Plaid(n_blocks=3, random_state=0).fit(X)
print(bk.metrics.external_report(plaid.blocks_, truth))
# [/snippet:plaid]

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(X, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
ax[0].set_title("Data as recorded")
order = np.argsort(km.labels_, kind="stable")
ax[1].imshow(X[order], aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
ax[1].set_title("Rows ordered by k-means")
bk.viz.plot_blocks(
    X,
    plaid.blocks_,
    ax=ax[2],
    cmap="RdBu_r",
    title="Rows and columns ordered by Plaid",
)
for a in ax:
    a.set_xlabel("columns")
ax[0].set_ylabel("rows")
plt.tight_layout()
