"""
Shopping baskets: groups of customers and products
==================================================

Eight customers of a small shop and the six products they bought. A clustering
puts every customer into one group; a bicluster names a group of customers
together with the products they share, and a customer may belong to two.
The matrix is the toy matrix of the book, with names.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans

import biclustkit as bk

# [snippet:data]
X, truth = bk.datasets.make_toy()
customers = [
    "Anna",
    "Bence",
    "Csilla",
    "Dani",
    "Eszter",
    "Feri",
    "Gabi",
    "Hanna",
]
products = ["bread", "butter", "milk", "coffee", "sugar", "nappies"]
baskets = pd.DataFrame(X, index=customers, columns=products)
print(baskets)
# [/snippet:data]

# %%
# One group per customer
# ----------------------

# [snippet:kmeans]
km = KMeans(3, n_init=10, random_state=0).fit(X)
for g in range(3):
    print("group", g, list(baskets.index[km.labels_ == g]))
# [/snippet:kmeans]

# %%
# Groups of customers together with their products
# ------------------------------------------------

# [snippet:blocks]
model = bk.ClosedBiclusters(min_rows=2, min_cols=2).fit(X)
for k, block in enumerate(model.blocks_):
    rows, cols = block.indices()
    print(
        k, list(baskets.index[rows]), "buy", list(baskets.columns[cols])
    )
# [/snippet:blocks]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].imshow(X, cmap="Greys", vmin=0, vmax=1.6, aspect="auto")
ax[0].set_yticks(
    range(8),
    [f"{c} (group {g})" for c, g in zip(customers, km.labels_)],
)
ax[0].set_xticks(range(6), products, rotation=40, ha="right")
ax[0].set_title("Baskets and the k-means groups")
bk.viz.plot_blocks(
    X,
    model.blocks_[:2],
    ax=ax[1],
    cmap="Greys",
    reorder=False,
    title="Two overlapping biclusters",
)
ax[1].set_aspect("auto")
ax[1].set_yticks(range(8), customers)
ax[1].set_xticks(range(6), products, rotation=40, ha="right")
ax[1].set_xlabel("")
ax[1].set_ylabel("")
fig.tight_layout()
