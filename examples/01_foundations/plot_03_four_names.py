"""
One rectangle, four names
=========================

On a 0/1 matrix the maximal all-ones biclusters are at the same time closed
itemsets, formal concepts and Boolean factors. Estimators built on the four
views return the same blocks on the book's toy example; the Boolean
factorization picks the few of them that cover all ones.
"""

import matplotlib.pyplot as plt

import biclustkit as bk

# [snippet:toy]
X, truth = bk.datasets.make_toy()
print(X)
# [/snippet:toy]

# %%
# Three enumerators, one answer
# -----------------------------

# [snippet:same]
results = {
    "Bimax": bk.Bimax(2, 2).fit(X).blocks_,
    "ClosedBiclusters": bk.ClosedBiclusters(2, 2).fit(X).blocks_,
    "BitTable": bk.BitTable(2, 2).fit(X).blocks_,
}
for name, bs in results.items():
    print(f"{name:17s}", sorted(b.shape for b in bs))
print(
    "identical:", len({frozenset(bs) for bs in results.values()}) == 1
)
# [/snippet:same]

# %%
# Boolean factors
# ---------------

# [snippet:bmf]
bmf = bk.BooleanMF().fit(X)
for b in bmf.blocks_:
    rows, cols = b.indices()
    print("rows", rows.tolist(), "columns", cols.tolist())
print("cells not reconstructed:", bmf.reconstruction_error_)
# [/snippet:bmf]

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
bk.viz.plot_blocks(
    X,
    bmf.blocks_,
    ax=ax[0],
    reorder=False,
    title="Boolean factors of the toy matrix",
)
bk.viz.plot_lattice(bk.ClosedBiclusters(1, 1).fit(X).blocks_, ax=ax[1])
ax[1].set_title("All closed biclusters ordered by containment")
plt.tight_layout()

# %%
# A fifth view: a biclique of a bipartite graph
# ---------------------------------------------
#
# Read as a bipartite graph, with the rows on one layer and the columns on
# the other, an all-ones block is a complete bipartite subgraph, a biclique:
# every row of the block is linked to every column of it.

# [snippet:bigraph]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
bk.viz.plot_bigraph(
    X, truth, ax=ax[0], title="Blocks A and B as bicliques"
)
bk.ordering.plot_bipartite(
    X, ax=ax[1], title="cocross order: crossings marked"
)
# [/snippet:bigraph]
plt.tight_layout()
