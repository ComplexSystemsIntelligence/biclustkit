"""
Biclusters as sparse factors
============================

A bicluster is a rank-one pattern restricted to its rows and columns, so a
sum of sparse rank-one terms is a model of overlapping biclusters. FABIA
fits sparse loadings and factors with a Laplace prior; the sparse SVD
penalises the singular vectors; on binary data the Boolean factorization
covers the ones with as few blocks as possible.
"""

import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

# [snippet:data]
X, truth = bk.datasets.make_planted_blocks(
    (150, 60),
    n_blocks=3,
    kind="constant",
    signal=3.0,
    noise=0.5,
    overlap=True,
    random_state=11,
)
print([b.shape for b in truth])
# [/snippet:data]

# [snippet:fabia]
fab = bk.FABIA(n_components=3, random_state=0).fit(X)
ssvd = bk.SSVD(n_blocks=3, random_state=0).fit(X)
for name, m in [("FABIA", fab), ("SSVD", ssvd)]:
    rep = bk.metrics.external_report(m.blocks_, truth)
    print(
        f"{name:6s} blocks {rep['n_found']}"
        f"  recovery {rep['recovery']:.2f}"
        f"  relevance {rep['relevance']:.2f}"
    )
# [/snippet:fabia]

# %%
# The three blocks share a few rows and columns. The first rank-one layer of
# the sparse SVD covers their union, and every later layer does the same with
# what is left; the stability selection below does not change that. FABIA
# models the blocks as a sum of factors and separates them.

# %%
# Stability selection of the sparse SVD
# -------------------------------------

# [snippet:stability]
stab = bk.SSVD(
    n_blocks=3,
    stability=True,
    n_subsamples=30,
    stability_threshold=0.6,
    random_state=0,
).fit(X)
print(
    "stable SSVD recovery",
    round(bk.metrics.recovery(stab.blocks_, truth), 2),
    [b.shape for b in stab.blocks_],
)
# [/snippet:stability]

# %%
# Selecting a few blocks from many
# --------------------------------
#
# On the binarized data the closed biclusters are many; greedy tiling and
# the minimum description length choose the few that explain the ones.

# [snippet:tiling]
B = bk.Threshold(method="quantile", q=0.8, axis=0).fit_transform(X)
closed = bk.ClosedBiclusters(5, 5).fit(B).blocks_
greedy = bk.select.greedy_tiling(closed, k=5)
mdl = bk.select.mdl_tiling(closed, B)
merged = bk.select.merge_similar(closed, threshold=0.3)
for name, bs in [
    ("closed", closed),
    ("greedy tiling", greedy),
    ("MDL tiling", mdl),
    ("merged", merged),
]:
    rec, rel = bk.metrics.recovery(bs, truth), bk.metrics.relevance(
        bs, truth
    )
    print(
        f"{name:14s} {len(bs):4d} blocks  recovery {rec:.2f}"
        f"  relevance {rel:.2f}"
    )
# [/snippet:tiling]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
L = fab.loadings_
ax[0].imshow(
    np.abs(L[np.argsort(-np.abs(L[:, 0]))]), aspect="auto", cmap="Greys"
)
ax[0].set_title("FABIA loadings (rows sorted by factor 0)")
ax[0].set_xlabel("factor")
ax[0].set_ylabel("rows")
bk.viz.plot_blocks(
    X, fab.blocks_, ax=ax[1], cmap="RdBu_r", title="FABIA biclusters"
)
bk.viz.plot_blocks(
    B, greedy, ax=ax[2], title="Greedy tiling of the binarized data"
)
plt.tight_layout()
