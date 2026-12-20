"""
Multidimensional multiblock clustering (MDMBC)
==============================================

MDMBC (Kosztyán, Telcs and Abonyi, 2022) codes a block by one binary vector
per dimension and grows it from a random core by hill climbing: a category
enters while the block stays pure enough, and similar blocks are merged.
The hill-climbing search of the paper is compared with the population
search of biclustkit, and the blocks are then tested dimension by
dimension against their dimensional negations.
"""

import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

# [snippet:fit]
X, truth = bk.datasets.make_planted_blocks(
    (80, 40, 10),
    n_blocks=3,
    kind="binary",
    noise=0.05,
    background=0.05,
    random_state=5,
)
models = {}
for search in ("hill", "population"):
    models[search] = bk.MDMBC(
        search=search, min_purity=0.85, random_state=0
    ).fit(X)
    rep = bk.metrics.external_report(models[search].blocks_, truth)
    print(
        f"{search:10s} blocks {rep['n_found']}"
        f"  recovery {rep['recovery']:.2f}"
        f"  relevance {rep['relevance']:.2f}"
    )
# [/snippet:fit]

# %%
# Purity threshold
# ----------------

# [snippet:purity]
for t in (0.6, 0.7, 0.8, 0.9, 0.95):
    m = bk.MDMBC(search="population", min_purity=t, random_state=0).fit(
        X
    )
    rec = bk.metrics.recovery(m.blocks_, truth)
    shape = np.mean([b.shape for b in m.blocks_], axis=0).round(1)
    print(
        f"min_purity {t:.2f}: blocks {len(m.blocks_):2d}"
        f"  recovery {rec:.2f}"
        f"  mean shape {shape}"
    )
# [/snippet:purity]

# %%
# Testing every dimension
# -----------------------

# [snippet:tests]
model = models["population"]
table, significant = bk.significance.dimension_tests(
    model.blocks_, X, alternative="greater"
)
print(
    table[
        [
            "block",
            "dim",
            "mean_in",
            "mean_out",
            "t",
            "p_t_adj",
            "significant",
        ]
    ].round(3)
)
print("blocks significant in every dimension:", len(significant))
# [/snippet:tests]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for k, d in enumerate((0, 1, 2)):
    b = model.blocks_[0]
    other = tuple(i for i in range(3) if i != d)
    inside = np.ones(X.shape, bool)
    for o in other:
        shape = [1, 1, 1]
        shape[o] = -1
        inside &= b.masks[o].reshape(shape)
    dens = (X * inside).sum(axis=other) / inside.sum(axis=other)
    ax[k].bar(
        np.arange(X.shape[d]),
        dens,
        color=np.where(b.masks[d], "#285780", "0.75"),
        width=1.0,
    )
    ax[k].axhline(0.85, color="#D55E00", lw=0.8, ls="--")
    ax[k].set_xlabel(f"categories of dimension {d}")
    ax[k].set_title(f"Slice densities of block 0, dimension {d}")
ax[0].set_ylabel("density inside the other dimensions")
plt.tight_layout()
