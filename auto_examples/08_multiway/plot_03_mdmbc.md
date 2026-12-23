> MDMBC (Kosztyán, Telcs and Abonyi, 2022) codes a block by one binary vector per dimension and grows it from a random core by hill climbing: a category enters while the block stays pure enough, and similar blocks are merged.

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_03_mdmbc.html

# Multidimensional multiblock clustering (MDMBC)

MDMBC (Kosztyán, Telcs and Abonyi, 2022) codes a block by one binary vector per dimension and grows it from a random core by hill climbing: a category enters while the block stays pure enough, and similar blocks are merged. The hill-climbing search of the paper is compared with the population search of biclustkit, and the blocks are then tested dimension by dimension against their dimensional negations.

```Python
import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

# [snippet:fit]
X, [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.datasets.make_planted_blocks(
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
    rep = bk.metrics.external_report(models[search].blocks_, [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet))
    print(
        f"{search:10s} blocks {rep['n_found']}"
        f"  recovery {rep['recovery']:.2f}"
        f"  relevance {rep['relevance']:.2f}"
    )
# [/snippet:fit]

```

```
hill       blocks 2  recovery 0.65  relevance 0.97
population blocks 3  recovery 0.98  relevance 0.98

```

## Purity threshold

```Python
# [snippet:purity]
for t in (0.6, 0.7, 0.8, 0.9, 0.95):
    m = bk.MDMBC(search="population", min_purity=t, random_state=0).fit(
        X
    )
    rec = bk.metrics.recovery([m.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet))
    shape = np.mean([[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).shape for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [m.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)], axis=0).round(1)
    print(
        f"min_purity {t:.2f}: blocks {len([m.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)):2d}"
        f"  recovery {rec:.2f}"
        f"  mean shape {shape}"
    )
# [/snippet:purity]

```

```
min_purity 0.60: blocks  3  recovery 1.00  mean shape [12.3  6.7  2. ]
min_purity 0.70: blocks  3  recovery 1.00  mean shape [12.3  6.7  2. ]
min_purity 0.80: blocks  3  recovery 0.98  mean shape [12.   6.7  2. ]
min_purity 0.90: blocks  3  recovery 0.90  mean shape [11.   6.7  2. ]
min_purity 0.95: blocks  6  recovery 0.84  mean shape [8.2 6.5 2. ]

```

## Testing every dimension

```Python
# [snippet:tests]
model = models["population"]
table, [significant](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.significance.dimension_tests(
    [model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), X, alternative="greater"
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
print("blocks significant in every dimension:", len([significant](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)))
# [/snippet:tests]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for k, d in enumerate((0, 1, 2)):
    [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) = [model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)[0]
    other = tuple(i for i in range(3) if i != d)
    inside = np.ones(X.shape, bool)
    for o in other:
        shape = [1, 1, 1]
        shape[o] = -1
        inside &= [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[o].reshape(shape)
    dens = (X * inside).sum(axis=other) / inside.sum(axis=other)
    ax[k].bar(
        np.arange(X.shape[d]),
        dens,
        color=np.where([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[d], "#285780", "0.75"),
        width=1.0,
    )
    ax[k].axhline(0.85, color="#D55E00", lw=0.8, ls="--")
    ax[k].set_xlabel(f"categories of dimension {d}")
    ax[k].set_title(f"Slice densities of block 0, dimension {d}")
ax[0].set_ylabel("density inside the other dimensions")
plt.tight_layout()

```

![Slice densities of block 0, dimension 0, Slice densities of block 0, dimension 1, Slice densities of block 0, dimension 2](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_03_mdmbc_001.png)

```
   block  dim  mean_in  mean_out       t  p_t_adj  significant
0      0    0    0.939     0.083  39.632      0.0         True
1      0    1    0.939     0.074  39.661      0.0         True
2      0    2    0.939     0.050  47.902      0.0         True
3      1    0    0.948     0.069  40.490      0.0         True
4      1    1    0.948     0.072  39.165      0.0         True
5      1    2    0.948     0.052  44.761      0.0         True
6      2    0    0.983     0.071  37.743      0.0         True
7      2    1    0.983     0.078  36.547      0.0         True
8      2    2    0.983     0.042  49.079      0.0         True
blocks significant in every dimension: 3

```

**Total running time of the script:** (0 minutes 2.707 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
