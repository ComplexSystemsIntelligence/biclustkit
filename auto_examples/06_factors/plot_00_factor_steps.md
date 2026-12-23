> Small examples for the three ideas of the chapter: overlapping blocks as a sum of sparse rank-one terms (dense SVD factors against sparse FABIA loadings), the choice of a few tiles by their description length, and fuzzy…

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_00_factor_steps.html

# Factors, tiles and fuzzy memberships step by step

Small examples for the three ideas of the chapter: overlapping blocks as a sum of sparse rank-one terms (dense SVD factors against sparse FABIA loadings), the choice of a few tiles by their description length, and fuzzy memberships and typicalities of a co-occurrence table.

```Python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

# [snippet:data]
# simulated: two overlapping multiplicative blocks in a 10 x 8 matrix
lam1 = np.array([2, 3, 2, 3, 0, 0, 0, 0, 0, 0.0])  # rows of block 1
z1 = np.array([1, 1, 1, 1, 0, 0, 0, 0.0])  # columns of block 1
lam2 = np.array([0, 0, 0, 2, 3, 2, 3, 0, 0, 0.0])  # rows of block 2
z2 = np.array([0, 0, 0, 1, 1, 1, 0, 0.0])  # columns of block 2
rng = np.random.default_rng(0)
X = (
    np.outer(lam1, z1)
    + np.outer(lam2, z2)
    + rng.normal(0, 0.2, (10, 8))
)
print(X.round(1))
# [/snippet:data]

# [snippet:svd]
U, s, Vt = np.linalg.svd(X)
print("singular values:", s.round(2)[:4])
print("first two right singular vectors:\n", Vt[:2].round(2))
# [/snippet:svd]

# [snippet:fabia]
fab = bk.FABIA(n_components=2, center=False, random_state=0).fit(X)
print("FABIA loadings (rows x factors):\n", fab.loadings_.round(2))
for k, [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in enumerate([fab.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)):
    r, c = [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()
    print(f"factor {k}: rows {r.tolist()}, columns {c.tolist()}")
# [/snippet:fabia]

```

```
[[ 2.   2.   2.1  2.  -0.1  0.1  0.3  0.2]
 [ 2.9  2.7  2.9  3.  -0.5 -0.  -0.2 -0.1]
 [ 1.9  1.9  2.1  2.2 -0.   0.3 -0.1  0.1]
 [ 3.2  3.   2.9  4.8  1.9  2.  -0.2 -0. ]
 [-0.   0.1  0.   3.1  2.9  3.   0.2  0.3]
 [-0.3  0.3  0.3  2.2  2.1  1.9  0.3  0.4]
 [ 0.4  0.3  0.1  2.8  3.   3.1 -0.3  0.1]
 [ 0.1  0.1 -0.2 -0.1 -0.1 -0.2  0.3 -0.1]
 [ 0.1 -0.1  0.3  0.3  0.1 -0.4  0.   0.1]
 [ 0.2 -0.1  0.4 -0.3 -0.1  0.2  0.   0.4]]
singular values: [12.03  6.77  0.91  0.76]
first two right singular vectors:
 [[-0.37 -0.36 -0.36 -0.66 -0.27 -0.31  0.01 -0.02]
 [-0.38 -0.33 -0.38  0.12  0.56  0.52  0.02  0.05]]
FABIA loadings (rows x factors):
 [[ 0.03  1.05]
 [-0.01  1.51]
 [ 0.11  1.03]
 [ 0.95  1.54]
 [ 1.39  0.03]
 [ 0.95  0.05]
 [ 1.37  0.06]
 [-0.07 -0.  ]
 [-0.03  0.08]
 [-0.03  0.03]]
factor 0: rows [0, 1, 2, 3], columns [0, 1, 2, 3]
factor 1: rows [3, 4, 5, 6], columns [3, 4, 5]

```

## A soft threshold, the step of the sparse SVD

```Python
# [snippet:soft]
u = U[:, 0]
a = X.T @ u  # least-squares update of v
w = 1 / np.abs(Vt[0]) ** 2  # adaptive weights, gamma = 2
lam = 0.15
v = np.sign(a) * np.maximum(np.abs(a) - lam * w / 2, 0)
print("X'u      :", a.round(2))
print("weights  :", w.round(1))
print("sparse v :", v.round(2))
# [/snippet:soft]

```

```
X'u      : [-4.41 -4.39 -4.35 -7.89 -3.3  -3.75  0.17 -0.2 ]
weights  : [7.5000e+00 7.5000e+00 7.7000e+00 2.3000e+00 1.3300e+01 1.0300e+01
 5.1904e+03 3.5415e+03]
sparse v : [-3.85 -3.83 -3.78 -7.71 -2.31 -2.98  0.   -0.  ]

```

## Tiles and their code length

```Python
# [snippet:tiles]
B, [_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.datasets.make_toy()
[closed](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.ClosedBiclusters(min_rows=1, min_cols=1).fit(B).blocks_
print(len([closed](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)), "closed blocks")
for k in range(1, 5):
    [tiles](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.select.greedy_tiling([closed](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), k=k)
    covered = np.zeros(B.shape, bool)
    for [t](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [tiles](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet):
        covered[np.ix_(*[t](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks)] = True
    print(
        k,
        "tiles cover",
        int((covered & (B == 1)).sum()),
        "of",
        int(B.sum()),
        "ones",
    )
[mdl](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.select.mdl_tiling([closed](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), B)
print("MDL keeps", len([mdl](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)), "tiles:", [[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).shape for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [mdl](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)])
# [/snippet:tiles]

```

```
8 closed blocks
1 tiles cover 12 of 25 ones
2 tiles cover 22 of 25 ones
3 tiles cover 24 of 25 ones
4 tiles cover 25 of 25 ones
MDL keeps 2 tiles: [(4, 3), (4, 3)]

```

## Fuzzy memberships of a co-occurrence table

```Python
# [snippet:fccm]
loans = np.array(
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
        [3, 3, 2, 0, 3, 0],
    ],
    float,
)  # reader 9 reads crime and romance
genres = ["crime", "romance", "thriller", "science", "drama", "history"]
fc = bk.FCCM(
    n_clusters=3, lambda_u=0.3, lambda_w=0.3, random_state=0
).fit(loans)
print(
    pd.DataFrame(
        fc.object_memberships_.round(2),
        index=[f"reader {i}" for i in range(10)],
    )
)
print(pd.DataFrame(fc.mode_weights_[0].round(2), index=genres))
# [/snippet:fccm]

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].imshow(X, cmap="RdBu_r", vmin=-9, vmax=9, aspect="auto")
ax[0].set_title("two overlapping blocks")
ax[1].plot(np.abs(Vt[0]), "o-", label="SVD $|v_1|$")
ax[1].plot(np.abs(Vt[1]), "s-", label="SVD $|v_2|$")
ax[1].plot(
    np.abs(v) / max(np.abs(v).max(), 1e-12), "^--", label="sparse $|v|$"
)
ax[1].set_xlabel("column")
ax[1].set_title("dense and sparse column vectors")
ax[1].legend(fontsize=8, frameon=False)
im = ax[2].imshow(
    fc.object_memberships_, cmap="Greens", vmin=0, vmax=1, aspect="auto"
)
ax[2].set_yticks(range(10), [f"reader {i}" for i in range(10)])
ax[2].set_xticks(range(3), ["cluster 0", "cluster 1", "cluster 2"])
ax[2].set_title("FCCM memberships")
fig.colorbar(im, ax=ax[2], fraction=0.046)
fig.tight_layout()

```

![two overlapping blocks, dense and sparse column vectors, FCCM memberships](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_00_factor_steps_001.png)

```
             0     1     2
reader 0  1.00  0.00  0.00
reader 1  0.00  0.00  1.00
reader 2  1.00  0.00  0.00
reader 3  0.00  1.00  0.00
reader 4  0.00  0.00  1.00
reader 5  0.00  1.00  0.00
reader 6  1.00  0.00  0.00
reader 7  0.00  0.00  0.99
reader 8  0.00  1.00  0.00
reader 9  0.67  0.33  0.01
            0     1     2
crime     0.0  0.54  0.00
romance   0.5  0.00  0.00
thriller  0.0  0.46  0.00
science   0.0  0.00  0.81
drama     0.5  0.00  0.00
history   0.0  0.00  0.19

```

**Total running time of the script:** (0 minutes 0.323 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
