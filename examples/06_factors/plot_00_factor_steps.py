"""
Factors, tiles and fuzzy memberships step by step
=================================================

Small examples for the three ideas of the chapter: overlapping blocks as a
sum of sparse rank-one terms (dense SVD factors against sparse FABIA
loadings), the choice of a few tiles by their description length, and
fuzzy memberships and typicalities of a co-occurrence table.
"""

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
for k, b in enumerate(fab.blocks_):
    r, c = b.indices()
    print(f"factor {k}: rows {r.tolist()}, columns {c.tolist()}")
# [/snippet:fabia]

# %%
# A soft threshold, the step of the sparse SVD
# --------------------------------------------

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

# %%
# Tiles and their code length
# ---------------------------

# [snippet:tiles]
B, _ = bk.datasets.make_toy()
closed = bk.ClosedBiclusters(min_rows=1, min_cols=1).fit(B).blocks_
print(len(closed), "closed blocks")
for k in range(1, 5):
    tiles = bk.select.greedy_tiling(closed, k=k)
    covered = np.zeros(B.shape, bool)
    for t in tiles:
        covered[np.ix_(*t.masks)] = True
    print(
        k,
        "tiles cover",
        int((covered & (B == 1)).sum()),
        "of",
        int(B.sum()),
        "ones",
    )
mdl = bk.select.mdl_tiling(closed, B)
print("MDL keeps", len(mdl), "tiles:", [b.shape for b in mdl])
# [/snippet:tiles]

# %%
# Fuzzy memberships of a co-occurrence table
# ------------------------------------------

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
