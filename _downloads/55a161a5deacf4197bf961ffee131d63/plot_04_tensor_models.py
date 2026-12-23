"""
Triclustering and tensor block models
=====================================

Numeric tensors have their own models. The tensor block model partitions
every mode and gives every combination of groups its own mean (the
checkerboard model in n dimensions); the number of groups per mode is
chosen by BIC. delta-Trimax extends the Cheng and Church residue to three
dimensions and deletes and adds whole rows, columns and slices.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari

import biclustkit as bk

rng = np.random.default_rng(1)

# [snippet:data]
ks = (4, 3, 2)
labels = [rng.integers(0, k, n) for k, n in zip(ks, (60, 40, 12))]
core = rng.normal(0, 2, ks)
X = core[np.ix_(*labels)] + rng.normal(0, 1, (60, 40, 12))
# [/snippet:data]

# [snippet:fit]
tbm = bk.TensorBlockModel(
    n_clusters=[(3, 4, 5), (2, 3, 4), (2, 3)],
    random_state=0,  # candidates per mode
).fit(X)
print(tbm.bic_table_.sort_values("bic").head(4))
print(
    "ARI per mode:",
    [round(ari(t, f), 2) for t, f in zip(labels, tbm.labels_per_mode_)],
)
# [/snippet:fit]

# %%
# delta-Trimax
# ------------

# [snippet:trimax]
for frac in (0.5, 0.4, 0.3):
    Y = rng.normal(0, 1, (60, 40, 12))
    n = [int(frac * k) for k in Y.shape]
    a, b, c = (rng.normal(0, 1, k) for k in n)
    Y[: n[0], : n[1], : n[2]] = (
        a[:, None, None]
        + b[None, :, None]
        + c[None, None, :]
        + rng.normal(0, 0.2, n)
    )
    planted = bk.Block.from_indices(Y.shape, [np.arange(k) for k in n])
    tri = bk.DeltaTrimax(n_blocks=1, delta=0.06, random_state=0).fit(Y)
    b = tri.blocks_[0]
    print(
        f"block {n}: found {b.shape}, residue {bk.metrics.msr(b, Y):.3f},"
        f" Jaccard with the planted block {b.jaccard(planted):.2f}"
    )
# [/snippet:trimax]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
tab = tbm.bic_table_.sort_values("bic").head(8)
ax[0].bar(
    [str(tuple(c)) for c in tab["clusters"]],
    tab["bic"] - tab["bic"].min(),
    color="#285780",
)
ax[0].set_ylabel("BIC above the minimum")
ax[0].set_xlabel("groups per mode")
ax[0].set_title("The eight best numbers of groups")
ax[0].tick_params(axis="x", rotation=30)
order = [np.argsort(l, kind="stable") for l in tbm.labels_per_mode_]
Z = X[np.ix_(*order)]
ax[1].imshow(
    Z[..., Z.shape[2] // 2 - 1],
    aspect="auto",
    cmap="RdBu_r",
    vmin=-5,
    vmax=5,
)
ax[1].set_title("One slice, rows and columns ordered by the groups")
ax[1].set_xticks([])
ax[1].set_yticks([])
plt.tight_layout()
