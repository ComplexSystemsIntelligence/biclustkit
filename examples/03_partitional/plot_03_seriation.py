"""
Co-clustering by ordering and cutting
=====================================

A matrix whose rows and columns are in a good order shows its blocks along
the diagonal; cutting the order into contiguous cells turns the picture into
a co-clustering. *cocross* does both steps: it orders the rows and columns
so that few links cross (the barycentric heuristic refined by sifting) and cuts the order into
cells of maximal grouping efficacy. ``SeriationCoclustering`` wraps the two
steps as a scikit-learn estimator. A permutation test of cocross first asks
whether the matrix has block structure at all.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari

import biclustkit as bk

rng = np.random.default_rng(1)

# [snippet:data]
zr, zc = rng.integers(0, 4, 120), rng.integers(0, 4, 60)
X = (
    rng.random((120, 60))
    < np.where(zr[:, None] == zc[None, :], 0.6, 0.08)
).astype(float)
noise = (rng.random((120, 60)) < X.mean()).astype(float)
for name, data in [("planted cells", X), ("noise", noise)]:
    t = bk.ordering.structure_test(data, n_perm=99)
    print(f"{name:13s} crossing-ratio test: p = {t.p_value:.3f}")
# [/snippet:data]

# [snippet:methods]
for method in ["barycenter", "sifting", "olo", "ra", "roc"]:
    m = bk.SeriationCoclustering(method=method, random_state=0).fit(X)
    print(
        f"{method:10s} cells {len(m.blocks_)}  efficacy {m.efficacy_:.2f}"
        f"  ARI rows {ari(zr, m.row_labels_):.2f}"
        f"  columns {ari(zc, m.column_labels_):.2f}"
    )
# [/snippet:methods]

# [snippet:fit]
sc = bk.SeriationCoclustering(method="sifting", random_state=0).fit(X)
print(
    "cells:",
    len(sc.blocks_),
    " grouping efficacy:",
    round(sc.efficacy_, 2),
)
print(
    "ARI rows",
    round(ari(zr, sc.row_labels_), 2),
    " columns",
    round(ari(zc, sc.column_labels_), 2),
)
for name, est in [
    (
        "SpectralCoclustering",
        bk.SpectralCoclustering(4, random_state=0),
    ),
    ("CoclustMod", bk.CoclustMod(4, random_state=0)),
]:
    m = est.fit(X)
    eff = bk.ordering.cell_measures(X, m.row_labels_, m.column_labels_)[
        "grouping_efficacy"
    ]
    print(
        f"{name:21s} grouping efficacy {eff:.2f}"
        f"  ARI rows {ari(zr, m.row_labels_):.2f}"
    )
# [/snippet:fit]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].imshow(X, aspect="auto", cmap="Greys", interpolation="nearest")
ax[0].set_title("Data as recorded")
Xo = X[np.ix_(sc.row_order_, sc.column_order_)]
ax[1].imshow(Xo, aspect="auto", cmap="Greys", interpolation="nearest")
ax[1].set_title("cocross order (barycentre + sifting)")
ax[2].imshow(Xo, aspect="auto", cmap="Greys", interpolation="nearest")
rl, cl = (
    sc.row_labels_[sc.row_order_],
    sc.column_labels_[sc.column_order_],
)
for g in np.unique(rl):
    r, c = np.flatnonzero(rl == g), np.flatnonzero(cl == g)
    if len(r) and len(c):
        ax[2].add_patch(
            plt.Rectangle(
                (c.min() - 0.5, r.min() - 0.5),
                c.max() - c.min() + 1,
                r.max() - r.min() + 1,
                fill=False,
                ec="#D55E00",
                lw=2,
            )
        )
ax[2].set_title(
    f"Cut into {len(sc.blocks_)} cells (efficacy {sc.efficacy_:.2f})"
)
for a in ax:
    a.set_xticks([])
    a.set_yticks([])
plt.tight_layout()
