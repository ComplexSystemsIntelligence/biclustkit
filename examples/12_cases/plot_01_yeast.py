"""
Gene expression: the yeast cell cycle
=====================================

The matrix analysed by Cheng and Church (2000): 2884 yeast genes measured
at 17 time points of the cell cycle (Cho et al. 1998, as preprocessed by
Tavazoie et al. 1999). Genes that respond together do so in some phases of
the cycle only, which is why the data became the first benchmark of
biclustering. Three views are compared: Cheng and Church with the
residue limit of the original paper, UniBic for genes that keep the same
temporal order, and FABIA on log-scaled, gene-standardised data.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

# [snippet:data]
yeast = (
    bk.datasets.load_yeast_tavazoie().dropna()
)  # two genes have missing values
yeast = yeast[yeast.std(axis=1) > 0]  # and some are constant
X = yeast.values
Z = np.log2(np.maximum(X, 1))
Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
print(X.shape)
# [/snippet:data]

# [snippet:fit]
found = {
    "Cheng-Church": bk.ChengChurch(
        n_blocks=5, delta=300, random_state=0
    )
    .fit(X)
    .blocks_,
    "UniBic": bk.UniBic(n_blocks=5, min_cols=6, random_state=0)
    .fit(X)
    .blocks_,
    "FABIA": bk.FABIA(n_components=5, random_state=0).fit(Z).blocks_,
}
rows = []
for name, bs in found.items():
    for k, b in enumerate(bs):
        rows.append(
            {
                "method": name,
                "block": k,
                "genes": b.shape[0],
                "times": b.shape[1],
                "MSR (raw)": bk.metrics.msr(b, X),
                "order": bk.metrics.order_score(b, X),
            }
        )
print(pd.DataFrame(rows).round(2).to_string(index=False))
# [/snippet:fit]

# [snippet:agree]
genes = {
    name: np.flatnonzero(np.any([b.masks[0] for b in bs], axis=0))
    for name, bs in found.items()
}
for a in genes:
    jac = {
        b: len(np.intersect1d(genes[a], genes[b]))
        / len(np.union1d(genes[a], genes[b]))
        for b in genes
        if b != a
    }
    print(a, {b: round(v, 2) for b, v in jac.items()})
# [/snippet:agree]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), sharey=False)
for a, name in zip(ax, found):
    b = found[name][0]
    r, c = b.indices()
    for i in r[:150]:
        a.plot(
            range(X.shape[1]), Z[i], color="#285780", alpha=0.08, lw=0.8
        )
    a.plot(range(X.shape[1]), Z[r].mean(0), color="#D55E00", lw=2)
    for j in c:
        a.axvspan(j - 0.5, j + 0.5, color="#E69F00", alpha=0.12, lw=0)
    a.set_title(f"{name}, block 0: {len(r)} genes")
    a.set_xlabel("time point (block columns shaded)")
ax[0].set_ylabel("standardised log expression")
plt.tight_layout()
