"""
Spectral and modularity co-clustering
=====================================

Partitional co-clustering splits the rows and the columns into groups at
the same time. The diagonal model (every row group pairs with one column
group) and the checkerboard model (every pair of groups has its own level)
are fitted by spectral methods; modularity and information-theoretic
co-clustering treat the matrix as a bipartite graph or a joint
distribution.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari

import biclustkit as bk

rng = np.random.default_rng(0)

# [snippet:data]
zr, zc = rng.integers(0, 4, 150), rng.integers(0, 4, 80)
diag = rng.poisson(np.where(zr[:, None] == zc[None, :], 3.0, 0.3)).astype(float)
levels = rng.normal(0, 2, (3, 3))
cr, cc = rng.integers(0, 3, 150), rng.integers(0, 3, 80)
check = levels[cr][:, cc] + rng.normal(0, 1, (150, 80))
# [/snippet:data]

# [snippet:fit]
models = {
    "SpectralCoclustering": (bk.SpectralCoclustering(4,
                                                     random_state=0), diag, zr, zc),
    "CoclustMod": (bk.CoclustMod(4, random_state=0), diag, zr, zc),
    "CoclustInfo": (bk.CoclustInfo(4, 4, random_state=0), diag, zr, zc),
    "SpectralBiclustering": (bk.SpectralBiclustering((3, 3), method="log",
                                                     random_state=0), check, cr, cc)
}
for name, (m, X, r, c) in models.items():
    m.fit(X)
    rows, cols = ari(r, m.row_labels_), ari(c, m.column_labels_)
    print(f"{name:21s} ARI rows {rows:.2f}  columns {cols:.2f}")
# [/snippet:fit]

fig, ax = plt.subplots(1, 4, figsize=(13, 3.2))
ax[0].imshow(diag, aspect="auto", cmap="Greys", vmax=6)
ax[0].set_title("Diagonal structure, as recorded")
m = models["SpectralCoclustering"][0]
ax[1].imshow(diag[np.argsort(m.row_labels_)][:, np.argsort(m.column_labels_)],
             aspect="auto", cmap="Greys", vmax=6)
ax[1].set_title("Reordered by spectral co-clustering")
ax[2].imshow(check, aspect="auto", cmap="RdBu_r", vmin=-5, vmax=5)
ax[2].set_title("Checkerboard, as recorded")
m = models["SpectralBiclustering"][0]
ax[3].imshow(check[np.argsort(m.row_labels_)][:, np.argsort(m.column_labels_)],
             aspect="auto", cmap="RdBu_r", vmin=-5, vmax=5)
ax[3].set_title("Reordered by spectral biclustering")
for a in ax:
    a.set_xticks([])
    a.set_yticks([])
plt.tight_layout()
