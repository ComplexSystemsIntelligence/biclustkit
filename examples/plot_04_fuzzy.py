"""
Fuzzy co-clustering and fuzzy MDMBC
===================================

FCCM partitions the objects and gives typicality weights to the items of a
co-occurrence matrix; Fuzzy MDMBC gives graded memberships to every
dimension of an n-way block.
"""
import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

rng = np.random.default_rng(0)
zr, zc = rng.permutation(np.arange(120) % 3), rng.permutation(np.arange(60) % 3)
X = rng.poisson(np.where(zr[:, None] == zc[None, :], 0.6, 0.05) * 3).astype(float)
fccm = bk.FCCM(3, lambda_u=0.3, lambda_w=0.3, random_state=0).fit(X)
print("object memberships (first rows):\n", fccm.object_memberships_[:5].round(2))

Xf, truth = bk.datasets.make_fuzzy_blocks((60, 40), 3, kind="none", noise=0.05, random_state=1)
fm = bk.FuzzyMDMBC(min_purity=0.6, temperature=0.08, random_state=0).fit(Xf)
print("fuzzy recovery:", round(bk.metrics.fuzzy_recovery(fm.blocks_, truth), 2))
bk.viz.plot_memberships(fm.blocks_[0])
plt.tight_layout()
