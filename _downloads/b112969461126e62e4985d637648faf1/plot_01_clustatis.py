"""
Clustering blocks of variables: CLUSTATIS
=========================================

In a multi-block data set the same objects are described by several
tables: sensory profiles of the same products by several assessors,
indicators of the same universities in several fields. CLUSTATIS groups
the tables whose configurations of the objects agree (measured by the RV
coefficient) and gives each group a compromise; tables that agree with no
group go to a noise cluster.
"""

import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

rng = np.random.default_rng(0)

# [snippet:data]
n = 30
views = [
    rng.normal(size=(n, 2)) for _ in range(3)
]  # three latent configurations
tables, groups = [], []
for g, V in enumerate(views):
    for _ in range(5):
        A = rng.normal(size=(2, rng.integers(3, 7)))
        tables.append(V @ A + rng.normal(0, 0.4, (n, A.shape[1])))
        groups.append(g)
for _ in range(3):  # three tables of pure noise
    tables.append(rng.normal(size=(n, 4)))
    groups.append(-1)
# [/snippet:data]

# [snippet:fit]
cs = bk.CLUSTATIS(noise_threshold=0.3).fit(tables)
print("clusters:", cs.n_clusters_)
print("labels:", cs.labels_)
print("planted:", np.array(groups))
print("RV with the compromise:", cs.rv_.round(2))
# [/snippet:fit]

# [snippet:rv]
R = np.array(
    [[bk.rv_coefficient(a, b) for b in tables] for a in tables]
)
# [/snippet:rv]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
im = ax[0].imshow(R, vmin=0, vmax=1, cmap="Blues")
ax[0].set_title("RV coefficients of the 18 tables")
ax[0].set_xlabel("table")
ax[0].set_ylabel("table")
plt.colorbar(im, ax=ax[0])
h = cs.merge_history_
ax[1].plot(h["n_clusters"], h["increase"], marker="o", color="#285780")
ax[1].set_xlabel("number of clusters after the merge")
ax[1].set_ylabel("increase of the criterion")
ax[1].invert_xaxis()
ax[1].set_title("Agglomeration: the jump marks the clusters")
plt.tight_layout()
