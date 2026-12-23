"""
Blocks across linked tables
===========================

Alarms are linked to plant units and to operator actions: two tables that
share their rows. A linked block selects alarms, units and actions so that
both tables are dense on the selected members, which no bicluster of one
table alone can do.
"""

import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

# [snippet:fit]
lt, truth = bk.datasets.make_linked_tables(random_state=0)
print(lt)
model = bk.LinkedBlocks(min_purity=0.8, random_state=0).fit(lt)
for b in model.blocks_[:3]:
    print(b, "purity", round(b.info["purity"], 2))
print("planted:", truth)

# [/snippet:fit]


# [snippet:match]
def jaccard(a, b):
    inter = sum(
        (a.masks[k] & b.masks[k]).sum() for k in a.masks if k in b.masks
    )
    union = sum(
        (a.masks[k] | b.masks[k]).sum()
        for k in set(a.masks) | set(b.masks)
        if k in a.masks and k in b.masks
    )
    return inter / union


print(
    np.array(
        [[jaccard(f, t) for t in truth] for f in model.blocks_]
    ).round(2)
)
# [/snippet:match]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
colors = ["#56B4E9", "#E69F00"]
b0, b1 = model.blocks_[:2]
order = {
    e: np.lexsort(
        (
            ~b1.masks.get(e, np.zeros(len(l), bool)),
            ~b0.masks.get(e, np.zeros(len(l), bool)),
        )
    )
    for e, l in lt.entities.items()
}
for a, (rel, M) in zip(ax, lt.relations.items()):
    ro, co = order[rel[0]], order[rel[1]]
    M = M[np.ix_(ro, co)]
    a.imshow(
        M,
        aspect="auto",
        cmap="Greys",
        vmax=2.4,
        interpolation="nearest",
    )
    for k, b in enumerate(model.blocks_[:2]):
        r, c = b.masks[rel[0]][ro], b.masks[rel[1]][co]
        rgba = np.zeros(M.shape + (4,))
        rgba[np.outer(r, c)] = (
            *plt.matplotlib.colors.to_rgb(colors[k]),
            0.6,
        )
        a.imshow(rgba, aspect="auto", interpolation="nearest")
    a.set_xlabel(f"{rel[1]} (reordered)")
    a.set_ylabel(f"{rel[0]} (reordered)")
    a.set_title(f"{rel[0]} x {rel[1]}")
plt.tight_layout()
