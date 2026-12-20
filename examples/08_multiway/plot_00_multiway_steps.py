"""
Blocks of a three-way array step by step
========================================

The shopping baskets of the book's toy example over four weeks: a binary
array of customers x products x weeks. The closed 3-sets list the complete
blocks; one hill climb of MDMBC, traced slice by slice, grows a dense block
from a single purchase and tolerates the missing purchases.
"""

import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

# [snippet:data]
B2, _ = bk.datasets.make_toy()
T = np.stack([B2, B2, B2, B2], axis=2).astype(int)  # 8 x 6 x 4 weeks
T[:4, :3, 3] = 0  # week 3: no breakfast block
T[1, 0, 1] = 0  # Bence skipped bread in week 1
T[5, 3, 2] = 0  # Feri skipped coffee in week 2
print("ones per week:", T.sum((0, 1)))
# [/snippet:data]

# [snippet:nsets]
ns = bk.ClosedNSets(min_sizes=(2, 2, 2)).fit(T)
for b in ns.blocks_:
    print([idx.tolist() for idx in b.indices()])
# [/snippet:nsets]


# [snippet:climb]
def slice_density(T, sets, d):
    """Share of ones in the slice of every category of dimension d."""
    sub = T
    for e in range(T.ndim):
        if e != d:
            sub = np.take(sub, sorted(sets[e]), axis=e)
    other = tuple(e for e in range(T.ndim) if e != d)
    return sub.mean(axis=other)


t = 0.8
sets = [{0}, {0}, {0}]  # core: Anna bought bread in week 0
for sweep in range(3):
    changed = False
    for d, name in enumerate(["customers", "products", "weeks"]):
        p = slice_density(T, sets, d)
        new = set(np.flatnonzero(p >= t).tolist())
        print(
            f"sweep {sweep}, {name:9s}: densities {p.round(2).tolist()}"
            f" -> {sorted(new)}"
        )
        changed |= new != sets[d]
        sets[d] = new
    if not changed:
        break
cells = T[np.ix_(*[sorted(s) for s in sets])]
print(
    "block:",
    [sorted(s) for s in sets],
    " purity",
    round(cells.mean(), 3),
)
# [/snippet:climb]

fig, ax = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
for k in range(4):
    ax[k].imshow(T[:, :, k], cmap="Greys", vmin=0, vmax=1.4)
    ax[k].set_title(f"week {k}")
    ax[k].set_xticks(range(6))
ax[0].set_yticks(range(8))
fig.tight_layout()
