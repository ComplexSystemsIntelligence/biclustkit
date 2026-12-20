"""
Closed n-sets in a binary tensor
================================

A closed 3-set is a set of rows, columns and slices whose every cell is
one and which no further row, column or slice can extend. It is the n-way
generalisation of the closed bicluster and of the formal concept
(triadic concept analysis). The enumeration peels the smallest dimension
and calls the two-way enumerator on every subset of it.
"""

import time

import matplotlib.pyplot as plt

import biclustkit as bk

# [snippet:fit]
X, truth = bk.datasets.make_planted_blocks(
    (40, 30, 8),
    n_blocks=3,
    kind="binary",
    noise=0.0,
    background=0.05,
    overlap=True,
    random_state=2,
    block_size=[(8, 12), (6, 10), (3, 4)],
)
t = time.perf_counter()
nsets = bk.ClosedNSets(min_sizes=(3, 3, 2)).fit(X).blocks_
print(
    len(nsets),
    "closed 3-sets in",
    round(time.perf_counter() - t, 2),
    "s",
)
print("planted:", [b.shape for b in truth])
print("largest:", [b.shape for b in nsets.sorted("size")[:5]])
print("recovery", round(bk.metrics.recovery(nsets, truth), 2))
# [/snippet:fit]

# %%
# Noise breaks the blocks into fragments
# --------------------------------------

# [snippet:noise]
for noise in (0.0, 0.05, 0.1):
    Xn = bk.datasets.make_planted_blocks(
        (40, 30, 8),
        n_blocks=3,
        kind="binary",
        noise=noise,
        background=0.05,
        overlap=True,
        random_state=2,
        block_size=[(8, 12), (6, 10), (3, 4)],
    )[0]
    found = bk.ClosedNSets(min_sizes=(3, 3, 2)).fit(Xn).blocks_
    rec = bk.metrics.recovery(found, truth)
    print(
        f"noise {noise:.2f}: {len(found):5d} closed 3-sets,"
        f" recovery {rec:.2f}"
    )
# [/snippet:noise]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
b = nsets.sorted("size")[0]
S = X[..., b.masks[2]].sum(axis=2)
top = bk.BlockSet(
    [bk.Block(c.masks[:2]) for c in nsets.sorted("size")[:3]], S.shape
)
bk.viz.plot_blocks(
    S,
    top,
    ax=ax[0],
    cmap="Greys",
    title="Sum over the slices of the largest 3-set",
)
dens = [X[..., k].mean() for k in range(X.shape[2])]
ax[1].bar(
    range(X.shape[2]),
    dens,
    color=["#285780" if m else "0.7" for m in b.masks[2]],
)
ax[1].set_xlabel("slice")
ax[1].set_ylabel("density of the slice")
ax[1].set_title("Slices of the block (blue)")
plt.tight_layout()
