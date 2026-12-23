"""
Boolean tensor factorization
============================

When the blocks are noisy, enumeration returns thousands of fragments.
A Boolean CP decomposition explains the tensor as the Boolean sum of a few
rank-one blocks and tolerates the noise; Walk'n'Merge finds dense blocks by
random walks on the graph of the ones and merges them, and serves as its
starting point.
"""

import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

# [snippet:fit]
X, truth = bk.datasets.make_planted_blocks(
    (40, 30, 8),
    n_blocks=3,
    kind="binary",
    noise=0.1,
    background=0.05,
    overlap=True,
    random_state=2,
    block_size=[(8, 12), (6, 10), (3, 4)],
)
walk = bk.WalkNMerge(n_walks=300, min_density=0.8, random_state=0).fit(
    X
)
cp = bk.BooleanCP(rank=3, init="walk", random_state=0).fit(X)
for name, m in [("Walk'n'Merge", walk), ("BooleanCP", cp)]:
    rec = bk.metrics.recovery(m.blocks_, truth)
    rel = bk.metrics.relevance(m.blocks_, truth)
    print(
        f"{name:13s} blocks {len(m.blocks_):3d}  recovery {rec:.2f}"
        f"  relevance {rel:.2f}"
    )
print(
    "cells not explained by the CP model:",
    cp.reconstruction_error_,
    "of",
    int(X.sum()),
    "ones",
)
# [/snippet:fit]

# %%
# Choosing the rank
# -----------------

# [snippet:rank]
errors = []
for rank in range(1, 7):
    m = bk.BooleanCP(rank=rank, init="walk", random_state=0).fit(X)
    errors.append(m.reconstruction_error_)
print("reconstruction errors for ranks 1-6:", errors)
# [/snippet:rank]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(range(1, 7), errors, marker="o", color="#285780")
ax[0].set_xlabel("rank")
ax[0].set_ylabel("cells in error")
ax[0].set_title("Error of the Boolean CP model")
J = bk.metrics.jaccard_matrix(cp.blocks_, truth)
im = ax[1].imshow(J, vmin=0, vmax=1, cmap="Blues")
for (i, j), v in np.ndenumerate(J):
    ax[1].text(
        j,
        i,
        f"{v:.2f}",
        ha="center",
        va="center",
        color="white" if v > 0.5 else "black",
    )
ax[1].set_xlabel("planted block")
ax[1].set_ylabel("CP component")
ax[1].set_title("Jaccard similarity, rank 3")
plt.colorbar(im, ax=ax[1])
plt.tight_layout()
