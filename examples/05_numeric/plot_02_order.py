"""
Trends instead of levels: order-preserving biclusters
=====================================================

In an order-preserving bicluster every row ranks the block columns in the
same order, whatever the values. UniBic finds such rows through longest
common subsequences of the column rankings; QUBIC discretizes every row
into up, down and unchanged states and grows blocks of consistent states.
"""

import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

# [snippet:data]
X, truth = bk.datasets.make_planted_blocks(
    (120, 40),
    n_blocks=2,
    kind="order",
    noise=0.1,
    block_size=[(20, 30), (8, 12)],
    overlap=False,
    random_state=3,
)
print(
    [b.shape for b in truth],
    "order score of the planted blocks:",
    [round(bk.metrics.order_score(b, X), 2) for b in truth],
)
# [/snippet:data]

# [snippet:fit]
uni = bk.UniBic(
    n_blocks=2, min_cols=8, consistency=0.8, random_state=0
).fit(X)
qub = bk.QUBIC(n_blocks=2, q=0.25, consistency=0.9).fit(X)
for name, m in [("UniBic", uni), ("QUBIC", qub)]:
    print(
        f"{name:7s} recovery {bk.metrics.recovery(m.blocks_, truth):.2f}",
        [
            (b.shape, round(bk.metrics.order_score(b, X), 2))
            for b in m.blocks_
        ],
    )
# [/snippet:fit]

# %%
# QUBIC is built for blocks of consistent up or down states, not for
# rankings. On level-shifted blocks of the same size it does better.

# [snippet:qubic]
Xc, truth_c = bk.datasets.make_planted_blocks(
    (120, 40),
    n_blocks=2,
    kind="constant",
    signal=2.5,
    noise=0.4,
    block_size=[(20, 30), (8, 12)],
    overlap=False,
    random_state=3,
)
qc = bk.QUBIC(n_blocks=2, q=0.25, consistency=0.9).fit(Xc)
print(
    "QUBIC on constant blocks: recovery",
    round(bk.metrics.recovery(qc.blocks_, truth_c), 2),
)
# [/snippet:qubic]

b = uni.blocks_[0]
rows, cols = b.indices()
order = cols[np.argsort(X[rows][:, cols].mean(0))]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for r in rows:
    ax[0].plot(X[r, order], color="#285780", alpha=0.35)
ax[0].set_xlabel("block columns, in the common order")
ax[0].set_ylabel("value")
ax[0].set_title("Rows of the first UniBic block")
rng = np.random.default_rng(0)
for r in rng.choice(
    np.flatnonzero(~b.masks[0]), len(rows), replace=False
):
    ax[1].plot(X[r, order], color="0.5", alpha=0.35)
ax[1].set_xlabel("the same columns")
ax[1].set_title("Other rows on the same columns")
plt.tight_layout()
