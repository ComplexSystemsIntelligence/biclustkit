> In an order-preserving bicluster every row ranks the block columns in the same order, whatever the values. UniBic finds such rows through longest common subsequences of the column rankings;

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_02_order.html

# Trends instead of levels: order-preserving biclusters

In an order-preserving bicluster every row ranks the block columns in the same order, whatever the values. UniBic finds such rows through longest common subsequences of the column rankings; QUBIC discretizes every row into up, down and unchanged states and grows blocks of consistent states.

```Python
import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

# [snippet:data]
X, [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.datasets.make_planted_blocks(
    (120, 40),
    n_blocks=2,
    kind="order",
    noise=0.1,
    block_size=[(20, 30), (8, 12)],
    overlap=False,
    random_state=3,
)
print(
    [[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).shape for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)],
    "order score of the planted blocks:",
    [round(bk.metrics.order_score([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block), X), 2) for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)],
)
# [/snippet:data]

# [snippet:fit]
uni = bk.UniBic(
    n_blocks=2, min_cols=8, consistency=0.8, random_state=0
).fit(X)
qub = bk.QUBIC(n_blocks=2, q=0.25, consistency=0.9).fit(X)
for name, m in [("UniBic", uni), ("QUBIC", qub)]:
    print(
        f"{name:7s} recovery {bk.metrics.recovery([m.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)):.2f}",
        [
            ([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).shape, round(bk.metrics.order_score([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block), X), 2))
            for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [m.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)
        ],
    )
# [/snippet:fit]

```

```
[(28, 10), (23, 8)] order score of the planted blocks: [0.98, 0.99]
UniBic  recovery 0.69 [((28, 10), 0.98), ((15, 8), 0.96)]
QUBIC   recovery 0.19 [((19, 6), 0.96), ((5, 6), 0.76)]

```

QUBIC is built for blocks of consistent up or down states, not for rankings. On level-shifted blocks of the same size it does better.

```Python
# [snippet:qubic]
Xc, [truth_c](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.datasets.make_planted_blocks(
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
    round(bk.metrics.recovery([qc.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), [truth_c](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)), 2),
)
# [/snippet:qubic]

[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) = [uni.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)[0]
rows, cols = [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()
order = cols[np.argsort(X[rows][:, cols].mean(0))]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for r in rows:
    ax[0].plot(X[r, order], color="#285780", alpha=0.35)
ax[0].set_xlabel("block columns, in the common order")
ax[0].set_ylabel("value")
ax[0].set_title("Rows of the first UniBic block")
rng = np.random.default_rng(0)
for r in rng.choice(
    np.flatnonzero(~[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[0]), len(rows), replace=False
):
    ax[1].plot(X[r, order], color="0.5", alpha=0.35)
ax[1].set_xlabel("the same columns")
ax[1].set_title("Other rows on the same columns")
plt.tight_layout()

```

![Rows of the first UniBic block, Other rows on the same columns](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_02_order_001.png)

```
QUBIC on constant blocks: recovery 0.96

```

**Total running time of the script:** (0 minutes 0.549 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
