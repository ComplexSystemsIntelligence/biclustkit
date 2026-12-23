> Each external measure answers its own question, and the difference shows best when the found blocks are distorted in a controlled way.

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_04_measures.html

# How the external measures react

Each external measure answers its own question, and the difference shows best when the found blocks are distorted in a controlled way. Starting from three planted blocks, the example builds eight block sets - exact, one block missing, extra blocks, a block split in two, two blocks merged, shrunken blocks, enlarged blocks and fragments - and scores each with every measure. It then varies three distortions continuously.

```Python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

rng = np.random.default_rng(0)
shape = (60, 40)
[truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = [bk.BlockSet](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)(
    [
        bk.Block.from_indices(
            shape, [np.arange(0, 20), np.arange(0, 12)]
        ),
        bk.Block.from_indices(
            shape, [np.arange(15, 35), np.arange(10, 24)]
        ),
        bk.Block.from_indices(
            shape, [np.arange(40, 56), np.arange(26, 38)]
        ),
    ],
    shape,
)

def block(rows, cols):
    return bk.Block.from_indices(
        shape, [np.asarray(rows), np.asarray(cols)]
    )

def resized([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block), f):
    """Keep the first share f of the rows and columns of b (f > 1 adds neighbours)."""
    r, c = [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()
    nr, nc = max(1, round(len(r) * f)), max(1, round(len(c) * f))
    rr = np.arange(r[0], min(r[0] + nr, shape[0]))
    cc = np.arange(c[0], min(c[0] + nc, shape[1]))
    return block(rr, cc)

def random_block():
    return block(
        rng.choice(shape[0], 10, replace=False),
        rng.choice(shape[1], 6, replace=False),
    )

# [snippet:scenarios]
r0, c0 = [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)[0].indices()
r1, c1 = [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)[1].indices()
scenarios = {
    "exact": list([truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)),
    "one missing": list([truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet))[:2],
    "three extra": list([truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)) + [random_block() for _ in range(3)],
    "one split": [block(r0[:10], c0), block(r0[10:], c0)]
    + list([truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet))[1:],
    "two merged": [
        block(np.union1d(r0, r1), np.union1d(c0, c1)),
        [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)[2],
    ],
    "shrunk to 70%": [resized([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block), 0.7) for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)],
    "enlarged by 30%": [resized([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block), 1.3) for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)],
    "fragments": [
        block(
            rng.choice(
                [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()[0], len([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()[0]) // 2, replace=False
            ),
            rng.choice(
                [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()[1], len([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()[1]) // 2, replace=False
            ),
        )
        for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)
        for _ in range(4)
    ],
}
measures = [
    "recovery",
    "relevance",
    "consensus",
    "ce",
    "rnia",
    "cell_precision",
    "cell_recall",
]
table = (
    pd.DataFrame(
        {
            name: bk.metrics.external_report(
                [bk.BlockSet](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)(bs, shape), [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)
            )
            for name, bs in scenarios.items()
        }
    )
    .T[measures]
    .astype(float)
)
print(table.round(2).to_string())
# [/snippet:scenarios]

fig, axes = plt.subplots(2, 4, figsize=(12, 5.6))
for ax, (name, bs) in zip(axes.ravel(), scenarios.items()):
    canvas = np.ones(shape + (3,))
    for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet):
        canvas[np.outer(*[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks)] = (0.85, 0.85, 0.85)
    ax.imshow(canvas, aspect="auto", interpolation="nearest")
    for k, [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in enumerate(bs):
        col = plt.cm.tab10(k % 10)
        mask = np.outer(*[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks).astype(float)
        rgba = np.zeros(shape + (4,))
        rgba[mask > 0] = (*col[:3], 0.45)
        ax.imshow(rgba, aspect="auto", interpolation="nearest")
    ax.set_title(name)
    ax.set_xticks()
    ax.set_yticks()
plt.suptitle("Found blocks (colours) over the planted blocks (grey)")
plt.tight_layout()

fig, ax = plt.subplots(figsize=(8.5, 4.2))
im = ax.imshow(
    table.values, vmin=0, vmax=1, cmap="Blues", aspect="auto"
)
ax.set_xticks(
    range(len(measures)),
    [m.replace("_", " ") for m in measures],
    rotation=30,
    ha="right",
)
ax.set_yticks(range(len(table)), table.index)
for (i, j), v in np.ndenumerate(table.values):
    ax.text(
        j,
        i,
        f"{v:.2f}",
        ha="center",
        va="center",
        color="white" if v > 0.6 else "black",
        fontsize=8,
    )
plt.colorbar(im, ax=ax)
ax.set_title("Every measure under every distortion")
plt.tight_layout()

```

- ![Found blocks (colours) over the planted blocks (grey), exact, one missing, three extra, one split, two merged, shrunk to 70%, enlarged by 30%, fragments](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_04_measures_001.png)- ![Every measure under every distortion](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_04_measures_002.png)```
                 recovery  relevance  consensus    ce  rnia  cell_precision  cell_recall
exact                1.00       1.00       1.00  1.00  1.00            1.00         1.00
one missing          0.67       1.00       0.67  0.73  0.73            1.00         0.73
three extra          1.00       0.52       0.50  0.80  0.80            0.84         1.00
one split            0.83       0.75       0.62  0.83  1.00            1.00         1.00
two merged           0.54       0.67       0.44  0.45  0.67            0.68         1.00
shrunk to 70%        0.48       0.48       0.48  0.48  0.48            1.00         0.48
enlarged by 30%      0.62       0.62       0.62  0.61  0.61            0.64         1.00
fragments            0.25       0.25       0.06  0.19  0.51            1.00         0.68

```## Continuous distortions

```Python
# [snippet:curves]
curves = {}
fs = np.linspace(0.3, 1.0, 8)
curves["block size kept"] = (
    fs,
    [
        bk.metrics.external_report(
            [bk.BlockSet](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)([resized([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block), f) for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)], shape), [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)
        )
        for f in fs
    ],
)
ks = np.arange(0, 11)
curves["extra random blocks"] = (
    ks,
    [
        bk.metrics.external_report(
            [bk.BlockSet](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)(
                list([truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)) + [random_block() for _ in range(k)], shape
            ),
            [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet),
        )
        for k in ks
    ],
)
ps = np.arange(1, 9)
curves["pieces per block"] = (
    ps,
    [
        bk.metrics.external_report(
            [bk.BlockSet](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)(
                [
                    block(
                        np.array_split([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()[0], p)[q],
                        [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()[1],
                    )
                    for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)
                    for q in range(p)
                ],
                shape,
            ),
            [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet),
        )
        for p in ps
    ],
)
# [/snippet:curves]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for a, (name, (x, reps)) in zip(ax, curves.items()):
    for m in measures:
        a.plot(
            x,
            [r[m] for r in reps],
            marker="o",
            ms=3,
            label=m.replace("_", " "),
        )
    a.set_xlabel(name)
    a.set_title(f"Measures against the {name}")
ax[0].set_ylabel("score")
ax[2].legend(frameon=False, fontsize=7)
plt.tight_layout()

```

![Measures against the block size kept, Measures against the extra random blocks, Measures against the pieces per block](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_04_measures_003.png)

**Total running time of the script:** (0 minutes 0.739 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
