"""
How the external measures react
===============================

Each external measure answers its own question, and the difference shows
best when the found blocks are distorted in a controlled way. Starting from
three planted blocks, the example builds eight block sets - exact, one
block missing, extra blocks, a block split in two, two blocks merged,
shrunken blocks, enlarged blocks and fragments - and scores each with every
measure. It then varies three distortions continuously.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

rng = np.random.default_rng(0)
shape = (60, 40)
truth = bk.BlockSet(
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


def resized(b, f):
    """Keep the first share f of the rows and columns of b (f > 1 adds neighbours)."""
    r, c = b.indices()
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
r0, c0 = truth[0].indices()
r1, c1 = truth[1].indices()
scenarios = {
    "exact": list(truth),
    "one missing": list(truth)[:2],
    "three extra": list(truth) + [random_block() for _ in range(3)],
    "one split": [block(r0[:10], c0), block(r0[10:], c0)]
    + list(truth)[1:],
    "two merged": [
        block(np.union1d(r0, r1), np.union1d(c0, c1)),
        truth[2],
    ],
    "shrunk to 70%": [resized(b, 0.7) for b in truth],
    "enlarged by 30%": [resized(b, 1.3) for b in truth],
    "fragments": [
        block(
            rng.choice(
                b.indices()[0], len(b.indices()[0]) // 2, replace=False
            ),
            rng.choice(
                b.indices()[1], len(b.indices()[1]) // 2, replace=False
            ),
        )
        for b in truth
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
                bk.BlockSet(bs, shape), truth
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
    for b in truth:
        canvas[np.outer(*b.masks)] = (0.85, 0.85, 0.85)
    ax.imshow(canvas, aspect="auto", interpolation="nearest")
    for k, b in enumerate(bs):
        col = plt.cm.tab10(k % 10)
        mask = np.outer(*b.masks).astype(float)
        rgba = np.zeros(shape + (4,))
        rgba[mask > 0] = (*col[:3], 0.45)
        ax.imshow(rgba, aspect="auto", interpolation="nearest")
    ax.set_title(name)
    ax.set_xticks([])
    ax.set_yticks([])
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

# %%
# Continuous distortions
# ----------------------

# [snippet:curves]
curves = {}
fs = np.linspace(0.3, 1.0, 8)
curves["block size kept"] = (
    fs,
    [
        bk.metrics.external_report(
            bk.BlockSet([resized(b, f) for b in truth], shape), truth
        )
        for f in fs
    ],
)
ks = np.arange(0, 11)
curves["extra random blocks"] = (
    ks,
    [
        bk.metrics.external_report(
            bk.BlockSet(
                list(truth) + [random_block() for _ in range(k)], shape
            ),
            truth,
        )
        for k in ks
    ],
)
ps = np.arange(1, 9)
curves["pieces per block"] = (
    ps,
    [
        bk.metrics.external_report(
            bk.BlockSet(
                [
                    block(
                        np.array_split(b.indices()[0], p)[q],
                        b.indices()[1],
                    )
                    for b in truth
                    for q in range(p)
                ],
                shape,
            ),
            truth,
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
