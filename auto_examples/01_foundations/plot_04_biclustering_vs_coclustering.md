> Co-clustering partitions the rows and the columns: every cell of the matrix belongs to exactly one block, a pair of a row group and a column group.

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_04_biclustering_vs_coclustering.html

# Biclustering and co-clustering

Co-clustering partitions the rows and the columns: every cell of the matrix belongs to exactly one block, a pair of a row group and a column group. Biclustering looks for a few blocks that may overlap and leaves the rest of the matrix as background. The example fits both kinds of method to two matrices: one with three local, overlapping blocks in a noisy background, and one with a checkerboard, where every pair of groups has its own level. Each method does well on the structure it assumes and poorly on the other.

![Local blocks, as recorded, Co-clustering (latent block model), Biclustering (plaid model), Checkerboard, as recorded, Co-clustering (latent block model), Biclustering (plaid model)](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_04_biclustering_vs_coclustering_001.png)

```
        data           method  blocks  recovery  relevance  cell precision  cell recall
local blocks LatentBlockModel      16      0.75       0.16            0.08         1.00
local blocks            Plaid       3      0.98       0.98            0.98         1.00
checkerboard LatentBlockModel       9      1.00       1.00            1.00         1.00
checkerboard            Plaid       3      0.31       0.79            1.00         0.51

```

```Python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

# [snippet:data]
local, [truth_local](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.datasets.make_planted_blocks(
    (100, 60),
    n_blocks=3,
    kind="constant",
    signal=2.5,
    noise=0.6,
    overlap=True,
    random_state=4,
)
rng = np.random.default_rng(2)
zr, zc = rng.integers(0, 3, 100), rng.integers(0, 3, 60)
levels = np.array([[2, -1, 0], [-1, 1.5, -2], [0.5, -1.5, 2.5]])
board = levels[zr][:, zc] + rng.normal(0, 1, (100, 60))
[truth_board](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = [bk.BlockSet](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)(
    [[bk.Block](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block)((zr == k, zc == l)) for k in range(3) for l in range(3)],
    board.shape,
)
# [/snippet:data]

# [snippet:fit]
methods = {
    "LatentBlockModel": lambda: bk.LatentBlockModel(
        range(2, 6),
        range(2, 6),
        family="gaussian",
        n_init=3,
        random_state=0,
    ),
    "Plaid": lambda: bk.Plaid(n_blocks=3, random_state=0),
}
rows, fitted = , {}
for data, X, [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) in [
    ("local blocks", local, [truth_local](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)),
    ("checkerboard", board, [truth_board](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)),
]:
    for name, make in methods.items():
        model = make().fit(X)
        fitted[data, name] = model
        rep = bk.metrics.external_report([model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet))
        rows.append(
            {
                "data": data,
                "method": name,
                "blocks": rep["n_found"],
                "recovery": rep["recovery"],
                "relevance": rep["relevance"],
                "cell precision": rep["cell_precision"],
                "cell recall": rep["cell_recall"],
            }
        )
print(pd.DataFrame(rows).round(2).to_string(index=False))
# [/snippet:fit]

def show_partition(ax, X, model, title):
    r = np.argsort(model.row_labels_, kind="stable")
    c = np.argsort(model.column_labels_, kind="stable")
    ax.imshow(
        X[np.ix_(r, c)],
        aspect="auto",
        cmap="RdBu_r",
        vmin=-4,
        vmax=4,
        interpolation="nearest",
    )
    for cut in (
        np.flatnonzero(np.diff(np.sort(model.row_labels_))) + 0.5
    ):
        ax.axhline(cut, color="black", lw=0.8)
    for cut in (
        np.flatnonzero(np.diff(np.sort(model.column_labels_))) + 0.5
    ):
        ax.axvline(cut, color="black", lw=0.8)
    ax.set_title(title)

fig, ax = plt.subplots(2, 3, figsize=(13, 7.6))
for i, (data, X) in enumerate(
    [("local blocks", local), ("checkerboard", board)]
):
    ax[i, 0].imshow(
        X,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-4,
        vmax=4,
        interpolation="nearest",
    )
    ax[i, 0].set_title(f"{data.capitalize()}, as recorded")
    show_partition(
        ax[i, 1],
        X,
        fitted[data, "LatentBlockModel"],
        "Co-clustering (latent block model)",
    )
    bk.viz.plot_blocks(
        X,
        fitted[data, "Plaid"].blocks_,
        ax=ax[i, 2],
        cmap="RdBu_r",
        title="Biclustering (plaid model)",
    )
for a in ax.ravel():
    a.set_xticks()
    a.set_yticks()
plt.tight_layout()

```

**Total running time of the script:** (0 minutes 2.036 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
