"""
Six kinds of blocks
===================

What makes a group of rows and columns a block depends on the model of the
values inside it. The generator plants each of the six kinds used in the
book, without noise, sorted so that the block is in the top-left corner, so that their patterns can be compared; the internal
measures show which kind each measure rewards.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

kinds = [
    "binary",
    "constant",
    "additive",
    "multiplicative",
    "order",
    "count",
]

# [snippet:kinds]
rows = []
fig, axes = plt.subplots(1, 6, figsize=(13, 2.6))
for ax, kind in zip(axes, kinds):
    X, truth = bk.datasets.make_planted_blocks(
        (20, 16),
        n_blocks=1,
        kind=kind,
        noise=0.0,
        block_size=[(10, 10), (8, 8)],
        random_state=1,
    )
    b = truth[0]
    rows.append(
        {
            "kind": kind,
            "variance": bk.metrics.variance(b, X),
            "MSR": bk.metrics.msr(b, X),
            "scaling MSR": bk.metrics.scaling_msr(b, X),
            "order": bk.metrics.order_score(b, X),
        }
    )
    ro, co = bk.viz.block_order(X, truth)
    ax.imshow(X[np.ix_(ro, co)], aspect="auto", cmap="viridis")
    ax.set_title(kind)
    ax.set_xticks([])
    ax.set_yticks([])
print(pd.DataFrame(rows).set_index("kind").round(3))
# [/snippet:kinds]
plt.tight_layout()
