"""
Biclusters in numeric data
==========================

Five classic algorithms search for blocks whose values follow a model:
Cheng and Church minimise the mean squared residue of the additive model,
ISA iterates signature rows and columns, Plaid fits layers one at a time,
xMotifs looks for conserved states and LAS for large average submatrices.
Each is run on planted constant and additive blocks.
"""

import matplotlib.pyplot as plt
import pandas as pd

import biclustkit as bk

# [snippet:run]
methods = {
    "ChengChurch": lambda: bk.ChengChurch(
        n_blocks=3, delta=0.3, random_state=0
    ),
    "ISA": lambda: bk.ISA(random_state=0),
    "Plaid": lambda: bk.Plaid(n_blocks=3, random_state=0),
    "xMotifs": lambda: bk.XMotifs(
        n_blocks=3, n_seeds=30, n_sets=200, set_size=4, random_state=0
    ),
    "LAS": lambda: bk.LAS(n_blocks=3, random_state=0),
}
rows, fitted = [], {}
for kind in ("constant", "additive"):
    X, truth = bk.datasets.make_planted_blocks(
        (150, 60),
        n_blocks=3,
        kind=kind,
        signal=2.5,
        noise=0.5,
        overlap=False,
        random_state=7,
    )
    for name, make in methods.items():
        # xMotifs works on discrete states: the low, middle and high third
        # of a column
        Xin = (
            bk.Discretizer(n_bins=3).fit_transform(X)
            if name == "xMotifs"
            else X
        )
        model = make().fit(Xin)
        fitted[kind, name] = (X, model)
        rep = bk.metrics.external_report(model.blocks_, truth)
        rows.append(
            {
                "kind": kind,
                "method": name,
                "blocks": rep["n_found"],
                "recovery": rep["recovery"],
                "relevance": rep["relevance"],
            }
        )
res = pd.DataFrame(rows)
table = res.pivot(
    index="method", columns="kind", values=["recovery", "relevance"]
)
print(table.round(2))
# [/snippet:run]

# %%
# The residue of the blocks
# -------------------------
#
# Cheng and Church find nothing of the planted blocks. The mean squared
# residue of the planted blocks is about 0.24, below ``delta``, but the
# blocks are also where the residue of the whole matrix is largest, so the
# deletion phase removes their rows first and ends in flat background
# regions whose residue is just as low.

# [snippet:msr]
X, model = fitted["additive", "ChengChurch"]
for b in list(model.blocks_) + list(
    bk.datasets.make_planted_blocks(
        (150, 60),
        n_blocks=3,
        kind="additive",
        signal=2.5,
        noise=0.5,
        overlap=False,
        random_state=7,
    )[1]
):
    print(
        b.shape,
        "MSR",
        round(bk.metrics.msr(b, X), 3),
        "variance",
        round(bk.metrics.variance(b, X), 3),
    )
# [/snippet:msr]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
bk.viz.plot_blocks(
    *[
        fitted["constant", "ISA"][0],
        fitted["constant", "ISA"][1].blocks_,
    ],
    ax=ax[0],
    cmap="RdBu_r",
    title="ISA on constant blocks",
)
bk.viz.plot_blocks(
    *[
        fitted["additive", "Plaid"][0],
        fitted["additive", "Plaid"][1].blocks_,
    ],
    ax=ax[1],
    cmap="RdBu_r",
    title="Plaid on additive blocks",
)
X, model = fitted["additive", "Plaid"]
bk.viz.plot_profiles(X, model.blocks_[0], ax=ax[2])
ax[2].set_title("Profiles of the rows of the first Plaid layer")
plt.tight_layout()
