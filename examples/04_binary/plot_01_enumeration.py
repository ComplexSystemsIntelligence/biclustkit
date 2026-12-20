"""
Enumerating all closed biclusters
=================================

Close-by-One, Bimax and the closed-itemset miner enumerate the same set of
maximal all-ones biclusters by different routes. The number of these blocks
grows quickly with the density of the matrix and with the noise inside the
blocks; minimum sizes and pattern aggregation keep it in hand.
"""

import time

import matplotlib.pyplot as plt
import pandas as pd

import biclustkit as bk

# [snippet:count]
rows = []
for density in (0.05, 0.1, 0.15, 0.2):
    X = bk.datasets.make_planted_blocks(
        (60, 30),
        n_blocks=3,
        kind="binary",
        noise=0.1,
        background=density,
        random_state=0,
    )[0]
    for name, est in [
        ("ClosedBiclusters", bk.ClosedBiclusters(3, 3)),
        ("Bimax", bk.Bimax(3, 3)),
        ("BitTable", bk.BitTable(3, 3)),
    ]:
        t = time.perf_counter()
        n = len(est.fit(X).blocks_)
        rows.append(
            {
                "density": density,
                "method": name,
                "blocks": n,
                "seconds": time.perf_counter() - t,
            }
        )
res = pd.DataFrame(rows)
print(res.pivot(index="density", columns="method", values="blocks"))
# [/snippet:count]

# %%
# Heuristics for noisy blocks
# ---------------------------

# [snippet:noisy]
X, truth = bk.datasets.make_planted_blocks(
    (100, 40),
    n_blocks=3,
    kind="binary",
    noise=0.15,
    background=0.08,
    overlap=False,
    random_state=1,
)
found = {
    "ClosedBiclusters": bk.ClosedBiclusters(4, 4).fit(X).blocks_,
    "FCPMiner": bk.FCPMiner(min_rows=4, min_cols=4, merge_threshold=0.3)
    .fit(X)
    .blocks_,
    "BiBit": bk.BiBit(4, 4).fit(X).blocks_,
    "IBBiG": bk.IBBiG(
        n_blocks=3, alpha=0.3, row_threshold=0.6, random_state=0
    )
    .fit(X)
    .blocks_,
}
for name, bs in found.items():
    rec, rel = bk.metrics.recovery(bs, truth), bk.metrics.relevance(
        bs, truth
    )
    print(
        f"{name:17s} blocks {len(bs):5d}  recovery {rec:.2f}"
        f"  relevance {rel:.2f}"
    )
# [/snippet:noisy]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for name, g in res.groupby("method"):
    ax[0].plot(g["density"], g["blocks"], marker="o", label=name)
ax[0].set_yscale("log")
ax[0].set_xlabel("background density")
ax[0].set_ylabel("closed biclusters (at least 3 x 3)")
ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("The output grows with the density")
bk.viz.plot_blocks(
    X,
    found["FCPMiner"],
    ax=ax[1],
    title="FCPMiner: aggregated patterns",
)
bk.viz.plot_blocks(
    X, found["IBBiG"], ax=ax[2], title="IBBiG: noise-tolerant search"
)
plt.tight_layout()
