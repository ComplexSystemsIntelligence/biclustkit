"""
From numbers to bits
====================

Binary methods need a 0/1 matrix, and the threshold decides which blocks
can be found. The example binarizes the same numeric matrix in three ways
and measures how the blocks found by Bimax depend on the quantile.
"""

import matplotlib.pyplot as plt

import biclustkit as bk

# [snippet:data]
X, truth = bk.datasets.make_planted_blocks(
    (80, 40),
    n_blocks=3,
    kind="constant",
    signal=2.0,
    noise=0.6,
    overlap=False,
    random_state=2,
)
# [/snippet:data]

# %%
# Three binarizations
# -------------------

# [snippet:three]
B_median = bk.Threshold(method="median", axis=0).fit_transform(X)
B_q80 = bk.Threshold(method="quantile", q=0.8, axis=0).fit_transform(X)
T = bk.TriState(low_q=0.2, high_q=0.8, axis=0).fit_transform(X)
B_up, B_down = bk.TriState.split(T)
for name, B in [
    ("median", B_median),
    ("q = 0.8", B_q80),
    ("up of three", B_up),
    ("down of three", B_down),
]:
    print(f"{name:15s} density {B.mean():.2f}")
# [/snippet:three]

# %%
# How the blocks depend on the quantile
# -------------------------------------

# [snippet:sensitivity]
sens = bk.threshold_sensitivity(
    X,
    bk.Bimax(5, 4, max_biclusters=300),
    (0.5, 0.6, 0.7, 0.8, 0.9),
    reference=truth,
)
print(sens.round(2))
# [/snippet:sensitivity]

# %%
# A data-driven threshold
# -----------------------
#
# Otsu's method chooses, for every column, the cut that best separates two
# classes of values; it needs no quantile.

# [snippet:otsu]
otsu = bk.Threshold(method="otsu", axis=0).fit(X)
B_otsu = otsu.transform(X)
found = bk.Bimax(5, 4, max_biclusters=300).fit(B_otsu).blocks_
print(
    f"Otsu: density {B_otsu.mean():.2f}, {len(found)} blocks, "
    f"recovery {bk.metrics.recovery(found, truth):.2f}"
)
# [/snippet:otsu]

fig, ax = plt.subplots(
    1,
    4,
    figsize=(13, 3.2),
    gridspec_kw={"width_ratios": [1, 1, 1, 1.2]},
)
ax[0].imshow(X, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
ax[0].set_title("Numeric data")
ax[1].imshow(B_median, aspect="auto", cmap="Greys")
ax[1].set_title("Column median")
ax[2].imshow(B_q80, aspect="auto", cmap="Greys")
ax[2].set_title("Column 0.8-quantile")
for c in [
    c
    for c in sens.columns
    if c not in ("quantile", "density", "n_blocks")
][:2]:
    ax[3].plot(sens["quantile"], sens[c], marker="o", label=c)
ax[3].plot(
    sens["quantile"],
    sens["density"],
    marker="s",
    color="0.5",
    label="density",
)
ax[3].set_xlabel("quantile of the threshold")
ax[3].legend(frameon=False, fontsize=8)
ax[3].set_title("Bimax on each binarization")
plt.tight_layout()
