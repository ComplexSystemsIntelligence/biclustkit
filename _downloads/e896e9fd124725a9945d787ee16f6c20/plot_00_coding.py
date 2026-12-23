"""
Five ways to turn numbers into bits
===================================

The exam points of eight students in five subjects are coded in several ways:
a pass mark, a threshold per subject (median, upper quartile, mean plus one
standard deviation, Otsu's cut), three states and three ordinal levels. The
same numbers give different bits, and the choice should follow the question.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

# [snippet:data]
points = pd.DataFrame(
    [
        [92, 88, 45, 51, 98],
        [85, 91, 52, 48, 30],
        [78, 83, 60, 55, 35],
        [55, 62, 90, 87, 40],
        [48, 58, 85, 93, 32],
        [62, 49, 81, 79, 38],
        [70, 74, 66, 64, 45],
        [40, 45, 38, 42, 94],
    ],
    index=["Ada", "Bob", "Cyd", "Dan", "Eve", "Fay", "Gus", "Hal"],
    columns=["maths", "physics", "history", "literature", "sport"],
)
X = points.to_numpy(float)
print(points)
# [/snippet:data]

# %%
# Thresholds
# ----------

# [snippet:thresholds]
coders = {
    "pass mark 60": bk.Threshold("absolute", value=60, axis=None),
    "median": bk.Threshold("median", axis=0),
    "upper quartile": bk.Threshold("quantile", q=0.75, axis=0),
    "mean + 1 sd": bk.Threshold("zscore", k=1.0, axis=0),
    "Otsu": bk.Threshold("otsu", axis=0),
}
codes = {}
for name, coder in coders.items():
    codes[name] = coder.fit_transform(X)
    t = np.round(np.ravel(coder.thresholds_), 1)
    print(f"{name:15s} thresholds {t}  ones {codes[name].sum()}")
# [/snippet:thresholds]

# %%
# Three states and three levels
# -----------------------------

# [snippet:states]
T = bk.TriState(low_q=0.25, high_q=0.75, axis=0).fit_transform(X)
print(pd.DataFrame(T, index=points.index, columns=points.columns))
for strategy in ["quantile", "uniform", "kmeans"]:
    levels = bk.Discretizer(3, strategy=strategy).fit_transform(X)
    print(f"{strategy:9s} sport levels {levels[:, 4]}")
# [/snippet:states]

fig, axes = plt.subplots(2, 4, figsize=(10, 5.6), sharey=True)
ax = axes.ravel()
ax[0].imshow(X, cmap="viridis", aspect="auto")
ax[0].set_title("points", fontsize=9)
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        ax[0].text(
            j,
            i,
            int(X[i, j]),
            ha="center",
            va="center",
            fontsize=7,
            color="white" if X[i, j] < 70 else "black",
        )
for a, (name, B) in zip(ax[1:6], codes.items()):
    a.imshow(B, cmap="Greys", vmin=0, vmax=1.3, aspect="auto")
    a.set_title(name, fontsize=9)
ax[6].imshow(T, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
ax[6].set_title("three states (red up, blue down)", fontsize=9)
lev = bk.Discretizer(3, strategy="kmeans").fit_transform(X)
ax[7].imshow(lev, cmap="Greens", vmin=-0.5, vmax=2.5, aspect="auto")
ax[7].set_title("three k-means levels", fontsize=9)
for a in ax:
    a.set_xticks(
        range(5), ["mat", "phy", "his", "lit", "spo"], fontsize=8
    )
for a in (ax[0], ax[4]):
    a.set_yticks(range(8), points.index)
fig.tight_layout()
