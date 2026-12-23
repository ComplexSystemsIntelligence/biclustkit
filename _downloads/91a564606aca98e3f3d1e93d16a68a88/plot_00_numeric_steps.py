"""
Numeric biclustering algorithms step by step
============================================

Small simulated matrices on which the steps of the classic numeric
algorithms can be followed by hand: the deletion and addition phases of
Cheng and Church, the score of LAS, the iterations of ISA, one layer of the
plaid model, the states of QUBIC and the common subsequence of UniBic.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln
from scipy.stats import norm

import biclustkit as bk

# [snippet:ccdata]
# simulated daily returns (%) of 12 shares over 10 days: shares
# 1, 3, 4, 7, 10 move together on days 0, 2, 5, 6, 8, each at its
# own level (an additive block)
rng = np.random.default_rng(3)
X = rng.normal(0, 2, (12, 10))
R0, C0 = [1, 3, 4, 7, 10], [0, 2, 5, 6, 8]
share = np.array([0.0, 1.5, -1.0, 0.5, -0.5])
day = np.array([1.5, -1.5, 0.5, -0.5, 1.0])
X[np.ix_(R0, C0)] = (
    share[:, None] + day[None, :] + rng.normal(0, 0.1, (5, 5))
)
X = X.round(1)
# [/snippet:ccdata]


# [snippet:residue]
def residues(X, rows, cols):
    """Mean squared residue H and the row and column residues."""
    S = X[np.ix_(rows, cols)]
    r = (
        S
        - S.mean(1, keepdims=True)
        - S.mean(0, keepdims=True)
        + S.mean()
    )
    return (r**2).mean(), (r**2).mean(1), (r**2).mean(0)


# [/snippet:residue]


# [snippet:ccdelete]
rows, cols, delta = list(range(12)), list(range(10)), 0.1
H, d, e = residues(X, rows, cols)
print(f"start: {len(rows)} x {len(cols)}, H = {H:.2f}")
while H > delta:  # single node deletion
    if d.max() >= e.max():
        k = rows.pop(int(d.argmax()))
        what = f"row {k}"
    else:
        k = cols.pop(int(e.argmax()))
        what = f"column {k}"
    H, d, e = residues(X, rows, cols)
    print(f"remove {what:9s} -> {len(rows)} x {len(cols)}, H = {H:.3f}")
# [/snippet:ccdelete]

# [snippet:ccadd]
S = X[np.ix_(rows, cols)]
for j in sorted(set(range(10)) - set(cols)):  # node addition: columns
    c = X[rows, j]
    e_j = ((c - S.mean(1) - c.mean() + S.mean()) ** 2).mean()
    print(f"column {j}: residue {e_j:.2f}", "add" if e_j <= H else "")
    if e_j <= H:
        cols.append(j)
S = X[np.ix_(rows, sorted(cols))]
for i in sorted(set(range(12)) - set(rows)):  # node addition: rows
    r = X[i, sorted(cols)]
    d_i = ((r - r.mean() - S.mean(0) + S.mean()) ** 2).mean()
    print(f"row {i}: residue {d_i:.2f}", "add" if d_i <= H else "")
    if d_i <= H:
        rows.append(i)
print("bicluster:", sorted(rows), sorted(cols))
# [/snippet:ccadd]

# [snippet:ccpkg]
cc = bk.ChengChurch(n_blocks=1, delta=0.1, random_state=0).fit(X)
r, c = cc.blocks_[0].indices()
print("ChengChurch:", r.tolist(), c.tolist())
# [/snippet:ccpkg]

# %%
# A block of high level
# ---------------------

# [snippet:highdata]
# simulated: 12 x 10 standard normal noise with a 4 x 4 block of mean 2.5
rng = np.random.default_rng(1)
Y = rng.normal(0, 1, (12, 10)).round(1)
R1, C1 = [0, 2, 5, 9], [1, 3, 4, 8]
Y[np.ix_(R1, C1)] += 2.5
# [/snippet:highdata]


# [snippet:las]
def las_score(Y, rows, cols):
    """LAS score of a submatrix of standard normal data."""
    n, m = Y.shape
    k, l = len(rows), len(cols)
    tau = Y[np.ix_(rows, cols)].mean()
    log_binom = (
        gammaln(n + 1)
        - gammaln(k + 1)
        - gammaln(n - k + 1)
        + gammaln(m + 1)
        - gammaln(l + 1)
        - gammaln(m - l + 1)
    )
    return -(log_binom + norm.logcdf(-tau * np.sqrt(k * l)))


for name, rr, cc_ in [
    ("planted 4 x 4", R1, C1),
    ("two of its rows", R1[:2], C1),
    ("plus two noise rows", R1 + [3, 7], C1),
    ("one cell", R1[:1], C1[:1]),
]:
    print(
        f"{name:20s} mean {Y[np.ix_(rr, cc_)].mean():5.2f}"
        f"  score {las_score(Y, rr, cc_):6.2f}"
    )
# [/snippet:las]

# [snippet:isa]
Er = (Y - Y.mean(1, keepdims=True)) / Y.std(1, keepdims=True)
Ec = (Y - Y.mean(0, keepdims=True)) / Y.std(0, keepdims=True)


def above(score, t):
    """Indices whose score is t standard deviations above the mean."""
    return np.flatnonzero(score > score.mean() + t * score.std())


rows = np.array([0, 4, 9])  # a random seed of rows
for it in range(5):
    cols = above(Er[rows].mean(0), 0.5)  # columns high on the rows
    new = above(Ec[:, cols].mean(1), 0.5)  # rows high on the columns
    print(
        f"iteration {it}: columns {cols.tolist()}, rows {new.tolist()}"
    )
    if set(new) == set(rows):
        break
    rows = new
# [/snippet:isa]

# [snippet:plaid]
plaid = bk.Plaid(n_blocks=1, random_state=0).fit(Y)
layer = plaid.blocks_[0]
r, c = layer.indices()
print("layer rows", r.tolist(), "columns", c.tolist())
print(
    "mu",
    round(layer.info["mu"], 2),
    " alpha",
    layer.info["alpha"].round(2),
    " beta",
    layer.info["beta"].round(2),
)
# [/snippet:plaid]

# %%
# States and orders
# -----------------

# [snippet:states]
for q in (0.3, 0.4):  # lowest and highest share q of each row
    hi = np.quantile(Y, 1 - q, axis=1, keepdims=True)
    up = Y >= hi  # the "+1" state of QUBIC
    pairs = {
        (i, j): int((up[i] & up[j]).sum())
        for i in range(12)
        for j in range(i + 1, 12)
    }
    block = [
        pairs[p]
        for p in [(0, 2), (0, 5), (0, 9), (2, 5), (2, 9), (5, 9)]
    ]
    print(
        f"q = {q}: block pairs share {block} up-columns;"
        f" best pairs {sorted(pairs.items(), key=lambda t: -t[1])[:3]}"
    )
# [/snippet:states]

# [snippet:lcs]
# simulated: two rows that share part of their ranking of nine columns
u = np.array([0.2, 1.0, 0.5, 2.0, -0.3, 0.9, 3.1, 0.1, 4.0])
v = np.array([1.5, 0.1, 2.2, 0.8, 0.4, -0.5, 1.2, 3.0, 2.9])
ou, ov = np.argsort(u), np.argsort(v)  # columns from lowest to highest
print("order of u:", ou.tolist())
print("order of v:", ov.tolist())
pos_v = np.empty(9, int)
pos_v[ov] = np.arange(9)
print("LCS:", bk.models.numeric.lcs_order(ou, pos_v).tolist())
# [/snippet:lcs]

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].imshow(X, cmap="RdBu_r", vmin=-5, vmax=5, aspect="auto")
ax[0].set_title("returns: block of shares 1,3,4,7,10")
ax[0].set_xlabel("day")
ax[0].set_ylabel("share")
for i in R0:
    ax[1].plot(C0, X[i, C0], marker="o", label=f"share {i}")
ax[1].set_xticks(C0)
ax[1].set_title("the five shares on the five days")
ax[1].set_xlabel("day")
ax[1].legend(fontsize=7, frameon=False)
ax[2].imshow(Y, cmap="RdBu_r", vmin=-4, vmax=4, aspect="auto")
ax[2].set_title("high block: rows 0,2,5,9, columns 1,3,4,8")
fig.tight_layout()
