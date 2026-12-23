> Membership is often a matter of degree: a document belongs mostly to one topic, a keyword is typical of a topic to some extent, an alarm is part of a flood pattern in most floods.

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/07_fuzzy/plot_01_fuzzy.html

# Fuzzy co-clustering and fuzzy MDMBC

Membership is often a matter of degree: a document belongs mostly to one topic, a keyword is typical of a topic to some extent, an alarm is part of a flood pattern in most floods. FCCM partitions the objects with graded memberships and gives every item a typicality weight; the n-mode version does the same for any number of modes. Fuzzy MDMBC gives graded memberships to every dimension of an n-way block.

```Python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari

import biclustkit as bk

rng = np.random.default_rng(0)

# [snippet:fccm]
zr, zc = rng.permutation(np.arange(120) % 3), rng.permutation(
    np.arange(60) % 3
)
rate = np.where(zr[:, None] == zc[None, :], 1.8, 0.15)
mixed = rng.choice(
    120, 20, replace=False
)  # 20 objects share two clusters
other = (zr[mixed] + 1) % 3
rate[mixed] = 0.5 * rate[mixed] + 0.5 * np.where(
    other[:, None] == zc[None, :], 1.8, 0.15
)
X = rng.poisson(rate).astype(float)
fccm = bk.FCCM(
    n_clusters=3, lambda_u=0.3, lambda_w=0.3, random_state=0
).fit(X)
U = fccm.object_memberships_
pure = np.setdiff1d(np.arange(120), mixed)
print(
    "ARI of the pure objects:",
    round(ari(zr[pure], U[pure].argmax(1)), 2),
)
print(
    "mean largest membership: pure",
    U[pure].max(1).mean().round(2),
    " mixed",
    U[mixed].max(1).mean().round(2),
)
# [/snippet:fccm]

```

```
ARI of the pure objects: 1.0
mean largest membership: pure 0.99  mixed 0.71

```

## Three modes

```Python
# [snippet:three]
za, zb, zc3 = (rng.permutation(np.arange(n) % 3) for n in (60, 30, 12))
lam = np.where(
    (za[:, None, None] == zb[None, :, None])
    & (zb[None, :, None] == zc3[None, None, :]),
    2.0,
    0.2,
)
T = rng.poisson(lam).astype(float)
fm3 = bk.FCCM(n_clusters=3, random_state=0).fit(T)
codok = bk.FuzzyCoDoK(n_clusters=3, random_state=0).fit(T)
for name, m in [("FCCM", fm3), ("FuzzyCoDoK", codok)]:
    print(
        f"{name:10s} ARI objects",
        round(ari(za, m.object_memberships_.argmax(1)), 2),
        " ARI second mode",
        round(ari(zb, m.mode_weights_[0].argmax(1)), 2),
    )
# [/snippet:three]

```

```
FCCM       ARI objects 0.85  ARI second mode 1.0
FuzzyCoDoK ARI objects 1.0  ARI second mode 1.0

```

## Fuzzy MDMBC

```Python
# [snippet:fmdmbc]
Xf, [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.datasets.make_fuzzy_blocks(
    (60, 40), 3, kind="none", noise=0.05, random_state=1
)
fm = bk.FuzzyMDMBC(
    min_purity=0.6, temperature=0.08, random_state=0
).fit(Xf)
print(
    "fuzzy recovery:",
    round(bk.metrics.fuzzy_recovery([fm.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)), 2),
    " crisp recovery:",
    round(bk.metrics.recovery([fm.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)), 2),
)
# [/snippet:fmdmbc]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))
order = np.lexsort((-U.max(1), U.argmax(1)))
ax[0].stackplot(
    np.arange(len(order)),
    U[order].T,
    colors=["#56B4E9", "#E69F00", "#009E73"],
    alpha=0.85,
)
is_mixed = np.isin(order, mixed)
ax[0].plot(
    np.flatnonzero(is_mixed),
    np.full(is_mixed.sum(), 1.03),
    "v",
    color="#D55E00",
    ms=3,
    clip_on=False,
)
ax[0].set_xlabel("objects, by cluster and membership")
ax[0].set_ylabel("membership")
ax[0].set_title("FCCM memberships (triangles: mixed objects)")
ax[1].imshow(Xf, aspect="auto", cmap="Greys")
ax[1].set_title("Data with three fuzzy blocks")
ax[1].set_xticks()
ax[1].set_yticks()
[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) = [fm.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)[0]
ax[2].plot(np.sort([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).memberships[0])[::-1], label="rows")
ax[2].plot(np.sort([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).memberships[1])[::-1], label="columns")
ax[2].axhline(0.5, color="0.6", lw=0.8, ls="--")
ax[2].set_xlabel("categories, by membership")
ax[2].set_ylabel("membership")
ax[2].legend(frameon=False)
ax[2].set_title("Memberships of the first fuzzy MDMBC block")
plt.tight_layout()

```

![FCCM memberships (triangles: mixed objects), Data with three fuzzy blocks, Memberships of the first fuzzy MDMBC block](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_01_fuzzy_001.png)

```
fuzzy recovery: 0.69  crisp recovery: 0.69

```

**Total running time of the script:** (0 minutes 0.234 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
