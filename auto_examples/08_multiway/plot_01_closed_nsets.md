> A closed 3-set is a set of rows, columns and slices whose every cell is one and which no further row, column or slice can extend.

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_01_closed_nsets.html

# Closed n-sets in a binary tensor

A closed 3-set is a set of rows, columns and slices whose every cell is one and which no further row, column or slice can extend. It is the n-way generalisation of the closed bicluster and of the formal concept (triadic concept analysis). The enumeration peels the smallest dimension and calls the two-way enumerator on every subset of it.

```Python
import time

import matplotlib.pyplot as plt

import biclustkit as bk

# [snippet:fit]
X, [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.datasets.make_planted_blocks(
    (40, 30, 8),
    n_blocks=3,
    kind="binary",
    noise=0.0,
    background=0.05,
    overlap=True,
    random_state=2,
    block_size=[(8, 12), (6, 10), (3, 4)],
)
t = time.perf_counter()
[nsets](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.ClosedNSets(min_sizes=(3, 3, 2)).fit(X).blocks_
print(
    len([nsets](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)),
    "closed 3-sets in",
    round(time.perf_counter() - t, 2),
    "s",
)
print("planted:", [[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).shape for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)])
print("largest:", [[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).shape for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [nsets](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet).sorted("size")[:5]])
print("recovery", round(bk.metrics.recovery([nsets](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)), 2))
# [/snippet:fit]

```

```
19 closed 3-sets in 0.02 s
planted: [(12, 9, 4), (12, 9, 4), (10, 10, 4)]
largest: [(12, 9, 4), (12, 9, 4), (10, 10, 4), (9, 10, 2), (8, 11, 2)]
recovery 1.0

```

## Noise breaks the blocks into fragments

```Python
# [snippet:noise]
for noise in (0.0, 0.05, 0.1):
    Xn = bk.datasets.make_planted_blocks(
        (40, 30, 8),
        n_blocks=3,
        kind="binary",
        noise=noise,
        background=0.05,
        overlap=True,
        random_state=2,
        block_size=[(8, 12), (6, 10), (3, 4)],
    )[0]
    [found](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.ClosedNSets(min_sizes=(3, 3, 2)).fit(Xn).blocks_
    rec = bk.metrics.recovery([found](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), [truth](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet))
    print(
        f"noise {noise:.2f}: {len([found](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)):5d} closed 3-sets,"
        f" recovery {rec:.2f}"
    )
# [/snippet:noise]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) = [nsets](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet).sorted("size")[0]
S = X[..., [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[2]].sum(axis=2)
[top](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = [bk.BlockSet](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)(
    [[bk.Block](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block)(c.masks[:2]) for c in [nsets](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet).sorted("size")[:3]], S.shape
)
bk.viz.plot_blocks(
    S,
    [top](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet),
    ax=ax[0],
    cmap="Greys",
    title="Sum over the slices of the largest 3-set",
)
dens = [X[..., k].mean() for k in range(X.shape[2])]
ax[1].bar(
    range(X.shape[2]),
    dens,
    color=["#285780" if m else "0.7" for m in [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[2]],
)
ax[1].set_xlabel("slice")
ax[1].set_ylabel("density of the slice")
ax[1].set_title("Slices of the block (blue)")
plt.tight_layout()

```

![Sum over the slices of the largest 3-set, Slices of the block (blue)](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_01_closed_nsets_001.png)

```
noise 0.00:    19 closed 3-sets, recovery 1.00
noise 0.05:  1902 closed 3-sets, recovery 0.31
noise 0.10:  1806 closed 3-sets, recovery 0.22

```

**Total running time of the script:** (0 minutes 1.061 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
