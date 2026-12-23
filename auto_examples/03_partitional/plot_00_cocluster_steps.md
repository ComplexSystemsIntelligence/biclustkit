> Nine readers of a library and the number of books they borrowed in six genres. Three methods of the chapter are traced on this table: the crossing-minimising order of cocross and its cells, the spectral embedding of the bipartite…

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_00_cocluster_steps.html

# Co-clustering a small table step by step

Nine readers of a library and the number of books they borrowed in six genres. Three methods of the chapter are traced on this table: the crossing-minimising order of cocross and its cells, the spectral embedding of the bipartite graph, and the modularity of the resulting co-clustering.

```Python
import cocross
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

# [snippet:data]
loans = pd.DataFrame(
    [
        [0, 5, 1, 0, 4, 0],
        [1, 0, 0, 6, 0, 3],
        [0, 4, 0, 1, 6, 0],
        [5, 0, 4, 0, 0, 1],
        [0, 1, 0, 5, 0, 4],
        [6, 0, 5, 0, 1, 0],
        [0, 6, 0, 0, 5, 1],
        [1, 0, 0, 4, 0, 5],
        [4, 1, 6, 0, 0, 0],
    ],
    index=[f"reader {i}" for i in range(9)],
    columns=[
        "crime",
        "romance",
        "thriller",
        "science",
        "drama",
        "history",
    ],
)
X = loans.to_numpy(float)
print(loans)
# [/snippet:data]

```

```
          crime  romance  thriller  science  drama  history
reader 0      0        5         1        0      4        0
reader 1      1        0         0        6      0        3
reader 2      0        4         0        1      6        0
reader 3      5        0         4        0      0        1
reader 4      0        1         0        5      0        4
reader 5      6        0         5        0      1        0
reader 6      0        6         0        0      5        1
reader 7      1        0         0        4      0        5
reader 8      4        1         6        0      0        0

```

## Ordering: fewer crossings

```Python
# [snippet:order]
before = cocross.crossings(X)
row_order, col_order = bk.ordering.seriate(X, method="barycenter")
after = cocross.crossings(X, row_order, col_order)
print(
    f"crossings: {before:.0f} as recorded, {after:.0f} after ordering"
)
print("rows   ", list(loans.index[row_order]))
print("columns", list(loans.columns[col_order]))
# [/snippet:order]

# [snippet:cells]
m = bk.SeriationCoclustering(
    n_clusters="auto", method="barycenter", random_state=0
).fit(X)
print(
    "cells:",
    len([m.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)),
    " grouping efficacy:",
    round(m.efficacy_, 2),
)
for k, [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in enumerate([m.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)):
    r, c = [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()
    print(k, list(loans.index[r]), list(loans.columns[c]))
# [/snippet:cells]

```

```
crossings: 1938 as recorded, 392 after ordering
rows    ['reader 1', 'reader 7', 'reader 4', 'reader 3', 'reader 5', 'reader 8', 'reader 6', 'reader 2', 'reader 0']
columns ['science', 'history', 'crime', 'thriller', 'romance', 'drama']
cells: 3  grouping efficacy: 0.67
0 ['reader 1', 'reader 4', 'reader 7'] ['science', 'history']
1 ['reader 3', 'reader 5', 'reader 8'] ['crime', 'thriller']
2 ['reader 0', 'reader 2', 'reader 6'] ['romance', 'drama']

```

## Spectral embedding

```Python
# [snippet:spectral]
d1, d2 = X.sum(1), X.sum(0)
Xn = X / np.sqrt(d1)[:, None] / np.sqrt(d2)[None, :]
U, s, Vt = np.linalg.svd(Xn)
print("singular values:", s.round(2))
rows_2d = (
    U[:, 1:3] / np.sqrt(d1)[:, None]
)  # skip the trivial first pair
cols_2d = Vt[1:3].T / np.sqrt(d2)[:, None]
print(
    pd.DataFrame(
        rows_2d.round(2), index=loans.index, columns=["u2", "u3"]
    )
)
print(
    pd.DataFrame(
        cols_2d.round(2), index=loans.columns, columns=["v2", "v3"]
    )
)
# [/snippet:spectral]

```

```
singular values: [1.   0.87 0.86 0.2  0.18 0.08]
            u2    u3
reader 0 -0.11  0.09
reader 1  0.00 -0.15
reader 2 -0.13  0.06
reader 3  0.13  0.05
reader 4 -0.02 -0.15
reader 5  0.12  0.07
reader 6 -0.13  0.07
reader 7  0.01 -0.15
reader 8  0.12  0.08
            v2    v3
crime     0.13  0.04
romance  -0.12  0.07
thriller  0.13  0.08
science  -0.01 -0.16
drama    -0.12  0.08
history  -0.00 -0.14

```

## Modularity of the co-clustering

```Python
# [snippet:modularity]
N = X.sum()
Bmod = X - np.outer(d1, d2) / N  # observed minus expected
z, w = m.row_labels_, m.column_labels_
Q = (Bmod * (z[:, None] == w[None, :])).sum() / N
print(
    pd.DataFrame(
        Bmod.round(1), index=loans.index, columns=loans.columns
    )
)
print("modularity of the cells:", round(Q, 3))
rng = np.random.default_rng(0)
Qr = [
    (Bmod * (rng.permutation(z)[:, None] == w[None, :])).sum() / N
    for _ in range(1000)
]
print(
    "modularity with shuffled row labels: mean",
    round(np.mean(Qr), 3),
    " max",
    round(np.max(Qr), 3),
)
# [/snippet:modularity]

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
ax[0].imshow(X, cmap="Blues", aspect="auto")
ax[0].set_title(f"as recorded ({before:.0f} crossings)")
ax[0].set_yticks(range(9), loans.index)
ax[0].set_xticks(range(6), loans.columns, rotation=40, ha="right")
Xo = X[np.ix_(row_order, col_order)]
ax[1].imshow(Xo, cmap="Blues", aspect="auto")
ax[1].set_title(f"cocross order ({after:.0f} crossings)")
ax[1].set_yticks(range(9), loans.index[row_order])
ax[1].set_xticks(
    range(6), loans.columns[col_order], rotation=40, ha="right"
)
for i in range(9):
    for j in range(6):
        if Xo[i, j]:
            ax[1].text(
                j,
                i,
                int(Xo[i, j]),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if Xo[i, j] > 3 else "k",
            )
for k in range(3):
    ax[2].scatter(
        *rows_2d[z == k].T, s=40, color=f"C{k}", label=f"readers {k}"
    )
    ax[2].scatter(
        *cols_2d[w == k].T,
        s=90,
        marker="s",
        color=f"C{k}",
        edgecolor="k",
        label=f"genres {k}",
    )
for k, (name, (x, y)) in enumerate(zip(loans.columns, cols_2d)):
    ax[2].annotate(
        name,
        (x, y),
        xytext=(6, 6 if k % 2 else -11),
        textcoords="offset points",
        fontsize=8,
    )
ax[2].set_xlabel("second singular vector")
ax[2].set_ylabel("third singular vector")
ax[2].set_title("spectral embedding")
ax[2].legend(fontsize=7, frameon=False, ncol=2)
fig.tight_layout()

```

![as recorded (1938 crossings), cocross order (392 crossings), spectral embedding](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_00_cocluster_steps_001.png)

```
          crime  romance  thriller  science  drama  history
reader 0   -1.8      3.2      -0.7     -1.7    2.3     -1.5
reader 1   -0.8     -1.8      -1.7      4.3   -1.7      1.5
reader 2   -1.9      2.1      -1.8     -0.8    4.2     -1.6
reader 3    3.2     -1.8       2.3     -1.7   -1.7     -0.5
reader 4   -1.8     -0.8      -1.7      3.3   -1.7      2.5
reader 5    3.9     -2.1       3.0     -2.0   -1.0     -1.8
reader 6   -2.1      3.9      -2.0     -2.0    3.0     -0.8
reader 7   -0.8     -1.8      -1.7      2.3   -1.7      3.5
reader 8    2.1     -0.9       4.2     -1.8   -1.8     -1.6
modularity of the cells: 0.572
modularity with shuffled row labels: mean -0.003  max 0.395

```

**Total running time of the script:** (0 minutes 0.319 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
