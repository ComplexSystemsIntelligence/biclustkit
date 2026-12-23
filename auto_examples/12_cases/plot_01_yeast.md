> The matrix analysed by Cheng and Church (2000): 2884 yeast genes measured at 17 time points of the cell cycle (Cho et al. 1998, as preprocessed by Tavazoie et al. 1999).

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_01_yeast.html

# Gene expression: the yeast cell cycle

The matrix analysed by Cheng and Church (2000): 2884 yeast genes measured at 17 time points of the cell cycle (Cho et al. 1998, as preprocessed by Tavazoie et al. 1999). Genes that respond together do so in some phases of the cycle only, which is why the data became the first benchmark of biclustering. Three views are compared: Cheng and Church with the residue limit of the original paper, UniBic for genes that keep the same temporal order, and FABIA on log-scaled, gene-standardised data.

![Cheng-Church, block 0: 611 genes, UniBic, block 0: 236 genes, FABIA, block 0: 879 genes](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_01_yeast_001.png)

```
(2879, 17)
      method  block  genes  times  MSR (raw)  order
Cheng-Church      0    611     17     282.26   0.63
Cheng-Church      1    104     15     286.63   0.73
Cheng-Church      2    100     17     215.48   0.73
Cheng-Church      3     96     15     286.35   0.77
Cheng-Church      4    114     13     272.54   0.69
      UniBic      0    236      6     511.17   1.00
      UniBic      1    162      6     395.96   1.00
      UniBic      2    199      6     505.72   1.00
      UniBic      3    167      6     297.51   0.92
      UniBic      4    136      6     458.01   1.00
       FABIA      0    879      2    1304.72   0.83
       FABIA      1    598      3    1400.40   0.63
       FABIA      2    602      4    1664.83   0.58
       FABIA      3    622      6    2085.36   0.53
       FABIA      4    509      6    1185.88   0.64
Cheng-Church {'UniBic': 0.13, 'FABIA': 0.32}
UniBic {'Cheng-Church': 0.13, 'FABIA': 0.22}
FABIA {'Cheng-Church': 0.32, 'UniBic': 0.22}

```

```Python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

# [snippet:data]
yeast = (
    bk.datasets.load_yeast_tavazoie().dropna()
)  # two genes have missing values
yeast = yeast[yeast.std(axis=1) > 0]  # and some are constant
X = yeast.values
Z = np.log2(np.maximum(X, 1))
Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
print(X.shape)
# [/snippet:data]

# [snippet:fit]
found = {
    "Cheng-Church": bk.ChengChurch(
        n_blocks=5, delta=300, random_state=0
    )
    .fit(X)
    .blocks_,
    "UniBic": bk.UniBic(n_blocks=5, min_cols=6, random_state=0)
    .fit(X)
    .blocks_,
    "FABIA": bk.FABIA(n_components=5, random_state=0).fit(Z).blocks_,
}
rows = 
for name, [bs](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) in found.items():
    for k, [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in enumerate([bs](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)):
        rows.append(
            {
                "method": name,
                "block": k,
                "genes": [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).shape[0],
                "times": [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).shape[1],
                "MSR (raw)": bk.metrics.msr([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block), X),
                "order": bk.metrics.order_score([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block), X),
            }
        )
print(pd.DataFrame(rows).round(2).to_string(index=False))
# [/snippet:fit]

# [snippet:agree]
genes = {
    name: np.flatnonzero(np.any([[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[0] for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [bs](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)], axis=0))
    for name, [bs](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) in found.items()
}
for a in genes:
    jac = {
        [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block): len(np.intersect1d(genes[a], genes[[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block)]))
        / len(np.union1d(genes[a], genes[[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block)]))
        for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in genes
        if [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) != a
    }
    print(a, {[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block): round(v, 2) for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block), v in jac.items()})
# [/snippet:agree]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), sharey=False)
for a, name in zip(ax, found):
    [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) = found[name][0]
    r, c = [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()
    for i in r[:150]:
        a.plot(
            range(X.shape[1]), Z[i], color="#285780", alpha=0.08, lw=0.8
        )
    a.plot(range(X.shape[1]), Z[r].mean(0), color="#D55E00", lw=2)
    for j in c:
        a.axvspan(j - 0.5, j + 0.5, color="#E69F00", alpha=0.12, lw=0)
    a.set_title(f"{name}, block 0: {len(r)} genes")
    a.set_xlabel("time point (block columns shaded)")
ax[0].set_ylabel("standardised log expression")
plt.tight_layout()

```

**Total running time of the script:** (0 minutes 44.723 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
