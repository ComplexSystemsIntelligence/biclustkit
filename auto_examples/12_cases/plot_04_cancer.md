> The benchmark of de Souto et al. (2008) collects 35 cancer gene-expression data sets with known tissue classes.

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_04_cancer.html

# Choosing a method on 35 cancer data sets

The benchmark of de Souto et al. (2008) collects 35 cancer gene-expression data sets with known tissue classes. Here the classes are the truth for the *samples*: a co-clustering that groups the samples into the tissue classes has found the main structure. Five partitional methods are compared by the adjusted Rand index on every data set, and the sum of ranking differences ranks them over all 35 at once. Two biclustering methods are scored by how well the sample sets of their biclusters match the classes.

![Agreement of the sample groups with the tissue classes, No method helps when the classes are not in the data](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_04_cancer_001.png)

```
              data  samples  classes  k-means  SpectralBiclustering  SpectralCoclustering  LatentBlockModel  SparseBiclustering  Plaid (match)  FABIA (match)
  alizadeh-2000-v1       42        2     0.06                  0.03                  0.43              0.01                0.09           0.14           0.18
  alizadeh-2000-v2       62        3     1.00                  0.95                  0.34              0.52                0.93           0.43           0.49
  alizadeh-2000-v3       62        4     0.42                  0.42                  0.52              0.38                0.42           0.42           0.42
 armstrong-2002-v1       72        2     0.24                  0.24                  0.48              0.24                0.24           0.35           0.33
 armstrong-2002-v2       72        3     0.88                  0.88                  0.68              0.70                0.72           0.44           0.36
bhattacharjee-2001      203        5     0.38                  0.27                  0.33              0.28                0.29           0.51           0.59
      bittner-2000       38        2    -0.02                 -0.02                 -0.02             -0.02                0.04           0.18           0.19
       bredel-2005       50        3     0.25                  0.32                  0.06              0.30                0.37           0.29           0.24
samples                 90.086
classes                  3.543
k-means                  0.300
SpectralBiclustering     0.283
SpectralCoclustering     0.298
LatentBlockModel         0.235
SparseBiclustering       0.266
Plaid (match)            0.277
FABIA (match)            0.321
dtype: float64
                 method    SRD       SRD%       p_lower  p_upper  verdict
0  SpectralCoclustering  122.0  19.934641  2.545906e-12      1.0  similar
1               k-means  124.0  20.261438  3.968542e-12      1.0  similar
2      LatentBlockModel  158.0  25.816993  2.719098e-09      1.0  similar
3    SparseBiclustering  168.0  27.450980  1.366959e-08      1.0  similar
4  SpectralBiclustering  182.0  29.738562  1.084834e-07      1.0  similar

```

```Python
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari

import biclustkit as bk

warnings.filterwarnings("ignore")

# [snippet:prepare]
def prepare(name, n_genes=500):
    X, labels = bk.datasets.load_cancer_benchmark(name)
    A = X.values.astype(float)
    if A.min() >= 0 and A.max() > 100:  # raw intensities: log scale
        A = np.log2(np.maximum(A, 1))
    A = A[
        np.argsort(-A.var(axis=1))[:n_genes]
    ]  # the most variable genes
    A = (A - A.mean(1, keepdims=True)) / (
        A.std(1, keepdims=True) + 1e-9
    )
    return A.T, labels  # samples x genes

# [/snippet:prepare]

# [snippet:partitional]
def class_match(blocks, labels):
    """Mean over classes of the best Jaccard match of a block's samples."""
    best = 
    for c in np.unique(labels):
        m = labels == c
        best.append(
            max(
                [
                    (m & b.masks[0]).sum() / (m | b.masks[0]).sum()
                    for b in blocks
                ]
                + [0]
            )
        )
    return float(np.mean(best))

def labels_of(model, S):
    return model.fit(S).row_labels_

rows = 
for name in bk.datasets.CANCER_BENCHMARK:
    S, labels = prepare(name)
    k = len(np.unique(labels))
    P = S - S.min() + 1  # positive copy for the spectral methods
    scores = {
        "k-means": ari(
            labels, KMeans(k, n_init=10, random_state=0).fit(S).labels_
        ),
        "SpectralBiclustering": ari(
            labels,
            labels_of(
                bk.SpectralBiclustering(
                    (k, k), method="log", random_state=0
                ),
                P,
            ),
        ),
        "SpectralCoclustering": ari(
            labels,
            labels_of(
                bk.SpectralCoclustering(k, random_state=0),
                S - S.min() + 1e-3,
            ),
        ),
        "LatentBlockModel": ari(
            labels,
            labels_of(
                bk.LatentBlockModel(
                    k, 3, family="gaussian", n_init=3, random_state=0
                ),
                S,
            ),
        ),
        "SparseBiclustering": ari(
            labels,
            labels_of(bk.SparseBiclustering(k, 3, random_state=0), S),
        ),
    }
    match = {
        "Plaid (match)": class_match(
            bk.Plaid(k, random_state=0).fit(S).blocks_, labels
        ),
        "FABIA (match)": class_match(
            bk.FABIA(k, random_state=0).fit(S).blocks_, labels
        ),
    }
    rows.append(
        {
            "data": name,
            "samples": S.shape[0],
            "classes": k,
            **scores,
            **match,
        }
    )
res = pd.DataFrame(rows)
print(res.round(2).head(8).to_string(index=False))
print(res.drop(columns=["data"]).mean().round(3))
# [/snippet:partitional]

# [snippet:srd]
methods = [
    "k-means",
    "SpectralBiclustering",
    "SpectralCoclustering",
    "LatentBlockModel",
    "SparseBiclustering",
]
tidy = res.melt(
    id_vars="data",
    value_vars=methods,
    var_name="method",
    value_name="value",
)
tidy = tidy.rename(columns={"data": "dataset"}).assign(measure="ARI")
print(bk.benchmark.srd_ranking(tidy, measures=("ARI",)))
# [/snippet:srd]

fig, ax = plt.subplots(
    1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.5, 1]}
)
order = res.sort_values("k-means")
for m in methods:
    ax[0].plot(
        range(len(order)), order[m], marker="o", ms=3, lw=0.8, label=m
    )
ax[0].set_xticks(
    range(len(order)), order["data"], rotation=90, fontsize=6
)
ax[0].set_ylabel("adjusted Rand index")
ax[0].set_title(
    "Agreement of the sample groups with the tissue classes"
)
ax[0].legend(frameon=False, fontsize=7, ncol=2)
ax[1].scatter(res["samples"], res[methods].max(axis=1), color="#285780")
ax[1].set_xscale("log")
ax[1].set_xlabel("number of samples")
ax[1].set_ylabel("best ARI of the five methods")
ax[1].set_title("No method helps when the classes are not in the data")
plt.tight_layout()

```

**Total running time of the script:** (3 minutes 27.100 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
