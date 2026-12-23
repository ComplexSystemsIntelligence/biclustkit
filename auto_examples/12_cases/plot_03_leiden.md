> The CWTS Leiden Ranking Open Edition 2026 reports indicators of impact, collaboration and open access for every university, main field and period.

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_03_leiden.html

# The Leiden Ranking in four dimensions

The CWTS Leiden Ranking Open Edition 2026 reports indicators of impact, collaboration and open access for every university, main field and period. A group of universities that stands out on some indicators in some fields and periods is a block of a four-way array. The indicators are binarized at their upper quartile within every field and period, and MDMBC searches for blocks that are pure in all four dimensions.

```Python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

# [snippet:data]
X, labels = bk.datasets.load_leiden_2026(min_publications=100)
universities, indicators, fields, periods = labels
print(X.shape)
B = bk.Threshold(method="quantile", q=0.75, axis=0).fit_transform(
    X
)  # top quarter of the universities
country = (
    bk.datasets.load_leiden_2026(as_frame=True)
    .drop_duplicates("University")
    .set_index("University")["Country"]
)
# [/snippet:data]

# [snippet:fit]
model = bk.MDMBC(
    n_cores=60,
    min_purity=0.8,
    min_size=4,
    search="population",
    random_state=0,
).fit(B)
short = {
    f: "".join(w[0] for w in f.split() if w[0].isupper())
    for f in fields
}
rows = 
for k, [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in enumerate([model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)):
    u, i, f, p = [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()
    top3 = country[[universities[j] for j in u]].value_counts().head(3)
    rows.append(
        {
            "block": k,
            "universities": len(u),
            "indicators": ", ".join(indicators[j] for j in i),
            "fields": " ".join(short[fields[j]] for j in f),
            "periods": len(p),
            "countries": ", ".join(f"{c} {n}" for c, n in top3.items()),
        }
    )
summary = pd.DataFrame(rows)
print(len(summary), "blocks")
print(summary.head(8).to_string(index=False))
# [/snippet:fit]

# [snippet:tests]
table, [significant](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.significance.dimension_tests(
    [model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet), B, alternative="greater"
)
print(
    "blocks significant in every testable dimension:",
    len([significant](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)),
    "of",
    len([model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)),
)
# [/snippet:tests]

```

```
(812, 10, 5, 3)
32 blocks
 block  universities                                      indicators    fields  periods                                          countries
     0            88                       MNCS, PP_top_1, PP_top_10 B L M P S        3 United States 49, United Kingdom 13, Switzerland 7
     1            42 MNCS, PP_top_1, PP_top_10, PP_int_collab, PP_OA B L M P S        3    United Kingdom 21, Netherlands 9, Switzerland 7
     2            83                            PP_int_collab, PP_OA B L M P S        3   United Kingdom 31, Netherlands 10, Switzerland 9
     3            49 MNCS, PP_top_1, PP_top_10, PP_int_collab, PP_OA     B L S        3    United Kingdom 20, Netherlands 9, Switzerland 7
     4            63                              PP_OA, PP_green_OA B L M P S        3    United Kingdom 11, Netherlands 8, Switzerland 6
     5            89                       MNCS, PP_top_1, PP_top_10       L S        3 United States 45, United Kingdom 22, Netherlands 8
     6            58  MNCS, PP_top_1, PP_top_10, PP_long_dist_collab       L P        3   United States 35, United Kingdom 10, Australia 4
     7            52        MNCS, PP_top_1, PP_top_10, PP_int_collab       B L        3    United Kingdom 20, Netherlands 8, Switzerland 7
blocks significant in every testable dimension: 32 of 32

```

## Which indicators, in which fields?

For the first two blocks the share of block universities in the top quarter is shown for every indicator and field (all periods pooled), next to the same share for the other universities.

```Python
fig, ax = plt.subplots(
    1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1, 1]}
)
for a, k in zip(ax[:2], (0, 1)):
    [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) = [model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)[k]
    share = B[[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[0]].mean(axis=(0, 3))
    im = a.imshow(share, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    a.set_yticks(range(len(indicators)), indicators, fontsize=7)
    a.set_xticks(
        range(len(fields)), [short[f] for f in fields], fontsize=7
    )
    a.set_title(f"Block {k}: {[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).shape[0]} universities")
    for (r, c), v in np.ndenumerate(share):
        if [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[1][r] and [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[2][c]:
            a.add_patch(
                plt.Rectangle(
                    (c - 0.5, r - 0.5),
                    1,
                    1,
                    fill=False,
                    ec="#D55E00",
                    lw=1.2,
                )
            )
plt.colorbar(im, ax=ax[1], label="share in the top quarter")
counts = pd.DataFrame(
    {
        k: country[
            [universities[j] for j in [model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)[k].indices()[0]]
        ].value_counts()
        for k in range(4)
    }
).fillna(0)
counts = counts.loc[
    counts.sum(axis=1).sort_values(ascending=False).index[:8]
]
counts.plot.barh(
    ax=ax[2],
    width=0.8,
    color=["#56B4E9", "#E69F00", "#009E73", "#CC79A7"],
)
ax[2].invert_yaxis()
ax[2].set_xlabel("universities")
ax[2].set_title("Countries in the first four blocks")
ax[2].legend(title="block", frameon=False, fontsize=8)
plt.tight_layout()

```

![Block 0: 88 universities, Block 1: 42 universities, Countries in the first four blocks](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_03_leiden_001.png)

**Total running time of the script:** (0 minutes 3.505 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
