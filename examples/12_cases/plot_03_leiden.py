"""
The Leiden Ranking in four dimensions
=====================================

The CWTS Leiden Ranking Open Edition 2026 reports indicators of impact,
collaboration and open access for every university, main field and
period. A group of universities that stands out on some indicators in
some fields and periods is a block of a four-way array. The indicators
are binarized at their upper quartile within every field and period, and
MDMBC searches for blocks that are pure in all four dimensions.
"""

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
rows = []
for k, b in enumerate(model.blocks_):
    u, i, f, p = b.indices()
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
table, significant = bk.significance.dimension_tests(
    model.blocks_, B, alternative="greater"
)
print(
    "blocks significant in every testable dimension:",
    len(significant),
    "of",
    len(model.blocks_),
)
# [/snippet:tests]

# %%
# Which indicators, in which fields?
# ----------------------------------
#
# For the first two blocks the share of block universities in the top
# quarter is shown for every indicator and field (all periods pooled),
# next to the same share for the other universities.

fig, ax = plt.subplots(
    1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1, 1]}
)
for a, k in zip(ax[:2], (0, 1)):
    b = model.blocks_[k]
    share = B[b.masks[0]].mean(axis=(0, 3))
    im = a.imshow(share, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    a.set_yticks(range(len(indicators)), indicators, fontsize=7)
    a.set_xticks(
        range(len(fields)), [short[f] for f in fields], fontsize=7
    )
    a.set_title(f"Block {k}: {b.shape[0]} universities")
    for (r, c), v in np.ndenumerate(share):
        if b.masks[1][r] and b.masks[2][c]:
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
            [universities[j] for j in model.blocks_[k].indices()[0]]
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
