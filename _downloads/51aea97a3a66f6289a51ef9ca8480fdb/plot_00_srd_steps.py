"""
The sum of ranking differences by hand
======================================

Three methods scored on six data sets. The reference is the best score of
every data set. Each method ranks the six data sets by its own scores; its
sum of ranking differences (SRD) is how far this ranking is from the
ranking by the reference. srdkit computes the same numbers and the
distribution of SRD for random rankings.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import srdkit
from scipy.stats import rankdata

# [snippet:data]
scores = pd.DataFrame(
    {
        "A": [0.95, 0.90, 0.80, 0.70, 0.55, 0.40],
        "B": [0.99, 0.60, 0.85, 0.75, 0.50, 0.45],
        "C": [0.70, 0.72, 0.65, 0.90, 0.68, 0.66],
    },
    index=[f"data set {i}" for i in range(6)],
)
scores["reference"] = scores[["A", "B", "C"]].max(axis=1)
print(scores)
# [/snippet:data]

# [snippet:ranks]
ranks = scores.apply(lambda col: rankdata(col))  # 1 = lowest score
diff = ranks[["A", "B", "C"]].sub(ranks["reference"], axis=0).abs()
print(ranks)
print("SRD:", diff.sum().to_dict(), " maximum for 6 cases:", 6**2 // 2)
# [/snippet:ranks]

# [snippet:srdkit]
res = srdkit.srd(scores[["A", "B", "C"]].to_numpy(), reference="max")
print(res)
# [/snippet:srdkit]

fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
for a, m in zip(ax, ["A", "B", "C"]):
    a.plot(ranks["reference"], ranks[m], "o")
    for x, y in zip(ranks["reference"], ranks[m]):
        a.plot([x, x], [x, y], color="0.6", lw=1)
    a.plot([1, 6], [1, 6], "k--", lw=0.8)
    a.set_title(f"method {m}: SRD = {int(diff[m].sum())}")
    a.set_xlabel("rank by the reference")
ax[0].set_ylabel("rank by the method")
fig.tight_layout()
