"""
Multidimensional multiblock clustering of a binary tensor
=========================================================

MDMBC (Kosztyán, Telcs and Abonyi, 2022) finds overlapping blocks in an
n-way array.  The hill-climbing search of the paper is compared with the
population-based search of biclustkit, and the blocks are tested dimension
by dimension against their dimensional negations.
"""
import matplotlib.pyplot as plt

import biclustkit as bk

X, truth = bk.datasets.make_planted_blocks((80, 40, 10), n_blocks=3, kind="binary", noise=0.05,
                                           background=0.05, random_state=5)
for search in ("hill", "population"):
    model = bk.MDMBC(search=search, min_purity=0.85, random_state=0).fit(X)
    rep = bk.metrics.external_report(model.blocks_, truth)
    print(f"{search:10s} blocks={len(model.blocks_)} recovery={rep['recovery']:.2f} rnia={rep['rnia']:.2f}")

table, significant = bk.significance.dimension_tests(model.blocks_, X, alternative="greater")
print(table[["block", "dim", "mean_in", "mean_out", "t", "p_t_adj", "significant"]])
print("significant blocks:", len(significant))

bk.viz.plot_tensor_block(X, model.blocks_[0], dims=(0, 1))
plt.tight_layout()
