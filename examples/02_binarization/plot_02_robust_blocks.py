"""
Blocks that survive the choice of the threshold
===============================================

Instead of choosing one threshold, ``ThresholdStack`` binarizes at several
and stacks the results as a third dimension. A closed 3-set that spans
several threshold levels is a block that does not depend on the choice.
"""

import matplotlib.pyplot as plt

import biclustkit as bk

X, truth = bk.datasets.make_planted_blocks((60, 30), 3, kind="constant", noise=0.4,
                                           signal=2.5, overlap=False, random_state=2)

# [snippet:stack]
S = bk.ThresholdStack(quantiles=(0.6, 0.7, 0.8, 0.9)).fit_transform(X)
print("stacked shape:", S.shape)
robust = bk.ClosedNSets(min_sizes=(5, 4, 3)).fit(S).blocks_
print(len(robust), "blocks span at least 3 threshold levels")
proj = bk.select.remove_contained(
    bk.BlockSet([bk.Block(b.masks[:2]) for b in robust], X.shape))
print(len(proj), "maximal ones; recovery:", round(bk.metrics.recovery(proj, truth),
                                                  2))
# [/snippet:stack]

# %%
# The 3-sets are fragments of the planted blocks: each misses some cells at
# one of the levels. Merging fragments that overlap restores the blocks.

# [snippet:merge]
merged = bk.select.merge_similar(proj, threshold=0.3)
print(len(merged), "merged blocks; recovery:",
      round(bk.metrics.recovery(merged, truth), 2), "relevance:",
      round(bk.metrics.relevance(merged, truth), 2))
# [/snippet:merge]

fig, ax = plt.subplots(1, 4, figsize=(12, 3))
for k in range(4):
    ax[k].imshow(S[..., k], aspect="auto", cmap="Greys", interpolation="nearest")
    ax[k].set_title(f"level {k}: column {0.6 + 0.1 * k:.1f}-quantile")
    ax[k].set_xticks([])
    ax[k].set_yticks([])
plt.tight_layout()

fig, ax = plt.subplots(figsize=(5, 4))
bk.viz.plot_blocks(X, merged, ax=ax, cmap="RdBu_r", title="Merged robust blocks")
plt.tight_layout()
