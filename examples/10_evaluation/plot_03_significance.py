"""
Is a block real? Significance and stability
===========================================

Every search finds blocks, also in pure noise. Three questions separate
real blocks from artefacts: is the block better than random blocks of the
same shape (permutation test), is every dimension of it better than its
dimensional negation (dimension-wise tests with false discovery rate
control), and does the search find it again on subsamples of the data
(bootstrap stability)? Only the last one survives the selection of the
block by the search.
"""

import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

# [snippet:noise]
rng = np.random.default_rng(0)
noise = rng.normal(size=(100, 50))
X, truth = bk.datasets.make_planted_blocks((100, 50), n_blocks=2, kind="constant",
                                           signal=1.5, noise=1.0, overlap=False,
                                           random_state=1)
for name, data in [("pure noise", noise), ("planted blocks", X)]:
    blocks = bk.ISA(thr_row=1.0, thr_col=1.0, random_state=0).fit(data).blocks_
    pvals = [
        bk.significance.permutation_test(b, data, "mean", n_perm=499,
                                         random_state=0)[1] for b in blocks
    ]
    n_small = sum(p < 0.01 for p in pvals)
    print(f"{name:15s} blocks {len(blocks):3d}  p < 0.01 for {n_small}")
# [/snippet:noise]

# %%
# The permutation test compares a block with random blocks. But ISA chose
# the block *because* its mean is high, so even the blocks in pure noise
# beat random blocks: the selection itself makes the test optimistic. The
# dimension-wise tests are fooled the same way, because they are computed
# on the data that selected the block.

# [snippet:dimtests]
for name, data in [("pure noise", noise), ("planted blocks", X)]:
    blocks = bk.ISA(thr_row=1.0, thr_col=1.0, random_state=0).fit(data).blocks_
    table, significant = bk.significance.dimension_tests(blocks, data,
                                                         alternative="greater")
    print(f"{name:15s} significant in every dimension:"
          f" {len(significant)} of {len(blocks)}")
# [/snippet:dimtests]

# %%
# Stability asks a different question: is the block found again when the
# search runs on other data? That is a property of the data, not of the
# selected block, and it separates the two cases.

# [snippet:stability]
est = bk.ISA(thr_row=1.0, thr_col=1.0, random_state=0)
stab_noise = bk.significance.bootstrap_stability(est, noise, n_boot=20,
                                                 random_state=0)
stab_real = bk.significance.bootstrap_stability(est, X, n_boot=20, random_state=0)
print("stability in noise:", np.round(np.sort(stab_noise)[::-1][:5], 2))
print("stability with blocks:", np.round(np.sort(stab_real)[::-1][:5], 2))
# [/snippet:stability]

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.hist(stab_noise, bins=np.linspace(0, 1, 21), alpha=0.7,
        label="blocks found in noise", color="0.6")
ax.hist(stab_real, bins=np.linspace(0, 1, 21), alpha=0.8,
        label="blocks found with planted blocks", color="#285780")
ax.set_xlabel("bootstrap stability (mean best Jaccard)")
ax.set_ylabel("blocks")
ax.legend(frameon=False)
ax.set_title("Real blocks are found again on subsamples")
plt.tight_layout()
