"""
Blocks that survive the choice of the threshold
================================================

The threshold becomes a third dimension (ThresholdStack); closed 3-sets
that span several threshold levels are robust to the binarization.
"""
import biclustkit as bk

X, truth = bk.datasets.make_planted_blocks((60, 30), 3, kind="constant", noise=0.4, signal=2.5,
                                           overlap=False, random_state=2)
S = bk.ThresholdStack(quantiles=(0.6, 0.7, 0.8, 0.9)).fit_transform(X)
robust = bk.ClosedNSets(min_sizes=(5, 4, 3)).fit(S).blocks_
print(len(robust), "blocks spanning at least 3 threshold levels")
proj = bk.BlockSet([bk.Block(b.masks[:2]) for b in robust], X.shape)
print("recovery of the planted blocks:", round(bk.metrics.recovery(bk.select.remove_contained(proj), truth), 2))
print(bk.threshold_sensitivity(X, bk.Bimax(5, 4, max_biclusters=200), (0.6, 0.7, 0.8, 0.9), reference=truth))
