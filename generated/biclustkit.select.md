> Selecting a small, informative set of blocks from many candidates. Exhaustive methods return thousands of overlapping patterns; these functions turn them into a readable summary.

Source: https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.select.html

# biclustkit.select

Selecting a small, informative set of blocks from many candidates.

Exhaustive methods return thousands of overlapping patterns; these functions turn them into a readable summary.

- `remove_contained()` - drop blocks contained in another block.

- `merge_similar()` - merge blocks whose Jaccard similarity exceeds a threshold (the aggregation step of FCPMiner and of MDMBC).

- `aggregate_patterns()` - merging plus containment removal.

- `greedy_tiling()` - pick blocks by the number of *new* cells they cover.

- `mdl_tiling()` - pick blocks that shorten the description of a binary array (minimum description length).

- `filter_blocks()` - size, purity and score filters.

Functions

| `aggregate_patterns`(blocks[, X, threshold, ...]) | Merge similar patterns, then remove contained ones; score = size x purity. |
|---|---|
| `filter_blocks`(blocks[, min_shape, min_size, ...]) |  |
| `greedy_tiling`(blocks[, k, min_gain]) | Choose blocks one by one, each time the one adding most uncovered cells. |
| `mdl_tiling`(blocks, X) | Select tiles that reduce the total description length of a binary array. |
| `merge_similar`(blocks[, threshold, X, min_purity]) | Greedily merge blocks whose cell Jaccard similarity is >= `threshold`. |
| `remove_contained`(blocks) |  |
