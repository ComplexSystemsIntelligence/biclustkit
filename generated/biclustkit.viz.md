> Seeing blocks: reordering, heatmaps, profiles, memberships, hypergraphs. Given blocks, the categories are ordered lexicographically by their membership pattern, so that the members of every block are contiguous as far as the…

Source: https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.viz.html

# biclustkit.viz

Seeing blocks: reordering, heatmaps, profiles, memberships, hypergraphs.

Given blocks, the categories are ordered lexicographically by their membership pattern, so that the members of every block are contiguous as far as the overlaps allow; without blocks, the barycentric seriation of *cocross* reorders the raw matrix when it is installed (Chapter 19 of the book). `to_hypergraph()` hands the blocks to *hatvis* as hyperedges.

Functions

| `block_order`(X, blocks[, dims, use_cocross]) | Orders of the categories that bring block members next to each other. |
|---|---|
| `plot_bigraph`(X[, blocks, ax, labels, ...]) | A binary matrix as a bipartite graph, with the links of every block coloured. |
| `plot_blocks`(X, blocks[, ax, reorder, ...]) | Heatmap of a matrix with the blocks overlaid in colour (overlaps blend). |
| `plot_lattice`(blocks[, ax, max_blocks]) | Hasse diagram of the containment order of the blocks (concept lattice for closed patterns). |
| `plot_memberships`(block[, ax, labels]) | Bar charts of the (fuzzy) memberships of a block, one panel per dimension. |
| `plot_overlap`(blocks[, ax]) | Heatmap of the pairwise cell-level Jaccard similarities of the blocks. |
| `plot_profiles`(X, block[, ax, show_others]) | Parallel-coordinate profiles of the block rows over all columns (block columns shaded). |
| `plot_tensor_block`(X, block[, dims, ax]) | Show an n-way block: the sub-matrix of two dimensions averaged over the others. |
| `to_hypergraph`(blocks[, dim, labels]) | Blocks as hyperedges over the categories of dimension `dim`. |
