# 9 Seeing blocks

> A list of index sets is hard to read; a good picture of the same blocks is read at a glance.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/09-seeing-blocks.html

## Chapter 9
Seeing blocks

A list of index sets is hard to read; a good picture of the same blocks is read at a glance. This chapter presents the pictures the package draws: the matrix reordered so that the blocks come together, the profiles of the rows of a block, the overlap matrix of the blocks, the blocks as a hypergraph, the containment order of closed blocks, and the memberships of fuzzy blocks. It also says what each picture can and cannot show, and it closes with a guide that matches the question a reader asks to the picture that answers it.

| Data | Any data with a set of blocks |
|---|---|
| Question | How do the blocks look in the data, how do they relate to each other, and who belongs to several? |
| Input | The data and a BlockSet |
| Result | Reordered heatmaps, profiles, overlap matrices, hypergraphs, lattices |
| In biclustkit | viz.block_order, ordering.seriate, viz.plot_blocks, viz.plot_bigraph, viz.plot_profiles, viz.plot_overlap, viz.to_hypergraph, viz.plot_lattice, viz.plot_memberships, viz.plot_tensor_block |
|  |

### 9.1 Reordering and profiles

The order of the rows and columns of a data matrix is usually arbitrary — alphabetical, by identifier, by time of recording — and in that order blocks are invisible (fig. [1.2](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-6033r2)). Reordering the rows and columns so that related ones are next to each other is the oldest technique of visual data analysis, studied as seriation or matrix reordering for more than a century [[40](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@liiv:2010)]. Two situations differ. Without blocks, a seriation method looks for an order that makes the matrix look structured; the cocross toolbox of our group provides fifteen of them, from the barycenter and sifting heuristics of graph drawing through the spectral order, the bond energy algorithm (bea), rank order clustering (roc) and the optimal leaf ordering of a dendrogram (olo) to an exact search for small matrices; ordering.seriate calls them by name, and section [3.3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-400003.3) compares five on one matrix. With blocks, the order should bring the members of every block together. block_order sorts the categories of every dimension lexicographically by their membership pattern: first the members of the first block, among them first those that are also in the second, and so on; categories with the same pattern, and the categories outside every block, are then ordered by a cocross seriation, so that the structure inside and between the blocks also shows. Disjoint blocks become contiguous rectangles, nested blocks nested rectangles; overlapping blocks cannot in general all be contiguous at once, and the lexicographic order favours the earlier blocks of the list, which is why the blocks should be sorted by importance before drawing.

plot_blocks draws the reordered matrix as a heatmap and colours the cells of every block, blending the colours where blocks overlap and labelling every block at its centre. For binary data the ones are drawn in a light grey so that the colours stay readable; for small matrices a grid separates the cells, and labels can be given for both dimensions.



Example 9.1: The Southern Women reordered

Task. Draw the Southern Women data of example [2.11](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-30003r11) with five tiles chosen greedily from the closed biclusters of at least three women and three events, and show how much the tiles overlap.

```
df = bk.datasets.load_southern_women()
closed = bk.ClosedBiclusters(min_rows=3, min_cols=3).fit(df).blocks_
tiles = bk.select.greedy_tiling(closed, k=5)
ro, co = bk.viz.block_order(df.values, tiles)
print("row order:", [df.index[i].split()[0] for i in ro][:8], "...")

```

Example 11_visualization/plot_01_seeing:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/11_visualization/plot_01_seeing.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/11_visualization/plot_01_seeing.ipynb)

![Figure 9.1](https://complexsystemsintelligence.github.io/biclustkit/book/figures/11_visualization/plot_01_seeing_1.png)

Figure 9.1. Left: the Southern Women data with five greedy tiles, women and events reordered by their membership in the tiles. Right: the cell Jaccard similarity of every pair of tiles; the light matrix says that the tiles are not redundant.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/11_visualization/plot_01_seeing.ipynb)[Example `plot_01_seeing.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/11_visualization/plot_01_seeing.html)

Results. In the reordered heatmap (fig. [9.1], left) the two groups of the ethnographers occupy the top left and the middle; women who belong to several tiles, such as Theresa Anderson, link them. The overlap matrix (right) is light, with darker cells only for the tiles that share the bridging women.

Lesson. Reordering by membership turns the tiles into rectangles; the overlap matrix tells whether the set of blocks is redundant.

A heatmap shows where a block is; a profile plot shows what it is. plot_profiles draws every row of a block as a line over all columns, with the columns of the block first and shaded, so that the pattern of the block and its contrast with the rest of the columns can be compared (fig. [4.3](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-59077r3), right). For order-preserving blocks the columns should be sorted in the common order of the block (fig. [4.4](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-59129r4)); for time-course data in time order, with the block columns marked (section [10.1](https://complexsystemsintelligence.github.io/biclustkit/book/10-genes-and-cancer.html#x13-12200010.1)).

### 9.2 How the blocks relate

Several pictures show the relations between the blocks rather than the blocks in the data. The overlap matrix of plot_overlap shows the cell Jaccard similarity of every pair of blocks (fig. [9.1], right). A set of blocks found by a method should have a light overlap matrix, with a few darker cells where blocks share members by design; a dark matrix signals redundant blocks that should be merged (chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005)).

The hypergraph view treats the blocks as hyperedges over the members of one dimension: every block is a set of women, of genes or of universities. to_hypergraph returns a hatvis.Hypergraph (with weighted incidences for fuzzy blocks), which the hatvis toolbox draws as hulls around the members of every hyperedge and analyses with the measures of hypergraph theory: centrality of members, overlap of hyperedges, communities. Members that sit in several hulls are the bridges between the blocks.



Example 9.2: Tiles as a hypergraph, blocks as a lattice

Task. Draw the five tiles of example [9.1] as hyperedges over the women, and the containment order of all closed biclusters of at least three women and three events.

```
H = bk.viz.to_hypergraph(
    tiles, dim=0, labels=[n.split()[0] for n in df.index]
)
print(H)

```

Example 11_visualization/plot_01_seeing:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/11_visualization/plot_01_seeing.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/11_visualization/plot_01_seeing.ipynb)

![Figure 9.2](https://complexsystemsintelligence.github.io/biclustkit/book/figures/11_visualization/plot_01_seeing_2.png)

Figure 9.2. Left: the five tiles as hyperedges over the women, drawn by hatvis. Right: the containment order of the closed biclusters of at least three women and three events.

Results. In the hypergraph (fig. [9.2], left) every tile is a hull around its women; the women inside several hulls are the bridges between the groups. The containment order (right) shows which closed blocks refine which; for a data set of this size it is still readable.

Lesson. The hypergraph puts the members first and shows who connects the groups; the lattice puts the blocks first and shows how they nest.

The containment order of the blocks, drawn by plot_lattice, connects every block to the smallest blocks that contain it. For the closed biclusters of a binary matrix it is the concept lattice of section [2.2](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-190002.2); for any other set of blocks it shows which blocks refine which (fig. [9.2], right). The lattice of a real data set grows quickly; restrict it to the largest blocks or to a part of interest.

The fourth picture is the bipartite graph of fig. [2.2](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-19023r2). plot_bigraph draws the rows and columns as two layers of nodes and the block edges in the colours of the blocks; it suits small matrices and blocks whose members should be named, and for binary relations it is the natural picture of a block as a biclique. For larger graphs the cocross drawing of ordering.plot_bipartite orders both layers to reduce the crossings, and its crossing counts measure how far the relation is from a set of disjoint blocks.

Two kinds of blocks need pictures of their own. A fuzzy block has a membership for every category of every dimension, and a sorted bar chart of the memberships per dimension, drawn by plot_memberships, shows its core, its rim and its outside (fig. [5.3](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-69032r3), right). An N-way block cannot be drawn as a heatmap at once. plot_tensor_block shows the sub-matrix of two of its dimensions averaged over the others; the slice densities of every dimension, as in fig. [6.6](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-80016r6), show which categories of each dimension carry the block; and for blocks with interpretable categories, a table of the members with their slice densities is often the clearest picture of all (section [11.2](https://complexsystemsintelligence.github.io/biclustkit/book/11-plants-and-universities.html#x14-13800011.2)).

### 9.3 Which picture for which question

Figure [9.3] matches the questions a reader asks about a set of blocks to the pictures that answer them. The questions come in a natural order: first whether there is any structure, then where the blocks are, what they look like, how they relate, and finally who the members are.

![Figure 9.3](https://complexsystemsintelligence.github.io/biclustkit/book/main_web42x.svg)

Figure 9.3. Questions about a set of blocks, in the order in which they are usually asked (left), and the pictures of the package that answer them (right).

Good pictures of blocks

Sort the blocks by importance before drawing, so that the reordering favours the important ones. Draw at most six to eight blocks in one heatmap; beyond that the colours cannot be told apart. Always show the data around the blocks, not only the blocks: the contrast with the rest of the matrix is what makes a block a block. And label the members whenever the labels mean something to the reader.

In a nutshell: Seeing blocks

- Reordering by block membership turns blocks into rectangles; without blocks, seriation (cocross) reveals structure.
- Heatmaps show where the blocks are, profiles what pattern they follow.
- The overlap matrix, the hypergraph of the members (hatvis), the containment order and the bipartite graph show how the blocks relate.
- Fuzzy blocks are shown by their membership profiles, multi-way blocks by two-dimensional projections and slice densities.

The methods, measures and pictures of the book are now in place. The last part applies them to real data: gene expression and cancer, an industrial alarm log, and a university ranking.

### Exercises



1.
Draw the closed biclusters of the toy matrix with plot_blocks in two different orders of the block list. Which blocks become contiguous in each case?

2.
Seriate the yeast data of section [10.1](https://complexsystemsintelligence.github.io/biclustkit/book/10-genes-and-cancer.html#x13-12200010.1) with cocross and compare the result with the reordering by the blocks of a biclustering method.

3.
Use hatvis to compute the degree centrality of the women in the hypergraph of the tiles. Who are the most central women, and are they the bridges seen in the heatmap?
