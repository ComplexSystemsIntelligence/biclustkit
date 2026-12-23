# 2 Binary blocks

> The simplest block is a group of rows that share a group of columns completely: a rectangle of ones in a binary matrix. It is also the most important one, because it can be found exactly.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html

## Chapter 2
Binary blocks

The simplest block is a group of rows that share a group of columns completely: a rectangle of ones in a binary matrix. It is also the most important one, because it can be found exactly. This chapter starts from the shopping baskets of example [1.1](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-5001r1) and builds the theory step by step. Two operators, which take a set of rows to the columns they share and back, define the closed blocks, the rectangles that cannot be extended; four research traditions — biclustering, pattern mining, formal concept analysis and Boolean factorization — turn out to study the same objects under four names. The closed blocks are ordered in a lattice and can be listed one by one without repetition, and the chapter traces the Close-by-One algorithm on the toy matrix to show how. It then shows how quickly the number of blocks grows with noise, how aggregation and noise-tolerant search keep it in hand, and how a few blocks are chosen to cover the ones. Most data are numeric, so the second half of the chapter turns numbers into bits: thresholds, three-state coding and ordinal levels, how strongly the blocks depend on the threshold, and the threshold stack, which makes them independent of it. The classic Southern Women data close the chapter.

| Data | A binary matrix — customers and products, transactions and items, objects and attributes — or a numeric matrix to binarize |
|---|---|
| Question | Which groups of rows share which groups of columns completely, or nearly so? |
| Input | A 0/1 matrixB, or a numeric matrixXand a binarization |
| Result | All maximal all-ones blocks, ordered by containment; a few that cover the ones; blocks that do not depend on the threshold |
| In biclustkit | ClosedBiclusters, Bimax, BitTable, BiBit, FCPMiner, IBBiG, BooleanMF, Threshold, TriState, Discretizer, ThresholdStack |
|  |

### 2.1 A binary matrix is a relation

Let B∈{0,1}n×m be a binary matrix, such as the baskets of the eight customers of example [1.1](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-5001r1). It can be read as a relation between the set of rows I1 and the set of columns I2: row i is in relation with column j when bij=1. The rows may be transactions and the columns items, the rows documents and the columns words, the rows upsets of a plant and the columns the alarms that fired in them. In all these readings, a group of rows that share a group of columns completely is an all-ones submatrix, a rectangle of the relation.

Rectangles are many. Every subset of a rectangle is again a rectangle, so a matrix with one 20×10 block of ones already contains about 230 of them. The interesting ones are the maximal rectangles, to which no row and no column can be added. In the toy matrix of fig. [1.5](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-9004r5) — the baskets, with customers numbered 0–7 and products 0–5 — the rows 0–3 share the columns 0–2, and no other row has all three of them and no other column is one in all four rows: the block A is maximal. So is B. The pair of rows 2 and 3 shares five columns, 0–4, and is maximal too, although it is contained in neither A nor B as a pair of sets: its rows are fewer, its columns more.

#### 2.1.1 The derivation operators and closure

How can the maximal rectangles be found without trying all 2n+m pairs of row and column sets? The answer rests on two simple operators, which ask the two questions a shopkeeper would ask: what do these customers all buy, and who buys all of these products? Two operators connect the rows and the columns in this way. For a set of rows R, let R↑ be the set of columns that are one in every row of R; for a set of columns C, let C↓ be the set of rows that are one in every column of C:

| R↑={j∈I2:bij=1∀⁡i∈R},C↓={i∈I1:bij=1∀⁡j∈C}. | (2.1) |
|---|---|

The pair is a Galois connection: both operators reverse inclusion (R1⊆R2 implies R2↑⊆R1↑), and C⊆R↑ holds exactly when R⊆C↓. Applying the two operators in turn gives the closure operators R↦(R↑)↓ and C↦(C↓)↑.

Definition 2.1 (Closed pair). A pair (R,C) of a row set and a column set is closed when R↑=C and C↓=R: the columns are exactly those shared by the rows, and the rows exactly those that have all the columns.

The closed pairs are exactly the maximal rectangles. If (R,C) is a rectangle, then C⊆R↑ and R⊆C↓; the rectangle can be extended by a column if R↑ is larger than C, and by a row if C↓ is larger than R. It is maximal when neither is possible, that is, when the pair is closed. The closure therefore turns any starting set into a maximal block, as the following example shows by hand.



Example 2.1: Closing a set of customers

Task. Start from two customers of the shop, Anna and Bence (rows 0 and 1). Which maximal group of customers and products do they belong to?

Computation. The operators are two lines of Python each; the code follows the definitions literally.

```
B, _ = bk.datasets.make_toy()
B = B.astype(bool)
n, m = B.shape


def up(rows):
    """Columns that are one in every row of ‘‘rows‘‘."""
    return {j for j in range(m) if all(B[i, j] for i in rows)}


def down(cols):
    """Rows that are one in every column of ‘‘cols‘‘."""
    return {i for i in range(n) if all(B[i, j] for j in cols)}

```

Example 04_binary/plot_00_cbo_trace:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/04_binary/plot_00_cbo_trace.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/04_binary/plot_00_cbo_trace.ipynb)

First, {0,1}↑: Anna and Bence both bought bread, butter and milk, and nothing else in common, so {0,1}↑={0,1,2}. Second, {0,1,2}↓: the customers who bought all three products are rows 0, 1, 2 and 3 (Anna, Bence, Csilla and Dani). Applying ↑ once more to {0,1,2,3} gives {0,1,2} again: the pair has stopped changing.

Results. The closure of {0,1} is the pair ({0,1,2,3},{0,1,2}), block A of the toy matrix. Starting from Csilla alone (row 2) gives a different result: {2}↑={0,1,2,3,4}, the five products she bought, and {0,1,2,3,4}↓={2,3}, the customers who bought all five, Csilla and Dani.

Lesson. Two applications of the operators turn any set of rows into a closed pair. Different starting sets can lead to the same closed pair ({0,1}, {0,3} and {0,1,2,3} all lead to A), which is why an enumeration algorithm must take care not to find a block twice.

### 2.2 One rectangle, four names

The same closed pair appears in four literatures, each with its own vocabulary (fig. [2.1]).

A bicluster.

In biclustering, a maximal all-ones submatrix is the inclusion-maximal bicluster of a binary matrix, the object enumerated by the Bimax algorithm of Prelić et al. [[4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006)].

A closed itemset.

In frequent pattern mining, the columns are items and the rows transactions. The support set of an itemset C is C↓, the transactions that contain all its items, and its support is |C↓|. An itemset is closed if no proper superset has the same support, which is the condition (C↓)↑=C [[11](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@pasquier:1999), [21](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@zaki:2002)]. A closed itemset together with its support set is a closed pair.

A formal concept.

In formal concept analysis the rows are objects, the columns attributes, the matrix is the formal context, and a concept is a pair of an extent (a set of objects) and an intent (a set of attributes) that determine each other through the derivation operators [[12](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@ganter:1999)]. This is the definition of a closed pair.

A Boolean factor.

In Boolean matrix factorization, B is approximated by the Boolean product A∘Z of a binary n×k matrix A and a binary k×m matrix Z, with (A∘Z)ij=∨ ⁡lailzlj [[13](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@miettinen:2008)]. Each of the k factors is a rank-one Boolean matrix, the outer product of a row indicator and a column indicator: a rectangle. Belohlavek and Vychodil showed that optimal factorizations can always be built from formal concepts [[22](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@belohlavek:2010)]: an exact Boolean factorization covers the ones by closed rectangles.

![Figure 2.1](https://complexsystemsintelligence.github.io/biclustkit/book/main_web5x.svg)

Figure 2.1. BlockAof the toy matrix under its four names.

The equivalence is not a curiosity. Each literature brings tools that the others lack. Pattern mining brings fast enumeration with support thresholds and condensed representations; formal concept analysis brings the lattice that orders the blocks and the theory of implications between attributes; Boolean factorization brings the idea of choosing a few blocks that explain the matrix; and biclustering brings the measures of quality, the significance tests and the applications. Our group used the equivalence to design the bicluster miner and the closed pattern miner FCPMiner [[23](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kiraly:2012), [24](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kiraly:2014)], and its multidimensional version underlies MDMBC [[25](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kosztyan:2022)].

A fifth name comes from graph theory. Read as a bipartite graph, with the rows on one layer, the columns on the other and an edge for every one, an all-ones block is a biclique, a complete bipartite subgraph in which every row of the block is linked to every column of it, and a maximal bicluster is a maximal biclique [[2](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@madeira:2004)]. viz.plot_bigraph draws the matrix in this way and colours the edges of every block; ordering.plot_bipartite draws the same graph through the cocross toolbox, after ordering both layers to minimise the crossings of the edges, which is the graph-drawing form of the seriation of section [3.3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-400003.3).



Example 2.2: Blocks as bicliques

Task. Draw the toy matrix as a bipartite graph and show blocks A and B in it.

Computation. plot_bigraph draws rows and columns as two layers and colours the edges of every block; plot_bipartite orders the layers with cocross first.

```
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
bk.viz.plot_bigraph(
    X, truth, ax=ax[0], title="Blocks A and B as bicliques"
)
bk.ordering.plot_bipartite(
    X, ax=ax[1], title="cocross order: crossings marked"
)

```

Example 01_foundations/plot_03_four_names:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_03_four_names.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_03_four_names.ipynb)

![Figure 2.2](https://complexsystemsintelligence.github.io/biclustkit/book/figures/01_foundations/plot_03_four_names_2.png)

Figure 2.2. Left: blocksAandBof the toy matrix as bicliques of its bipartite graph, block edges coloured; every row of a block is linked to every column of it. Right: the same graph with both layers ordered by cocross, which reduces the crossings of the edges and brings each block together.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_03_four_names.ipynb)[Example `plot_03_four_names.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_03_four_names.html)

Results. Each block is a complete bipartite subgraph: four row nodes linked to three column nodes by all twelve edges. In the original order the edges of the two blocks cross many times; after the cocross ordering the rows and columns of each block are adjacent and the blocks separate, with the shared column 2 and rows 2–3 between them.

Lesson. A block of ones, a biclique and a group of adjacent rows and columns in a good order are the same structure; the drawing that makes it visible is a matter of ordering.

#### 2.2.1 The same blocks from three algorithms

The package has three exact enumerators that come from three of the traditions: Bimax, the divide-and-conquer biclustering algorithm of Prelić et al.; ClosedBiclusters, the Close-by-One enumeration of formal concepts [[26](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kuznetsov:2002)]; and BitTable, a closed itemset miner.



Example 2.3: The same blocks from three traditions

Task. Run the three enumerators on the toy matrix with at least two rows and two columns. Do they agree?

```
X, truth = bk.datasets.make_toy()
print(X)

```

Example 01_foundations/plot_03_four_names:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_03_four_names.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_03_four_names.ipynb)

```
results = {
    "Bimax": bk.Bimax(2, 2).fit(X).blocks_,
    "ClosedBiclusters": bk.ClosedBiclusters(2, 2).fit(X).blocks_,
    "BitTable": bk.BitTable(2, 2).fit(X).blocks_,
}
for name, bs in results.items():
    print(f"{name:17s}", sorted(b.shape for b in bs))
print(
    "identical:", len({frozenset(bs) for bs in results.values()}) == 1
)

```

Example 01_foundations/plot_03_four_names:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_03_four_names.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_03_four_names.ipynb)

Results. All three return the same four blocks. The four blocks are A (4×3), B (4×3), the two rows 2–3 with the five columns 0–4 (2×5), and the three rows 2, 3 and 7 with the columns 0 and 4 (3×2). The last one is the least obvious: row 7 has ones in columns 0 and 4 only, and rows 2 and 3 share these two columns with it. Nothing in the definition of a closed block prefers A and B to these two; they are all equally maximal.

Lesson. The three algorithms come from different traditions and work in different ways, but they compute the same mathematical object. Nothing in the definition prefers the blocks a person would draw: “all blocks” and “the blocks a person would draw” are different sets, a theme that returns throughout the book.

#### 2.2.2 The concept lattice

The closed pairs are ordered by the inclusion of their row sets, which is the reverse inclusion of their column sets: (R1,C1)≤(R2,C2) when R1⊆R2, equivalently C2⊆C1. With this order they form a complete lattice, the concept lattice [[12](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@ganter:1999)]. Figure [2.3] draws it for the toy matrix, including the concepts with a single row or a single column and the two trivial ones at the top (all rows, no common column) and the bottom (no row, all columns).

![Figure 2.3](https://complexsystemsintelligence.github.io/biclustkit/book/main_web6x.svg)

Figure 2.3. The concept lattice of the toy matrix: every node is a closed pair (rows above, columns below); a line joins a pair to the larger pairs that cover it. BlocksAandBare coloured.

The lattice is read from the top down. Moving down adds columns and loses rows: the concept of column 2 alone has six rows, adding columns 0 and 1 leaves the four rows of A, adding columns 3 and 4 as well leaves rows 2 and 3. The meet of two concepts (their greatest common lower bound) is their common refinement: the meet of A and B is the pair of rows 2–3 with the columns 0–4, the rows they share with the union of their columns. Concepts in which a row or a column first appears when moving down or up — the object and attribute concepts — are the natural anchors for reading a large lattice. The function viz.plot_lattice draws the containment order of any set of blocks, which is the lattice when the blocks are all closed pairs (fig. [2.6] in section [2.5]).

### 2.3 Listing all closed blocks

The closure operator of section [2.1.1] maps every set of columns to the closed set that contains it, C↦(C↓)↑. Every closed pair is therefore reached from many column sets, and a naive search would find it many times. The enumeration algorithms differ in how they make sure that each closed pair is generated exactly once, and in how they prune the search with minimum sizes.

Close-by-One (CbO) of Kuznetsov orders the columns and extends a closed set only by columns that come later than its last added column [[26](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kuznetsov:2002)]. After adding column j to the closed set C and closing the result, the algorithm checks whether the closure added any column that comes before j and is not in C. If it did, the new closed set has been or will be generated from another branch, and this branch is abandoned. The test is called the canonicity test, and it guarantees that every closed set is generated once, from its canonical parent. A minimum number of rows prunes the search naturally: adding columns can only remove rows, so once a branch has fewer than the minimum, all its extensions have too. ClosedBiclusters implements CbO with the rows of every column stored as an integer bitset, so that intersections of row sets are single machine operations on 64 rows at a time.

The idea of the canonicity test is easiest to see on a trace. Every closed set has one canonical path in the search tree: the path that adds its columns in increasing order and reaches it the first time. A branch that reaches a closed set by adding column j while the closure also brings in a column k<j that was not there before has found the set the “wrong way round”: the same set will be, or has been, reached by the branch that adds k first. The test compares the columns before j in the old and in the new closed set, and accepts the branch only if they agree.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web7x.svg)



Example 2.4: Close-by-One on the toy matrix

Task. List all closed blocks of the toy matrix with at least two rows and two columns, and watch how Close-by-One avoids finding a block twice.

Computation. A plain-Python version of algorithm [2.1] prints every step: the column added, the rows that remain, the closure, and the verdict of the canonicity test. The search starts from all rows and their common columns, the empty set.

```
def extend(rows, cols, y, r=2, c=2, depth=0, out=None):
    pad = "  " * depth
    if len(cols) >= c:
        out.append((sorted(rows), sorted(cols)))
    for j in range(y, m):
        if j in cols:
            continue
        rows2 = rows & down({j})
        if len(rows2) < r:
            print(f"{pad}+col {j}: rows {sorted(rows2)} too few")
            continue
        cols2 = up(rows2)
        canonical = {k for k in cols2 if k < j} == {
            k for k in cols if k < j
        }
        print(
            f"{pad}+col {j}: rows {sorted(rows2)}"
            f" -> closure {sorted(cols2)}"
            f" {’accepted’ if canonical else ’rejected (not canonical)’}"
        )
        if canonical:
            extend(rows2, cols2, j + 1, r, c, depth + 1, out)
    return out


found = extend(set(range(n)), up(set(range(n))), 0, out=)
print(found)

```

Example 04_binary/plot_00_cbo_trace:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/04_binary/plot_00_cbo_trace.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/04_binary/plot_00_cbo_trace.ipynb)

Results. The trace has 21 steps. Adding column 0 to the empty set keeps rows 0, 1, 2, 3 and 7, whose closure is {0}; the branch is accepted. From there, adding column 1 keeps rows 0–3 and the closure jumps to {0,1,2}, block A: column 2 enters for free, which is allowed because 2>1. In the same branch, adding column 2 gives the same rows and the same closure; the test compares the columns before 2 — {0,1} in the closure, {0} in the parent — and rejects the branch, because A has already been found by adding column 1. At the top level, adding column 1 alone is rejected for the same reason: its closure contains column 0, which comes earlier. Branches that leave fewer than two rows are cut at once (“too few”). Four blocks are accepted: A, B, rows 2–3 with columns 0–4, and rows 2, 3, 7 with columns 0 and 4; the closed sets {0}, {2} and {4} are visited but have fewer than two columns. The last line checks the result against the package:

```
model = bk.ClosedBiclusters(min_rows=2, min_cols=2).fit(B.astype(int))
pkg = sorted(
    (sorted(b.indices()[0].tolist()), sorted(b.indices()[1].tolist()))
    for b in model.blocks_
)
print("same as ClosedBiclusters:", sorted(found) == pkg)

```

Example 04_binary/plot_00_cbo_trace:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/04_binary/plot_00_cbo_trace.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/04_binary/plot_00_cbo_trace.ipynb)

Lesson. Each closed block is output exactly once, from its canonical parent, and the minimum number of rows prunes whole subtrees. The test needs no memory of the blocks found so far, which is what makes Close-by-One fast and easy to parallelise.

Bimax of Prelić et al. divides instead of extending [[4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006)]. It works on a submatrix, at the start the whole matrix. If the submatrix is all ones, it is a block, and the recursion stops. Otherwise Bimax picks a row that has both ones and zeros in it and splits the columns into CU, where the row is one, and CV, the rest. The rows then fall into three groups: those with ones only in CU, those with ones only in CV, and those with ones in both. Every block of ones lies either within the columns CU — and then within the rows of the first and third group — or uses at least one column of CV — and then lies within the rows of the second and third group. Bimax recurses into these two submatrices. To avoid finding a block in both, the second recursion carries CV as a set of mandatory columns: a block it returns must contain at least one of them. Figure [2.4] shows one split on the toy matrix.

![Figure 2.4](https://complexsystemsintelligence.github.io/biclustkit/book/main_web8x.svg)

Figure 2.4. One split of Bimax on the toy matrix. Row 0 is one in columns 0–2 (CU) and zero in columns 3–5 (CV). Blocks within CUare searched among the rows that have ones there (top); blocks that use a column ofCVamong the rows that have ones there (bottom), withCVmandatory so that no block is found twice.

Bimax was designed as the reference method of a benchmark: the simplest possible model, a block of ones, solved exactly, against which heuristic methods can be compared.

Bimax returns the inclusion-maximal blocks, the same closed pairs as Close-by-One, and its recursion is easy to follow; but its running time depends on the order of the splits, and on dense matrices it is slower than Close-by-One.

Closed itemset mining reads the columns as items and the rows as transactions [[10](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@agrawal:1993), [11](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@pasquier:1999), [21](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@zaki:2002)]. BitTable follows the bit-table algorithm of our group [[27](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kiraly:2014:bittable)]: the candidate itemsets of one level are the rows of a 0/1 matrix P, the supports of all candidates are obtained at once from the matrix product BPT, and an itemset is closed when the AND of its supporting transactions adds no item. The level-wise organisation makes the method fast for sparse data with short patterns, and the matrix products use optimised linear algebra. BiBit takes yet another route: every pair of rows defines a column pattern, their AND; all rows that contain the pattern form a bicluster [[28](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@rodriguezbaena:2011)]. It finds the closed biclusters generated by two of their rows, which covers most closed pairs of interest at a cost quadratic in the rows. On the toy matrix, the AND of rows 0 and 4 is the single column 2; the rows that contain it are 0–5, which gives the closed pair ({0,…,5},{2}). The AND of rows 2 and 7 is {0,4}, and the rows that contain it are 2, 3 and 7. A closed pair whose column set is not the AND of any two of its rows — possible only for pairs with a single row — is missed, which matters little when blocks of at least two rows are wanted.

Table [2.1] compares the four strategies.

Table 2.1. Four enumeration strategies for closed blocks. All return the same blocks of at least two rows; they differ in how they avoid repetitions and in the data they suit.

| method | search | no repetition by | suits |
|---|---|---|---|
| Close-by-One | extend column sets in order | canonicity test | any density; minimum rows prune |
| Bimax | divide the matrix by a row | mandatory columns | small matrices, teaching, benchmarks |
| BitTable | level-wise over itemsets | closedness check | sparse data, short patterns |
| BiBit | AND of every pair of rows | duplicate removal | few rows, many columns |

### 2.4 Too many blocks: noise and its remedies

The exact enumerators return the same blocks, a fact that the test suite of the package checks on random matrices. On the toy matrix there were four. The question is how many there are in realistic data.



Example 2.5: How many closed blocks?

Task. Three blocks of ones with 10% noise are planted in a simulated 60×30 binary matrix, and the density of the background is varied from 0.05 to 0.2. How many closed biclusters of at least three rows and three columns does the matrix have?

```
rows = 
for density in (0.05, 0.1, 0.15, 0.2):
    X = bk.datasets.make_planted_blocks(
        (60, 30),
        n_blocks=3,
        kind="binary",
        noise=0.1,
        background=density,
        random_state=0,
    )[0]
    for name, est in [
        ("ClosedBiclusters", bk.ClosedBiclusters(3, 3)),
        ("Bimax", bk.Bimax(3, 3)),
        ("BitTable", bk.BitTable(3, 3)),
    ]:
        t = time.perf_counter()
        n = len(est.fit(X).blocks_)
        rows.append(
            {
                "density": density,
                "method": name,
                "blocks": n,
                "seconds": time.perf_counter() - t,
            }
        )
res = pd.DataFrame(rows)
print(res.pivot(index="density", columns="method", values="blocks"))

```

Example 04_binary/plot_01_enumeration:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/04_binary/plot_01_enumeration.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/04_binary/plot_01_enumeration.ipynb)

Results. The number grows from 119 to 962 (fig. [2.5], left), with three planted blocks in every case.

Lesson. The output of an exact enumeration measures the noise and the density of the data more than the number of real blocks.

Two mechanisms drive the growth. A denser background creates more chance rectangles of the minimum size. And every zero inside a planted block breaks it into overlapping maximal pieces, each of which avoids that zero, so a noisy block of

20×10

cells is replaced by dozens of slightly smaller closed blocks. The number of closed pairs can grow exponentially with the size of the matrix in the worst case, and enumeration algorithms are therefore judged by their time per output block rather than by their total time.

#### 2.4.1 Remedies: aggregation and noise-tolerant search

Two remedies keep the output in hand. The first accepts the enumeration and post-processes it: highly overlapping patterns are merged into one and the merged patterns that are not informative are dropped. This is the aggregation step of FCPMiner, the closed pattern miner of Király et al. [[24](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kiraly:2014)], which also handles three-state data: every column j yields two items, j+ for the value +1 and j− for −1, so that a closed pattern may combine columns that change in opposite directions, as genes do when a regulator activates some targets and represses others. The second remedy changes the model: it searches for blocks that are dense rather than complete. IBBiG of Gusenleitner et al. [[29](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@gusenleitner:2012)] searches column sets with a genetic algorithm; the rows of a column set are those whose share of ones exceeds a threshold, the score is the weighted number of ones times one minus the entropy of the column densities, and after a module is accepted the weights of its cells are multiplied by a factor α<1, so that later modules may overlap but are pushed to new regions.



Example 2.6: Exact, aggregated and noise-tolerant blocks

Task. A simulated 100×40 matrix has three disjoint blocks with 15% noise and a background density of 0.08. Which of the binary methods finds the three blocks?

```
X, truth = bk.datasets.make_planted_blocks(
    (100, 40),
    n_blocks=3,
    kind="binary",
    noise=0.15,
    background=0.08,
    overlap=False,
    random_state=1,
)
found = {
    "ClosedBiclusters": bk.ClosedBiclusters(4, 4).fit(X).blocks_,
    "FCPMiner": bk.FCPMiner(min_rows=4, min_cols=4, merge_threshold=0.3)
    .fit(X)
    .blocks_,
    "BiBit": bk.BiBit(4, 4).fit(X).blocks_,
    "IBBiG": bk.IBBiG(
        n_blocks=3, alpha=0.3, row_threshold=0.6, random_state=0
    )
    .fit(X)
    .blocks_,
}
for name, bs in found.items():
    rec, rel = bk.metrics.recovery(bs, truth), bk.metrics.relevance(
        bs, truth
    )
    print(
        f"{name:17s} blocks {len(bs):5d}  recovery {rec:.2f}"
        f"  relevance {rel:.2f}"
    )

```

Example 04_binary/plot_01_enumeration:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/04_binary/plot_01_enumeration.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/04_binary/plot_01_enumeration.ipynb)

Results. On this matrix with three disjoint blocks with 15% noise and a background density of 0.08 the differences are stark. The exact enumerators with at least four rows and four columns return 80 (ClosedBiclusters) and 51 (BiBit) blocks, each a fragment of a planted block or a chance rectangle, with a recovery of 0.44. FCPMiner aggregates its patterns into seven blocks with a recovery of 0.84; its relevance of 0.44 shows that some of the seven are still fragments or chance blocks. IBBiG returns exactly three modules with a recovery and relevance of 0.62: it finds the three blocks, but not their exact boundaries, and its result depends on the random search (fig. [2.5]). The alpha and row_threshold parameters matter: with a row threshold of 0.75 instead of 0.6 the recovery falls to 0.28.

![Figure 2.5](https://complexsystemsintelligence.github.io/biclustkit/book/figures/04_binary/plot_01_enumeration_1.png)

Figure 2.5. Left: the number of closed biclusters of at least three rows and three columns as the density of the background grows. Middle and right: the blocks of FCPMiner and IBBiG on a matrix with three noisy blocks, rows and columns reordered; both find the three blocks, FCPMiner with extra fragments, IBBiG with blurred boundaries.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/04_binary/plot_01_enumeration.ipynb)[Example `plot_01_enumeration.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/04_binary/plot_01_enumeration.html)

Lesson. Exact enumeration answers a precise question that noisy data do not ask. Aggregation repairs the fragments after the fact; a noise-tolerant model avoids them, at the price of a random search and parameters that matter.

Choosing among the binary methods

Enumerate when the matrix is sparse and the blocks are clean, or when you need a guarantee that nothing was missed, and set the minimum sizes as high as the question allows. Aggregate the output (FCPMiner, or the merge and tiling functions of chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005)) when the blocks are noisy. Use a noise-tolerant search such as IBBiG, or MDMBC of section [6.3](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-770006.3), when you want a few dense blocks rather than all complete ones.

### 2.5 Boolean factors: a few rectangles that cover the ones

The lattice of a real matrix has thousands of concepts. A Boolean factorization asks for a few of them that cover all ones of the matrix (an exact factorization) or most of them (an approximate one). Finding the smallest exact factorization is NP-hard [[13](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@miettinen:2008)], so practical algorithms are greedy. The GreConD algorithm of Belohlavek and Vychodil [[22](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@belohlavek:2010)] builds the factors one at a time (algorithm [2.2]). To build a factor it starts from the empty column set and grows it column by column: for every candidate column it computes the closed pair generated by the current columns plus the candidate, and counts how many still uncovered ones that pair would cover; it adds the best candidate — in fact the whole closure, which may bring further columns — as long as the count grows. The finished concept becomes a factor, its ones are marked as covered, and the next factor is built on the ones that remain. BooleanMF implements it; with coverage=1.0 it stops when all ones are covered, with a smaller value when that share of the ones is covered.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web9x.svg)



Example 2.7: Four factors for the toy matrix

Task. Cover all ones of the toy matrix with as few closed blocks as possible.

```
bmf = bk.BooleanMF().fit(X)
for b in bmf.blocks_:
    rows, cols = b.indices()
    print("rows", rows.tolist(), "columns", cols.tolist())
print("cells not reconstructed:", bmf.reconstruction_error_)

```

Example 01_foundations/plot_03_four_names:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_03_four_names.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_03_four_names.ipynb)

Results. Four factors reconstruct the toy matrix exactly (fig. [2.6], left): A, B, the 3×2 concept that covers the ones of row 7, and the single cell of row 6. The two cells shared by A and B are covered twice, which the Boolean sum allows (1∨1=1); in an ordinary sum they would be counted twice. This is the difference between a Boolean factorization and the numeric factor models of chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005). The first factor is A because it covers 12 ones, as many as B, and comes first in the column order; once A is covered, B adds 10 new ones.

![Figure 2.6](https://complexsystemsintelligence.github.io/biclustkit/book/figures/01_foundations/plot_03_four_names_1.png)

Figure 2.6. Left: the four Boolean factors that reconstruct the toy matrix; the two cells shared byAandBare covered twice. Right: the containment order of all its closed biclusters, as drawn by viz.plot_lattice.

Lesson. Of the many closed blocks, a few suffice to explain the data; a greedy choice by newly covered ones finds them. The same idea, choosing a few blocks from many, returns for numeric data in chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005).

Which view to use

Use the biclustering view when you want blocks and their quality; the itemset view when the matrix is large and sparse and you need support thresholds; the lattice when you want to understand how blocks nest and which attributes imply others; and Boolean factors when you want a short summary that covers the data.

### 2.6 From numbers to bits

Binarization throws information away, and it is fair to ask why one would do it. There are three good reasons. The first is that the question is often binary to begin with: an alarm is active or not, a gene is up-regulated or not, a university is among the best quarter or not. The second is that binary blocks can be enumerated exactly, with the guarantees of the previous sections, while numeric blocks can only be searched for. The third is robustness: a binary block does not care whether a value is 3 or 30 standard deviations above the threshold, so a few extreme values cannot dominate it, and blocks from data on different scales become comparable.

The price is the choice of the threshold. A threshold that is too low fills the matrix with ones and merges blocks with the background; one that is too high cuts the blocks into fragments. Biclustering studies have long noted that the result of binary methods depends strongly on the discretization [[4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006), [30](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@henriques:2015)], and section [2.6.2] measures how strongly.

#### 2.6.1 Thresholds, states and levels

A threshold can be set for the whole matrix, for each column or for each row. A global threshold treats all values alike, which is right when they are measured on the same scale, for example log ratios of expression. A column-wise threshold puts every column on an equal footing: with the column median, half of every column is one, whatever its scale; with the 0.8-quantile, the top fifth of every column. It is the right choice when the columns are different variables, such as the indicators of a ranking. A row-wise threshold does the same for the rows, for example for genes with very different baseline expression. Threshold supports all three through its axis argument.

The value of the threshold can be chosen in five ways, each with its own meaning. An absolute value comes from the meaning of the data: a pass mark, a log ratio of 1 (a twofold change), an alarm limit. A median or a quantile fixes the share of ones: the column median makes half of every column one, the 0.8-quantile a fifth; this is the right choice when the expected size of a block is known, and it makes the density of the binary matrix independent of the data. A z-score threshold, the mean plus k standard deviations, marks the values that are unusually high for their column; with k=1 about a sixth of a normal sample is one, but a skewed column gives more or fewer. Finally, Otsu’s method [[31](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@otsu:1979)], borrowed from image processing, lets the data choose: it tries every cut between two sorted values and takes the one that maximises the between-class variance

| σb2(t)=w0(t)w1(t)(μ0(t)−μ1(t))2, | (2.2) |
|---|---|

where w0,w1 are the shares and μ0,μ1 the means of the values below and above the cut t. The criterion is large when the two classes are both well filled and well separated, so it works when the values of a column form two clear groups of comparable size, and it fails, as the example of section [2.6.2] shows, when the high values are a small minority in noise. Figure [2.7] summarises the coding schemes.

![Figure 2.7](https://complexsystemsintelligence.github.io/biclustkit/book/main_web10x.svg)

Figure 2.7. Five ways to code the same fifteen values. A threshold makes two classes, three-state coding separates the low, the middle and the high values, and discretization makes ordinal levels. The schemes differ in who chooses the cut: the analyst (an absolute value), the expected share of ones (a quantile), or the data (Otsu’s method).

Three-state coding distinguishes the high values, the low values and the rest: +1 above an upper threshold, −1 below a lower one, 0 between. It is the coding of up- and down-regulation in expression data, and the coding used by our closed pattern miner to find groups of rows that change in opposite directions [[24](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kiraly:2014)]. TriState produces the coding, and its split method gives the two binary matrices of the up and the down states, which can be mined separately or side by side. Discretization into a few ordinal levels is the input of the conserved-state methods xMotifs and QUBIC of chapter [4](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-530004) [[32](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@murali:2003), [33](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@li:2009:qubic)]. Discretizer offers three strategies. Equal-frequency bins ("quantile") put the same share of the values into every level. Equal-width bins ("uniform") cut the range between the minimum and the maximum into equal intervals, so that a few extreme values leave the middle levels crowded and the outer ones almost empty. k-means bins ("kmeans") run a one-dimensional k-means and cut halfway between neighbouring centres, which follows the gaps in the data.



Example 2.8: Exam points in bits

Task. Eight students have points out of 100 in five subjects. Code the table in the ways described above and compare the results.

```
points = pd.DataFrame(
    [
        [92, 88, 45, 51, 98],
        [85, 91, 52, 48, 30],
        [78, 83, 60, 55, 35],
        [55, 62, 90, 87, 40],
        [48, 58, 85, 93, 32],
        [62, 49, 81, 79, 38],
        [70, 74, 66, 64, 45],
        [40, 45, 38, 42, 94],
    ],
    index=["Ada", "Bob", "Cyd", "Dan", "Eve", "Fay", "Gus", "Hal"],
    columns=["maths", "physics", "history", "literature", "sport"],
)
X = points.to_numpy(float)
print(points)

```

Example 02_binarization/plot_00_coding:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_00_coding.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_00_coding.ipynb)

Computation. Five thresholds — a pass mark of 60 for the whole table and four per-subject thresholds — are applied, followed by three-state coding at the quartiles and three-level discretization of the sport points.

```
coders = {
    "pass mark 60": bk.Threshold("absolute", value=60, axis=None),
    "median": bk.Threshold("median", axis=0),
    "upper quartile": bk.Threshold("quantile", q=0.75, axis=0),
    "mean + 1 sd": bk.Threshold("zscore", k=1.0, axis=0),
    "Otsu": bk.Threshold("otsu", axis=0),
}
codes = {}
for name, coder in coders.items():
    codes[name] = coder.fit_transform(X)
    t = np.round(np.ravel(coder.thresholds_), 1)
    print(f"{name:15s} thresholds {t}  ones {codes[name].sum()}")

```

Example 02_binarization/plot_00_coding:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_00_coding.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_00_coding.ipynb)

```
T = bk.TriState(low_q=0.25, high_q=0.75, axis=0).fit_transform(X)
print(pd.DataFrame(T, index=points.index, columns=points.columns))
for strategy in ["quantile", "uniform", "kmeans"]:
    levels = bk.Discretizer(3, strategy=strategy).fit_transform(X)
    print(f"{strategy:9s} sport levels {levels[:, 4]}")

```

Example 02_binarization/plot_00_coding:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_00_coding.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_00_coding.ipynb)

![Figure 2.8](https://complexsystemsintelligence.github.io/biclustkit/book/figures/02_binarization/plot_00_coding_1.png)

Figure 2.8. The exam points of eight students (top left), five binary codings, the three-state coding and three k-means levels of the same table. The pass mark finds who passed; the per-subject thresholds find who is good relative to the class, and they disagree about how many are good.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_00_coding.ipynb)[Example `plot_00_coding.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_00_coding.html)

Results. The pass mark gives 21 ones: it answers the question “who passed”, and Hal, who failed everything, gets a row of zeros. The per-subject median gives 20 ones, half of every column by construction. The upper quartile and the mean plus one standard deviation both give 10 ones, the best two or so in every subject; their thresholds are close (79.8 against 83.3 in maths) because the points are roughly symmetric. Otsu’s cut lies between the two groups of every subject — 73.5 in history, between the humanities group (Dan, Eve, Fay) and the rest — and gives 16 ones. The three-state coding shows the two profiles of the class at a glance: Ada and Bob are up in the sciences and down or neutral in the humanities, Dan and Eve the opposite. On the skewed sport column, where two students have more than 90 points and the others 30–45, the three discretizations disagree: equal-width bins put the six others into the lowest level, equal-frequency bins spread them over all three, and k-means separates the two athletes and splits the rest by the gap between 35 and 38.

Lesson. The same numbers give different bits, and each coding answers a different question: an absolute threshold asks about a fixed standard, a quantile about rank within a column, Otsu’s method about a natural split. Choose the coding by the question before looking at the blocks.

#### 2.6.2 How much the threshold matters

The function threshold_sensitivity binarizes the data at a list of quantiles, runs an estimator on each binary matrix and reports the number of blocks, their coverage and, if a ground truth is given, the recovery of the planted blocks.



Example 2.9: The threshold decides what can be found

Task. Three blocks of 8–20 rows and 4–10 columns with the mean 2 are planted in a simulated 80×40 matrix of standard normal noise, with noise of standard deviation 0.6 inside the blocks. How do the blocks found by Bimax depend on the binarization?

```
X, truth = bk.datasets.make_planted_blocks(
    (80, 40),
    n_blocks=3,
    kind="constant",
    signal=2.0,
    noise=0.6,
    overlap=False,
    random_state=2,
)

```

Example 02_binarization/plot_01_thresholds:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_01_thresholds.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_01_thresholds.ipynb)

```
B_median = bk.Threshold(method="median", axis=0).fit_transform(X)
B_q80 = bk.Threshold(method="quantile", q=0.8, axis=0).fit_transform(X)
T = bk.TriState(low_q=0.2, high_q=0.8, axis=0).fit_transform(X)
B_up, B_down = bk.TriState.split(T)
for name, B in [
    ("median", B_median),
    ("q = 0.8", B_q80),
    ("up of three", B_up),
    ("down of three", B_down),
]:
    print(f"{name:15s} density {B.mean():.2f}")

```

Example 02_binarization/plot_01_thresholds:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_01_thresholds.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_01_thresholds.ipynb)

Computation. The column median produces a matrix with density 0.5 in which the blocks are barely visible; the 0.8-quantile produces density 0.2, and the blocks stand out (fig. [2.9]). The upper and lower states of the three-state coding with the quantiles 0.2 and 0.8 each have density 0.2; the blocks are all in the upper state. Bimax then enumerates all maximal blocks of at least five rows and four columns at five quantiles, with a cap of 300 blocks, and Otsu’s method is tried as a threshold that needs no quantile.

```
sens = bk.threshold_sensitivity(
    X,
    bk.Bimax(5, 4, max_biclusters=300),
    (0.5, 0.6, 0.7, 0.8, 0.9),
    reference=truth,
)
print(sens.round(2))

```

Example 02_binarization/plot_01_thresholds:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_01_thresholds.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_01_thresholds.ipynb)

```
otsu = bk.Threshold(method="otsu", axis=0).fit(X)
B_otsu = otsu.transform(X)
found = bk.Bimax(5, 4, max_biclusters=300).fit(B_otsu).blocks_
print(
    f"Otsu: density {B_otsu.mean():.2f}, {len(found)} blocks, "
    f"recovery {bk.metrics.recovery(found, truth):.2f}"
)

```

Example 02_binarization/plot_01_thresholds:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_01_thresholds.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_01_thresholds.ipynb)

![Figure 2.9](https://complexsystemsintelligence.github.io/biclustkit/book/figures/02_binarization/plot_01_thresholds_1.png)

Figure 2.9. A numeric matrix with three planted blocks, its binarizations at the column median and at the column 0.8-quantile, and the effect of the quantile on the blocks found by Bimax: the coverage of the blocks, their agreement with the planted blocks (recovery) and the density of the binary matrix.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_01_thresholds.ipynb)[Example `plot_01_thresholds.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_01_thresholds.html)

Results. The numbers tell a clear story. At the median and at the 0.6-quantile the background is so dense that random rectangles of five rows and four columns abound, and the cap of 300 blocks is reached; the planted blocks are among them but drowned. At the 0.7-quantile the number of blocks falls to 171 and the recovery peaks at 0.70. At the 0.8-quantile only eight blocks remain and the recovery drops to 0.37, because the threshold now cuts into the blocks themselves: a block occupies 10–25% of a column, so the top fifth of a column cannot contain all of its rows. At the 0.9-quantile nothing of five by four survives. The useful window is narrow, and where it lies depends on the size of the blocks, which is unknown. Otsu’s method does not find it either: in every column the high values are a minority of a tenth to a quarter in a sea of noise, the between-class criterion prefers a split near the middle of the noise, and the binary matrix has density 0.49, with a recovery of 0.08.

Lesson. Binary blocks exist only within a window of thresholds, and the window depends on the unknown size of the blocks. A data-driven cut helps only when the data really have two groups of comparable size.

Choosing a threshold

Start from the meaning of the data: a quantile that matches the expected share of ones in a block column, or a value with a physical meaning (a log ratio of 1, an alarm being active). Then check with threshold_sensitivity that the result does not change abruptly around the chosen value. If it does, use the threshold stack of the next section.

#### 2.6.3 Blocks that do not depend on the threshold

Instead of choosing one threshold, ThresholdStack binarizes the data at several and stacks the binary matrices along a new last dimension. The result is a binary n×m×L array whose third dimension is the threshold level. A three-way block of this array selects rows, columns and threshold levels such that all its cells are one: the rows are above the threshold on the columns at every selected level. A block that spans several levels does not depend on the exact threshold; a block that exists at a single level is an artefact of that level. The idea turns the choice of a parameter into a dimension of the data, and it lets the exact N-way enumeration of chapter [6](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-710006) do the robustness analysis.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web11x.svg)

Because the levels are nested — a cell that is one at a high threshold is one at every lower one — a block present at levels k1<k2 is present at all levels between them, and the enumeration of closed 3-sets with at least ℓ levels returns exactly the blocks that are one at ℓ consecutive levels or more.



Example 2.10: The threshold stack

Task. A simulated 60×30 matrix has blocks with noise of standard deviation 0.4 around the mean 2.5. Find the blocks that are present at three or more of the column quantiles 0.6, 0.7, 0.8 and 0.9.

```
S = bk.ThresholdStack(quantiles=(0.6, 0.7, 0.8, 0.9)).fit_transform(X)
print("stacked shape:", S.shape)
robust = bk.ClosedNSets(min_sizes=(5, 4, 3)).fit(S).blocks_
print(len(robust), "blocks span at least 3 threshold levels")
proj = bk.select.remove_contained(
    bk.BlockSet([bk.Block(b.masks[:2]) for b in robust], X.shape)
)
print(
    len(proj),
    "maximal ones; recovery:",
    round(bk.metrics.recovery(proj, truth), 2),
)

```

Example 02_binarization/plot_02_robust_blocks:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_02_robust_blocks.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_02_robust_blocks.ipynb)

Results. The four levels of the stack are shown in fig. [2.10]. Forty closed 3-sets of at least five rows, four columns and three levels are found. Their projections recover the planted blocks only with 0.44, because they are fragments: a block cell that falls below the threshold at one level breaks the all-ones condition, and each fragment avoids a different set of such cells. Merging fragments that overlap restores the blocks:

```
merged = bk.select.merge_similar(proj, threshold=0.3)
print(
    len(merged),
    "merged blocks; recovery:",
    round(bk.metrics.recovery(merged, truth), 2),
    "relevance:",
    round(bk.metrics.relevance(merged, truth), 2),
)

```

Example 02_binarization/plot_02_robust_blocks:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_02_robust_blocks.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_02_robust_blocks.ipynb)

Five merged blocks remain, with recovery 0.82 and relevance 0.72 (fig. [2.11]). Two of the five are pieces of planted blocks that the merge kept separate; the relevance measures exactly this. The selection and merging of blocks is a topic in its own right, taken up in chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005).

![Figure 2.10](https://complexsystemsintelligence.github.io/biclustkit/book/figures/02_binarization/plot_02_robust_blocks_1.png)

Figure 2.10. The four levels of the threshold stack: the same matrix binarized at the column 0.6-, 0.7-, 0.8- and 0.9-quantiles.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/02_binarization/plot_02_robust_blocks.ipynb)[Example `plot_02_robust_blocks.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/02_binarization/plot_02_robust_blocks.html)

![Figure 2.11](https://complexsystemsintelligence.github.io/biclustkit/book/figures/02_binarization/plot_02_robust_blocks_2.png)

Figure 2.11. The merged blocks that are present at three or more threshold levels, drawn on the numeric data: the planted blocks come out whole or in two pieces.

Lesson. Turning a parameter into a dimension of the data replaces a guess by a question the data can answer: which blocks survive every reasonable threshold. The price is fragmentation, which the merge repairs.

A threshold stack is one way to keep the uncertainty of a binarization; there are others. A threshold makes a sharp decision where the data are uncertain: a value just below it counts as zero, a value just above as one. Two alternatives keep the uncertainty. The threshold stack keeps it as a dimension, as above. Fuzzy methods keep it as a membership: the fuzzy MDMBC of section [5.5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-670005.5) works on intensities in [0,1] and gives every row and column of a block a graded membership, and the fuzzy co-clustering methods of the same chapter work on counts directly. For count data, the latent block model with a Poisson distribution (chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003)) avoids binarization altogether.

### 2.7 A classic: Davis’ Southern Women

The chapter closes with real data. The Southern Women data of Davis, Gardner and Gardner [[34](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@davis:1941)] record which of 18 women attended which of 14 social events in a town of the American South in the 1930s. The data are a classic of social network analysis, where they are used to test methods that find groups in two-mode networks, and they are also a data set of the cocross toolbox. Cocross uses them to show how an order of the two layers reveals the groups [[35](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@abonyi:cocross:2026)]; here they show what closed blocks add.



Example 2.11: Groups of the Southern Women

Task. Which groups of women attended which events together?

Computation. With at least four women and three events there are ten closed biclusters. A minimum-description-length tiling (chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005)) keeps six of them that together describe the matrix most economically:

```
df = bk.datasets.load_southern_women()
closed = bk.ClosedBiclusters(min_rows=4, min_cols=3).fit(df).blocks_
tiles = bk.select.mdl_tiling(closed, df.values)
print(
    len(closed), "closed biclusters,", len(tiles), "in the MDL tiling"
)
for b in tiles:
    print(b.describe([list(df.index), list(df.columns)]), "\n")

```

Example 04_binary/plot_02_southern_women:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/04_binary/plot_02_southern_women.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/04_binary/plot_02_southern_women.ipynb)

Results. The tiles show the two groups that the ethnographers described: Evelyn Jefferson, Laura Mandeville, Theresa Anderson, Brenda Rogers and Frances Anderson at the events E3, E5, E6 and E8, and Verne Sanderson, Myra Liddel, Katherina Rogers and Sylvia Avondale at E8, E9 and E12 (fig. [2.12]). The other tiles show the women who bridge the groups. Theresa Anderson, for instance, is in four of the six tiles, and event E8 is shared by both groups.

![Figure 2.12](https://complexsystemsintelligence.github.io/biclustkit/book/figures/04_binary/plot_02_southern_women_1.png)

Figure 2.12. The minimum-description-length tiling of the Southern Women data: women in rows, events in columns, both reordered. The two groups of the ethnographers appear as the large tiles; the smaller tiles show the women and the events that bridge them.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/04_binary/plot_02_southern_women.ipynb)[Example `plot_02_southern_women.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/04_binary/plot_02_southern_women.html)

Lesson. A partition of the women into two clusters, which is what a clustering method would return, cannot show the bridging members; overlapping closed blocks can, and a tiling keeps the readable few.

In a nutshell: Binary blocks

- The derivation operators R↑ and C↓ take rows to their shared columns and back; a pair is closed when each set is the image of the other, and the closed pairs are exactly the maximal all-ones blocks.
- The same closed pairs are inclusion-maximal biclusters, closed itemsets with their support sets, formal concepts and the building blocks of optimal Boolean factorizations, and bicliques of the bipartite graph; they form the concept lattice.
- Close-by-One lists them without repetition by its canonicity test; Bimax divides, bit-table mining computes supports by matrix products, BiBit closes the AND of pairs of rows. All return the same blocks.
- The number of closed blocks grows quickly with the density and the noise; aggregation (FCPMiner) merges fragments, noise-tolerant search (IBBiG) looks for dense blocks, GreConD chooses a few that cover the ones.
- Numbers become bits by absolute, quantile, z-score or Otsu thresholds, by three-state coding and by ordinal levels; the blocks exist only in a window of thresholds, and the threshold stack keeps those that do not depend on it.

The binary block is complete: every row of the block has every column. Numeric data allow finer patterns, and they also allow a different goal: instead of listing blocks one by one, partition the whole matrix at once. The next chapter takes this second road, co-clustering, which summarises a matrix by a small checkerboard of blocks; chapter [4](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-530004) then returns to local blocks in numeric data.

### Exercises



1.
Verify the Galois property C⊆R↑⇔R⊆C↓ for the toy matrix and R={2,3}, C={0,4}.

2.
Add a ninth row (1,1,1,1,1,0) to the toy matrix. Which concepts change, and how does the lattice of fig. [2.3] change? Rerun the trace of example [2.4] to check.

3.
Show that the number of closed pairs is at most min ⁡(2n,2m), and construct a matrix that reaches the bound. (Hint: the complement of the identity matrix.)

4.
Run BooleanMF(coverage=0.8) on the toy matrix. Which ones remain uncovered, and why are they the last to be covered?

5.
Count the closed biclusters of a 60×30 random matrix with density 0.2 and no planted blocks, with the minimum sizes 3×3 and 4×4. How many of the 962 blocks of example [2.5] would you expect by chance?

6.
Code the matrix of example [2.9] in three states (TriState) and run FCPMiner. Do the patterns combine up and down states?

7.
Run IBBiG with ten random seeds and plot the recovery. How stable is the result?

8.
Repeat the sensitivity analysis with blocks of 20–30 rows. How does the best quantile move, and why? Does Otsu’s method work better now?

9.
Show that the levels of a threshold stack are nested, and explain why a closed 3-set of the stack has a contiguous set of levels.

10.
Use the two halves of a TriState coding as two slices of a binary array. What does a block that spans both slices mean?
