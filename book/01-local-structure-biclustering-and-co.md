# 1 Local structure: biclustering and co-clustering

> Clusters that hold on every variable are the exception in real data; groups that hold on some variables only are the rule.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html

## Chapter 1
Local structure: biclustering and co-clustering

Clusters that hold on every variable are the exception in real data; groups that hold on some variables only are the rule. This chapter shows why a clustering of the rows misses such groups, and then compares the two ways of grouping rows and columns together that the rest of the book develops: co-clustering, which partitions the rows and the columns so that every cell belongs to one block, and biclustering, which looks for a few, possibly overlapping blocks in a background. It then defines what a block looks like — the patterns of values and the measures that reward them — and how blocks can relate to each other, and it closes with a map of the methods and an introduction to the package. The chapter starts from an everyday example, the baskets of the customers of a small shop, and needs no prior knowledge beyond the idea of a data table.

| Data | A matrix of objects and variables, or an array with more dimensions |
|---|---|
| Question | Which objects are alike, and on which variables? |
| Input | A numeric or binary matrixX |
| Result | Blocks: subsets of rows together with subsets of columns |
| In biclustkit | Block, BlockSet, the common estimator interface; LatentBlockModel and Plaid as representatives of the two families |
|  |

### 1.1 Groups that hold on some variables only

Grouping things that are alike is one of the oldest ways of making sense of data. A shop groups its customers to decide what to put on the same shelf, a biologist groups genes to guess their function, an analyst groups universities to find peers. The usual tool is clustering: every object is described by the same list of variables, two objects are alike when their values are close on all of them, and every object is put into one group. This chapter is about the situation in which this picture is wrong, and it starts with an example small enough to check by eye.



Example 1.1: Shopping baskets

Task. Eight customers of a small shop bought some of six products. The data are a table with one row per customer and one column per product, with a one where the customer bought the product. Which customers form groups, and what holds each group together?

```
X, truth = bk.datasets.make_toy()
customers = [
    "Anna",
    "Bence",
    "Csilla",
    "Dani",
    "Eszter",
    "Feri",
    "Gabi",
    "Hanna",
]
products = ["bread", "butter", "milk", "coffee", "sugar", "nappies"]
baskets = pd.DataFrame(X, index=customers, columns=products)
print(baskets)

```

Example 01_foundations/plot_00_shopping:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_00_shopping.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_00_shopping.ipynb)

Computation. A k-means clustering puts every customer into one of three groups on the basis of the whole basket. A biclustering method looks instead for groups of customers together with the products that all of them bought; here the enumeration of closed biclusters of chapter [2](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-160002) is used, which lists every such group of at least two customers and two products that cannot be extended.

```
km = KMeans(3, n_init=10, random_state=0).fit(X)
for g in range(3):
    print("group", g, list(baskets.index[km.labels_ == g]))

```

Example 01_foundations/plot_00_shopping:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_00_shopping.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_00_shopping.ipynb)

```
model = bk.ClosedBiclusters(min_rows=2, min_cols=2).fit(X)
for k, block in enumerate(model.blocks_):
    rows, cols = block.indices()
    print(
        k, list(baskets.index[rows]), "buy", list(baskets.columns[cols])
    )

```

Example 01_foundations/plot_00_shopping:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_00_shopping.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_00_shopping.ipynb)

![Figure 1.1](https://complexsystemsintelligence.github.io/biclustkit/book/figures/01_foundations/plot_00_shopping_1.png)

Figure 1.1. The baskets of eight customers. Left: the groups of k-means, one per customer; Csilla and Dani fall into the breakfast group, and their coffee purchases are lost. Right: two biclusters, the breakfast buyers (bread, butter, milk) and the coffee drinkers (milk, coffee, sugar), which share Csilla, Dani and the milk.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_00_shopping.ipynb)[Example `plot_00_shopping.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_00_shopping.html)

Results. k-means puts Anna, Bence, Csilla and Dani into one group, Eszter and Feri into a second, and Gabi and Hanna, who have nothing in common, into a third. The biclusters tell a richer story. Anna, Bence, Csilla and Dani buy bread, butter and milk; Csilla, Dani, Eszter and Feri buy milk, coffee and sugar. Csilla and Dani belong to both groups, and milk belongs to both product sets. Two further biclusters are smaller: Csilla and Dani alone share five products, and Csilla, Dani and Hanna share bread and sugar.

Lesson. A group of objects is often defined by some of the variables only, and the same object can belong to several such groups. A clustering of the rows cannot express either fact. A bicluster can: it is a group of rows together with a group of columns. The matrix of this example is the running example of the book (fig. [1.5]).

The example shows in miniature what happens in large data. A clustering of the rows of a matrix compares rows over all of their columns. Two rows end up in the same cluster when they are close in the full space of the variables. This works when the variables that make the rows alike are also the majority of the variables. It fails, quietly, when they are not.

Three applications show how common the second case is. In a gene-expression experiment the rows are genes, the columns are samples or time points, and a group of genes that is regulated by the same transcription factor responds together under the conditions in which the factor is active. Under the other conditions the same genes follow other programmes, so their profiles over all conditions need not be similar at all [[1](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@cheng:2000), [2](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@madeira:2004)]. In a university ranking the rows are universities and the columns are indicators in fields and periods; a group of universities may share a strong international collaboration profile in the life sciences without sharing anything in mathematics. In the event log of a chemical plant the rows are upsets of the process and the columns are alarms and operator actions; a few alarms and the response of the operators to them recur together in some upsets, among dozens of unrelated events. In all three cases the object of interest is a group of rows together with a group of columns.

The idea is old. Hartigan proposed the direct clustering of a data matrix in 1972: a search for submatrices whose values are nearly constant [[3](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@hartigan:1972)]. Cheng and Church coined the word biclustering in 2000, when they applied a similar search to gene expression [[1](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@cheng:2000)], and the term stuck in bioinformatics [[2](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@madeira:2004), [4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006), [5](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@pontes:2015)]. The same goal was pursued under other names: two-mode clustering in psychometrics [[6](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@vanmechelen:2004)], co-clustering in text mining [[7](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@dhillon:2001), [8](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@dhillon:2003), [9](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@govaert:2013)], frequent closed itemsets in data mining [[10](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@agrawal:1993), [11](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@pasquier:1999)], formal concepts in lattice theory [[12](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@ganter:1999)], and Boolean matrix factorization in the study of binary data [[13](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@miettinen:2008)]. Each community developed its own algorithms and its own measures of success. One of the purposes of this book is to show that they solve closely related problems.

#### 1.1.1 Why a clustering of the rows misses them

The shopping example is small enough to read; the same effect in a matrix of realistic size needs a computation.



Example 1.2: Global clusters miss local blocks

Task. A matrix of 120 rows and 200 columns is filled with standard normal noise, and three blocks are planted in it: in each block a group of 23–30 rows has the mean 1.5 on a group of 8–11 columns. Outside its block a row is pure noise. The data are simulated, so the planted blocks are known. Can a clustering of the rows find the three groups of rows?

```
X, truth = bk.datasets.make_planted_blocks(
    (120, 200),
    n_blocks=3,
    kind="constant",
    signal=1.5,
    noise=1.0,
    block_size=[(20, 30), (8, 12)],
    overlap=False,
    shuffle=True,
    random_state=3,
)
print(X.shape, [b.shape for b in truth])

```

Example 01_foundations/plot_01_local_structure:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_01_local_structure.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_01_local_structure.ipynb)

Computation. The rows of a block differ from the other rows on about one twentieth of the columns. In the Euclidean distance between two rows of the same block, the 10 shared columns contribute a signal, while the 190 other columns contribute only noise, which is larger. A k-means clustering of the rows into four groups (three blocks and the rest) is compared with the planted row groups by the adjusted Rand index, which is 1 for identical partitions and about 0 for unrelated ones.

```
row_label = np.full(X.shape[0], -1)
for k, b in enumerate(truth):
    row_label[b.masks[0]] = k
km = KMeans(4, n_init=10, random_state=0).fit(X)
print(
    "ARI of k-means rows vs planted rows:",
    round(adjusted_rand_score(row_label, km.labels_), 2),
)

```

Example 01_foundations/plot_01_local_structure:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_01_local_structure.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_01_local_structure.ipynb)

A biclustering method searches for rows and columns at the same time. The plaid model of chapter [4](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-530004) is run with three layers, and its blocks are compared with the planted ones by the recovery, which is defined in chapter [8](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-930008) and is 1 when every planted block is found exactly:

```
plaid = bk.Plaid(n_blocks=3, random_state=0).fit(X)
print(bk.metrics.external_report(plaid.blocks_, truth))

```

Example 01_foundations/plot_01_local_structure:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_01_local_structure.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_01_local_structure.ipynb)

![Figure 1.2](https://complexsystemsintelligence.github.io/biclustkit/book/figures/01_foundations/plot_01_local_structure_1.png)

Figure 1.2. The same matrix with three planted blocks: as recorded (left), with the rows ordered by a k-means clustering (middle), and with the rows and columns ordered by the blocks of the plaid model (right). Only the joint order of rows and columns makes the blocks visible.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_01_local_structure.ipynb)[Example `plot_01_local_structure.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_01_local_structure.html)

Results. The adjusted Rand index of k-means is 0.54: about half of the row structure is found, the rest is mixed. The plaid model finds the three blocks with a recovery of 0.89, and 97% of the cells it puts into blocks are block cells. In the data as recorded nothing is visible (fig. [1.2]). Ordering the rows by the k-means clusters does not help, because the columns are still in their original order and the clusters are mixed. Ordering the rows and the columns by the blocks found by Plaid brings the three blocks to the top left corner, where they are obvious.

Lesson. k-means is not a poor method: it answers a different question: which rows are alike on all columns. When the answer to that question is “none of them, really”, the right question is which rows are alike on which columns. A second lesson follows from the experiment: the difficulty grows with the number of irrelevant columns. In data with thousands of variables, which is typical of genomics, text and event logs, almost every group is local.

### 1.2 Three ways to group a matrix

A matrix can be grouped in three ways, and the difference between them is the single most important distinction of the field (fig. [1.3]).

![Figure 1.3](https://complexsystemsintelligence.github.io/biclustkit/book/main_web1x.svg)

Figure 1.3. Three ways to group a matrix, with rows and columns ordered so that the groups are contiguous. Clustering groups the rows on all columns; co-clustering partitions rows and columns, so the blocks tile the matrix; biclustering finds a few blocks that may share rows, columns and cells, and leaves the other cells to the background.

Clustering groups the rows (or the columns) only. Every group is described by all columns, and this is the assumption that fails for local structure.

Co-clustering groups the rows and the columns at the same time. Every row gets one row label zi∈{1,…,K}, every column one column label wj∈{1,…,L}, and the blocks are the pairs of a row group and a column group.

Definition 1.1 (Co-clustering). A co-clustering of X is a pair of partitions, one of the rows into K groups and one of the columns into L groups. Its blocks are the K⋅L pairs ({i:zi=k},{j:wj=l}).

The blocks tile the matrix: every cell belongs to exactly one block, and no two blocks share a row unless they share the whole row group. Co-clustering is a simultaneous partition, a summary of the whole matrix by a small matrix of K×L block parameters. Its natural questions are: into how many groups do the rows and the columns fall, and what is the level of each pair of groups? The text-mining and statistics communities developed it [[3](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@hartigan:1972), [7](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@dhillon:2001), [8](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@dhillon:2003), [9](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@govaert:2013), [14](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@govaert:2003)], and chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003) covers it.

Definition 1.2 (Biclustering). Biclustering, in the narrow sense in which the word is used in this book, is the search for a set of blocks {(Rk,Ck)} whose cells follow a pattern, with no condition on the cells outside them.

Biclustering looks for a few blocks (Rk,Ck) of rows and columns whose cells follow a pattern, and makes no statement about the rest of the matrix. A row may be in several blocks, in one, or in none; blocks may share rows, columns and even cells; and most cells are typically left to the background. Its natural questions are: which local patterns does the matrix contain, and which rows and columns carry each of them? It grew out of gene expression [[1](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@cheng:2000), [2](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@madeira:2004), [4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006)] and, under other names, out of pattern mining and formal concept analysis (section [2.2](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-190002.2)).

Table [1.1] sets the two side by side. In the literature, the two words are often used interchangeably; the distinction matters more than the words, and the book keeps it.

Table 1.1. Co-clustering and biclustering compared.

|  | Co-clustering | Biclustering |
|---|---|---|
| result | a partition of the rows and a partition of the columns | a list of blocks(Rk,Ck) |
| coverage | every cell in exactly one block | most cells in no block |
| overlap | none | allowed: rows, columns and cells may be shared |
| background | is itself a set of blocks | left unmodelled, or one layer |
| number of blocks | K×L(orKon the diagonal), chosen by a criterion | found by the search, often unknown in advance |
| typical model | checkerboard of block levels, block diagonal | block of a pattern (constant, additive, order, ones) |
| question | how do rows and columns fall into groups? | which local patterns exist, and who carries them? |
| in this book | chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003); LatentBlockModel, spectral and modularity methods | section [2.3](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-220002.3)and chapters [4](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-530004)and [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005); Plaid, ISA, closed biclusters |
|  |

The difference is not academic: a method answers the question of its own structure, whatever the data. The next example makes this concrete.



Example 1.3: Biclustering and co-clustering on two structures

Task. Two simulated matrices of 100×60 cells are grouped by a co-clustering and a biclustering method. The first has three local, slightly overlapping blocks of mean 2.5 in a noisy background; the second is a checkerboard of 3×3 groups, each pair with its own level. Which method recovers which structure?

```
local, truth_local = bk.datasets.make_planted_blocks(
    (100, 60),
    n_blocks=3,
    kind="constant",
    signal=2.5,
    noise=0.6,
    overlap=True,
    random_state=4,
)
rng = np.random.default_rng(2)
zr, zc = rng.integers(0, 3, 100), rng.integers(0, 3, 60)
levels = np.array([[2, -1, 0], [-1, 1.5, -2], [0.5, -1.5, 2.5]])
board = levels[zr][:, zc] + rng.normal(0, 1, (100, 60))
truth_board = bk.BlockSet(
    [bk.Block((zr == k, zc == l)) for k in range(3) for l in range(3)],
    board.shape,
)

```

Example 01_foundations/plot_04_biclustering_vs_coclustering:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_04_biclustering_vs_coclustering.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_04_biclustering_vs_coclustering.ipynb)

Computation. The co-clustering method is the latent block model of chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003), with the numbers of row and column groups chosen by the ICL criterion; the biclustering method is the plaid model of chapter [4](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-530004) with three layers. Both results are compared with the planted blocks by the measures of chapter [8](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-930008): recovery (is every planted block found?), relevance (is every found block planted?), and the precision and recall of the cells covered by blocks.

```
methods = {
    "LatentBlockModel": lambda: bk.LatentBlockModel(
        range(2, 6),
        range(2, 6),
        family="gaussian",
        n_init=3,
        random_state=0,
    ),
    "Plaid": lambda: bk.Plaid(n_blocks=3, random_state=0),
}
rows, fitted = , {}
for data, X, truth in [
    ("local blocks", local, truth_local),
    ("checkerboard", board, truth_board),
]:
    for name, make in methods.items():
        model = make().fit(X)
        fitted[data, name] = model
        rep = bk.metrics.external_report(model.blocks_, truth)
        rows.append(
            {
                "data": data,
                "method": name,
                "blocks": rep["n_found"],
                "recovery": rep["recovery"],
                "relevance": rep["relevance"],
                "cell precision": rep["cell_precision"],
                "cell recall": rep["cell_recall"],
            }
        )
print(pd.DataFrame(rows).round(2).to_string(index=False))

```

Example 01_foundations/plot_04_biclustering_vs_coclustering:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_04_biclustering_vs_coclustering.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_04_biclustering_vs_coclustering.ipynb)

![Figure 1.4](https://complexsystemsintelligence.github.io/biclustkit/book/figures/01_foundations/plot_04_biclustering_vs_coclustering_1.png)

Figure 1.4. Top: three local blocks in a noisy background. Bottom: a checkerboard. Left: the data as recorded. Middle: co-clustering (latent block model), rows and columns ordered by the groups, the partition drawn in black. Right: biclustering (plaid model), the three layers coloured. Each method succeeds on the structure it assumes and fails on the other.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_04_biclustering_vs_coclustering.ipynb)[Example `plot_04_biclustering_vs_coclustering.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_04_biclustering_vs_coclustering.html)

Results. On the local blocks the plaid model finds the three blocks (recovery and relevance 0.98). The latent block model also “finds” them, in the sense that every planted block is covered by some of its cells (recovery 0.75, cell recall 1.00), but it must tile the whole matrix: it returns 16 blocks, 13 of which are background, so its relevance is 0.16 and only 8% of the cells it puts in blocks are block cells. On the checkerboard the roles reverse. The latent block model recovers the nine pairs of groups exactly; the plaid model returns three layers, which cover the three most extreme pairs but cannot represent a matrix in which every cell belongs to a block of its own level (recovery 0.31, cell recall 0.51).

Lesson. Choose the family by the question, not by the data alone: co-clustering summarises the whole matrix, biclustering finds what is special in parts of it. A high recall alone proves nothing, because a method that tiles the matrix covers every block by construction.

Three bridges connect the two families. A co-clustering whose blocks are scored, with the background blocks dropped, yields candidate biclusters; the sparse biclustering of Tan and Witten does exactly that by shrinking uninformative block means to zero (chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003)). An order of the rows and columns, as produced by the seriation methods of the cocross toolbox, shows both kinds of structure, and cutting the order into contiguous cells gives a co-clustering (chapters [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003) and [9](https://complexsystemsintelligence.github.io/biclustkit/book/09-seeing-blocks.html#x12-1160009)). And fuzzy co-clustering relaxes the partition into graded memberships, so that an object can belong to two groups (section [5.5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-670005.5)). In practice, the choice follows the question: summarise the whole matrix, or find what is special in parts of it.

### 1.3 What a block is

The examples so far used the word block informally. This section makes it precise in three steps: what a block is as a selection of rows and columns, and how the idea extends to arrays and linked tables; what the values inside a block look like, and which measures reward each pattern; and how the blocks of one data set can relate to each other.

#### 1.3.1 Blocks of a matrix, an array and linked tables

Let X∈ℝn×m be a data matrix with rows I1={0,…,n−1} and columns I2={0,…,m−1}.

Definition 1.3 (Bicluster, block). A bicluster or block of X is a pair B=(R,C) of a row set R⊆I1 and a column set C⊆I2. Its cells form the submatrix XRC, and its size is |B|=|R|⋅|C|.

The rows of a block need not be adjacent in the matrix, and neither need its columns: in the shopping example the coffee drinkers happen to be rows 2–5, but they would form the same block if the customers were listed in any other order. A block is a selection, not a rectangle on the screen; it becomes a rectangle only when the rows and columns are reordered, which is why reordering plays such a role in the pictures of the book. What makes a pair a good block is the subject of section [1.3.2]; for now it suffices that its cells follow a pattern that the rest of the matrix does not.

The definition extends to arrays with more dimensions. An N-way array X∈ℝn1×⋯×nN has one index set Id per dimension, and an N-way block is a tuple B=(M1,…,MN) with Md⊆Id. The Leiden Ranking of section [11.2](https://complexsystemsintelligence.github.io/biclustkit/book/11-plants-and-universities.html#x14-13800011.2) is a four-way array of universities, indicators, fields and periods, and a block selects a group of universities together with the indicators, fields and periods on which they stand out. For three dimensions the literature speaks of triclusters [[15](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@zhao:2005), [16](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@henriques:2018)].

A third generalisation concerns data held in several tables. The alarms of a plant are linked to plant units in one table and to operator actions in another; the two tables share the alarms. A linked block selects members of every entity set, alarms, units and actions, such that every table is dense on the selected members (chapter [7](https://complexsystemsintelligence.github.io/biclustkit/book/07-multi-block-data-and-linked.html#x10-880007)). Finally, a block may be fuzzy: instead of a set of rows it has a membership ui∈[0,1] for every row, and similarly for every other dimension (section [5.5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-670005.5)).

Figure [1.5] shows the small binary matrix that serves as the running example of the book. Its eight rows and six columns contain two overlapping blocks of ones, A=({0,1,2,3},{0,1,2}) and B=({2,3,4,5},{2,3,4}), which share the two cells of rows 2–3 in column 2, and a few isolated ones. Indices start at zero, as in Python, so that the text and the code use the same numbers.

![Figure 1.5](https://complexsystemsintelligence.github.io/biclustkit/book/main_web2x.svg)

Figure 1.5. The toy matrix of the book (bk.datasets.make_toy()): blockAin blue, blockBin vermilion, their shared cells in green, other ones in grey.

In the package a block is a Block: a tuple of Boolean masks, one per dimension, with optional memberships, a score and a dictionary of further information. A BlockSet holds the blocks found in one data set together with the shape of the data. The two classes are the common currency of all methods: every estimator returns a BlockSet, every measure takes one, every plot draws one.

```
import biclustkit as bk
X, truth = bk.datasets.make_toy()
A = truth[0]
A.shape, A.indices()          # (4, 3), (array([0, 1, 2, 3]), array([0, 1, 2]))
A.submatrix(X)                # the 4 x 3 submatrix of ones
truth.coverage()              # share of the cells covered by the blocks
```

#### 1.3.2 What a block looks like

Madeira and Oliveira classified biclusters by the pattern of the values in their cells [[2](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@madeira:2004)]; the classification has become the standard vocabulary of the field [[5](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@pontes:2015), [17](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@padilha:2017)]. Let xij be a cell of a block (R,C), μ a typical value of the block, αi an effect of row i, βj an effect of column j and 𝜀ij noise. The patterns, from the most restrictive to the least, are the following.

Constant block.

xij=μ+𝜀ij: all cells have the same value. In binary data this is the block of ones, the most important special case of the book.

Constant rows or columns.

xij=μ+αi+𝜀ij or xij=μ+βj+𝜀ij: every row (column) has its own level.

Additive block.

xij=μ+αi+βj+𝜀ij: the rows are shifted copies of each other. A group of genes whose expression rises and falls together under the same conditions, each at its own level, follows this pattern.

Multiplicative block.

xij=μαiβj(1+𝜀ij): the rows are scaled copies of each other. On the logarithmic scale it becomes additive.

Order-preserving block.

There is an order of the columns of C that every row of R follows: xiπ(1)<xiπ(2)<… for a permutation π [[18](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@bendor:2003)]. Only the trend matters, not the values; additive and multiplicative blocks with positive effects are special cases.

Count block.

xij∼Poisson(λB) with a rate that differs from the background: the typical pattern of co-occurrence data, documents and words, papers and keywords, upsets and alarms.

Figure [1.6] shows small examples of the first five patterns. The generator of the package plants all six kinds in simulated data, and it is used for the experiments throughout the book; example [1.4] in the next subsection uses it to show how the measures of a block react to its pattern.

![Figure 1.6](https://complexsystemsintelligence.github.io/biclustkit/book/main_web3x.svg)

Figure 1.6. Patterns of values in a block of three rows and four columns (darker: larger). In the additive block each row is a shifted copy of the first, in the multiplicative block a scaled copy; in the order-preserving block the rows only share the ranking of the columns.

#### 1.3.3 Measures that reward a pattern

Every pattern comes with a measure that is zero, or maximal, for a perfect block of that kind. These internal measures judge a block from the data alone, without a ground truth; chapter [8](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-930008) adds the external measures that compare found blocks with known ones.

The variance of the cells is zero for a constant block. The mean squared residue of Cheng and Church [[1](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@cheng:2000)] removes the row and column means:

| H(R,C)=1\|R\|\|C\|∑i∈R∑j∈C(xij−xiC−xRj+xRC)2, | (1.1) |
|---|---|

where xiC is the mean of row i over the columns of the block, xRj the mean of column j over its rows, and xRC the mean of the block. The term in brackets is the residual of the additive model fitted by the marginal means; it is zero for every cell of an additive block, so H=0 there. The package generalises the residue to N dimensions by subtracting the mean along every dimension and adding back N−1 times the grand mean, which is the residue used by the triclustering method δ-Trimax [[19](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@bhar:2012)]. The scaling residue is the same quantity computed on the logarithm of the cells, so it vanishes for a multiplicative block. The order score is the share of pairs of columns on which a row agrees with the consensus order of the block; it is one for an order-preserving block. For binary data, the purity is the share of ones in the block.



Example 1.4: Patterns and their measures

Task. Six blocks of 10×8 cells, one of each pattern, are planted without noise in the top left corner of simulated matrices. Which internal measure is zero (or one) for which pattern?

```
rows = 
fig, axes = plt.subplots(1, 6, figsize=(13, 2.6))
for ax, kind in zip(axes, kinds):
    X, truth = bk.datasets.make_planted_blocks(
        (20, 16),
        n_blocks=1,
        kind=kind,
        noise=0.0,
        block_size=[(10, 10), (8, 8)],
        random_state=1,
    )
    b = truth[0]
    rows.append(
        {
            "kind": kind,
            "variance": bk.metrics.variance(b, X),
            "MSR": bk.metrics.msr(b, X),
            "scaling MSR": bk.metrics.scaling_msr(b, X),
            "order": bk.metrics.order_score(b, X),
        }
    )
    ro, co = bk.viz.block_order(X, truth)
    ax.imshow(X[np.ix_(ro, co)], aspect="auto", cmap="viridis")
    ax.set_title(kind)
    ax.set_xticks()
    ax.set_yticks()
print(pd.DataFrame(rows).set_index("kind").round(3))

```

Example 01_foundations/plot_02_bicluster_types:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_02_bicluster_types.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_02_bicluster_types.ipynb)

![Figure 1.7](https://complexsystemsintelligence.github.io/biclustkit/book/figures/01_foundations/plot_02_bicluster_types_1.png)

Figure 1.7. Six kinds of blocks planted by make_planted_blocks, without noise, with the block in the top left corner. Only the count block is visibly noisy, because its cells are Poisson draws.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/01_foundations/plot_02_bicluster_types.ipynb)[Example `plot_02_bicluster_types.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/01_foundations/plot_02_bicluster_types.html)

Computation. For every block the four measures above are computed from its cells.

Results. The printed table reads diagonally. The variance is zero for the binary and the constant block only; the residue is also zero for the additive block and small for the multiplicative one (0.022); the scaling residue is zero for both; the order score is one for all but the count block (0.65).

Lesson. The measures are nested in the same way as the patterns: a measure that rewards a general pattern also rewards the special ones.

The nesting has two consequences in practice. First, a method that minimises the residue does not prefer a constant block over an additive one, and it does not prefer a block with a high level over a flat region of the background either; chapter [4](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-530004) shows the effect. Second, the more general the pattern, the more blocks fit it by chance, so general patterns need larger blocks or stronger evidence.

#### 1.3.4 How blocks relate to each other

Beyond the two extremes of section [1.2], the set of blocks can take five shapes (fig. [1.8]). In a checkerboard the rows are partitioned into groups and the columns into groups, and every pair of a row group and a column group is a block; the latent block model and spectral biclustering assume this structure (chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003)). In a block diagonal structure every row group is paired with one column group, as in document clustering, where a group of documents goes with a group of words. In the exclusive structure blocks do not share rows or columns but need not cover the matrix. In the overlapping structure blocks may share rows, columns or cells, as genes that take part in several programmes do; most biclustering algorithms allow it. Additive layers are overlapping blocks whose contributions add up in the shared cells, the assumption of the plaid model and of factor models.

![Figure 1.8](https://complexsystemsintelligence.github.io/biclustkit/book/main_web4x.svg)

Figure 1.8. Structures of a set of blocks, with rows and columns ordered so that the blocks are contiguous. In real data the order is unknown, and overlapping blocks cannot in general all be made contiguous at the same time.

The structure decides what a method can find. A checkerboard method returns a block for every cell of the matrix, including blocks that are pure background, and it cannot represent a row that belongs to two groups. An overlapping method can represent anything, but it must decide how much overlap to accept, and it often returns many similar blocks that have to be merged or selected (chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005)).

### 1.4 Three decisions and a map of the methods

The search space is enormous: a matrix with n rows and m columns has 2n+m candidate blocks, and many formulations of the problem are NP-hard, for example finding the largest all-ones submatrix of a binary matrix [[2](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@madeira:2004)]. Every method therefore restricts the problem by three decisions. The model of a block fixes what the values inside it look like (section [1.3.2]). The structure of the block set fixes how blocks relate: a partition, an overlapping set, or additive layers (section [1.3.4]). The search strategy fixes how the blocks are found: exact enumeration, possible for binary blocks thanks to closure (section [2.3](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-220002.3)); greedy and iterative searches that grow or shrink one block at a time (chapter [4](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-530004)); fitting of a probabilistic model (chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003)); or a population of candidates that are recombined (section [6.3](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-770006.3)). The three decisions are not independent: exact enumeration needs a model with a closure property, a checkerboard can be fitted by likelihood but not enumerated, and overlapping blocks need either a sum model or a search that tolerates them.

Table [1.2] arranges the estimators of the package by these decisions. It is also a guide to the book: the chapters follow the rows of the table.

Table 1.2. The estimators of biclustkit by data, model of a block, structure of the block set and search strategy.

| Estimators | Model | Structure | Search |
|---|---|---|---|
| SpectralCoclustering, CoclustMod | dense blocks | block diagonal | spectral; modularity |
| SpectralBiclustering, CoclustInfo | constant | checkerboard | spectral; information loss |
| SeriationCoclustering | dense cells | block diagonal | ordering (cocross) and cutting |
| LatentBlockModel, BipartiteSBM, SparseBiclustering | Bernoulli, Poisson, Gaussian | checkerboard | variational EM; penalised k-means |
| ClosedBiclusters, Bimax, BitTable, BiBit | binary, exact | overlapping | exact enumeration |
| FCPMiner, IBBiG | binary, noisy | overlapping | aggregation; genetic search |
| ChengChurch | additive | overlapping | greedy deletion and addition |
| ISA, LAS | constant, high mean | overlapping | iteration; score maximisation |
| Plaid | additive layers | layers | layer-by-layer fitting |
| XMotifs, QUBIC | conserved states | overlapping | randomised seeds; graph growth |
| UniBic | order-preserving | overlapping | longest common subsequences |
| FABIA, SSVD | multiplicative layers | layers | sparse factor models |
| BooleanMF | binary | Boolean layers | greedy covering |
| FCCM, FuzzyCoDoK | co-occurrence | fuzzy partition | alternating optimisation |
| FuzzyMDMBC | binary, graded | overlapping, fuzzy | logistic memberships |
| ClosedNSets | binaryN-way, exact | overlapping | exact enumeration |
| BooleanCP, WalkNMerge | binaryN-way | Boolean layers | alternating; random walks |
| MDMBC | binaryN-way, pure | overlapping | hill climbing; population |
| TensorBlockModel, DeltaTrimax | numericN-way | checkerboard; overlapping | alternating; greedy |
| CLUSTATIS, StatisRowClustering | tables of the same objects | partition of tables | agglomerative |
| LinkedBlocks | linked binary tables | overlapping | hill climbing |
|  |

Two further distinctions cut across the table. Some methods enumerate and return every block that satisfies a definition, others search and return a fixed number of good ones. The first group answers a well-defined question but may return thousands of blocks; the second returns a readable result that depends on random starts and tuning. And some methods need the number of blocks or groups in advance, while others find it themselves or choose it by a criterion such as ICL or BIC. The examples of the following chapters show how much these properties matter.

### 1.5 The package and its companions

biclustkit follows the conventions of scikit-learn [[20](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@pedregosa:2011)]. An estimator is configured in its constructor, learns from the data in fit, and exposes the result in attributes that end with an underscore. Every estimator has blocks_, a BlockSet; the two-way estimators also have the attributes rows_, columns_ and biclusters_ of the scikit-learn bicluster interface, so that they can be used wherever a scikit-learn biclustering can. They validate their input as scikit-learn does, can be cloned, pickled and put into pipelines, and pass the estimator checks of scikit-learn, which the test suite runs for every two-way estimator.

Estimator(...).fit(X).blocks_

fit(X): learns the blocks of the array X (a NumPy array or a pandas DataFrame; two-way estimators require a matrix). blocks_: a BlockSet, usually sorted by the score of the method. rows_, columns_: Boolean indicator matrices with one row per block (two-way estimators). get_indices(k): row and column indices of block k. describe(labels): the blocks with the labels of their members.

Around the estimators the package provides what is needed to use them: binarizers (section [2.6](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-260002.6)), selection of a few blocks from many (chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005)), external and internal measures, significance tests and stability (chapter [8](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-930008)), benchmarks and the ranking of methods (chapter [8](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-930008)), and pictures (chapter [9](https://complexsystemsintelligence.github.io/biclustkit/book/09-seeing-blocks.html#x12-1160009)). Where a toolbox of the group does a job better, the package uses it. The closest companion is cocross, which orders the rows and columns of one table or of many linked tables so that their blocks show with few crossing links: the module bk.ordering uses its seriation methods to draw blocks, converts the LinkedTables of the package to and from the cocross Schema (the two are the same idea of entity sets and relations), exposes its cell measures and its permutation test of block structure, and SeriationCoclustering turns its ordering and cutting into a co-clustering estimator. hatvis draws blocks as hypergraphs, srdkit ranks methods by the sum of ranking differences, fuzzyclust supplies fuzzy clustering, and alarmkit the industrial alarm log.

In a nutshell: Local structure

- A clustering of the rows misses groups that hold on a small share of the columns, because the irrelevant columns dominate the distances.
- Co-clustering partitions the rows and the columns, so the blocks tile the matrix; biclustering finds a few blocks that may overlap and leaves the rest as background. Each answers the question of its own structure, and each fails on data of the other kind.
- A block is defined by the pattern of its values; the patterns are nested (constant ⊂ additive ⊂ order-preserving), and the internal measures reward them in the same nested way.
- Every method makes three decisions — model, structure, search — and table [1.2] places all estimators of the package.
- In biclustkit every estimator returns a BlockSet, which all measures, tests and plots accept; bk.ordering connects it to cocross.

This chapter has defined blocks in general. The next chapter takes the simplest and most important kind, the block of ones in a binary matrix, which the shopping example already showed. On binary data the search for blocks can be exact, and four research traditions — biclustering, pattern mining, formal concept analysis and Boolean factorization — turn out to describe the same objects; the chapter also shows how numeric data are turned into binary data without losing the blocks.

### Exercises



1.
Repeat the experiment of section [1.1.1] with 60, 100, 200 and 500 columns. At which number of columns does the adjusted Rand index of k-means fall below 0.5, and how does the recovery of Plaid change?

2.
Fit SparseBiclustering to the local-block matrix of section [1.2]. How many of its blocks survive the shrinkage, and how do they compare with the planted blocks?

3.
Show that the residue ([1.1]) is zero for every cell of an additive block. Is it zero for a block with constant rows?

4.
In the toy matrix of fig. [1.5], list all pairs of row and column sets of at least two rows and two columns whose cells are all ones. Which of them can be extended by a row or a column? (Section [2.2](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-190002.2) gives the answer.)

5.
Place a method you know that is not in table [1.2] (k-means, or non-negative matrix factorization) in the table, and decide whether it is a clustering, a co-clustering or a biclustering method.
