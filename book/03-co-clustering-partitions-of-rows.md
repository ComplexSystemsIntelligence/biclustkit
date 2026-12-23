# 3 Co-clustering: partitions of rows and columns

> Co-clustering cuts the rows and the columns into groups at the same time, so that the blocks tile the matrix.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html

## Chapter 3
Co-clustering: partitions of rows and columns

Co-clustering cuts the rows and the columns into groups at the same time, so that the blocks tile the matrix. This chapter presents the four families of methods that do it: graph partitioning by spectral embedding and by modularity, compression of a joint distribution, ordering and cutting with the cocross toolbox, and a probabilistic model, the latent block model, whose fit by variational EM also chooses the numbers of groups. It closes with sparse biclustering, which keeps only the informative blocks of a checkerboard and so builds a bridge to biclustering, and with the question of when a partition is the right model. Every family is first traced by hand on a small loan table of a library, so that each step of each algorithm can be followed; larger simulated examples then show how the methods behave. The ordering methods are developed in full in the companion book of the cocross toolbox [[35](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@abonyi:cocross:2026)], and the two packages work together: biclustkit calls the orders, cells and tests of cocross and exchanges data with it.

| Data | A matrix of co-occurrences, counts, intensities or measurements: documents and words, samples and genes, users and items |
|---|---|
| Question | How do the rows and the columns fall into groups that go together, and how many groups are there? |
| Input | A matrixX; the numbers of groups, or candidate numbers |
| Result | Row labelszi, column labelswj, block parameters, the chosen numbers of groups |
| In biclustkit | SpectralCoclustering, SpectralBiclustering, CoclustMod, CoclustInfo, SeriationCoclustering, LatentBlockModel, BipartiteSBM, SparseBiclustering |
|  |

### 3.1 Co-clustering as a partition

A co-clustering assigns every row i a label zi∈{1,…,K} and every column j a label wj∈{1,…,L}. The blocks are the sets {(i,j):zi=k,wj=l}. Two shapes are common (fig. [1.8](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-12001r8)). In the block diagonal shape K=L and only the K blocks k=l carry the signal: a group of documents goes with a group of words, a group of users with a group of items. In the checkerboard shape every pair (k,l) is a block with its own level: tumour types differ from each other on every group of genes, each pair with its own mean.

A small table shows what such a partition looks like and how the methods of the chapter arrive at it.



Example 3.1: The loan table of a library

Task. Nine readers borrowed books in six genres; the table counts the loans. Do the readers and the genres fall into groups that go together?

```
loans = pd.DataFrame(
    [
        [0, 5, 1, 0, 4, 0],
        [1, 0, 0, 6, 0, 3],
        [0, 4, 0, 1, 6, 0],
        [5, 0, 4, 0, 0, 1],
        [0, 1, 0, 5, 0, 4],
        [6, 0, 5, 0, 1, 0],
        [0, 6, 0, 0, 5, 1],
        [1, 0, 0, 4, 0, 5],
        [4, 1, 6, 0, 0, 0],
    ],
    index=[f"reader {i}" for i in range(9)],
    columns=[
        "crime",
        "romance",
        "thriller",
        "science",
        "drama",
        "history",
    ],
)
X = loans.to_numpy(float)
print(loans)

```

Example 03_partitional/plot_00_cocluster_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_00_cocluster_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_00_cocluster_steps.ipynb)

Computation. In the order as recorded the table looks like noise. The cocross toolbox reorders the readers and the genres so that the table, drawn as a two-layer graph with a line for every loan, has as few crossing lines as possible (section [3.3] explains how); SeriationCoclustering then cuts the order into cells.

```
before = cocross.crossings(X)
row_order, col_order = bk.ordering.seriate(X, method="barycenter")
after = cocross.crossings(X, row_order, col_order)
print(
    f"crossings: {before:.0f} as recorded, {after:.0f} after ordering"
)
print("rows   ", list(loans.index[row_order]))
print("columns", list(loans.columns[col_order]))

```

Example 03_partitional/plot_00_cocluster_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_00_cocluster_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_00_cocluster_steps.ipynb)

```
m = bk.SeriationCoclustering(
    n_clusters="auto", method="barycenter", random_state=0
).fit(X)
print(
    "cells:",
    len(m.blocks_),
    " grouping efficacy:",
    round(m.efficacy_, 2),
)
for k, b in enumerate(m.blocks_):
    r, c = b.indices()
    print(k, list(loans.index[r]), list(loans.columns[c]))

```

Example 03_partitional/plot_00_cocluster_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_00_cocluster_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_00_cocluster_steps.ipynb)

![Figure 3.1](https://complexsystemsintelligence.github.io/biclustkit/book/figures/03_partitional/plot_00_cocluster_steps_1.png)

Figure 3.1. The loans of nine readers in six genres. Left: as recorded. Middle: in the order of fewest crossings, where three cells appear along the diagonal. Right: the spectral embedding of example [3.2], in which every group of readers (dots) sits next to its group of genres (squares).

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_00_cocluster_steps.ipynb)[Example `plot_00_cocluster_steps.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_00_cocluster_steps.html)

Results. Ordering cuts the weighted number of crossings from 1938 to 392, and the table falls into three diagonal cells: readers 1, 4 and 7 borrow science and history, readers 3, 5 and 8 crime and thriller, readers 0, 2 and 6 romance and drama (fig. [3.1]). The grouping efficacy of the three cells, the share of loans inside them discounted by the empty entries there, is 0.67; the remaining loans are the occasional borrowings outside a reader’s group.

Lesson. A co-clustering is a partition of both sides at once, and it is easy to see once the rows and the columns are in the right order. Every reader and every genre belongs to exactly one group, which is the defining assumption of the chapter.

Co-clustering is older than biclustering. Hartigan’s direct clustering already produced a hierarchy of blocks [[3](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@hartigan:1972)], and Govaert and Nadif developed it into a family of methods with a probabilistic foundation [[9](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@govaert:2013), [14](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@govaert:2003)]. The methods differ in how they read the matrix.

Figure [3.2] summarises the four families by the object they see in the matrix and the criterion they optimise. The graph view reads a non-negative matrix as a weighted bipartite graph and cuts it so that heavy edges stay inside the groups; the information view reads it as a joint distribution of a row variable and a column variable and compresses it with minimal loss; the order view looks for an order of the rows and the columns in which the groups become contiguous diagonal cells; and the model view assumes that the groups are hidden variables that generated the cells.

![Figure 3.2](https://complexsystemsintelligence.github.io/biclustkit/book/main_web12x.svg)

Figure 3.2. Four families of co-clustering methods: what each sees in the matrix (left), what it optimises (middle), and the common result, a label for every row and every column.

### 3.2 Graphs and information

The first two families need nothing but the matrix: they read it as a bipartite graph or as a joint distribution, and partition it by linear algebra or by alternating reassignment.

#### 3.2.1 Spectral co-clustering of a bipartite graph

Dhillon read a non-negative matrix as the weighted adjacency of a bipartite graph between rows and columns [[7](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@dhillon:2001)]. A block diagonal co-clustering is then a partition of the graph into K parts with heavy edges inside the parts and light edges between them, and the normalised cut is the classic measure of such a partition. Minimising it exactly is hard, but its spectral relaxation is easy. With the diagonal matrices of the row sums D1 and the column sums D2, the scaled matrix

| Xn=D1−1∕2XD2−1∕2 | (3.1) |
|---|---|

has the trivial singular vectors D11∕21 and D21∕21 with singular value one. The next ℓ=⌈log ⁡2K⌉ left and right singular vectors, scaled back by D1−1∕2 and D2−1∕2, embed the rows and the columns in the same ℓ-dimensional space, where k-means finds the K groups of rows and columns together.

![Figure 3.3](https://complexsystemsintelligence.github.io/biclustkit/book/main_web13x.svg)

Figure 3.3. Spectral co-clustering step by step: rows and columns are embedded in one space, where a single k-means finds the co-clusters.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web14x.svg)

The trivial singular pair deserves a word. Its vectors are proportional to the square roots of the degrees, so they say only that heavy rows go with heavy columns; the structure starts with the second pair. Why should the second and later vectors separate the groups? For a perfectly block diagonal matrix the scaled matrix Xn is itself block diagonal, and every block contributes a singular value of one; the singular vectors of the K blocks can be combined into indicator vectors of the groups. Noise and links between the groups lift this degeneracy, but as long as they are weak, the leading K singular values stay close to one, a gap opens to the rest, and the corresponding vectors remain nearly constant on the groups.



Example 3.2: The spectral embedding of the loan table

Task. Embed the readers and the genres of example [3.1] in one space with the singular vectors of the degree-normalised table.

Computation. The steps of algorithm [3.1] are written out with NumPy: degrees, scaling, singular value decomposition, and the second and third singular vectors scaled back by the degrees.

```
d1, d2 = X.sum(1), X.sum(0)
Xn = X / np.sqrt(d1)[:, None] / np.sqrt(d2)[None, :]
U, s, Vt = np.linalg.svd(Xn)
print("singular values:", s.round(2))
rows_2d = (
    U[:, 1:3] / np.sqrt(d1)[:, None]
)  # skip the trivial first pair
cols_2d = Vt[1:3].T / np.sqrt(d2)[:, None]
print(
    pd.DataFrame(
        rows_2d.round(2), index=loans.index, columns=["u2", "u3"]
    )
)
print(
    pd.DataFrame(
        cols_2d.round(2), index=loans.columns, columns=["v2", "v3"]
    )
)

```

Example 03_partitional/plot_00_cocluster_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_00_cocluster_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_00_cocluster_steps.ipynb)

Results. The singular values are 1.00, 0.87, 0.86, 0.20, 0.18 and 0.08: three values close to one and a clear gap after them, the spectral signature of three groups. In the plane of the second and third vectors (fig. [3.1], right) the crime and thriller readers and genres sit at the right (u2≈v2≈0.13), the romance and drama readers and genres at the top left (u2≈v2≈−0.12), and the science and history readers and genres at the bottom (u3≈v3≈−0.15). A k-means with three clusters on the fifteen points gives the three co-clusters of example [3.1].

Lesson. The embedding puts rows and columns in the same space, so a row group and its column group are found together by a single clustering. The gap in the singular values suggests the number of groups.

#### 3.2.2 Spectral biclustering of a checkerboard

Kluger, Basri, Chang and Gerstein designed spectral biclustering for gene expression with a checkerboard structure [[36](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kluger:2003)]. If the matrix is a checkerboard, then after a suitable normalisation its singular vectors are piecewise constant on the groups: the row vector takes one value per row group, the column vector one value per column group. The method normalises the matrix — by independent row and column scaling, by bistochastisation (alternate scaling until all row sums and all column sums are equal), or by taking logarithms and removing the row, column and overall means — computes a few singular vector pairs, keeps those that are best approximated by piecewise constant vectors, and clusters the rows and the columns on them. The method argument chooses the normalisation; "log" is the natural choice for positive data with multiplicative effects. Algorithm [3.2] summarises the procedure.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web15x.svg)

#### 3.2.3 Modularity of a bipartite graph

Modularity measures how much heavier the edges inside the groups of a graph are than expected by chance. For a bipartite graph with weights xij, row sums xi⋅, column sums x⋅j and total weight N, Barber defined the modularity of a pairing of row and column groups [[37](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@barber:2007)]; for a block diagonal co-clustering it reads

| Q(z,w)=1N∑i,j(xij−xi⋅x⋅jN)[zi=wj], | (3.2) |
|---|---|

where the bracket is one when row i and column j are in groups with the same index. The term in parentheses compares each weight with its expected value under independence of rows and columns. Ailem, Role and Nadif maximised Q directly by alternating updates [[38](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@ailem:2016)]: with the column labels fixed, Q is a sum over rows, and each row goes to the group k that maximises ∑ ⁡jbij[wj=k] with bij the term in parentheses; then the columns are updated with the rows fixed. Each step cannot decrease Q, so the iteration converges, and several random starts guard against poor local optima (algorithm [3.3]).

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web16x.svg)



Example 3.3: Modularity of the loan table

Task. How much heavier are the loans inside the three cells of example [3.1] than expected if readers chose genres independently?

```
N = X.sum()
Bmod = X - np.outer(d1, d2) / N  # observed minus expected
z, w = m.row_labels_, m.column_labels_
Q = (Bmod * (z[:, None] == w[None, :])).sum() / N
print(
    pd.DataFrame(
        Bmod.round(1), index=loans.index, columns=loans.columns
    )
)
print("modularity of the cells:", round(Q, 3))
rng = np.random.default_rng(0)
Qr = [
    (Bmod * (rng.permutation(z)[:, None] == w[None, :])).sum() / N
    for _ in range(1000)
]
print(
    "modularity with shuffled row labels: mean",
    round(np.mean(Qr), 3),
    " max",
    round(np.max(Qr), 3),
)

```

Example 03_partitional/plot_00_cocluster_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_00_cocluster_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_00_cocluster_steps.ipynb)

Results. The matrix of observed minus expected loans has large positive entries exactly in the three cells (3.2 to 4.3) and negative entries elsewhere: reader 1 borrowed 6 science books where independence predicts 1.7. The modularity of the three cells is 0.572. Shuffling the row labels a thousand times gives a mean of −0.003 and a maximum of 0.395, far below.

Lesson. Modularity measures a co-clustering against the independence of rows and columns, so it is comparable across solutions and has a natural zero; the alternating updates of algorithm [3.3] move every row and column to the group where its excess weight is largest.

Unlike the spectral method, modularity needs no embedding and no k-means, and its value is a criterion for comparing solutions. CoclustMod is a native implementation of the method of the CoClust package [[39](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@role:2019)].

#### 3.2.4 Information-theoretic co-clustering

Dhillon, Mallela and Modha viewed a non-negative matrix, normalised to sum to one, as the joint distribution p(x,y) of a row variable and a column variable [[8](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@dhillon:2003)]. A co-clustering into row groups x^ and column groups ŷ compresses this distribution, and the best co-clustering is the one that loses the least mutual information, I(X;Y)−I(X^;Ŷ). They showed that the loss equals the Kullback–Leibler divergence of the approximation

| q(x,y)=p(x^,ŷ)p(x∣x^)p(y∣ŷ) | (3.3) |
|---|---|

from p, and that it decreases monotonically when the rows are reassigned, each to the row group x^ whose column profile q(y∣x^) is closest to the row’s own profile p(y∣x) in Kullback–Leibler divergence, and then the columns in the same way. The method produces a checkerboard: every pair of a row group and a column group has its own density p(x^,ŷ). CoclustInfo implements it natively (algorithm [3.4]) and reports the final loss in information_loss_.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web17x.svg)

#### 3.2.5 Four methods on two structures



Example 3.4: Four methods on two structures

Task. Two simulated matrices are co-clustered. The first has a block diagonal structure: 150 rows and 80 columns in four groups each, with Poisson counts of mean 3 inside the diagonal blocks and 0.3 elsewhere. The second is a checkerboard of three by three groups with normally distributed levels and unit noise. Which method recovers which structure?

```
zr, zc = rng.integers(0, 4, 150), rng.integers(0, 4, 80)
diag = rng.poisson(
    np.where(zr[:, None] == zc[None, :], 3.0, 0.3)
).astype(float)
levels = rng.normal(0, 2, (3, 3))
cr, cc = rng.integers(0, 3, 150), rng.integers(0, 3, 80)
check = levels[cr][:, cc] + rng.normal(0, 1, (150, 80))

```

Example 03_partitional/plot_01_spectral:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_01_spectral.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_01_spectral.ipynb)

Computation. The three block-diagonal methods are run on the first matrix, spectral biclustering with the log normalisation on the second; the labels are compared with the planted groups by the adjusted Rand index.

```
models = {
    "SpectralCoclustering": (
        bk.SpectralCoclustering(4, random_state=0),
        diag,
        zr,
        zc,
    ),
    "CoclustMod": (bk.CoclustMod(4, random_state=0), diag, zr, zc),
    "CoclustInfo": (bk.CoclustInfo(4, 4, random_state=0), diag, zr, zc),
    "SpectralBiclustering": (
        bk.SpectralBiclustering((3, 3), method="log", random_state=0),
        check,
        cr,
        cc,
    ),
}
for name, (m, X, r, c) in models.items():
    m.fit(X)
    rows, cols = ari(r, m.row_labels_), ari(c, m.column_labels_)
    print(f"{name:21s} ARI rows {rows:.2f}  columns {cols:.2f}")

```

Example 03_partitional/plot_01_spectral:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_01_spectral.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_01_spectral.ipynb)

Results. On the block diagonal data, modularity and information-theoretic co-clustering find the planted groups exactly (adjusted Rand index 1.00 for rows and columns); spectral co-clustering is close (0.93 and 0.97). Spectral biclustering with the log normalisation recovers the checkerboard exactly. Figure [3.4] shows the data before and after reordering by the labels.

![Figure 3.4](https://complexsystemsintelligence.github.io/biclustkit/book/figures/03_partitional/plot_01_spectral_1.png)

Figure 3.4. A block diagonal count matrix and a checkerboard, as recorded and reordered by spectral co-clustering and spectral biclustering. After reordering, the four diagonal blocks and the nine checkerboard blocks are obvious.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_01_spectral.ipynb)[Example `plot_01_spectral.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_01_spectral.html)

Lesson. On clean co-clustering data the methods agree; the choice between block-diagonal and checkerboard methods follows the structure, and the spectral method pays for its speed with small errors near the group boundaries.

### 3.3 Ordering and cutting

A matrix whose rows and columns are in a good order shows its co-clusters as contiguous cells along the diagonal, and a co-clustering can be read off by cutting the two orders at the right places. The idea is as old as the field: Hartigan’s direct clustering and the bond energy algorithm of McCormick, Schweitzer and White grouped matrices through their orders [[3](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@hartigan:1972), [40](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@liiv:2010)], and manufacturing engineers used it for decades to form machine cells from part–machine tables. This section explains the two steps — ordering and cutting — as they are implemented in the cocross toolbox of our group; its companion book develops them in full, from the counting of crossings and the barycentric coordinates (chapter 4) through the fifteen seriation methods for a single table (chapter 5) and the cutting of orders into cells (chapter 9) to the permutation test of structure (chapter 13) [[35](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@abonyi:cocross:2026)].

#### 3.3.1 Crossings of a two-layer drawing

Draw the rows on one horizontal line and the columns on a parallel line below it, each in some order, and join row i to column j by a straight segment whenever xij>0 (fig. [3.5]). Two segments (i,j) and (i′,j′) cross when the rows and the columns are in opposite orders, (π(i)−π(i′))(σ(j)−σ(j′))<0, where π and σ give the positions. The weighted number of crossings,

| C(π,σ)=∑π(i)<π(i′)∑σ(j)>σ(j′)xijxi′j′, | (3.4) |
|---|---|

is small when rows that link to the same columns are adjacent and in the same order as their columns. A block diagonal matrix in the right order has no crossings at all between its cells, so minimising crossings brings the cells together. The problem is NP-hard even when one of the two orders is fixed [[35](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@abonyi:cocross:2026)], and it is solved by heuristics.

![Figure 3.5](https://complexsystemsintelligence.github.io/biclustkit/book/main_web18x.svg)

Figure 3.5. A small binary table drawn as a two-layer graph: rows above, columns below, a line for every one. In the recorded order the lines cross 25 times. After ordering only 3 crossings remain, which an exhaustive search over all orders confirms to be the minimum: the links of the second group form a cycle, which no order can draw without crossings. The groups{r0,r2}with{c2,c4}and{r1,r3,r4}with{c0,c1,c3}become visible.

#### 3.3.2 The barycentric heuristic and its refinements

The barycentric heuristic of graph drawing [[35](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@abonyi:cocross:2026)] fixes the order of the columns and places every row at the weighted mean position of its columns,

| bi=∑jxijσ(j)∑jxij, | (3.5) |
|---|---|

sorts the rows by bi, then fixes the rows and does the same for the columns, and alternates until the number of crossings stops falling (algorithm [3.5]). Each half-step is cheap — a weighted mean and a sort — and the alternation quickly pulls rows towards their columns and columns towards their rows. It can stall in a local optimum, so it is run from several starts, the first from the spectral order. Two refinements improve the result. The median heuristic uses the weighted median instead of the mean, which ignores a few stray links. Sifting takes one element at a time, removes it from the order, tries it in every slot, and puts it back where the crossings are fewest; it repairs the elements that the mean placed badly. Beyond crossing minimisation, cocross offers seriation methods from other traditions: the spectral order, correspondence analysis, the bond energy algorithm, which maximises the sum of products of adjacent entries [[40](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@liiv:2010)], rank order clustering of manufacturing cell formation, and the optimal leaf ordering of a dendrogram [[35](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@abonyi:cocross:2026)]. bk.ordering.seriate calls any of them by name.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web19x.svg)

#### 3.3.3 Cutting an order into cells

An order alone is not a co-clustering. To obtain one, the row order is cut into contiguous segments, every column joins the segment to which it has the strongest links, and every segment with its columns is a cell. The quality of a cut is measured by the grouping efficacy of Kumar and Chandrasekharan, a classic of cell formation [[35](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@abonyi:cocross:2026)]:

| efficacy=e−eoute+vin=ones inside the cellsones+zeros inside the cells, | (3.6) |
|---|---|

where e is the total number (or weight) of ones, eout the ones outside the cells — the exceptional elements — and vin the zeros inside the cells, the voids. Efficacy is one for a perfect block diagonal matrix and falls both when cells leave ones outside and when they swallow zeros, so it balances the two errors that a cut can make. Because cells are contiguous segments of the order, the best cut for a given number of cells can be found exactly by dynamic programming over the positions of the cut points; cocross.segment does this, and with n_cells="auto" it also chooses the number of cells that maximises the efficacy.

SeriationCoclustering chains the two steps into an estimator: it orders the rows and columns with a cocross method, cuts the row order into cells, lets every column join the cell of its strongest links, and returns the cells as a block-diagonal co-clustering, with the orders in row_order_ and column_order_ and the efficacy in efficacy_. The number of cells can be fixed or chosen by the efficacy.

#### 3.3.4 Is there structure to find?

Before grouping a matrix it is worth asking whether it has any group structure at all, because every method returns groups, also on noise. ordering.structure_test runs the permutation test of cocross: the crossing ratio of the best order of the matrix — its crossings divided by those expected in a random order — is compared with the ratios of many matrices whose entries are permuted, which have the same density but no structure. A small p-value says that the matrix can be ordered much better than chance allows.



Example 3.5: Ordering, cutting and testing

Task. A simulated 120×60 binary matrix has four planted cells of density 0.6 in a background of density 0.08. Is there structure, which seriation method reveals it best, and how good are the cells?

```
zr, zc = rng.integers(0, 4, 120), rng.integers(0, 4, 60)
X = (
    rng.random((120, 60))
    < np.where(zr[:, None] == zc[None, :], 0.6, 0.08)
).astype(float)
noise = (rng.random((120, 60)) < X.mean()).astype(float)
for name, data in [("planted cells", X), ("noise", noise)]:
    t = bk.ordering.structure_test(data, n_perm=99)
    print(f"{name:13s} crossing-ratio test: p = {t.p_value:.3f}")

```

Example 03_partitional/plot_03_seriation:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_03_seriation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_03_seriation.ipynb)

Computation. The structure test is run on the matrix and on a random matrix of the same density. Five seriation methods are then each followed by the cut of maximal efficacy, and the cells are compared with the planted groups; finally the default method is compared with two co-clustering methods of the previous section.

```
for method in ["barycenter", "sifting", "olo", "ra", "roc"]:
    m = bk.SeriationCoclustering(method=method, random_state=0).fit(X)
    print(
        f"{method:10s} cells {len(m.blocks_)}  efficacy {m.efficacy_:.2f}"
        f"  ARI rows {ari(zr, m.row_labels_):.2f}"
        f"  columns {ari(zc, m.column_labels_):.2f}"
    )

```

Example 03_partitional/plot_03_seriation:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_03_seriation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_03_seriation.ipynb)

```
sc = bk.SeriationCoclustering(method="sifting", random_state=0).fit(X)
print(
    "cells:",
    len(sc.blocks_),
    " grouping efficacy:",
    round(sc.efficacy_, 2),
)
print(
    "ARI rows",
    round(ari(zr, sc.row_labels_), 2),
    " columns",
    round(ari(zc, sc.column_labels_), 2),
)
for name, est in [
    (
        "SpectralCoclustering",
        bk.SpectralCoclustering(4, random_state=0),
    ),
    ("CoclustMod", bk.CoclustMod(4, random_state=0)),
]:
    m = est.fit(X)
    eff = bk.ordering.cell_measures(X, m.row_labels_, m.column_labels_)[
        "grouping_efficacy"
    ]
    print(
        f"{name:21s} grouping efficacy {eff:.2f}"
        f"  ARI rows {ari(zr, m.row_labels_):.2f}"
    )

```

Example 03_partitional/plot_03_seriation:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_03_seriation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_03_seriation.ipynb)

![Figure 3.6](https://complexsystemsintelligence.github.io/biclustkit/book/figures/03_partitional/plot_03_seriation_1.png)

Figure 3.6. Left: a binary matrix with four planted cells. Middle: its cocross order. Right: the order cut into four cells. The cells are contiguous in the order by construction.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_03_seriation.ipynb)[Example `plot_03_seriation.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_03_seriation.html)

Results. The p-value of the structure test is 0.01 for the planted cells and 0.56 for the random matrix. The choice of the seriation method matters (fig. [3.6]). Plain barycentric ordering recovers the row groups with an adjusted Rand index of 0.73; refining it by sifting raises it to 0.90, and optimal leaf ordering of average-linkage dendrograms reaches 0.96; rank order clustering, designed for clean cell-formation tables, fails on this noisy matrix (0.16). With sifting, the default, the four cells have a grouping efficacy of 0.49, the same as spectral co-clustering and as close to modularity (0.50) as the noise allows.

Lesson. Test before grouping, and keep the order: it is the picture a reader needs, and the cells are contiguous in it by construction. The method assumes a block diagonal structure; a checkerboard with blocks of different levels is better served by the spectral and model-based methods.

The two packages are designed to be used together. Every result of biclustkit is a BlockSet, which bk.ordering converts into the orders and cells of cocross, and the linked tables of chapter [7](https://complexsystemsintelligence.github.io/biclustkit/book/07-multi-block-data-and-linked.html#x10-880007) convert to and from a cocross Schema; conversely, a schema built with cocross can be passed directly to LinkedBlocks. A reader who knows one package therefore meets the same objects in the other.

### 3.4 A probabilistic model: the latent block model

The graph, information and order methods optimise a criterion; they say nothing about how the data were generated, and they need the number of groups from outside. A probabilistic model fills both gaps: it states how the cells arise from hidden groups, so that the fit is a likelihood, and the likelihood, suitably penalised, chooses the numbers of groups. This section presents the model, its fit by variational EM, the choice of the numbers of groups, its reading as a network model, and a sparse variant that keeps only the informative blocks.

#### 3.4.1 The model

The latent block model of Govaert and Nadif treats the row labels zi and the column labels wj of a co-clustering as independent hidden variables, with probabilities πk of a row being in group k and ρl of a column being in group l [[9](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@govaert:2013), [14](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@govaert:2003), [41](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@govaert:2008)]. Given the labels, the cells are independent and the cell (i,j) follows a distribution f(⋅;𝜃ziwj) that depends only on the block:

| p(X)=∑z,w∏iπzi∏jρwj∏i,jf(xij;𝜃ziwj). | (3.7) |
|---|---|

For binary data f is Bernoulli with probability 𝜃kl, for counts Poisson with rate 𝜃kl, for continuous data normal with mean 𝜃kl and a common variance σ2. The model is a mixture over both dimensions at once, and it is the generative model behind the checkerboard of section [3.2.2]: every block has its own level, and the levels are parameters to be estimated.

#### 3.4.2 Variational EM

The sum in ([3.7]) runs over KnLm label configurations, and unlike an ordinary mixture the posterior of the row labels depends on the column labels and vice versa, so the E-step of EM cannot be computed. The variational approach replaces the posterior by a product of independent distributions, q(z,w)=∏ ⁡iτizi ∏jνjwj, and maximises a lower bound of the log-likelihood alternately over the row posteriors τ, the column posteriors ν and the parameters [[41](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@govaert:2008)]. With the column posteriors fixed, the row posteriors have a closed form,

| log⁡τik=log⁡πk+∑j,lνjllog⁡f(xij;𝜃kl)+const, | (3.8) |
|---|---|

and symmetrically for the columns; the parameters are weighted means, for example 𝜃kl=∑ ⁡ijτikνjlxij∕(∑iτik ∑jνjl) for all three families. The algorithm alternates the two half-steps with M-steps in between until the complete-data log-likelihood of the most probable labels stops increasing, from several random starts.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web20x.svg)

#### 3.4.3 Choosing the numbers of groups

The likelihood grows with K and L, so it cannot choose them. The integrated completed likelihood (ICL) of Biernacki, Celeux and Govaert penalises the complete-data likelihood of the most probable labels by the number of parameters [[42](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@biernacki:2000)]; for the latent block model, Keribin et al. derived its asymptotic form [[43](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@keribin:2015)]:

| ICL⁡(K,L)=log⁡p(X,ẑ,ŵ;𝜃^)−K−12log⁡n−L−12log⁡m−KL2log⁡(nm). | (3.9) |
|---|---|

The three penalties account for the row proportions, estimated from n rows, the column proportions, estimated from m columns, and the KL block parameters, estimated from nm cells. Because ICL uses the complete likelihood, it also rewards well-separated groups, which is what a co-clustering is meant to find. When n_row_clusters and n_col_clusters are ranges, LatentBlockModel fits every pair and keeps the one with the largest ICL; the table of all pairs is in icl_table_.



Example 3.6: The latent block model chooses its groups

Task. A Bernoulli checkerboard of three row groups and four column groups is planted in a simulated 200×120 binary matrix. Can the latent block model find the numbers of groups and the block probabilities?

```
K, L = 3, 4
pi = np.array(
    [[0.8, 0.1, 0.1, 0.5], [0.1, 0.7, 0.2, 0.1], [0.3, 0.3, 0.9, 0.1]]
)
zr, zc = rng.integers(0, K, 200), rng.integers(0, L, 120)
X = (rng.random((200, 120)) < pi[zr][:, zc]).astype(float)

```

Example 03_partitional/plot_02_latent_block:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_02_latent_block.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_02_latent_block.ipynb)

Computation. The model is fitted for every pair K,L∈{2,…,5}, and ICL chooses the pair.

```
lbm = bk.LatentBlockModel(
    n_row_clusters=range(2, 6),
    n_col_clusters=range(2, 6),
    family="bernoulli",
    n_init=5,
    random_state=0,
).fit(X)
print("chosen (K, L):", lbm.params_.shape, " ICL:", round(lbm.icl_, 1))
print(
    "ARI rows",
    round(ari(zr, lbm.row_labels_), 2),
    "columns",
    round(ari(zc, lbm.column_labels_), 2),
)
print(np.round(lbm.params_, 2))

```

Example 03_partitional/plot_02_latent_block:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_02_latent_block.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_02_latent_block.ipynb)

Results. ICL chooses (3,4), the labels match the planted ones exactly, and the estimated probabilities match the planted ones up to the order of the groups and two decimals: the row group with the probabilities (0.8,0.1,0.1,0.5) is found as (0.78,0.11,0.1,0.51) after reordering the columns. Figure [3.7] shows the ICL of all pairs: the maximum is clear, and adding a group in either dimension costs more than it gains.

![Figure 3.7](https://complexsystemsintelligence.github.io/biclustkit/book/figures/03_partitional/plot_02_latent_block_1.png)

Figure 3.7. Left: ICL of the latent block model for every pair of numbers of groups; the maximum is at three row and four column groups. Right: the binary data ordered by the fitted groups, in which the twelve blocks of different density are visible.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/03_partitional/plot_02_latent_block.ipynb)[Example `plot_02_latent_block.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/03_partitional/plot_02_latent_block.html)

Lesson. A probabilistic model turns the choice of the numbers of groups into a model selection problem with a principled answer, and its parameters are interpretable as block densities.

#### 3.4.4 A stochastic block model of a bipartite network

A binary matrix is also the biadjacency matrix of a bipartite network: rows and columns are nodes of two kinds, and a one is an edge. The stochastic block model of network science assigns every node to a group and lets the probability of an edge depend only on the groups of its two ends. For bipartite networks this is exactly the latent block model with Bernoulli blocks (or Poisson blocks for multi-edges) [[44](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@larremore:2014)]. BipartiteSBM is the same estimator under the name the network community uses, so that the methods of the book can be found from both sides. Larremore et al. also showed that degree heterogeneity can dominate the groups found by such a model; when a few rows or columns have far more ones than the others, normalise them or treat them separately.

#### 3.4.5 Sparse biclustering: only the informative blocks

The latent block model gives every block a parameter, also the blocks that are pure background. Tan and Witten proposed to fit the checkerboard of block means by least squares with a lasso penalty on the means [[45](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@tan:2014)]:

| min⁡z,w,μ∑i,j(xij−μziwj)2+λ∑k,l\|μkl\|. | (3.10) |
|---|---|

For fixed labels the solution is a soft-thresholded block mean, μkl= sign ⁡(x¯kl)(|x¯kl|−λ∕(2nkl))+, where nkl is the number of cells of the block; for fixed means the rows and the columns are reassigned to the closest group, as in k-means. Blocks whose mean is not clearly different from zero get the mean zero and are not reported, so the method returns only the informative blocks of the checkerboard. The data are centred first; center="median" centres on the median, which keeps the background of a matrix with a few strong blocks at zero. With λ=0 the method is a k-means co-clustering of the checkerboard. Algorithm [3.7] summarises the procedure.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web21x.svg)

### 3.5 When a partition is the right model

The model-based view brings three things that the graph and order methods lack: a criterion to choose the numbers of groups, a distribution for each kind of data (binary, counts, continuous) instead of a single distance, and posterior probabilities that express the uncertainty of every row and column. All co-clustering methods share the limits of the partition. Every row must belong to exactly one group, so a row that takes part in two patterns, or in none, is forced into one; local blocks in a large background are a poor fit (section [1.2](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-70001.2)). And the methods differ in what they assume: spectral co-clustering, modularity and ordering look for a block diagonal, spectral biclustering, the information-theoretic method and the latent block model for a checkerboard. Choosing the method means choosing the structure. The fuzzy co-clustering of section [5.5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-670005.5) relaxes the first limit; the biclustering methods of the next chapters, and the factor and layer models of chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005), relax the second.

Table [3.1] compares the methods of the chapter.

Table 3.1. The co-clustering methods of the chapter: what they assume, what they optimise and what they need.

| method | structure | criterion | number of groups |
|---|---|---|---|
| SpectralCoclustering | diagonal | normalised cut (relaxed) | given |
| SpectralBiclustering | checkerboard | piecewise constant singular vectors | given |
| CoclustMod | diagonal | bipartite modularity | given;Qcompares |
| CoclustInfo | checkerboard | loss of mutual information | given |
| SeriationCoclustering | diagonal | crossings, then efficacy | chosen by efficacy |
| LatentBlockModel | checkerboard | likelihood (variational EM) | chosen by ICL |
| SparseBiclustering | checkerboard, sparse | penalised least squares | given;λprunes blocks |

Practical notes

Spectral and modularity methods need non-negative data; shift or exponentiate other data first, or use spectral biclustering with the "scale" or "bistochastic" normalisation. Rows or columns of zeros have no place in a normalised graph: remove them. For large sparse matrices, the spectral methods accept sparse input through scikit-learn.

In a nutshell: Co-clustering

- A co-clustering assigns every row and every column to one group; the blocks are the pairs of groups, arranged as a block diagonal or a checkerboard, and they tile the matrix.
- Spectral co-clustering embeds the rows and columns of a bipartite graph with the singular vectors of the degree-normalised matrix; spectral biclustering finds piecewise constant singular vectors of a normalised checkerboard.
- Modularity co-clustering maximises the excess weight inside the diagonal blocks over independence; information-theoretic co-clustering minimises the loss of mutual information.
- Ordering and cutting (SeriationCoclustering, with cocross) groups the matrix through an order with few crossings and cuts of maximal grouping efficacy; a permutation test checks first that there is structure to find.
- The latent block model makes the groups hidden variables and the blocks distributions; variational EM fits it and ICL chooses the numbers of groups. Sparse biclustering shrinks uninformative block means to zero.
- A partition cannot express overlapping blocks or a background: it is the right model when every row and column belongs to some group.

Co-clustering forces every row and every column into a group. Often only a few rows share a pattern on a few columns, and the rest of the matrix is background. The next chapter turns to such local blocks in numeric data, and to the classic algorithms that search for them one at a time.

### Exercises



1.
Show that the modularity ([3.2]) of the trivial co-clustering with one group is zero.

2.
Add 50 rows of pure background noise (Poisson with mean 0.3) to the block diagonal example. What happens to the groups of the four methods of example [3.4], and why?

3.
Run SeriationCoclustering with n_clusters from 2 to 6 on the example of example [3.5] and plot the grouping efficacy. Is its maximum at the planted number of cells?

4.
Count the crossings of the two drawings of fig. [3.5] by ([3.4]) and check the numbers in the caption with cocross.crossings.

5.
Apply one barycentric half-step by hand to the loan table of example [3.1], starting from the recorded column order. Which readers move to the front?

6.
Derive the weighted-mean update of 𝜃kl for the Poisson family from the variational lower bound.

7.
In the ICL ([3.9]), why is the penalty of the block parameters log ⁡(nm) and not log ⁡n?

8.
Generate a matrix with one dense block of 30×20 cells in a sparse background, and compare LatentBlockModel with K=L=2 and SparseBiclustering with K=L=3. Which blocks does each report?
