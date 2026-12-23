# 5 Factors, layers and fuzzy blocks

> The methods of the previous chapter find one block at a time. This chapter takes a global view: it explains the whole matrix at once by a small number of blocks, and it relaxes the requirement that a row either belongs to a block…

Source: https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html

## Chapter 5
Factors, layers and fuzzy blocks

The methods of the previous chapter find one block at a time. This chapter takes a global view: it explains the whole matrix at once by a small number of blocks, and it relaxes the requirement that a row either belongs to a block or does not. A bicluster is a rank-one pattern restricted to its rows and columns, so a sum of sparse rank-one terms is a model of overlapping biclusters; the chapter shows on a small example why ordinary singular vectors do not separate such blocks and sparse factors do, and then presents two sparse factor models, FABIA and the sparse singular value decomposition with stability selection. It turns next to the companion problem of the enumeration methods of chapter [2](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-160002): how to choose a few good blocks from many, by merging, greedy tiling and the minimum description length. The last part replaces yes-or-no membership by degrees: fuzzy co-clustering gives every object a membership in every group and every item a typicality, so that objects that mix two groups become visible. Fuzzy blocks in arrays of any order follow in chapter [6](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-710006).

| Data | A numeric matrix with overlapping multiplicative patterns; a long list of candidate blocks; or a co-occurrence matrix whose objects belong to groups by degree |
|---|---|
| Question | Which few sparse factors explain the data? Which few blocks summarise many candidates? How strongly does each object belong to each group? |
| Input | A matrixX; or a BlockSet and the data; or a non-negative matrix or array |
| Result | Sparse factors with their biclusters; a small set of blocks; memberships and typicalities |
| In biclustkit | FABIA, SSVD, select.merge_similar, select.greedy_tiling, select.mdl_tiling, FCCM, FuzzyCoDoK |
|  |

### 5.1 Biclusters as sparse factors

A multiplicative bicluster has cells xij=λizj for i∈R, j∈C and zero elsewhere. As a matrix it is the outer product λzT of a vector λ that is non-zero only on the rows of the block and a vector z that is non-zero only on its columns. A set of p overlapping blocks is then a sum

| X=∑k=1pλkzkT+Υ=ΛZ+Υ, | (5.1) |
|---|---|

a factor model in which both the loadings Λ and the factors Z are sparse. Without sparseness, ([5.1]) is an ordinary factor analysis or a truncated singular value decomposition, whose factors are dense and say nothing about blocks. The models of this chapter differ in how they enforce sparseness. A small example shows why sparseness is the whole point.



Example 5.1: Dense and sparse factors of two overlapping blocks

Task. A simulated 10×8 matrix is the sum of two multiplicative blocks, rows 0–3 on columns 0–3 and rows 3–6 on columns 3–5, which share row 3 and column 3, plus a little noise. Do the singular vectors of the matrix show the two blocks?

```
# simulated: two overlapping multiplicative blocks in a 10 x 8 matrix
lam1 = np.array([2, 3, 2, 3, 0, 0, 0, 0, 0, 0.0])  # rows of block 1
z1 = np.array([1, 1, 1, 1, 0, 0, 0, 0.0])  # columns of block 1
lam2 = np.array([0, 0, 0, 2, 3, 2, 3, 0, 0, 0.0])  # rows of block 2
z2 = np.array([0, 0, 0, 1, 1, 1, 0, 0.0])  # columns of block 2
rng = np.random.default_rng(0)
X = (
    np.outer(lam1, z1)
    + np.outer(lam2, z2)
    + rng.normal(0, 0.2, (10, 8))
)
print(X.round(1))

```

Example 06_factors/plot_00_factor_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_00_factor_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_00_factor_steps.ipynb)

Computation. The singular value decomposition gives the best rank-two approximation; FABIA fits two sparse factors.

```
U, s, Vt = np.linalg.svd(X)
print("singular values:", s.round(2)[:4])
print("first two right singular vectors:\n", Vt[:2].round(2))

```

Example 06_factors/plot_00_factor_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_00_factor_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_00_factor_steps.ipynb)

```
fab = bk.FABIA(n_components=2, center=False, random_state=0).fit(X)
print("FABIA loadings (rows x factors):\n", fab.loadings_.round(2))
for k, b in enumerate(fab.blocks_):
    r, c = b.indices()
    print(f"factor {k}: rows {r.tolist()}, columns {c.tolist()}")

```

Example 06_factors/plot_00_factor_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_00_factor_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_00_factor_steps.ipynb)

![Figure 5.1](https://complexsystemsintelligence.github.io/biclustkit/book/figures/06_factors/plot_00_factor_steps_1.png)

Figure 5.1. Left: two overlapping multiplicative blocks. Middle: the first two right singular vectors, which mix the blocks, and the sparse vector of example [5.2], which is exactly zero on the background columns. Right: the FCCM memberships of ten readers in example [5.6]; reader 9 belongs to two clusters.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_00_factor_steps.ipynb)[Example `plot_00_factor_steps.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_00_factor_steps.html)

Results. Two singular values (12.03 and 6.77) stand far above the rest (0.91 and below), so the matrix is indeed of rank two plus noise. But the singular vectors do not match the blocks: the first right vector is large on all six block columns (with the largest entry, −0.66, on the shared column 3), and the second contrasts the two blocks with opposite signs. Any rotation of the two vectors fits the data equally well, and the SVD picks the one that makes them orthogonal, not the one that makes them sparse. FABIA, fitted without centring the rows (on so few columns, centring would move the zero background away from zero), returns one factor per block: its loadings are near 1 to 1.5 on the rows of one block and near zero elsewhere, and its biclusters are exactly rows 0–3 with columns 0–3 and rows 3–6 with columns 3–5. The blocks are listed by explained variance, so the first bicluster comes from the second column of the loading matrix.

Lesson. A low-rank model fixes the space spanned by the blocks, not the blocks themselves; sparseness picks, among all bases of that space, the one whose vectors are zero outside the blocks.

### 5.2 FABIA

FABIA (factor analysis for bicluster acquisition) of Hochreiter et al. puts Laplace priors on both the loadings and the factors [[53](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@hochreiter:2010)]. The Laplace distribution has a sharp peak at zero and heavy tails, so the posterior pushes most entries towards zero and lets a few be large. The model is fitted by variational expectation maximisation (algorithm [5.1]). The trick that makes the Laplace prior tractable is that it can be written as the largest of a family of normal distributions with different variances; the E-step therefore treats the factors of every column as normal with a variational variance ξ per factor, computes their posterior means and second moments by the usual linear-Gaussian formulas, and sets ξ to the square root of the second moment. The M-step is a regression of the data on the expected factors, from which the Laplace prior on the loadings subtracts αΨi sign ⁡(λik), a shrinkage towards zero; a loading that would cross zero is set to zero. alpha sets the strength of this shrinkage.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web28x.svg) A factor

k

yields a bicluster: the rows with

|λik|

above a threshold (by default half of the largest absolute loading of the factor) and the columns with

|zkj|

above thresZ after the factor is scaled to unit variance. The biclusters are ranked by the variance their factors explain. Because the factors are fitted jointly, overlapping blocks share the explanation of the cells in their intersection, which is what the sum in ([5.1]) prescribes.

### 5.3 The sparse SVD and stability selection

Lee, Shen, Huang and Marron obtained sparse singular vectors by penalising them [[54](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@lee:2010:ssvd)]. For one layer, X≈duvT is fitted by alternating updates of u and v, each an adaptive lasso regression [[55](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@zou:2006)]: with u fixed, v minimises ‖X−uvT‖2+λv∑ ⁡jwj|vj|, whose solution soft-thresholds XTu entry by entry, with weights wj=|v~j|−γ from the ordinary singular vector v~. The penalty λv is chosen by the Bayesian information criterion of the layer. The package evaluates the criterion at every penalty at which one more entry becomes zero, so that every distinct sparsity pattern is considered. After a layer is found, it is subtracted and the next one is fitted to the residual.



Example 5.2: One soft-threshold step

Task. Carry out one update of the column vector v of the sparse SVD on the matrix of example [5.1], with the first left singular vector u fixed, γ=2 and λv=0.15.

```
u = U[:, 0]
a = X.T @ u  # least-squares update of v
w = 1 / np.abs(Vt[0]) ** 2  # adaptive weights, gamma = 2
lam = 0.15
v = np.sign(a) * np.maximum(np.abs(a) - lam * w / 2, 0)
print("X’u      :", a.round(2))
print("weights  :", w.round(1))
print("sparse v :", v.round(2))

```

Example 06_factors/plot_00_factor_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_00_factor_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_00_factor_steps.ipynb)

Results. The least-squares update XTu is large on the six block columns (−3.3 to −7.9) and small on columns 6 and 7 (0.17 and −0.20). The adaptive weights |v~j|−2 are about 2 to 13 on the block columns but several thousand on the background columns, whose ordinary singular vector entries are close to zero. The soft threshold subtracts λvwj∕2 from every absolute value: the block columns shrink a little, the background columns become exactly zero.

Lesson. The adaptive weights make the lasso penalise small entries much more than large ones, so the sparse vector keeps the block columns almost unchanged and removes the background.

The result of a lasso depends on the data in a way that is hard to judge from one fit. Sill et al. applied stability selection [[56](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@meinshausen:2010)] to the sparse SVD [[57](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@sill:2011)]: the layer is fitted to many random half-samples of the rows and the columns, and a row or column is kept only if it is selected in a large share of the half-samples in which it appears. SSVD(stability=True) implements this with n_subsamples half-samples and the selection threshold stability_threshold. Algorithm [5.2] summarises one layer.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web29x.svg)

#### 5.3.1 Three overlapping blocks



Example 5.3: Joint and greedy factors on overlapping blocks

Task. Three constant blocks of 18×15, 37×10 and 25×11 cells with the mean 3 are planted in a simulated 150×60 matrix of standard normal noise. The blocks overlap slightly: a few rows and columns belong to two of them. Which factor model separates them?

```
X, truth = bk.datasets.make_planted_blocks(
    (150, 60),
    n_blocks=3,
    kind="constant",
    signal=3.0,
    noise=0.5,
    overlap=True,
    random_state=11,
)
print([b.shape for b in truth])

```

Example 06_factors/plot_01_factors:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_01_factors.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_01_factors.ipynb)

```
fab = bk.FABIA(n_components=3, random_state=0).fit(X)
ssvd = bk.SSVD(n_blocks=3, random_state=0).fit(X)
for name, m in [("FABIA", fab), ("SSVD", ssvd)]:
    rep = bk.metrics.external_report(m.blocks_, truth)
    print(
        f"{name:6s} blocks {rep[’n_found’]}"
        f"  recovery {rep[’recovery’]:.2f}"
        f"  relevance {rep[’relevance’]:.2f}"
    )

```

Example 06_factors/plot_01_factors:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_01_factors.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_01_factors.ipynb)

Results. FABIA with three factors finds the three blocks with recovery and relevance 0.93 (fig. [5.2]); the loadings of each factor are large on the rows of one block and near zero elsewhere. The sparse SVD finds blocks of 67×28, 42×23 and 62×27 cells, with recovery 0.22. Its first layer is the union of the three blocks: because they share rows and columns, their union is itself close to a rank-one pattern, and a single sparse layer that covers all of it explains more of the sum of squares than a layer that covers one block. The later layers fit what is left in the same way. Stability selection does not change this:

```
stab = bk.SSVD(
    n_blocks=3,
    stability=True,
    n_subsamples=30,
    stability_threshold=0.6,
    random_state=0,
).fit(X)
print(
    "stable SSVD recovery",
    round(bk.metrics.recovery(stab.blocks_, truth), 2),
    [b.shape for b in stab.blocks_],
)

```

Example 06_factors/plot_01_factors:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_01_factors.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_01_factors.ipynb)

It confirms the union, because the union is stably selected. On disjoint blocks of the same size the sparse SVD recovers the planted blocks with relevance above 0.9, as the tests of the package check.

![Figure 5.2](https://complexsystemsintelligence.github.io/biclustkit/book/figures/06_factors/plot_01_factors_1.png)

Figure 5.2. Left: the absolute FABIA loadings, rows sorted by the first factor; each factor is large on one block only. Middle: the three FABIA biclusters on the data. Right: a greedy tiling of five closed biclusters of the data binarized at the column 0.8-quantile (example [5.5]).

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_01_factors.ipynb)[Example `plot_01_factors.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_01_factors.html)

Lesson. The difference is structural: a sequence of rank-one layers fitted greedily cannot separate blocks whose union is nearly rank one, while a joint factor model can.

### 5.4 Choosing a few blocks from many

The enumeration methods of section [2.3](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-220002.3) and of chapter [6](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-710006) return every block that satisfies a definition, which may be hundreds or thousands of overlapping blocks for a few real ones. Selecting from them is a problem in its own right, studied as pattern set mining [[58](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@geerts:2004), [59](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@vreeken:2011)]. The package offers four tools, which can be combined.

Removing contained blocks.

remove_contained drops every block that lies inside another. For closed blocks of one matrix this does nothing, since closed blocks are not contained in each other in both dimensions, but for blocks pooled from several runs or projected from higher dimensions it removes much.

Merging similar blocks.

merge_similar merges, from the largest block down, every block whose cell Jaccard similarity with an already kept block reaches a threshold; with the data and min_purity a merge is accepted only if the merged block keeps that share of ones. It turns fragments of a noisy block back into one block, as in example [2.10](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-29009r10).

Greedy tiling.

A tiling is a set of blocks that covers the ones of a binary matrix; Geerts, Goethals and Mielikäinen asked for the k tiles of largest total area [[58](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@geerts:2004)]. greedy_tiling chooses, k times, the block that adds the most uncovered cells, which has the usual 1−1∕e approximation guarantee of greedy coverage.

Minimum description length.

The best set of blocks is the one that describes the data with the fewest bits [[59](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@vreeken:2011)]. mdl_tiling codes every tile by the indices of its members, ∑ ⁡d|Md|log ⁡2nd bits, and every cell where the union of the tiles disagrees with the data by its position, log ⁡2(nm) bits; it adds tiles greedily while the total code length decreases. The criterion needs no number of tiles and balances coverage against complexity.



Example 5.4: Tiles for the toy matrix

Task. The toy matrix has eight closed blocks of at least one row and one column. How much do one to four greedy tiles cover, and how many tiles does the minimum description length keep?

```
B, _ = bk.datasets.make_toy()
closed = bk.ClosedBiclusters(min_rows=1, min_cols=1).fit(B).blocks_
print(len(closed), "closed blocks")
for k in range(1, 5):
    tiles = bk.select.greedy_tiling(closed, k=k)
    covered = np.zeros(B.shape, bool)
    for t in tiles:
        covered[np.ix_(*t.masks)] = True
    print(
        k,
        "tiles cover",
        int((covered & (B == 1)).sum()),
        "of",
        int(B.sum()),
        "ones",
    )
mdl = bk.select.mdl_tiling(closed, B)
print("MDL keeps", len(mdl), "tiles:", [b.shape for b in mdl])

```

Example 06_factors/plot_00_factor_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_00_factor_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_00_factor_steps.ipynb)

Results. One tile, block A, covers 12 of the 25 ones; two tiles (A and B) cover 22, three cover 24 and four all 25. The MDL tiling stops at two tiles, A and B. The toy matrix has 8×6=48 cells, so a cell left uncovered costs log ⁡248≈5.6 bits, while a tile costs the indices of its members, log ⁡28=3 bits per row and log ⁡26≈2.6 bits per column. The third tile, rows 2, 3, 7 with columns 0, 4, would add only the two ones of row 7, about 11 bits, but costs about 14 bits; the single cell of row 6 costs a tile of 5.6 bits for one cell of 5.6 bits and is left as an exception.

Lesson. The description length weighs every tile against the cells it explains, so it keeps the blocks a person would draw and treats isolated ones as noise.



Example 5.5: Selecting from many noisy blocks

Task. Select a few blocks from the closed biclusters of the data of example [5.3], binarized at the column 0.8-quantile.

```
B = bk.Threshold(method="quantile", q=0.8, axis=0).fit_transform(X)
closed = bk.ClosedBiclusters(5, 5).fit(B).blocks_
greedy = bk.select.greedy_tiling(closed, k=5)
mdl = bk.select.mdl_tiling(closed, B)
merged = bk.select.merge_similar(closed, threshold=0.3)
for name, bs in [
    ("closed", closed),
    ("greedy tiling", greedy),
    ("MDL tiling", mdl),
    ("merged", merged),
]:
    rec, rel = bk.metrics.recovery(bs, truth), bk.metrics.relevance(
        bs, truth
    )
    print(
        f"{name:14s} {len(bs):4d} blocks  recovery {rec:.2f}"
        f"  relevance {rel:.2f}"
    )

```

Example 06_factors/plot_01_factors:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_01_factors.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_01_factors.ipynb)

Results. On the binarized data binarized at the column 0.8-quantile, the 234 closed biclusters of at least 5×5 cells recover the planted blocks with 0.49 and a relevance of 0.14: they contain fragments of the blocks and many chance rectangles. The greedy tiling with five tiles keeps the recovery and raises the relevance to 0.33; the MDL tiling keeps 24 tiles, because on this noisy binarization many small tiles still pay for themselves; merging with a Jaccard threshold of 0.3 raises the recovery to 0.70 at the price of 78 blocks. None of them matches FABIA on the numeric data.

Lesson. Selection repairs the output of an enumeration, but the information lost by a poor binarization is not recovered.

Selecting blocks

Remove contained blocks first, merge fragments with a threshold between 0.3 and 0.5, and then choose: greedy tiling when you know how many blocks you want, MDL when you want the data to decide. Check the selection with the external measures when a ground truth exists, and with the stability of section [8.4](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-1000008.4) when it does not.

### 5.5 Fuzzy co-clustering

So far a row either belongs to a block or does not. Membership is often a matter of degree. A document belongs mostly to one topic and a little to another, a keyword is more or less typical of a topic, a reader borrows mostly crime novels and sometimes romance. Fuzzy co-clustering keeps such degrees instead of rounding them away.

Fuzzy clustering replaces the crisp assignment of an object to a cluster by a membership uci∈[0,1] with ∑ ⁡cuci=1 [[60](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@bezdek:1981)]; the fuzzyclust toolbox of our group covers the classic algorithms for objects described by vectors. For co-occurrence data the two dimensions play different roles. The objects (documents, samples) are partitioned: each spreads a unit of membership over the clusters. The items (words, genes) are not partitioned but weighted: every cluster gives each item a typicalitywcj≥0 with ∑ ⁡jwcj=1, which says how characteristic the item is of the cluster. A word can be typical of several topics, and most words are typical of none.

The two kinds of weight meet in the aggregation degree of a cluster,

| ∑i∑juciwcjrij, | (5.2) |
|---|---|

where rij is the normalised co-occurrence of object i and item j. It is large when the objects of the cluster co-occur with the typical items of the cluster. Maximising it alone would give crisp memberships and put all typicality on one item; the methods differ in the regulariser that keeps the solution fuzzy.

#### 5.5.1 FCCM and Fuzzy CoDoK

Oh, Honda and Ichihashi proposed fuzzy clustering for co-occurrence matrices (FCCM) with entropy regularisation [[61](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@oh:2001)]:

| max⁡U,W∑c∑i,juciwcjrij−λu∑c,iucilog⁡uci−λw∑c,jwcjlog⁡wcj. | (5.3) |
|---|---|

The Lagrangian conditions give closed-form updates of softmax type,

| uci=exp⁡(1λu∑jwcjrij)∑c′exp⁡(1λu∑jwc′jrij),wcj=exp⁡(1λw∑iucirij)∑j′exp⁡(1λw∑iucirij′), | (5.4) |
|---|---|

which are applied in turn (algorithm [5.3]). The updates have an intuitive reading: an object’s membership in a cluster grows exponentially with how much it co-occurs with the typical items of the cluster, and an item’s typicality grows exponentially with how much it co-occurs with the members of the cluster. The parameters λu and λw set the fuzziness: as they approach zero the memberships become crisp, as they grow they become uniform.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web30x.svg)



Example 5.6: A reader between two groups

Task. Add a tenth reader to the loan table of example [3.1](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-33001r1), who borrows crime, romance, thriller and drama, and fit FCCM with three clusters.

```
loans = np.array(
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
        [3, 3, 2, 0, 3, 0],
    ],
    float,
)  # reader 9 reads crime and romance
genres = ["crime", "romance", "thriller", "science", "drama", "history"]
fc = bk.FCCM(
    n_clusters=3, lambda_u=0.3, lambda_w=0.3, random_state=0
).fit(loans)
print(
    pd.DataFrame(
        fc.object_memberships_.round(2),
        index=[f"reader {i}" for i in range(10)],
    )
)
print(pd.DataFrame(fc.mode_weights_[0].round(2), index=genres))

```

Example 06_factors/plot_00_factor_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/06_factors/plot_00_factor_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/06_factors/plot_00_factor_steps.ipynb)

Results. The nine original readers get a membership of 0.99 or 1.00 in their own cluster. Reader 9 gets 0.67 in the romance–drama cluster and 0.33 in the crime–thriller cluster (fig. [5.1], right). The typicalities describe the clusters: romance and drama share the first cluster (0.50 each), crime (0.54) and thriller (0.46) the second, and science dominates the third (0.81) over history (0.19): the cluster’s readers borrowed slightly more science (15 loans) than history (12), and the exponential of the update amplifies the difference.

Lesson. Memberships expose objects that mix groups, which a crisp co-clustering would assign to one group without a trace of doubt; typicalities rank the items of a cluster by how characteristic they are.

Kummamuru, Dhawale and Krishnapuram’s Fuzzy CoDoK uses a quadratic (Gini) regulariser instead of the entropy [[62](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kummamuru:2003)]; its updates are linear in the aggregation and are clipped at zero, so it can give an item a typicality of exactly zero.

Honda, Suzuki, Ubukata and Notsu generalised both methods to three-mode data, for example customers × products × time [[63](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@honda:2017)]: the first mode is partitioned, and each further mode gets its own typicalities, so the aggregation degree becomes ∑ ⁡uciwcj(2)wck(3)rijk. The package implements the same model for any number of modes. Two details make the methods easier to use than their original descriptions. The regularisation weights are scale-free by default (scale_lambda=True): they are multiplied by the spread of the aggregation degrees, so the same λ gives similar fuzziness on data of any size. And the memberships are initialised from a k-means partition of the objects rather than at random, which avoids the poor local optima that random starts often reach in three or more modes.

#### 5.5.2 Mixed objects



Example 5.7: Mixed objects in a count matrix

Task. A simulated 120×60 count matrix has three groups of objects and three groups of items, Poisson counts of mean 1.8 where an object group meets its item group and 0.15 elsewhere. Twenty objects are mixed: their rates are the average of their own group and the next one. Do the memberships reveal them?

```
zr, zc = rng.permutation(np.arange(120) % 3), rng.permutation(
    np.arange(60) % 3
)
rate = np.where(zr[:, None] == zc[None, :], 1.8, 0.15)
mixed = rng.choice(
    120, 20, replace=False
)  # 20 objects share two clusters
other = (zr[mixed] + 1) % 3
rate[mixed] = 0.5 * rate[mixed] + 0.5 * np.where(
    other[:, None] == zc[None, :], 1.8, 0.15
)
X = rng.poisson(rate).astype(float)
fccm = bk.FCCM(
    n_clusters=3, lambda_u=0.3, lambda_w=0.3, random_state=0
).fit(X)
U = fccm.object_memberships_
pure = np.setdiff1d(np.arange(120), mixed)
print(
    "ARI of the pure objects:",
    round(ari(zr[pure], U[pure].argmax(1)), 2),
)
print(
    "mean largest membership: pure",
    U[pure].max(1).mean().round(2),
    " mixed",
    U[mixed].max(1).mean().round(2),
)

```

Example 07_fuzzy/plot_01_fuzzy:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/07_fuzzy/plot_01_fuzzy.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/07_fuzzy/plot_01_fuzzy.ipynb)

Results. FCCM with λu=λw=0.3 assigns all pure objects correctly (adjusted Rand index 1.0), with a mean largest membership of 0.99; the mixed objects have a mean largest membership of 0.71, so their double nature is visible in the memberships (fig. [5.3], left). A crisp co-clustering would have assigned them to one group without a trace of doubt.

![Figure 5.3](https://complexsystemsintelligence.github.io/biclustkit/book/figures/07_fuzzy/plot_01_fuzzy_1.png)

Figure 5.3. Left: FCCM memberships of the objects, sorted by cluster and membership; the triangles mark the mixed objects, whose largest membership is clearly lower. Middle: a matrix with three fuzzy blocks. Right: the row and column memberships of the first fuzzy MDMBC block (example [6.8](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-83013r8)), sorted.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/07_fuzzy/plot_01_fuzzy.ipynb)[Example `plot_01_fuzzy.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/07_fuzzy/plot_01_fuzzy.html)

Lesson. The size of the largest membership is a diagnostic: values near one mark typical objects, intermediate values mark objects between groups.



Example 5.8: Three modes

Task. Recover the groups of a simulated three-mode array of 60×30×12 counts with three planted co-clusters.

```
za, zb, zc3 = (rng.permutation(np.arange(n) % 3) for n in (60, 30, 12))
lam = np.where(
    (za[:, None, None] == zb[None, :, None])
    & (zb[None, :, None] == zc3[None, None, :]),
    2.0,
    0.2,
)
T = rng.poisson(lam).astype(float)
fm3 = bk.FCCM(n_clusters=3, random_state=0).fit(T)
codok = bk.FuzzyCoDoK(n_clusters=3, random_state=0).fit(T)
for name, m in [("FCCM", fm3), ("FuzzyCoDoK", codok)]:
    print(
        f"{name:10s} ARI objects",
        round(ari(za, m.object_memberships_.argmax(1)), 2),
        " ARI second mode",
        round(ari(zb, m.mode_weights_[0].argmax(1)), 2),
    )

```

Example 07_fuzzy/plot_01_fuzzy:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/07_fuzzy/plot_01_fuzzy.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/07_fuzzy/plot_01_fuzzy.ipynb)

Results. On this array of 60×30×12 counts with three planted co-clusters, Fuzzy CoDoK recovers the groups of the objects and of the second mode exactly; FCCM recovers the second mode exactly and the objects with an adjusted Rand index of 0.85.

Lesson. The typicalities of the further modes extend co-clustering to arrays without any change in the logic of the method; the quadratic regulariser of Fuzzy CoDoK, which allows typicalities of exactly zero, is the more robust of the two here.

Fuzzy or crisp

Use FCCM or Fuzzy CoDoK when every object should belong to some group and the question is how strongly; start with λ between 0.1 and 0.5 and look at the distribution of the largest memberships. When blocks are islands in a background and their boundaries are uncertain, use the fuzzy MDMBC of section [6.4](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-830006.4).

In a nutshell: Factors, selection and fuzzy blocks

- Overlapping multiplicative biclusters are a factor model with sparse loadings and sparse factors; dense singular vectors span the right space but mix the blocks.
- FABIA uses Laplace priors and fits all factors jointly by variational EM; the sparse SVD fits adaptive-lasso layers one at a time, with the penalty chosen by BIC, and can add stability selection. Greedy rank-one layers merge overlapping blocks whose union is nearly rank one; joint factor models separate them.
- From many candidate blocks, remove the contained ones, merge fragments, and select by greedy tiling or by minimum description length, which weighs every tile against the cells it explains.
- Fuzzy co-clustering partitions the objects with memberships and weights the items with typicalities; FCCM regularises with entropy, Fuzzy CoDoK quadratically; both extend to any number of modes.

All methods so far work on a single matrix. Many data sets have more dimensions — genes, samples and time; universities, indicators, fields and periods — or consist of several tables that share some of their dimensions. The third part of the book moves to such data, starting with blocks in arrays of any order.

### Exercises



1.
Fit FABIA with five factors to the example of example [5.3]. What do the two extra factors capture, and how can their information content tell them apart?

2.
Plant three disjoint blocks and compare the sparse SVD with and without stability selection at noise levels 0.5, 1 and 2.

3.
Show that greedy tiling covers at least 1−1∕e of the area of the best k-tiling. (Hint: the covered area is a monotone submodular function of the tile set.)

4.
Change the cell cost of mdl_tiling to 2log ⁡2(nm). How does the number of tiles change on the toy matrix and on example [5.5], and why?

5.
Derive the update of uci in FCCM from ([5.3]) with a Lagrange multiplier for ∑ ⁡cuci=1.

6.
Run FCCM on the mixed-object example with λu∈{0.1,0.3,1,3} and plot the mean largest membership of the pure and the mixed objects. Which value separates them best?
