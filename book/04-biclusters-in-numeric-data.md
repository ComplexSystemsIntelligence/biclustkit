# 4 Biclusters in numeric data

> Most biclustering algorithms were written for numeric matrices, above all gene expression.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html

## Chapter 4
Biclusters in numeric data

Most biclustering algorithms were written for numeric matrices, above all gene expression. This chapter presents the classic ones by the pattern they look for: Cheng and Church for low residue, the iterative signature algorithm and large average submatrices for high levels, the plaid model for additive layers, xMotifs and QUBIC for conserved states, and UniBic for preserved order. Every algorithm is first traced step by step on a small simulated matrix whose block is known, so that the reader can follow each deletion, iteration and score by hand; on larger planted data the methods then behave very differently, and the reasons are instructive.

| Data | A numeric matrix: expression values, ratings, measurements |
|---|---|
| Question | Which groups of rows have a common pattern on which groups of columns? |
| Input | A real matrix, usually standardised; for the state methods a discretized one |
| Result | Overlapping biclusters with their scores |
| In biclustkit | ChengChurch, ISA, LAS, Plaid, XMotifs, QUBIC, UniBic |
|  |

Figure [4.1] previews the five search strategies of the chapter. They differ less in their mathematics than in the question they put to a candidate block: is it coherent, is it high, does it explain the data, does it repeat a state, or does it repeat an order?

![Figure 4.1](https://complexsystemsintelligence.github.io/biclustkit/book/main_web22x.svg)

Figure 4.1. Five search strategies for numeric biclusters: greedy deletion and addition under a residue bound, alternating signatures, additive layers, conserved discrete states and preserved order.

### 4.1 Low residue: Cheng and Church

Gene expression experiments of the late 1990s measured thousands of genes under dozens of conditions, and biologists looked for genes that respond alike: rise together and fall together, even if one gene is always expressed at a higher level than another. Cheng and Church turned this idea into the additive pattern of section [1.3.2](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-100001.3.2) and into a measure of how far a submatrix is from it, the mean squared residue H of ([1.1](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-11002r1)) [[1](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@cheng:2000)]. A δ-bicluster is a submatrix with H≤δ. Finding the largest one is NP-hard, so they proposed a greedy procedure that starts from the whole matrix and deletes rows and columns until the residue is small enough.

The procedure rests on the contributions of single rows and columns to the residue. For the current submatrix (R,C) the row residue of row i and the column residue of column j are the means of the squared residuals in that row and column,

| d(i)=1\|C\|∑j∈Crij2,e(j)=1\|R\|∑i∈Rrij2,rij=xij−xiC−xRj+xRC, | (4.1) |
|---|---|

and H is their mean. A row with a large d(i) does not follow the common pattern, and removing it lowers H. The algorithm has three phases (algorithm [4.1]).

Multiple deletion.

As long as the matrix is large, all rows with d(i)>αH are removed at once, then all columns with e(j)>αH, with a factor α>1. This removes the clearly deviating rows and columns quickly.

Single deletion.

Then the row or column with the largest residue is removed, one at a time, and the residues are recomputed, until H≤δ.

Addition.

Finally, rows and columns that were deleted but fit the pattern of the final submatrix — their residue with respect to it is at most H — are added back, first columns, then rows; optionally also rows that follow the pattern with the opposite sign, xij≈−xiC+xRj−xRC, as genes do when they are repressed by the same regulator that activates others.

A found bicluster is masked with random values before the next search, so that the next run finds a different one.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web23x.svg)



Example 4.1: Cheng and Church step by step

Task. The simulated daily returns of 12 shares over 10 days contain one additive block: five shares of one sector move together on five days of sector news, each at its own level. Find the block by deletion and addition with δ=0.1.

```
# simulated daily returns (%) of 12 shares over 10 days: shares
# 1, 3, 4, 7, 10 move together on days 0, 2, 5, 6, 8, each at its
# own level (an additive block)
rng = np.random.default_rng(3)
X = rng.normal(0, 2, (12, 10))
R0, C0 = [1, 3, 4, 7, 10], [0, 2, 5, 6, 8]
share = np.array([0.0, 1.5, -1.0, 0.5, -0.5])
day = np.array([1.5, -1.5, 0.5, -0.5, 1.0])
X[np.ix_(R0, C0)] = (
    share[:, None] + day[None, :] + rng.normal(0, 0.1, (5, 5))
)
X = X.round(1)

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

Computation. The residue and the row and column residues ([4.1]) take three lines:

```
def residues(X, rows, cols):
    """Mean squared residue H and the row and column residues."""
    S = X[np.ix_(rows, cols)]
    r = (
        S
        - S.mean(1, keepdims=True)
        - S.mean(0, keepdims=True)
        + S.mean()
    )
    return (r**2).mean(), (r**2).mean(1), (r**2).mean(0)

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

Single deletion removes the worst row or column until H≤δ; the matrix is small, so the multiple deletion phase is skipped:

```
rows, cols, delta = list(range(12)), list(range(10)), 0.1
H, d, e = residues(X, rows, cols)
print(f"start: {len(rows)} x {len(cols)}, H = {H:.2f}")
while H > delta:  # single node deletion
    if d.max() >= e.max():
        k = rows.pop(int(d.argmax()))
        what = f"row {k}"
    else:
        k = cols.pop(int(e.argmax()))
        what = f"column {k}"
    H, d, e = residues(X, rows, cols)
    print(f"remove {what:9s} -> {len(rows)} x {len(cols)}, H = {H:.3f}")

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

Then the deleted columns and rows are tried for addition, and the result is compared with the estimator of the package:

```
S = X[np.ix_(rows, cols)]
for j in sorted(set(range(10)) - set(cols)):  # node addition: columns
    c = X[rows, j]
    e_j = ((c - S.mean(1) - c.mean() + S.mean()) ** 2).mean()
    print(f"column {j}: residue {e_j:.2f}", "add" if e_j <= H else "")
    if e_j <= H:
        cols.append(j)
S = X[np.ix_(rows, sorted(cols))]
for i in sorted(set(range(12)) - set(rows)):  # node addition: rows
    r = X[i, sorted(cols)]
    d_i = ((r - r.mean() - S.mean(0) + S.mean()) ** 2).mean()
    print(f"row {i}: residue {d_i:.2f}", "add" if d_i <= H else "")
    if d_i <= H:
        rows.append(i)
print("bicluster:", sorted(rows), sorted(cols))

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

```
cc = bk.ChengChurch(n_blocks=1, delta=0.1, random_state=0).fit(X)
r, c = cc.blocks_[0].indices()
print("ChengChurch:", r.tolist(), c.tolist())

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

![Figure 4.2](https://complexsystemsintelligence.github.io/biclustkit/book/figures/05_numeric/plot_00_numeric_steps_1.png)

Figure 4.2. Left: the simulated returns of 12 shares over 10 days. Middle: the five shares of the block on its five days, parallel lines at different levels — the additive pattern. Right: the matrix with a block of high level used for LAS, ISA, Plaid and QUBIC.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)[Example `plot_00_numeric_steps.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)

Results. The residue of the whole matrix is 3.79. The deletion removes column 9 first, the day on which the returns deviate most from the additive fit, then rows 6, 11 and 0, and continues until, after twelve deletions, the 5×5 submatrix of shares 1, 3, 4, 7, 10 and days 0, 2, 5, 6, 8 remains with H=0.009. In the addition phase the residue of every deleted column (1.32 and more) and row (3.33 and more) with respect to the block is far above 0.009, so nothing is added. The bicluster is the planted block, and ChengChurch returns the same.

Lesson. The residue rewards the shape of a pattern, not its level: the block shares move by different amounts but in parallel (fig. [4.2], middle), and the deletion strips away everything that is not parallel to them. It works here because the background varies more than the block does; example [4.6] shows what happens otherwise.

The procedure reflects its origin. On the yeast cell-cycle data of section [10.1](https://complexsystemsintelligence.github.io/biclustkit/book/10-genes-and-cancer.html#x13-12200010.1), with δ=300 on integer-scaled log ratios, it finds large groups of genes with a common shape over many time points, as in the original paper. On data in which the blocks are islands of a different level in a noisy background, it fails in a characteristic way, shown in section [4.6].

### 4.2 High level: ISA and LAS

The iterative signature algorithm (ISA) of Bergmann, Ihmels and Barkai looks for transcription modules: sets of genes that are strongly expressed together under a set of conditions [[46](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@ihmels:2002), [47](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@bergmann:2003)]. The data are standardised twice, once per row (Er) and once per column (Ec). The idea is a pair of signatures. A set of genes defines a signature over the conditions: the average of the genes in each condition. The conditions in which this signature is unusually high are the ones in which the genes are active together. Conversely, a set of conditions defines a signature over the genes, and the genes that are unusually high in it are the ones active in those conditions. A module is a pair of a gene set and a condition set that define each other in this way, a fixed point of the two maps. Formally, starting from a random set of rows r (an indicator vector), the column score ErTr is thresholded at thr_col standard deviations above its mean to get a column set c, the row score Ecc is thresholded at thr_row to get a new row set, and the two steps alternate until the sets stop changing (algorithm [4.2]). Many random seeds give many modules, of which the duplicates are removed. The thresholds set the resolution: low thresholds give large, loose modules, high thresholds small, tight ones. The two standardisations matter: the column scores use row-standardised data, so that every gene counts equally whatever its overall level, and the row scores use column-standardised data, so that every condition counts equally. The construction resembles the closure of section [2.1.1](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-180002.1.1): a set of rows is mapped to its columns and back, with “high” in place of “one”.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web24x.svg)

Large average submatrices (LAS) of Shabalin et al. score a k×l submatrix of a standardised matrix by how improbable its average τ is under pure noise, with a Bonferroni correction for the number of submatrices of that size [[48](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@shabalin:2009)]:

| S(R,C)=−log⁡[(nk)(ml)Φ(−τkl)]. | (4.2) |
|---|---|

Read from the inside out, the score has a simple meaning. The average of kl independent standard normal cells is normal with standard deviation 1∕kl, so Φ(−τkl) is the probability that one random k×l submatrix has an average of at least τ. There are (nk)(ml) such submatrices, and their number times the probability bounds the chance that any of them reaches τ; the score is the negative logarithm of this bound. A large score is therefore strong evidence against noise. The score balances size against level: a large block with a modest mean and a small block with a large mean can score the same, and a single cell, however high, scores little because there are nm cells to choose from. The search alternates between the best rows for the current columns and the best columns for the current rows — for fixed columns, the best rows of a given number are simply those with the largest sums over the columns, and the best number is found by trying all — from random starts; the best block is subtracted (its mean is removed from its cells) and the search is repeated.



Example 4.2: The signature and the score of a high block

Task. A simulated 12×10 matrix of standard normal noise contains a 4×4 block of mean 2.5 in rows 0, 2, 5, 9 and columns 1, 3, 4, 8 (fig. [4.2], right). How does the LAS score rate the block and its neighbours, and how does ISA reach it from a poor seed?

```
# simulated: 12 x 10 standard normal noise with a 4 x 4 block of mean 2.5
rng = np.random.default_rng(1)
Y = rng.normal(0, 1, (12, 10)).round(1)
R1, C1 = [0, 2, 5, 9], [1, 3, 4, 8]
Y[np.ix_(R1, C1)] += 2.5

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

Computation. The LAS score of four candidate submatrices is computed by its formula:

```
def las_score(Y, rows, cols):
    """LAS score of a submatrix of standard normal data."""
    n, m = Y.shape
    k, l = len(rows), len(cols)
    tau = Y[np.ix_(rows, cols)].mean()
    log_binom = (
        gammaln(n + 1)
        - gammaln(k + 1)
        - gammaln(n - k + 1)
        + gammaln(m + 1)
        - gammaln(l + 1)
        - gammaln(m - l + 1)
    )
    return -(log_binom + norm.logcdf(-tau * np.sqrt(k * l)))


for name, rr, cc_ in [
    ("planted 4 x 4", R1, C1),
    ("two of its rows", R1[:2], C1),
    ("plus two noise rows", R1 + [3, 7], C1),
    ("one cell", R1[:1], C1[:1]),
]:
    print(
        f"{name:20s} mean {Y[np.ix_(rr, cc_)].mean():5.2f}"
        f"  score {las_score(Y, rr, cc_):6.2f}"
    )

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

ISA starts from the seed rows 0, 4 and 9 — two of them in the block, one not — with thresholds of 0.5 standard deviations, low because the matrix is tiny:

```
Er = (Y - Y.mean(1, keepdims=True)) / Y.std(1, keepdims=True)
Ec = (Y - Y.mean(0, keepdims=True)) / Y.std(0, keepdims=True)


def above(score, t):
    """Indices whose score is t standard deviations above the mean."""
    return np.flatnonzero(score > score.mean() + t * score.std())


rows = np.array([0, 4, 9])  # a random seed of rows
for it in range(5):
    cols = above(Er[rows].mean(0), 0.5)  # columns high on the rows
    new = above(Ec[:, cols].mean(1), 0.5)  # rows high on the columns
    print(
        f"iteration {it}: columns {cols.tolist()}, rows {new.tolist()}"
    )
    if set(new) == set(rows):
        break
    rows = new

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

Results. The planted block has the mean 2.32 and the score 34.6. Two of its rows have a slightly higher mean, 2.38, but only half the cells, and the score falls to 15.9; adding two noise rows lowers the mean to 1.65 and the score to 23.4; the single highest cell, with the value 3.30, scores 2.9. The block wins because it combines level and size. ISA reaches the block in two iterations: the seed rows make columns 1, 4 and 8 stand out, these columns bring in exactly the four block rows (row 4 drops out), and the four rows add column 3. The next iteration returns the same sets, a fixed point.

Lesson. LAS asks how unlikely a block is under noise, which trades level against size automatically; ISA asks for a pair of sets that select each other, which corrects a poor seed in a few steps. Both look for high blocks and need standardised data.

### 4.3 Additive layers: the plaid model

Lazzeroni and Owen modelled the matrix as a sum of overlapping layers [[49](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@lazzeroni:2002)]:

| xij=∑k=0K(μk+αik+βjk)ρikκjk+𝜀ij, | (4.3) |
|---|---|

where layer 0 is the background, ρik,κjk∈{0,1} say whether row i and column j belong to layer k, and each layer is an additive block. The layers are fitted one at a time to the residual of the previous ones. Turner, Bailey and Krzanowski replaced the original continuous relaxation of ρ and κ by binary least squares, which is faster and more accurate [[50](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@turner:2005)]. A layer is kept only if its sum of squares exceeds that of the best layer fitted to row-wise permutations of the residual, a permutation test built into the search; rows and columns that explain too little of the layer’s variance are released from it. Because the layers add up, overlapping blocks are represented correctly: a cell in two blocks carries the sum of both effects.

Fitting one layer alternates two steps (algorithm [4.3]). With the members fixed, the layer parameters are the obvious means: μk is the mean of the residual in the layer’s cells, αik the mean of row i minus μk, βjk the mean of column j minus μk. With the parameters fixed, a row joins the layer if including it reduces the sum of squared residuals, that is if its cells are closer to μk+αik+βjk than to zero, and similarly a column. The layer starts from a seed, for example the rows and columns with the largest values in the leading singular vectors of the residual, and the two steps are repeated until the members stop changing.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web25x.svg)



Example 4.3: One plaid layer

Task. Fit one plaid layer to the matrix of example [4.2].

```
plaid = bk.Plaid(n_blocks=1, random_state=0).fit(Y)
layer = plaid.blocks_[0]
r, c = layer.indices()
print("layer rows", r.tolist(), "columns", c.tolist())
print(
    "mu",
    round(layer.info["mu"], 2),
    " alpha",
    layer.info["alpha"].round(2),
    " beta",
    layer.info["beta"].round(2),
)

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

Results. The layer contains the four block columns and the four block rows, plus row 10. Its mean is 1.8, the row effects of the block rows are between −0.03 and 0.62, and row 10 enters with the effect −0.93: its cells in the block columns are positive but low, and with its effect the additive fit is still better than zero.

Lesson. A layer is an additive block with explicit parameters, so its members can be judged by their effects; a row with a large negative effect, like row 10 here, is a weak member that a stricter release threshold would remove.

### 4.4 Conserved states: xMotifs and QUBIC

Measurements of different genes or sensors are often not comparable in value, but they can be compared in state: high, normal or low relative to their own range. Two methods build biclusters from such states.

Murali and Kasif’s xMotifs look for conserved gene expression motifs: genes that are in the same discrete state (for example “high”) across a subset of samples [[32](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@murali:2003)]. The data are discretized first (section [2.6.1](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-270002.6.1)). For a random seed sample and a random small set of further samples, the genes whose state is the same on all of them are collected, and the samples on which all these genes keep that state form the motif; many random sets are tried and the largest motif is reported, its genes removed, and the search repeated. The random small sets serve as witnesses: if a motif exists, a few of its samples, drawn at random, already pin down its genes, and the more samples are drawn, the fewer chance genes survive.

QUBIC of Li et al. codes every row qualitatively: values in its lowest q quantile become −1, in its highest q quantile +1, the rest 0 [[33](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@li:2009:qubic)]. Seeds are pairs of rows that share many equal non-zero labels; a seed grows by adding the row that keeps the block largest, as long as a share consistency of the cells of every column agree. The quantile q must be at least as large as the share of a row’s columns that belong to a block, or the block columns cannot all carry the label. Algorithm [4.4] summarises the procedure.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web26x.svg)



Example 4.4: States need a large enough quantile

Task. Code the rows of the matrix of example [4.2] in up states with q=0.3 and q=0.4, and count for every pair of rows the columns on which both are up. Do the block rows stand out as seeds?

```
for q in (0.3, 0.4):  # lowest and highest share q of each row
    hi = np.quantile(Y, 1 - q, axis=1, keepdims=True)
    up = Y >= hi  # the "+1" state of QUBIC
    pairs = {
        (i, j): int((up[i] & up[j]).sum())
        for i in range(12)
        for j in range(i + 1, 12)
    }
    block = [
        pairs[p]
        for p in [(0, 2), (0, 5), (0, 9), (2, 5), (2, 9), (5, 9)]
    ]
    print(
        f"q = {q}: block pairs share {block} up-columns;"
        f" best pairs {sorted(pairs.items(), key=lambda t: -t[1])[:3]}"
    )

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

Results. With q=0.3 every row has three up-columns out of ten, but the block has four columns; the pairs of block rows share only two or three of them, and the best pairs include two noise pairs, (0,10) and (3,7). With q=0.4 every row has four up-columns, the block pairs share three or four, and three of the four best pairs are block pairs.

Lesson. The quantile caps the number of columns a row can contribute to a bicluster; set it at least as large as the share of the columns a block is expected to span, and let the consistency condition of the growth step remove the chance seeds.

### 4.5 Preserved order: UniBic

Sometimes neither the level nor the shape of a profile matters, only its direction: a group of genes whose expression rises over the same stages of a process, each at its own speed. An order-preserving submatrix is a set of rows that rank a set of columns in the same order [[18](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@bendor:2003)]. UniBic of Wang et al. finds such blocks through the longest common subsequence (LCS) of the column orders of two rows [[51](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@wang:2016:unibic)]: if each row is written as the sequence of its columns sorted by value, the LCS of two rows is the longest list of columns that both rows rank in the same order. For seed pairs of rows the LCS gives a column pattern, and the bicluster collects the rows that follow the pattern on at least a share consistency of its columns. The package computes the LCS of two permutations through a longest increasing subsequence, in O(mlog ⁡m) time, ranks all seed pairs by the length of their LCS, and extends the best patterns by consistent columns.



Example 4.5: A common subsequence of two rows

Task. Two rows rank nine columns. Which columns do both rows rank in the same order?

```
# simulated: two rows that share part of their ranking of nine columns
u = np.array([0.2, 1.0, 0.5, 2.0, -0.3, 0.9, 3.1, 0.1, 4.0])
v = np.array([1.5, 0.1, 2.2, 0.8, 0.4, -0.5, 1.2, 3.0, 2.9])
ou, ov = np.argsort(u), np.argsort(v)  # columns from lowest to highest
print("order of u:", ou.tolist())
print("order of v:", ov.tolist())
pos_v = np.empty(9, int)
pos_v[ov] = np.arange(9)
print("LCS:", bk.models.numeric.lcs_order(ou, pos_v).tolist())

```

Example 05_numeric/plot_00_numeric_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_00_numeric_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_00_numeric_steps.ipynb)

Results. Row u orders the columns from lowest to highest as 4, 7, 0, 2, 5, 1, 3, 6, 8, row v as 5, 1, 4, 3, 6, 0, 2, 8, 7. The longest list of columns that appears in this order in both sequences — not necessarily adjacent — is 5, 1, 3, 6, 8: on these five columns the two rows rise together. To compute it, the positions of u’s order are written in v’s ranking and the longest increasing run of positions is found by patience sorting, in O(mlog ⁡m) time.

Lesson. Two rows suffice to propose an order pattern; UniBic then collects all rows that follow it on most of its columns.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web27x.svg)

### 4.6 Seven methods on the same data

The small examples showed how each algorithm works. On larger data with known blocks the methods can be compared, and the comparison reveals what each of them really assumes.



Example 4.6: Seven methods on planted blocks

Task. Three disjoint blocks with the mean 2.5 and noise 0.5 are planted in a simulated 150×60 standard normal matrix, once as constant blocks and once as additive blocks with row and column effects. Which methods find them?

Computation. Each method is run with three blocks where it needs a number; xMotifs receives the data discretized into three equal-frequency levels per column.

```
methods = {
    "ChengChurch": lambda: bk.ChengChurch(
        n_blocks=3, delta=0.3, random_state=0
    ),
    "ISA": lambda: bk.ISA(random_state=0),
    "Plaid": lambda: bk.Plaid(n_blocks=3, random_state=0),
    "xMotifs": lambda: bk.XMotifs(
        n_blocks=3, n_seeds=30, n_sets=200, set_size=4, random_state=0
    ),
    "LAS": lambda: bk.LAS(n_blocks=3, random_state=0),
}
rows, fitted = , {}
for kind in ("constant", "additive"):
    X, truth = bk.datasets.make_planted_blocks(
        (150, 60),
        n_blocks=3,
        kind=kind,
        signal=2.5,
        noise=0.5,
        overlap=False,
        random_state=7,
    )
    for name, make in methods.items():
        # xMotifs works on discrete states: the low, middle and high third
        # of a column
        Xin = (
            bk.Discretizer(n_bins=3).fit_transform(X)
            if name == "xMotifs"
            else X
        )
        model = make().fit(Xin)
        fitted[kind, name] = (X, model)
        rep = bk.metrics.external_report(model.blocks_, truth)
        rows.append(
            {
                "kind": kind,
                "method": name,
                "blocks": rep["n_found"],
                "recovery": rep["recovery"],
                "relevance": rep["relevance"],
            }
        )
res = pd.DataFrame(rows)
table = res.pivot(
    index="method", columns="kind", values=["recovery", "relevance"]
)
print(table.round(2))

```

Example 05_numeric/plot_01_numeric:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_01_numeric.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_01_numeric.ipynb)

Results. The table shows three groups. ISA, LAS and Plaid find the three blocks almost exactly, with recovery and relevance between 0.99 and 1.00 on both kinds of data. xMotifs finds a third of them (recovery 0.32–0.33): its motifs are sets of rows that share a state on a few columns, and with three levels a third of all cells are “high”, so chance motifs compete with the real ones. Cheng and Church find nothing of the planted blocks (recovery 0.00), although the residue of each planted block, about 0.24, is below the limit δ=0.3:

```
X, model = fitted["additive", "ChengChurch"]
for b in list(model.blocks_) + list(
    bk.datasets.make_planted_blocks(
        (150, 60),
        n_blocks=3,
        kind="additive",
        signal=2.5,
        noise=0.5,
        overlap=False,
        random_state=7,
    )[1]
):
    print(
        b.shape,
        "MSR",
        round(bk.metrics.msr(b, X), 3),
        "variance",
        round(bk.metrics.variance(b, X), 3),
    )

```

Example 05_numeric/plot_01_numeric:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_01_numeric.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_01_numeric.ipynb)

The blocks it does find are 14×16, 14×13 and 17×13 regions of the background with a residue of 0.29. The reason is the deletion phase. On the full matrix the cells with the largest residue are exactly the cells of the planted blocks, which deviate most from the row and column means; the multiple deletion therefore removes the block rows first and ends in flat background, where enough rows and columns can always be removed to push the residue of noise below any δ. The residue does not prefer high blocks to flat regions, as chapter [1](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-40001) warned. Cheng and Church work when the coherent blocks dominate the residue of the matrix, as in example [4.1] and in the expression data they were designed for; Prelić et al. found the same weakness in their benchmark [[4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006)], and so did later comparisons [[17](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@padilha:2017), [52](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@eren:2013)].

![Figure 4.3](https://complexsystemsintelligence.github.io/biclustkit/book/figures/05_numeric/plot_01_numeric_1.png)

Figure 4.3. ISA on constant blocks and Plaid on additive blocks, with rows and columns reordered by the blocks, and the profiles of the rows of the first Plaid layer, block columns first: the rows are shifted copies of each other on the block columns.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_01_numeric.ipynb)[Example `plot_01_numeric.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_01_numeric.html)

Lesson. A method finds the pattern it was built for. Methods for high blocks find high blocks; the residue of Cheng and Church rewards flatness as much as coherence, and its deletion order removes strong blocks first.



Example 4.7: Order-preserving blocks

Task. Two order-preserving blocks of 20–30 rows and 8–12 columns are planted in a simulated 120×40 matrix. Can UniBic and QUBIC find them?

```
X, truth = bk.datasets.make_planted_blocks(
    (120, 40),
    n_blocks=2,
    kind="order",
    noise=0.1,
    block_size=[(20, 30), (8, 12)],
    overlap=False,
    random_state=3,
)
print(
    [b.shape for b in truth],
    "order score of the planted blocks:",
    [round(bk.metrics.order_score(b, X), 2) for b in truth],
)

```

Example 05_numeric/plot_02_order:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_02_order.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_02_order.ipynb)

```
uni = bk.UniBic(
    n_blocks=2, min_cols=8, consistency=0.8, random_state=0
).fit(X)
qub = bk.QUBIC(n_blocks=2, q=0.25, consistency=0.9).fit(X)
for name, m in [("UniBic", uni), ("QUBIC", qub)]:
    print(
        f"{name:7s} recovery {bk.metrics.recovery(m.blocks_, truth):.2f}",
        [
            (b.shape, round(bk.metrics.order_score(b, X), 2))
            for b in m.blocks_
        ],
    )

```

Example 05_numeric/plot_02_order:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_02_order.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_02_order.ipynb)

Results. UniBic finds the first block exactly (28×10) and 15 of the 23 rows of the second, with a recovery of 0.69; every found block has an order score of at least 0.96. QUBIC, which looks for consistent up and down states rather than for a ranking, finds only fragments (recovery 0.20). On constant blocks of the same size, its own kind of pattern, it does better:

```
Xc, truth_c = bk.datasets.make_planted_blocks(
    (120, 40),
    n_blocks=2,
    kind="constant",
    signal=2.5,
    noise=0.4,
    block_size=[(20, 30), (8, 12)],
    overlap=False,
    random_state=3,
)
qc = bk.QUBIC(n_blocks=2, q=0.25, consistency=0.9).fit(Xc)
print(
    "QUBIC on constant blocks: recovery",
    round(bk.metrics.recovery(qc.blocks_, truth_c), 2),
)

```

Example 05_numeric/plot_02_order:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_02_order.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_02_order.ipynb)

Figure [4.4] shows why order is a weak pattern to the eye and a strong one to an algorithm. The rows of the first UniBic block have different levels and different slopes, and a heatmap would not group them; plotted over the block columns in their common order, every row rises. The other rows, on the same columns, go up and down at random.

![Figure 4.4](https://complexsystemsintelligence.github.io/biclustkit/book/figures/05_numeric/plot_02_order_1.png)

Figure 4.4. Left: the rows of the first UniBic block over its columns in their common order; every row rises, at its own level and slope. Right: other rows over the same columns, which go up and down at random.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/05_numeric/plot_02_order.ipynb)[Example `plot_02_order.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/05_numeric/plot_02_order.html)

Lesson. Match the method to the pattern: a trend is invisible in a heatmap and to methods that look for levels or states, and obvious to a method that compares rankings.

Choosing a numeric method

For blocks of high (or low) level, use ISA or LAS on standardised data; for overlapping blocks whose effects add up, Plaid; for trends regardless of level, UniBic; for qualitative states in noisy data, QUBIC with q above the block share. Use Cheng and Church when the coherent patterns, not the background, dominate the variability of the matrix, and compare its blocks with blocks found on shuffled data.

In a nutshell: Numeric biclusters

- Cheng and Church minimise the mean squared residue by deletion and addition; the residue does not prefer high blocks to flat background, and the deletion removes strong blocks first.
- ISA iterates thresholded row and column signatures; LAS maximises a Bonferroni-corrected significance of the block average; both find blocks of high level.
- The plaid model fits additive layers one at a time and tests each against permuted residuals; overlapping effects add up.
- xMotifs and QUBIC look for conserved discrete states; UniBic for rows that share the order of the columns, through longest common subsequences.

Table [4.1] summarises the seven methods.

Table 4.1. The numeric biclustering methods of the chapter by the pattern they look for and the way they search.

| method | pattern | search | main parameters |
|---|---|---|---|
| Cheng–Church | additive (low residue) | greedy deletion and addition | δ,α |
| ISA | high level | fixed point of two signatures | thresholdstr,tc |
| LAS | high average | alternating maximisation of a significance score | number of blocks |
| Plaid | additive layers | layer by layer, permutation test | number of layers, release |
| xMotifs | conserved discrete state | random witness samples | number of seeds and sets |
| QUBIC | consistent up/down states | growth from seed row pairs | q, consistency |
| UniBic | preserved order | longest common subsequences | consistency, minimum columns |

Each method of this chapter finds one block at a time and decides by itself which rows and columns belong to it. The next chapter takes a global view instead: it explains the whole matrix by a sum of a few factors or layers, and it chooses a few good blocks from the many that a search returns; it then relaxes the yes-or-no membership into graded memberships with fuzzy biclustering.

### Exercises



1.
Run ChengChurch on the first example with the blocks made four times larger. From which block size on does it find them?

2.
Vary the thresholds of ISA from 1 to 2.5. How do the number and the size of the modules change?

3.
Plant two overlapping additive blocks and compare Plaid with LAS. Which method estimates the cells in the overlap correctly?

4.
In example [4.1], set δ=0.5. Where does the deletion stop, and what does the addition phase add?

5.
Rerun the ISA trace of example [4.2] from the seed rows {3,7}, which contain no block row. Where does it end?

6.
Show that the LCS of two permutations of the same columns equals the longest increasing subsequence of one permutation written in the positions of the other.
