# 6 Multi-way blocks

> Data often have more than two dimensions: customers × products × weeks, genes × samples × time, universities × indicators × fields × periods.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html

## Chapter 6
Multi-way blocks

Data often have more than two dimensions: customers × products × weeks, genes × samples × time, universities × indicators × fields × periods. This chapter carries the approaches of the matrix chapters to arrays of any order, starting from the shopping baskets of the toy example followed over four weeks. For binary arrays it first enumerates the maximal all-ones sub-arrays, the closed n-sets, and shows how quickly noise fragments them; it then factorizes the array into a few Boolean rank-one blocks, which tolerates the noise. The third approach, multidimensional multiblock clustering (MDMBC) of our group, grows dense blocks from single ones under a purity constraint and tests every dimension of every block; a hill climb is traced step by step, and the fuzzy version of the method gives every member a graded membership. For numeric arrays the chapter fits a model, the tensor block model, which partitions every mode, and it carries the residue of Cheng and Church to three dimensions.

| Data | A binary or numeric array of three or more dimensions |
|---|---|
| Question | Which combinations of members of every dimension go together? |
| Input | An arrayX∈ℝn1×⋯×nN(binary, or intensities in[0,1], for most of the chapter) |
| Result | Closedn-sets; a few Boolean blocks; dense, possibly overlapping and fuzzy blocks with tests per dimension; groups of every mode with block means |
| In biclustkit | ClosedNSets, BooleanCP, WalkNMerge, MDMBC, FuzzyMDMBC, TensorBlockModel, DeltaTrimax |
|  |

Figure [6.1] shows the three approaches side by side on one three-way block.

![Figure 6.1](https://complexsystemsintelligence.github.io/biclustkit/book/main_web31x.svg)

Figure 6.1. Three approaches to blocks of a three-way array: enumeration lists every complete block, factorization explains the array by a few blocks, and the tensor block model partitions every mode. MDMBC (section [6.3]) sits between the first two: it looks for dense rather than complete blocks, without fixing their number.

### 6.1 Closed n-sets

An N-ary relation is a binary array B with N dimensions. An n-set is a tuple (M1,…,MN) of subsets of the index sets, and it is all-ones when every cell B[i1,…,iN] with id∈Md is one. It is closed when no element can be added to any of its sets without breaking the all-ones condition. For N=2 these are the closed pairs of section [2.2](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-190002.2). For N=3 they are the triadic concepts of Lehmann and Wille’s triadic concept analysis [[64](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@lehmann:1995)], mined by TRIAS in folksonomies of users, tags and resources [[65](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@jaschke:2006)]; Cerf et al. gave the general N-ary definition and the Data-Peeler algorithm [[66](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@cerf:2009)].

The two-way derivation operators have N-way counterparts. Fix the sets of all dimensions but d; the elements of dimension d that can join are those whose slice is one on the whole product of the other sets. A tuple is closed when, for every d, Md is exactly this set. Unlike the two-way case, the closed n-sets do not form a lattice in general, but they share the property that matters for enumeration: every all-ones n-set is contained in at least one closed one, so listing the closed ones lists every maximal pattern.



Example 6.1: Shopping baskets over four weeks

Task. The eight customers of example [1.1](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-5001r1) are followed for four weeks. Their baskets are the same as in the toy matrix, except that nobody buys breakfast in week 3, Bence skips bread in week 1 and Feri skips coffee in week 2. Which complete blocks of customers, products and weeks does the array contain?

```
B2, _ = bk.datasets.make_toy()
T = np.stack([B2, B2, B2, B2], axis=2).astype(int)  # 8 x 6 x 4 weeks
T[:4, :3, 3] = 0  # week 3: no breakfast block
T[1, 0, 1] = 0  # Bence skipped bread in week 1
T[5, 3, 2] = 0  # Feri skipped coffee in week 2
print("ones per week:", T.sum((0, 1)))

```

Example 08_multiway/plot_00_multiway_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_00_multiway_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_00_multiway_steps.ipynb)

Computation. The closed 3-sets with at least two members in every dimension are enumerated.

```
ns = bk.ClosedNSets(min_sizes=(2, 2, 2)).fit(T)
for b in ns.blocks_:
    print([idx.tolist() for idx in b.indices()])

```

Example 08_multiway/plot_00_multiway_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_00_multiway_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_00_multiway_steps.ipynb)

![Figure 6.2](https://complexsystemsintelligence.github.io/biclustkit/book/figures/08_multiway/plot_00_multiway_steps_1.png)

Figure 6.2. The baskets of eight customers (rows) and six products (columns) in four weeks. The breakfast block is missing in week 3, and two single purchases are missing in weeks 1 and 2.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_00_multiway_steps.ipynb)[Example `plot_00_multiway_steps.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_00_multiway_steps.html)

Results. Nine closed 3-sets exist. Two missing purchases are enough to break the two blocks into overlapping pieces: the breakfast block appears as Anna, Bence, Csilla and Dani with butter and milk in weeks 0–2 (without bread, because Bence skipped it once) and with all three products in weeks 0 and 2 (without week 1); the coffee block appears in four variants, depending on whether Feri, coffee or week 2 is left out. Rows 2, 3, 7 with products 0 and 4 form a block of their own in weeks 0–2.

Lesson. Every missing cell splits a complete block, and in three dimensions the pieces can be combined in more ways than in two. Exact enumeration is the right tool for clean data and a poor one for noisy data, a fact that the larger example below confirms.

#### 6.1.1 Enumeration by peeling a dimension

Data-Peeler searches a tree in which every node keeps, for every dimension, the elements already in the set, the candidates that may still be added, and the elements excluded; a branch is cut when it cannot reach the minimum sizes, or when an excluded element could be added to every n-set of the branch, which would make them non-closed [[66](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@cerf:2009)]. The package uses a simpler scheme that reuses the fast two-way enumerator. It picks the smallest dimension d, typically the time points, levels or periods. For every subset K of its elements, the AND of the slices in K is a binary array with one dimension less, whose closed (N−1)-sets are found recursively; at two dimensions the Close-by-One enumerator of section [2.3](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-220002.3) takes over. A result (M1,…,MN−1) is closed in the full array if the set of slices that are one on its whole product is exactly K. Subsets of slices whose AND is too sparse to contain an n-set of the minimum size are pruned before the recursion, and since the AND can only lose ones when slices are added, so are all their supersets.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web32x.svg)

The number of subsets of the peeled dimension is 2nd, so the scheme suits arrays with one short dimension, which is the common case: a few time points, threshold levels, periods or replicates. The test suite of the package checks the result against a brute-force enumeration on small random arrays.



Example 6.2: Closed 3-sets with and without noise

Task. Three overlapping all-ones blocks of about 12×9×4 cells are planted in a simulated 40×30×8 binary array with background density 0.05. How many closed 3-sets of at least 3×3×2 cells are there, without noise and with noise inside the blocks?

```
X, truth = bk.datasets.make_planted_blocks(
    (40, 30, 8),
    n_blocks=3,
    kind="binary",
    noise=0.0,
    background=0.05,
    overlap=True,
    random_state=2,
    block_size=[(8, 12), (6, 10), (3, 4)],
)
t = time.perf_counter()
nsets = bk.ClosedNSets(min_sizes=(3, 3, 2)).fit(X).blocks_
print(
    len(nsets),
    "closed 3-sets in",
    round(time.perf_counter() - t, 2),
    "s",
)
print("planted:", [b.shape for b in truth])
print("largest:", [b.shape for b in nsets.sorted("size")[:5]])
print("recovery", round(bk.metrics.recovery(nsets, truth), 2))

```

Example 08_multiway/plot_01_closed_nsets:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_01_closed_nsets.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_01_closed_nsets.ipynb)

Results. Without noise, 19 closed 3-sets of at least 3×3×2 cells exist, found in a few hundredths of a second. The three largest are the planted blocks, and the recovery is 1.0. The other sixteen are the overlaps of the planted blocks, which are closed in their own right (9×10×2, 8×11×2 and smaller), and a few chance blocks of the background. Figure [6.3] shows the array summed over the slices of the largest block, with the three largest 3-sets projected onto the rows and columns, and the density of every slice; the slices of the block are not the densest ones, which is why the slices cannot be chosen by their density alone.

![Figure 6.3](https://complexsystemsintelligence.github.io/biclustkit/book/figures/08_multiway/plot_01_closed_nsets_1.png)

Figure 6.3. Left: the array summed over the slices of the largest closed 3-set, rows and columns reordered, with the three largest 3-sets. Right: the density of the slices; the slices of the largest 3-set (blue) are not the densest ones.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_01_closed_nsets.ipynb)[Example `plot_01_closed_nsets.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_01_closed_nsets.html)

The weakness of exact enumeration, already seen in two dimensions, is stronger in three:

```
for noise in (0.0, 0.05, 0.1):
    Xn = bk.datasets.make_planted_blocks(
        (40, 30, 8),
        n_blocks=3,
        kind="binary",
        noise=noise,
        background=0.05,
        overlap=True,
        random_state=2,
        block_size=[(8, 12), (6, 10), (3, 4)],
    )[0]
    found = bk.ClosedNSets(min_sizes=(3, 3, 2)).fit(Xn).blocks_
    rec = bk.metrics.recovery(found, truth)
    print(
        f"noise {noise:.2f}: {len(found):5d} closed 3-sets,"
        f" recovery {rec:.2f}"
    )

```

Example 08_multiway/plot_01_closed_nsets:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_01_closed_nsets.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_01_closed_nsets.ipynb)

With 5% of the block cells flipped to zero, the number of closed 3-sets jumps from 19 to 1902, and the recovery drops to 0.31; with 10% it is 0.22. A block of 12×9×4=432 cells with 5% noise has about 22 zeros, each of which splits it, and the pieces can be combined in many ways along three dimensions.

Lesson. Exact enumeration in three dimensions is fast and exact on clean data and explodes on noisy data. Two remedies are the same as in two dimensions: aggregate the fragments (chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005)), or look for dense instead of complete blocks. The next sections develop the second remedy with Boolean tensor factorization, which explains the array with a few blocks and tolerates errors, and with MDMBC, which grows blocks under a purity constraint.

### 6.2 Boolean tensor factorization

Enumeration lists every complete block and drowns in noise. Factorization turns the question round: instead of all blocks, it asks for the few blocks whose union reproduces the array best, and it counts the cells where the union and the array disagree. This section extends the Boolean factors of section [2.5](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-250002.5) to arrays.

#### 6.2.1 The Boolean CP decomposition

The CP decomposition writes a real tensor as a sum of rank-one tensors, each the outer product of one vector per dimension [[67](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kolda:2009)]. Its Boolean counterpart replaces the vectors by binary indicators and the sum by the logical OR [[68](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@miettinen:2011)]:

| B≈∨r=1Rar∘br∘cr,(∨rar∘br∘cr)ijk=∨rairbjrckr, | (6.1) |
|---|---|

for three dimensions and analogously for more. Each rank-one component ar∘br∘cr is the indicator of a block: the rows with air=1, the columns with bjr=1 and the slices with ckr=1. The quality of the decomposition is the number of cells in which the two sides of ([6.1]) differ. A one of the data outside every block costs as much as a zero inside a block, so the model tolerates noise in both directions: it does not need complete blocks, only blocks that are worth more than they cost.

Finding the best decomposition is NP-hard even for two dimensions [[13](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@miettinen:2008), [68](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@miettinen:2011)]. The package uses Boolean alternating least squares: the factor matrices are updated one entry at a time, and an entry is flipped whenever the flip lowers the number of disagreements, until no flip helps. The result depends on the starting point, which is where Walk’n’Merge comes in.

#### 6.2.2 Walk’n’Merge

Erdős and Miettinen observed that a dense block of a binary tensor is a dense region of a graph [[69](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@erdos:2013)]. The nodes of the graph are the ones of the tensor, and two ones are adjacent when they differ in exactly one coordinate. Inside a dense block every one has many neighbours, all inside the block, so a random walk that starts there tends to stay there. Walk’n’Merge starts many short random walks from random ones, takes the coordinates visited by each walk as a candidate block, trims the candidate to a sub-block whose density is at least min_density, and finally merges candidates as long as the merged block stays dense enough. The output is a set of dense blocks, typically more than needed and partly overlapping, which BooleanCP(init="walk") uses as its initial components.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web33x.svg)



Example 6.3: Boolean factors of a noisy array

Task. Factorize the array of example [6.2] with 10% of the block cells flipped to zero, where the enumeration returned more than 1800 closed 3-sets with a recovery of 0.22, and choose the rank.

```
X, truth = bk.datasets.make_planted_blocks(
    (40, 30, 8),
    n_blocks=3,
    kind="binary",
    noise=0.1,
    background=0.05,
    overlap=True,
    random_state=2,
    block_size=[(8, 12), (6, 10), (3, 4)],
)
walk = bk.WalkNMerge(n_walks=300, min_density=0.8, random_state=0).fit(
    X
)
cp = bk.BooleanCP(rank=3, init="walk", random_state=0).fit(X)
for name, m in [("Walk’n’Merge", walk), ("BooleanCP", cp)]:
    rec = bk.metrics.recovery(m.blocks_, truth)
    rel = bk.metrics.relevance(m.blocks_, truth)
    print(
        f"{name:13s} blocks {len(m.blocks_):3d}  recovery {rec:.2f}"
        f"  relevance {rel:.2f}"
    )
print(
    "cells not explained by the CP model:",
    cp.reconstruction_error_,
    "of",
    int(X.sum()),
    "ones",
)

```

Example 08_multiway/plot_02_boolean_tensor:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_02_boolean_tensor.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_02_boolean_tensor.ipynb)

Results. Walk’n’Merge finds 55 dense blocks; they cover the planted blocks well (recovery 0.86) but most of them are pieces or variants (relevance 0.27). The Boolean CP decomposition of rank 3, started from the three largest of them, finds the three planted blocks exactly: recovery and relevance 1.00 (fig. [6.4], right). It leaves 530 cells in error: the zeros inside the blocks that the noise created and the ones of the background, which no block of reasonable size can explain.

The number of cells in error can only decrease with the rank, so it cannot choose the rank by its minimum. Its shape can:

```
errors = 
for rank in range(1, 7):
    m = bk.BooleanCP(rank=rank, init="walk", random_state=0).fit(X)
    errors.append(m.reconstruction_error_)
print("reconstruction errors for ranks 1-6:", errors)

```

Example 08_multiway/plot_02_boolean_tensor:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_02_boolean_tensor.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_02_boolean_tensor.ipynb)

From rank 1 to 3 every component removes about 300 errors; from rank 3 to 6 the error stays at 530, apart from a single cell. The elbow at 3 is the planted rank (fig. [6.4], left). A more formal choice uses the minimum description length of chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005): a component is worth adding when the bits saved on the error cells exceed the bits needed to describe it. Because the further components here save nothing, the two criteria agree.

![Figure 6.4](https://complexsystemsintelligence.github.io/biclustkit/book/figures/08_multiway/plot_02_boolean_tensor_1.png)

Figure 6.4. Left: the number of cells in error of the Boolean CP model by rank, with a clear elbow at the planted rank 3. Right: the Jaccard similarity of the three rank-3 components with the three planted blocks.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_02_boolean_tensor.ipynb)[Example `plot_02_boolean_tensor.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_02_boolean_tensor.html)

Lesson. A few Boolean blocks explain a noisy array that enumeration shatters into thousands of pieces; the elbow of the error, or its description length, chooses their number.

The two approaches answer different questions. Enumeration answers “which complete blocks exist?”, and it answers it exactly; its output is large and has to be summarised. Factorization answers “which few blocks explain the data best?”, and it answers it approximately; its output is small but depends on the rank and on the starting point. For noisy data the second question is usually the better one, and the Walk’n’Merge start makes the answer reproducible enough for practice. For clean or carefully binarized data the first question gives guarantees that a factorization cannot.

### 6.3 Dense blocks: multidimensional multiblock clustering

The exact methods of sections [2.3](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-220002.3) and [6.1] look for complete blocks and break down when a block has a few zeros; the factorization of section [6.2] needs the number of blocks and explains the whole array. MDMBC takes a third route [[25](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kosztyan:2022)]. A block is any sub-array whose share of ones, its purity, is high enough; blocks may overlap; their number is not given in advance but found by a randomised search from many starting points; and every block is then checked statistically, dimension by dimension. The method was designed for high-dimensional, sparse binary data, where both enumeration and factorization become impractical: data of many categories in several dimensions, of which only a small share are ones.

The key to the method is its representation. A block of an N-way array B∈{0,1}n1×⋯×nN is coded by N binary vectors vd∈{0,1}nd, one per dimension, with vdi=1 when category i of dimension d belongs to the block (fig. [6.5]). The block is their outer product, v1∘⋯∘vN, so it takes ∑ ⁡dnd bits to describe a block of up to ∏ ⁡dnd cells, and the search moves in the space of these vectors rather than in the space of cells.

![Figure 6.5](https://complexsystemsintelligence.github.io/biclustkit/book/main_web34x.svg)

Figure 6.5. The compact representation of a three-way block: one binary vector per dimension; the block is their outer product (shown for one slice).

#### 6.3.1 Hill climbing under a purity constraint

The search starts from a core, a single one of the array chosen at random, and grows it into a block by re-estimating the vectors one dimension at a time. For dimension d, every category i is judged by its slice density: the share of ones in the slice of the block at i, that is, in the cells whose coordinate d is i and whose other coordinates are in the block,

| pdi=1∏d′≠d\|Md′\|∑id′∈Md′d′≠dB[i1,…,id−1,i,id+1,…,iN]. | (6.2) |
|---|---|

Category i is in the block when pdi≥tr, the minimum purity. The dimensions are visited in random order, each vector is replaced by the set of categories that pass the test, and the visits repeat until no vector changes. The result is a block in which every slice, in every dimension, has at least the share tr of ones; the purity of the whole block is then at least tr as well. Blocks with too few categories in a dimension, or too few cells, are discarded as noise.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web35x.svg)



Example 6.4: One hill climb, slice by slice

Task. Grow a block of purity at least tr=0.8 in the four-week baskets of example [6.1], starting from a single one: Anna bought bread in week 0.

Computation. The slice densities ([6.2]) are computed by taking the current members in all other dimensions and averaging; each dimension in turn keeps the categories whose density reaches 0.8.

```
def slice_density(T, sets, d):
    """Share of ones in the slice of every category of dimension d."""
    sub = T
    for e in range(T.ndim):
        if e != d:
            sub = np.take(sub, sorted(sets[e]), axis=e)
    other = tuple(e for e in range(T.ndim) if e != d)
    return sub.mean(axis=other)


t = 0.8
sets = [{0}, {0}, {0}]  # core: Anna bought bread in week 0
for sweep in range(3):
    changed = False
    for d, name in enumerate(["customers", "products", "weeks"]):
        p = slice_density(T, sets, d)
        new = set(np.flatnonzero(p >= t).tolist())
        print(
            f"sweep {sweep}, {name:9s}: densities {p.round(2).tolist()}"
            f" -> {sorted(new)}"
        )
        changed |= new != sets[d]
        sets[d] = new
    if not changed:
        break
cells = T[np.ix_(*[sorted(s) for s in sets])]
print(
    "block:",
    [sorted(s) for s in sets],
    " purity",
    round(cells.mean(), 3),
)

```

Example 08_multiway/plot_00_multiway_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_00_multiway_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_00_multiway_steps.ipynb)

Results. In the first sweep the core is a single cell, so the customer densities are simply Anna’s week-0 bread purchase for every customer: Anna, Bence, Csilla, Dani and Hanna bought bread in week 0, and all five enter. With these five customers in week 0, bread (1.0), butter (0.8) and milk (0.8) reach the threshold; coffee (0.4) and sugar (0.6) do not. With five customers and three products, weeks 0–2 have densities 0.87, 0.80 and 0.87 and enter; week 3, without breakfast, has 0.07. In the second sweep Hanna’s density falls to 0.33 — she buys bread but not butter or milk — and she leaves. Bence stays with 0.89 despite the bread he skipped in week 1. The third sweep changes nothing: the block is Anna, Bence, Csilla and Dani with bread, butter and milk in weeks 0–2, with a purity of 0.972, the one missing purchase out of 36 cells.

Lesson. The slice test lets a block grow from one cell to its full extent in two sweeps, admits a member with an occasional zero, and removes members that were admitted early but do not fit the final block. The breakfast block, which enumeration broke into pieces, is found whole.

Starting from a single cell may look naive, but the slice test makes the growth fast. In the first visit of the first dimension, every category that has a one at the other coordinates of the core passes; the block jumps to a line of the array, then to a plane, and settles within a few visits at a dense block around the core, or vanishes if the core was a stray one of the background. Many cores give many blocks, and each real block is found from many of its own cells. The final step merges blocks whose cell Jaccard similarity exceeds merge_threshold when their union still has the minimum purity, which collapses the many copies of the same block into one.

#### 6.3.2 Population search

Hill climbing from random cores finds a block only if some core falls into it and climbs to the whole of it rather than to a part. Small blocks and blocks that overlap with larger ones are found rarely. The package adds a population-based, memetic search search="population". A population of blocks, each the result of a climb, evolves for a number of generations: the better half (by size, for valid blocks) are parents; a child takes, in every dimension independently, the vector of one parent, the other, or their union; a few bits are mutated; and every child is refined by hill climbing. An archive keeps every valid block met during the search, so that blocks found in early generations are not lost when the population converges to the largest ones. The archive is merged at the end exactly as the blocks of the hill climbing.



Example 6.5: Hill climbing and population search

Task. Three blocks with 5% noise are planted in a simulated 80×40×10 array of background density 0.05. Does hill climbing find them, and does the population search add anything? How do the purity threshold and the dimension tests behave?

```
X, truth = bk.datasets.make_planted_blocks(
    (80, 40, 10),
    n_blocks=3,
    kind="binary",
    noise=0.05,
    background=0.05,
    random_state=5,
)
models = {}
for search in ("hill", "population"):
    models[search] = bk.MDMBC(
        search=search, min_purity=0.85, random_state=0
    ).fit(X)
    rep = bk.metrics.external_report(models[search].blocks_, truth)
    print(
        f"{search:10s} blocks {rep[’n_found’]}"
        f"  recovery {rep[’recovery’]:.2f}"
        f"  relevance {rep[’relevance’]:.2f}"
    )

```

Example 08_multiway/plot_03_mdmbc:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_03_mdmbc.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_03_mdmbc.ipynb)

Results. On this array with three planted blocks of 5% noise and background density 0.05, the hill climbing of the paper finds two of the three (recovery 0.65, relevance 0.97: what it finds is right, but it misses one); the population search finds all three (recovery 0.98). The price is time: on this array the hill climbing takes about a hundredth of a second and the population search, with its default 30 blocks and 30 generations, about a third of a second. The purity threshold and the tests are discussed in the next two subsections on the same data.

Lesson. Random cores find the large blocks quickly; recombination and an archive find the ones that a single climb misses.

#### 6.3.3 The purity threshold

The purity tr is the one parameter that matters most. It trades completeness against size: a low purity admits categories whose slices are half empty and merges blocks with their surroundings; a high purity cuts noisy blocks into pieces.



Example 6.6: The purity threshold

Task. Rerun MDMBC on the array of example [6.5] with purities from 0.6 to 0.95.

```
for t in (0.6, 0.7, 0.8, 0.9, 0.95):
    m = bk.MDMBC(search="population", min_purity=t, random_state=0).fit(
        X
    )
    rec = bk.metrics.recovery(m.blocks_, truth)
    shape = np.mean([b.shape for b in m.blocks_], axis=0).round(1)
    print(
        f"min_purity {t:.2f}: blocks {len(m.blocks_):2d}"
        f"  recovery {rec:.2f}"
        f"  mean shape {shape}"
    )

```

Example 08_multiway/plot_03_mdmbc:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_03_mdmbc.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_03_mdmbc.ipynb)

Results. Between 0.6 and 0.8 the three planted blocks are recovered almost perfectly; at 0.9 the recovery falls to 0.90 because rows with more than one zero among their block cells drop out; at 0.95 the blocks break into six pieces. The planted noise of 5% sets the scale: a purity well below 1−noise keeps the blocks whole, and a purity that is too low would start to admit background, which here is sparse enough not to matter. Figure [6.6] shows the slice densities of the first block in its three dimensions: the members are far above the threshold, the other categories far below.

![Figure 6.6](https://complexsystemsintelligence.github.io/biclustkit/book/figures/08_multiway/plot_03_mdmbc_1.png)

Figure 6.6. Slice densities of the first block in its three dimensions; members of the block are blue, the dashed line is the purity threshold 0.85. Members and non-members are separated by a wide gap.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_03_mdmbc.ipynb)[Example `plot_03_mdmbc.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_03_mdmbc.html)

Lesson. Choose the purity somewhat below one minus the expected noise inside the blocks; the slice densities of the result show whether the threshold falls into a gap.

#### 6.3.4 Testing every dimension

A dense block is not necessarily a meaningful one. Its rows may be dense on its columns because they are dense everywhere, in which case the column set adds nothing. Kosztyán et al. therefore tested every dimension of a block against its dimensional negation: for dimension d, the cells of the block are compared with the cells that have the same coordinates in all other dimensions but a coordinate outside the block in dimension d [[25](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kosztyan:2022)]. If the rows of the block are dense only because the block’s columns are dense, the negation in the row dimension (other rows, same columns and slices) is dense too, and the test fails. The comparison uses a two-sample t-test of the means and an F-test of the variances; with many blocks the p-values are adjusted for multiple testing, by default with the false discovery rate of Benjamini and Hochberg [[70](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@benjamini:1995)].



Example 6.7: Testing every dimension

Task. Test every dimension of the three blocks of example [6.5] against its negation.

```
model = models["population"]
table, significant = bk.significance.dimension_tests(
    model.blocks_, X, alternative="greater"
)
print(
    table[
        [
            "block",
            "dim",
            "mean_in",
            "mean_out",
            "t",
            "p_t_adj",
            "significant",
        ]
    ].round(3)
)
print("blocks significant in every dimension:", len(significant))

```

Example 08_multiway/plot_03_mdmbc:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_03_mdmbc.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_03_mdmbc.ipynb)

Results. All three blocks are significant in all three dimensions: inside them about 95% of the cells are ones, in each of their negations 4–8%. A dimension in which a block contains every category has no negation and cannot be tested; dimension_tests marks it as not testable and decides on the other dimensions. Note that the tests are computed on the same data that the search used to find the block. They answer whether each dimension contributes to the block’s density, not whether the block would be found again in new data; section [8.4](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-1000008.4) discusses the difference and the stability analysis that answers the second question.

Lesson. The test per dimension exposes blocks that are dense for the wrong reason, for example because their rows are dense everywhere; it does not replace a check of reproducibility.

#### 6.3.5 Shaping the blocks

The search of MDMBC can be guided. The argument accept takes a function that receives a candidate block and returns whether it may be kept. It lets an expert, or a rule that encodes domain knowledge, reject blocks during the search rather than after it, in the spirit of interactive evolutionary computation. In the case study of section [11.1](https://complexsystemsintelligence.github.io/biclustkit/book/11-plants-and-universities.html#x14-13300011.1) a rule requires every block to contain at least one alarm and at least one operator action, so that the blocks describe situations together with the responses to them. Because the rule acts inside the search, the effort goes to the blocks that are wanted instead of being spent on blocks that would be filtered out.

The idea of MDMBC also underlies three methods developed elsewhere in the book: the fuzzy MDMBC of the next section, which makes the slice test graded; the linked blocks of chapter [7](https://complexsystemsintelligence.github.io/biclustkit/book/07-multi-block-data-and-linked.html#x10-880007), which apply the slice test to several tables that share a dimension; and the threshold stack of section [2.6.3](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-290002.6.3), which makes any binary method, MDMBC included, robust to the binarization.

### 6.4 Fuzzy blocks: fuzzy MDMBC

The fuzzy co-clustering of section [5.5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-670005.5) partitions the objects, so it inherits the limits of a partition: every object belongs to the clusters with a total membership of one, and blocks of the background cannot be left out. Fuzzy MDMBC, a method of this package, starts from the other end, from the overlapping blocks of MDMBC. MDMBC admits a category i of dimension d into a block when the share of ones in the slice of the block at i reaches a purity threshold. Fuzzy MDMBC makes this decision graded. For a block with memberships ud′ in every dimension, the weighted slice density of category i of dimension d is

| pdi=∑wx∑w,w=∏d′≠dud′, | (6.3) |
|---|---|

where the sums run over the cells of the slice i of dimension d and w is the product of the memberships of the cell in the other dimensions. The membership of the category follows from a logistic function of the distance between this density and the purity threshold t,

| udi=11+exp⁡(−(pdi−t)∕T), | (6.4) |
|---|---|

and the updates are iterated dimension by dimension until the memberships settle. The temperature T sets the fuzziness: as T→0 the logistic becomes a step function and crisp MDMBC is recovered. The method works on binary data and on intensities in [0,1], for example normalised counts or the share of thresholds of a threshold stack at which a cell is one; there the memberships also express the uncertainty of the binarization.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web36x.svg)

The fuzzy Jaccard similarity of two fuzzy blocks is the sum of the minima of their cell memberships over the sum of the maxima, where the membership of a cell is the product of the memberships of its indices; metrics.fuzzy_recovery averages, over the reference blocks, the best fuzzy Jaccard match among the found blocks, in the same way as the crisp recovery of chapter [8](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-930008).



Example 6.8: Blocks with soft boundaries

Task. Three simulated fuzzy blocks are planted in a 60×40 matrix. Recover them and their graded memberships.

```
Xf, truth = bk.datasets.make_fuzzy_blocks(
    (60, 40), 3, kind="none", noise=0.05, random_state=1
)
fm = bk.FuzzyMDMBC(
    min_purity=0.6, temperature=0.08, random_state=0
).fit(Xf)
print(
    "fuzzy recovery:",
    round(bk.metrics.fuzzy_recovery(fm.blocks_, truth), 2),
    " crisp recovery:",
    round(bk.metrics.recovery(fm.blocks_, truth), 2),
)

```

Example 07_fuzzy/plot_01_fuzzy:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/07_fuzzy/plot_01_fuzzy.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/07_fuzzy/plot_01_fuzzy.ipynb)

Results. The generator make_fuzzy_blocks plants blocks with a core of membership one and a rim whose membership decays linearly with the distance from the core; the cell intensity is the largest product of memberships over the blocks, plus noise. Fuzzy MDMBC with t=0.6 and T=0.08 recovers three blocks of a 60×40 matrix with a fuzzy recovery of 0.69, and the memberships of the first block fall from one in the core through the rim to zero (fig. [5.3](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-69032r3), right), as planted. The recovery is limited by the rims: where two rims meet, the cell intensity is the larger of two small memberships, and the method cannot tell which block a rim cell belongs to. The data and the memberships are drawn in fig. [5.3](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-69032r3) of chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005) (middle and right).

Lesson. Graded memberships describe a block with a soft boundary honestly: a core of full members, a rim of partial ones; the temperature controls how soft the boundary may be.

### 6.5 Numeric arrays

Numeric arrays allow the two numeric approaches of the matrix chapters: a model of all groups at once, which extends the checkerboard of the latent block model, and a greedy search for coherent sub-arrays, which extends Cheng and Church.

#### 6.5.1 The tensor block model

The checkerboard of chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003) extends directly to arrays. Every mode d is partitioned into Kd groups by labels z(d), and every cell has the mean of its combination of groups:

| xi1…iN=czi1(1)…ziN(N)+𝜀i1…iN, | (6.5) |
|---|---|

where C∈ℝK1×⋯×KN is the core of block means. Wang and Zeng studied this tensor block model, proved that its least-squares estimator recovers the groups consistently, and added a lasso penalty on the core so that only the combinations whose mean differs from zero count as blocks [[71](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@wang:2019)]. The estimator alternates: with the labels fixed, the core entries are the block means, soft-thresholded by the penalty λ; with the core and the labels of the other modes fixed, each category of mode d is reassigned to the group that minimises its squared error, which is a k-means step on the slices. Several random initialisations, by k-means of the unfoldings, guard against local optima.

The number of groups per mode is chosen by the Bayesian information criterion [[72](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@schwarz:1978)],

| BIC=Nclog⁡RSSNc+dflog⁡Nc, | (6.6) |
|---|---|

where Nc is the number of cells, RSS the residual sum of squares and df the number of non-zero core entries. When n_clusters is a list of candidates per mode, TensorBlockModel fits every combination and keeps the one with the smallest BIC.



Example 6.9: The tensor block model chooses its groups

Task. Recover the groups of every mode of a simulated array with a block structure, and choose their numbers.

```
ks = (4, 3, 2)
labels = [rng.integers(0, k, n) for k, n in zip(ks, (60, 40, 12))]
core = rng.normal(0, 2, ks)
X = core[np.ix_(*labels)] + rng.normal(0, 1, (60, 40, 12))

```

Example 08_multiway/plot_04_tensor_models:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_04_tensor_models.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_04_tensor_models.ipynb)

```
tbm = bk.TensorBlockModel(
    n_clusters=[(3, 4, 5), (2, 3, 4), (2, 3)],
    random_state=0,  # candidates per mode
).fit(X)
print(tbm.bic_table_.sort_values("bic").head(4))
print(
    "ARI per mode:",
    [round(ari(t, f), 2) for t, f in zip(labels, tbm.labels_per_mode_)],
)

```

Example 08_multiway/plot_04_tensor_models:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_04_tensor_models.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_04_tensor_models.ipynb)

Results. The example generates a 60×40×12 array with 4×3×2 groups, normally distributed core means of standard deviation 2 and unit noise, and searches 3–5, 2–4 and 2–3 groups per mode. BIC chooses (4,3,2), the planted numbers, and the labels of every mode are recovered exactly (adjusted Rand index 1.0). The next best choices, five or four groups in one mode more, are 30–60 BIC units worse; models with too few groups are worse by thousands (fig. [6.7]). The asymmetry is typical: too few groups merge blocks with different means and pay in the residual, too many split a block and pay only the penalty.

![Figure 6.7](https://complexsystemsintelligence.github.io/biclustkit/book/figures/08_multiway/plot_04_tensor_models_1.png)

Figure 6.7. Left: BIC of the eight best numbers of groups, relative to the minimum at(4,3,2). Right: one slice of the array with its rows and columns ordered by the fitted groups, which shows its checkerboard.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_04_tensor_models.ipynb)[Example `plot_04_tensor_models.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_04_tensor_models.html)

Lesson. The checkerboard of the latent block model carries over to arrays unchanged, and BIC chooses the numbers of groups in every mode at once.

#### 6.5.2 δ-Trimax

Bhar et al. extended the δ-biclusters of Cheng and Church to three dimensions [[19](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@bhar:2012)], building on the triclustering of gene expression time series by Zhao and Zaki’s TriCluster [[15](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@zhao:2005)]. The residue of a cell is that of the additive model with an effect of every mode,

| rijk=xijk−xiCT−xRjT−xRCk+2xRCT, | (6.7) |
|---|---|

where a set in place of an index means the mean over it; the mean squared residue is generalised in the same way to any number of modes (chapter [1](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-40001)). The search is that of Cheng and Church in every mode: multiple deletion of rows, columns and slices whose mean residue exceeds λH, single deletion until H≤δ, and addition of elements that do not increase the residue. Found triclusters are masked with random values before the next search.

The method inherits the weakness of its ancestor that chapter [4](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-530004) demonstrated: the deletion removes first the elements with the largest residue, which are the members of strong blocks, so it finds blocks only when they dominate the residue of the array.



Example 6.10: When δ-Trimax works and when it does not

Task. Plant one additive block of 50%, 40% or 30% of every mode in a simulated 60×40×12 array and run δ-Trimax.

```
for frac in (0.5, 0.4, 0.3):
    Y = rng.normal(0, 1, (60, 40, 12))
    n = [int(frac * k) for k in Y.shape]
    a, b, c = (rng.normal(0, 1, k) for k in n)
    Y[: n[0], : n[1], : n[2]] = (
        a[:, None, None]
        + b[None, :, None]
        + c[None, None, :]
        + rng.normal(0, 0.2, n)
    )
    planted = bk.Block.from_indices(Y.shape, [np.arange(k) for k in n])
    tri = bk.DeltaTrimax(n_blocks=1, delta=0.06, random_state=0).fit(Y)
    b = tri.blocks_[0]
    print(
        f"block {n}: found {b.shape}, residue {bk.metrics.msr(b, Y):.3f},"
        f" Jaccard with the planted block {b.jaccard(planted):.2f}"
    )

```

Example 08_multiway/plot_04_tensor_models:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/08_multiway/plot_04_tensor_models.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/08_multiway/plot_04_tensor_models.ipynb)

Results. A single additive block that takes half of every mode, 30×20×6 cells of a 60×40×12 array, is found exactly, with a residue of 0.039. A block of 40% of every mode, 24×16×4 cells, is not: the search ends in a 2×3×3 region of the noise with a residue of 0.041. With 30% the same happens. The threshold between success and failure is sharp, because the deletion phase either starts in a matrix dominated by the block or in one dominated by noise. The tensor block model, which fits all groups at once, has no such threshold.

Lesson. A greedy residue search needs the block to dominate the array; a model of all groups at once does not.

When to enumerate n-sets

Enumerate when the array is clean or has been made robust, for example a threshold stack whose levels absorb the noise of the binarization (section [2.6](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-260002.6)); when one dimension is short enough to peel; and when completeness matters, for example to test a hypothesis that no block of a given size exists. Set the minimum sizes per dimension from the question: two periods, three fields, five universities.

Choosing a numeric multi-way method

If every element of every mode belongs to some group, fit a tensor block model and choose the groups by BIC; add the penalty λ when many combinations of groups should be background. If the array holds a few coherent sub-arrays in a large background, binarize it (or stack thresholds) and use MDMBC or Boolean factorization. Use δ-Trimax for coherent patterns that dominate the array, as in time-course data restricted to responsive genes.

In a nutshell: Multi-way blocks

- A closed n-set is a maximal all-ones sub-array (a triadic concept for three dimensions); the package enumerates them by peeling the smallest dimension and ending in the two-way Close-by-One. Noise multiplies them: with 5% noise, 19 closed 3-sets become 1902.
- The Boolean CP decomposition explains a binary array as the OR of a few rank-one blocks and counts the cells in error; started from Walk’n’Merge, it recovers noisy blocks exactly, and the elbow of the error chooses the rank.
- MDMBC codes a block by one binary vector per dimension and grows it from a random one: a category enters when its slice density reaches the purity. Population search finds blocks that hill climbing misses; every dimension is tested against its negation; an acceptance rule can shape the blocks.
- Fuzzy MDMBC turns the purity test into a logistic membership of the weighted slice density; zero temperature gives crisp MDMBC.
- The tensor block model partitions every mode and gives each combination of groups a mean; BIC chooses the groups. δ-Trimax carries the residue search of Cheng and Church to N modes and inherits its weakness.

An array has one value for every combination of its dimensions. Many data sets are not arrays but several tables that share some of their dimensions: alarms linked to plant units in one table and to operator actions in another, papers linked to authors and to keywords. The next chapter finds blocks that span such linked tables, and it connects them to the schemas of the cocross toolbox.

### Exercises



1.
Show that every all-ones n-set is contained in a closed one, by giving a procedure that extends it.

2.
Measure the running time of ClosedNSets on random 40×30×L arrays for L=4,6,8,10. How does it grow, and why?

3.
Show that the Boolean rank of a binary matrix can be smaller than its real rank. (Hint: the 3×3 matrix of ones with zeros in the top right and the bottom left corner.)

4.
Run BooleanCP with init="random" ten times on the example of example [6.3]. How often does it find the planted blocks?

5.
Rerun the hill climb of example [6.4] from the core “Eszter bought coffee in week 0” and with tr=0.9. Which blocks result?

6.
Show that a block whose every slice has density at least tr has an overall purity of at least tr. Is the converse true?

7.
Plant a block whose rows are dense on all columns (a “dense rows” artefact). Which dimension fails the test of section [6.3.4]?

8.
Show that ([6.4]) becomes the crisp purity test of MDMBC as T→0. What happens at pdi=t?

9.
Fit the tensor block model of section [6.5.1] with λ>0. From which penalty on do core entries become zero, and which?

10.
Show that the residue of δ-Trimax is zero for every cell of a block xijk=μ+αi+βj+γk.
