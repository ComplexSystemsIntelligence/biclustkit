# 8 Measuring blocks and choosing methods

> How good is a set of blocks? With a ground truth the found blocks can be compared with the planted ones; without it, only the blocks and the data remain. This chapter treats both situations.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html

## Chapter 8
Measuring blocks and choosing methods

How good is a set of blocks? With a ground truth the found blocks can be compared with the planted ones; without it, only the blocks and the data remain. This chapter treats both situations. It first builds the external measures from a single quantity, the Jaccard similarity of two blocks, and shows on a small drawing how recovery, relevance and the consensus score combine it. It then distorts a set of planted blocks in eight controlled ways and in three continuous ones, so that the reaction of every measure can be seen rather than described. The second part turns to data without a truth: the internal measures of a block and of a partition, and the question every search must answer, whether a block is real, by tests, by stability and by held-out data. The last part compares methods: it builds a benchmark from planted blocks, runs six methods on it, and ranks them over all data sets and measures with the sum of ranking differences, worked out first by hand on a small table.

| Data | Found blocks, with or without reference blocks |
|---|---|
| Question | How well do the blocks match the truth, and in what sense? Without a truth: are they real? |
| Input | Found blocks; reference blocks, or the data and the estimator; for a comparison, several methods and data sets |
| Result | External measures; internal measures;p-values and stability scores per block; a ranking of methods |
| In biclustkit | metrics.external_report, metrics, ordering.cell_measures, significance, benchmark, srdkit |
|  |

### 8.1 Comparing found blocks with true ones

Let 𝔹 be the blocks found by a method and 𝔹∗ the reference blocks. Comparing them is harder than comparing two partitions, for three reasons: the two sets may have different sizes, blocks may overlap, and most cells may belong to no block at all. The measures in use differ in how they handle these complications, and each answers a slightly different question. All of them are one for a perfect match and zero for no overlap. This section builds them step by step, from the comparison of two blocks to the comparison of two sets.

#### 8.1.1 Two blocks: the Jaccard similarity

The basic similarity of two blocks is the Jaccard similarity of their cells, the number of cells they share divided by the number of cells in either:

| J⁡(B,B′)=\|B∩B′\|\|B∪B′\|. | (8.1) |
|---|---|

Because a block is a product of a row set and a column set, its intersection with another block is again a block, the product of the common rows and the common columns, and |B∩B′|=|R∩R′|⋅|C∩C′|. Figure [8.1] works out an example: two 4×4 blocks that share two rows and three columns have 2⋅3=6 common cells out of 16+16−6=26, and J ⁡=0.23. The product makes the Jaccard similarity strict: a block that has the right rows and half of the right columns has a similarity of only one half, and one with half the rows and half the columns only one quarter.

![Figure 8.1](https://complexsystemsintelligence.github.io/biclustkit/book/main_web38x.svg)

Figure 8.1. The Jaccard similarity of two blocks. The intersection of two blocks is the product of their common rows and common columns (dark), so a partial match in both dimensions is penalised twice.

#### 8.1.2 Two sets: best matches and one-to-one matches

With several blocks on both sides, the Jaccard similarities form a |𝔹∗|×|𝔹| matrix, and the measures differ in how they read it. Prelić et al. defined the match score of one set with respect to another as the average, over its blocks, of their best Jaccard match in the other set [[4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006)]. Used in both directions it gives two measures:

| recovery=1\|𝔹∗\|∑B∗∈𝔹∗max⁡B∈𝔹J⁡(B∗,B),relevance=1\|𝔹\|∑B∈𝔹max⁡B∗∈𝔹∗J⁡(B,B∗). | (8.2) |
|---|---|

Recovery asks whether every true block was found; it does not penalise spurious blocks. Relevance asks whether every found block is real; it does not penalise missed ones. A method that returns thousands of blocks has a high recovery and a low relevance; a method that returns one perfect block out of three has a relevance of one and a recovery of one third. The two must be read together.

The best match lets one found block serve several true ones. The consensus score forbids this: it pairs the blocks one to one by the Hungarian algorithm, maximising the total Jaccard similarity, and divides the total by the size of the larger set [[53](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@hochreiter:2010)]. It penalises missing blocks, extra blocks and merged blocks alike. Figure [8.2] contrasts the two readings on a found set that merged two true blocks into one: recovery credits the merged block twice, the consensus score only once.

![Figure 8.2](https://complexsystemsintelligence.github.io/biclustkit/book/main_web39x.svg)

Figure 8.2. Three true blocks (grey) and two found blocks (blue), of whichB1merges B1∗and B2∗; the numbers are Jaccard similarities. The match scores letB1serve two true blocks; the consensus score pairs the blocks one to one and leaves a true block unmatched.

#### 8.1.3 Covered cells

Two further families compare cells rather than blocks. The clustering error and the relative non-intersecting area (RNIA) of Patrikainen and Meilă count a cell as many times as blocks cover it [[76](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@patrikainen:2006)]. With U the size of the union of the two coverages (with multiplicities), RNIA reports the share of U covered by both, and the clustering error the share of U in the optimal one-to-one matching of the blocks; the package reports both as similarities (1−error), so that one is best. They judge the shapes and positions of the blocks together and are sensitive to overlaps.

Cell precision and recall treat the union of the found blocks as a prediction of the union of the true blocks: precision is the share of covered cells that are truly in a block, recall the share of true block cells that are covered. They ignore which block a cell belongs to, and they are the right measures when the question is where the signal is rather than how it is organised. For partitions, as in the co-clustering of chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003), the adjusted Rand index of the row and of the column labels is the usual measure [[77](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@hubert:1985)]. All of them come from one call:

```
rep = bk.metrics.external_report(found, truth)
# {’recovery’, ’relevance’, ’consensus’, ’ce’, ’rnia’, ’cell_precision’,
#  ’cell_recall’, ’cell_f1’, ’n_found’, ’n_reference’}
```

Table [8.1] summarises what each measure punishes. The measures are not alternatives but views: each is blind to some error, and the errors a method tends to make decide which views matter.

Table 8.1. What the external measures penalise. A dot means that the error lowers the measure; the rows follow the distortions of section [8.2].

| error | recov. | relev. | cons. | CE | RNIA | cell prec. | cell rec. |
|---|---|---|---|---|---|---|---|
| true block missed | ∙ |  | ∙ | ∙ | ∙ |  | ∙ |
| spurious block |  | ∙ | ∙ | ∙ | ∙ | ∙ |  |
| block split | ∙ | ∙ | ∙ | ∙ |  |  |  |
| blocks merged | ∙ | ∙ | ∙ | ∙ | ∙ | ∙ |  |
| block too small | ∙ | ∙ | ∙ | ∙ | ∙ |  | ∙ |
| block too large | ∙ | ∙ | ∙ | ∙ | ∙ | ∙ |  |

### 8.2 How the measures react

Definitions say what a measure computes; seeing it react to known errors says what it means.



Example 8.1: Eight controlled distortions

Task. Three blocks are planted in a simulated 60×40 matrix, and eight found block sets are built, each with one kind of error (fig. [8.3]): the exact blocks, one block missing, three random extra blocks, one block split in two, two overlapping blocks merged, all blocks shrunk to 70% of their rows and columns, all enlarged by 30%, and every block replaced by four random fragments of half its rows and half its columns. How does every measure react?

```
r0, c0 = truth[0].indices()
r1, c1 = truth[1].indices()
scenarios = {
    "exact": list(truth),
    "one missing": list(truth)[:2],
    "three extra": list(truth) + [random_block() for _ in range(3)],
    "one split": [block(r0[:10], c0), block(r0[10:], c0)]
    + list(truth)[1:],
    "two merged": [
        block(np.union1d(r0, r1), np.union1d(c0, c1)),
        truth[2],
    ],
    "shrunk to 70%": [resized(b, 0.7) for b in truth],
    "enlarged by 30%": [resized(b, 1.3) for b in truth],
    "fragments": [
        block(
            rng.choice(
                b.indices()[0], len(b.indices()[0]) // 2, replace=False
            ),
            rng.choice(
                b.indices()[1], len(b.indices()[1]) // 2, replace=False
            ),
        )
        for b in truth
        for _ in range(4)
    ],
}
measures = [
    "recovery",
    "relevance",
    "consensus",
    "ce",
    "rnia",
    "cell_precision",
    "cell_recall",
]
table = (
    pd.DataFrame(
        {
            name: bk.metrics.external_report(
                bk.BlockSet(bs, shape), truth
            )
            for name, bs in scenarios.items()
        }
    )
    .T[measures]
    .astype(float)
)
print(table.round(2).to_string())

```

Example 10_evaluation/plot_04_measures:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_04_measures.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_04_measures.ipynb)

![Figure 8.3](https://complexsystemsintelligence.github.io/biclustkit/book/figures/10_evaluation/plot_04_measures_1.png)

Figure 8.3. Eight found block sets (colours) over three planted blocks (grey): the exact blocks and seven kinds of error.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_04_measures.ipynb)[Example `plot_04_measures.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_04_measures.html)

Results. The table of scores, drawn in fig. [8.4], reads like a diagnosis. A missing block costs recovery, consensus and the cell measures a third (0.67, 0.73), while relevance and cell precision stay at one: what was found is right. Three extra blocks leave recovery and cell recall at one and halve relevance (0.52) and consensus (0.50); cell precision drops less (0.84), because the extra blocks are small. A split block keeps RNIA and both cell measures at one — the same cells are covered — while recovery (0.83), relevance (0.75) and consensus (0.62) see two half blocks where one should be. A merge is penalised by every block measure (recovery 0.54, consensus 0.44) and, because the merged block covers cells between the two, also by cell precision (0.68). Shrunk blocks show the strictness of the product in eq. ([8.1]): keeping 70% of the rows and of the columns keeps 49% of the cells, and every block measure falls to 0.48 while precision stays one. Enlarged blocks are the mirror image, with recall at one and precision at 0.64. Fragments are the hardest case: cell precision is still one, because every fragment lies in a true block, but the consensus score collapses to 0.06, since no one-to-one pairing can assemble a block from twelve small pieces.

![Figure 8.4](https://complexsystemsintelligence.github.io/biclustkit/book/figures/10_evaluation/plot_04_measures_2.png)

Figure 8.4. The seven external measures (columns) under the eight distortions (rows) of fig. [8.3]. Every row has light cells: every measure is blind to some error.

Lesson. Each measure answers its own question, and only together do they diagnose what went wrong.



Example 8.2: Continuous distortions

Task. Vary three distortions continuously: the share of each block’s rows and columns that is kept, the number of random extra blocks, and the number of pieces into which each block is cut along its rows.

```
curves = {}
fs = np.linspace(0.3, 1.0, 8)
curves["block size kept"] = (
    fs,
    [
        bk.metrics.external_report(
            bk.BlockSet([resized(b, f) for b in truth], shape), truth
        )
        for f in fs
    ],
)
ks = np.arange(0, 11)
curves["extra random blocks"] = (
    ks,
    [
        bk.metrics.external_report(
            bk.BlockSet(
                list(truth) + [random_block() for _ in range(k)], shape
            ),
            truth,
        )
        for k in ks
    ],
)
ps = np.arange(1, 9)
curves["pieces per block"] = (
    ps,
    [
        bk.metrics.external_report(
            bk.BlockSet(
                [
                    block(
                        np.array_split(b.indices()[0], p)[q],
                        b.indices()[1],
                    )
                    for b in truth
                    for q in range(p)
                ],
                shape,
            ),
            truth,
        )
        for p in ps
    ],
)

```

Example 10_evaluation/plot_04_measures:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_04_measures.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_04_measures.ipynb)

Results. Figure [8.5] shows three different shapes. As blocks shrink, the five block-level measures fall together and quadratically, from one to about 0.1 at 30% of the rows and columns, while cell precision stays at one. As extra blocks are added, recovery and cell recall do not move at all; relevance and consensus decline roughly like 3∕(3+k), to about 0.3, and RNIA, the clustering error and cell precision fall more slowly, to about 0.55–0.65, because each extra block is small. As blocks are cut into pieces, RNIA and both cell measures stay at one — the pieces cover exactly the true cells — recovery, relevance and the clustering error fall to about 0.15, and consensus falls fastest, to 0.03 at eight pieces.

![Figure 8.5](https://complexsystemsintelligence.github.io/biclustkit/book/figures/10_evaluation/plot_04_measures_3.png)

Figure 8.5. The external measures as each block is shrunk (left), as random blocks are added (middle) and as each block is cut into pieces along its rows (right). The block measures fall quadratically with shrinking; extra blocks leave recovery untouched; fragments leave the cell measures untouched.

Lesson. A method that fragments its blocks, as enumeration does in noise (section [2.4](https://complexsystemsintelligence.github.io/biclustkit/book/02-binary-blocks.html#x5-230002.4)), looks perfect by cell precision and recall and useless by consensus; both are right about different questions.

Which measure to report

Report recovery and relevance together, and the numbers of found and true blocks; add the consensus score when the number of blocks matters, RNIA when their exact extent matters, and cell precision and recall when only the location of the signal matters. Avoid reporting a single measure: as the curves show, every one of them can be satisfied by a method that returns too many, too few or too fragmented blocks.

### 8.3 Measures without a ground truth

On real data the truth is unknown, and only the blocks and the data remain. Internal measures judge each block by the pattern it was meant to have; they were introduced with the patterns in section [1.3.3](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-110001.3.3) and are collected in bk.metrics (internal_report computes them all): the mean squared residue for additive blocks, the variance for constant ones, the purity (share of ones) for binary blocks, and the order score for trends. They are necessary but not sufficient. Every method optimises one of them, so a method always scores well by its own measure, and every one of them can be improved by making the block smaller: a single cell has zero residue and a purity of one. Internal measures must therefore be read with the size of the block, and compared across methods only by a measure that none of the methods optimised.

For a co-clustering, the internal measures judge the whole partition. The grouping efficacy of cell formation, which SeriationCoclustering maximises (section [3.3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-400003.3)), counts the ones that fall into the diagonal cells against the zeros inside them and the ones outside; the bipartite modularity compares the weight inside the blocks with that expected from the row and column sums (section [3.2.3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-370003.2.3)). ordering.cell_measures computes both, with the densities inside and outside the cells and the counts of exceptional elements and voids, through the cocross toolbox, so that the partitions of different methods can be compared on the same scale.

Internal measures say whether a block has its pattern. They cannot say whether a pattern of that strength would arise by chance in a matrix of that size, nor whether the search would find the block again. These are the questions of the rest of the chapter.

### 8.4 Is a block real?

Every search finds blocks, also in pure noise. A block found by a method may be a real structure of the data or an artefact of the search, and three questions help to decide. Is the block better than a random block of the same shape? This is the question of a permutation test. Is every dimension of the block needed, or would the block be just as good with other rows, or other columns? This is the question of the dimension-wise tests of MDMBC (section [6.3](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-770006.3)). And would the search find the block again on other data from the same source? This is the question of stability. Several methods build the first question into their search: the plaid model keeps a layer only if it beats layers fitted to permuted residuals [[49](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@lazzeroni:2002), [50](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@turner:2005)], LAS scores blocks by a Bonferroni-corrected tail probability [[48](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@shabalin:2009)], and SAMBA scores them by the likelihood ratio of a statistical model of the bipartite graph [[78](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@tanay:2002)].

#### 8.4.1 Permutation and dimension tests

The permutation test of significance.permutation_test compares a statistic of the block — its mean, its share of non-zero cells, or its residue, for which smaller is better — with the same statistic of many random blocks of the same shape, drawn by choosing the same number of categories in every dimension at random. The p-value is the share of random blocks that are at least as good, with the usual correction (1+#{better})∕(1+#{random}).

The dimension-wise tests of significance.dimension_tests follow the MDMBC paper [[25](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kosztyan:2022)]. For every block and every dimension d, the cells of the block are compared with the cells of its dimensional negation — same categories in the other dimensions, categories outside the block in dimension d — by a two-sample t-test of the means (one-sided with alternative="greater") and an F-test of the variances. With many blocks and dimensions, many tests are made, and the p-values are adjusted with the false discovery rate procedure of Benjamini and Hochberg [[70](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@benjamini:1995)], which keeps the expected share of false rejections among all rejections below the level α. A block is significant when it is significant in every dimension that can be tested.

#### 8.4.2 Selection makes tests optimistic



Example 8.3: Significant blocks in pure noise

Task. ISA is run with permissive thresholds on two simulated matrices of 100×50 cells: one of pure standard normal noise, and one with two planted blocks of mean 1.5 in noise of standard deviation 1. Do the permutation and dimension tests tell the two apart?

```
rng = np.random.default_rng(0)
noise = rng.normal(size=(100, 50))
X, truth = bk.datasets.make_planted_blocks(
    (100, 50),
    n_blocks=2,
    kind="constant",
    signal=1.5,
    noise=1.0,
    overlap=False,
    random_state=1,
)
for name, data in [("pure noise", noise), ("planted blocks", X)]:
    blocks = (
        bk.ISA(thr_row=1.0, thr_col=1.0, random_state=0)
        .fit(data)
        .blocks_
    )
    pvals = [
        bk.significance.permutation_test(
            b, data, "mean", n_perm=499, random_state=0
        )[1]
        for b in blocks
    ]
    n_small = sum(p < 0.01 for p in pvals)
    print(f"{name:15s} blocks {len(blocks):3d}  p < 0.01 for {n_small}")

```

Example 10_evaluation/plot_03_significance:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_03_significance.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_03_significance.ipynb)

Results. On pure noise ISA finds 93 modules, and every one of them has a permutation p-value below 0.01. On the matrix with blocks it finds 6 modules, all with p<0.01 as well. The test does not separate the two cases at all. The reason is not a flaw of the test but of its use: ISA selected each module because its rows and columns have high values, and a random block of the same shape has not been selected. Compared with random blocks, a selected block always looks good. The dimension-wise tests are fooled in the same way:

```
for name, data in [("pure noise", noise), ("planted blocks", X)]:
    blocks = (
        bk.ISA(thr_row=1.0, thr_col=1.0, random_state=0)
        .fit(data)
        .blocks_
    )
    table, significant = bk.significance.dimension_tests(
        blocks, data, alternative="greater"
    )
    print(
        f"{name:15s} significant in every dimension:"
        f" {len(significant)} of {len(blocks)}"
    )

```

Example 10_evaluation/plot_03_significance:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_03_significance.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_03_significance.ipynb)

All 93 noise modules are significant in both dimensions after FDR adjustment, because their rows were chosen for being high on their columns and their columns for being high on their rows.

Lesson. A test computed on the data that selected a block is not a test of that block.

This is the problem of selective inference: a test computed on the data that selected the hypothesis is not valid for that hypothesis. The tests remain useful in two situations. They are valid for blocks that were defined independently of the data being tested, for example blocks found on one part of the data and tested on another part. And they are informative between the blocks of one search: a block that fails a dimension test even though the search selected it has a dimension that adds nothing, as the dense-rows artefact of section [6.3](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-770006.3) shows.

#### 8.4.3 Stability

Stability asks a question that selection cannot fake: whether the search finds the same block on other data from the same source [[56](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@meinshausen:2010)]. With only one data set at hand, subsamples stand in for new data. significance.bootstrap_stability fits the estimator to the full data and to n_boot subsamples of the rows (or of another dimension), each with a share fraction of them, maps the blocks of every subsample back to the full index set, and records for every block of the full fit its best Jaccard match among the blocks of the subsample, both restricted to the subsampled rows. The stability of a block is the mean of these matches, so it is the recovery of eq. ([8.2]) for a single block, with the full fit playing the role of the truth.

![Algorithm](https://complexsystemsintelligence.github.io/biclustkit/book/main_web40x.svg)



Example 8.4: Stability separates real blocks from noise

Task. Compute the subsampling stability of the ISA modules of example [8.3], on the noise and on the planted blocks.

```
est = bk.ISA(thr_row=1.0, thr_col=1.0, random_state=0)
stab_noise = bk.significance.bootstrap_stability(
    est, noise, n_boot=20, random_state=0
)
stab_real = bk.significance.bootstrap_stability(
    est, X, n_boot=20, random_state=0
)
print("stability in noise:", np.round(np.sort(stab_noise)[::-1][:5], 2))
print(
    "stability with blocks:", np.round(np.sort(stab_real)[::-1][:5], 2)
)

```

Example 10_evaluation/plot_03_significance:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_03_significance.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_03_significance.ipynb)

Results. On pure noise the most stable module reaches 0.61, and most stay far lower: a random module is found again in parts at best. On the matrix with two planted blocks, two modules have stabilities of 0.98 and 0.90 — the planted blocks — and the other four fall to 0.15 and below (fig. [8.6]). The gap between the real blocks and the rest is wide, and no threshold on a p-value would have produced it.

![Figure 8.6](https://complexsystemsintelligence.github.io/biclustkit/book/figures/10_evaluation/plot_03_significance_1.png)

Figure 8.6. Subsampling stability of the blocks found by ISA in pure noise and in data with two planted blocks. Only the two planted blocks are found again on almost every subsample.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_03_significance.ipynb)[Example `plot_03_significance.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_03_significance.html)

Lesson. Selection cannot fake reproducibility: real blocks are found again on subsamples, chance blocks are not.

#### 8.4.4 Testing on held-out data

Sample splitting restores the validity of the tests. Split the rows at random into a training half and a test half; run the search on the training half; for every block, take its columns and ask whether the test half contains rows that are high on these columns, for example by a one-sided test of the row means of the test half over the block columns against the row means over random column sets of the same size. A block of pure noise has columns that mean nothing for new rows, and the test fails; a real block brings its columns into the test half, where its own rows light up. The price is power: half the rows are used for the search and half for the test. The same idea applies to every dimension, and it is the bridge between the descriptive use of the tests above and a confirmatory one.

A practical protocol

Run the search, then compute the stability of every block on 20–50 subsamples of 80% of the rows (and, for small numbers of columns, of the columns as well). Keep the blocks whose stability clearly exceeds the largest stability reached on a matrix of the same size whose cells have been permuted, which is the best estimate of what noise can do. Report the permutation and dimension tests only as descriptions of the kept blocks, or compute them on held-out data.

### 8.5 Benchmarks

The measures of the first sections judge one set of blocks. Choosing a method needs many: every method on many data sets, scored by several measures. A benchmark answers the question of section [8.1] many times over. Figure [8.7] shows its parts: a family of data sets that vary one factor at a time, a set of estimators, the external measures, and a summary that turns the resulting table into a ranking.

![Figure 8.7](https://complexsystemsintelligence.github.io/biclustkit/book/main_web41x.svg)

Figure 8.7. The parts of a benchmark and the functions of the package that build them.

#### 8.5.1 Designing a benchmark

A synthetic benchmark plants blocks of known kind, size and noise and asks each method to find them. The comparative studies of the field have converged on a few design rules [[4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006), [17](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@padilha:2017), [52](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@eren:2013)]. Vary one factor at a time — the kind of block, the noise, the overlap, the size of the matrix, the number of blocks — so that the effect of each can be read. Use several data sets per setting, because a single random matrix can favour any method by chance. Give every method the information it needs and no more: the number of blocks if it requires one, a binarization if it works on binary data. And tune the parameters of every method on data that is not used for the comparison, or not at all; a method tuned on the benchmark looks better than it is.

benchmark_suite generates such a family: for every combination of kind, shape, noise level and overlap it plants a number of blocks with make_planted_blocks and names the data set after its setting. run_benchmark fits a fresh clone of every estimator on every data set, optionally binarizing the input for the binary methods, computes the external measures and returns a tidy table with one row per data set, method and measure, together with the run time and any error message, so that a failing method does not stop the benchmark.

#### 8.5.2 Six methods on sixteen data sets



Example 8.5: A benchmark of six methods

Task. Build a benchmark of simulated data sets and compare six numeric biclustering methods on it.

```
datasets = bk.benchmark.benchmark_suite(
    kinds=("constant", "additive"),
    noise_levels=(0.5, 1.0, 1.5, 2.0),
    overlap=(False, True),
    random_state=0,
)
print(
    len(datasets),
    "data sets:",
    [name for name, X, truth in datasets][:3],
    "...",
)

```

Example 10_evaluation/plot_01_benchmark:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_01_benchmark.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_01_benchmark.ipynb)

```
methods = {
    "ISA": bk.ISA(random_state=0),
    "Plaid": bk.Plaid(3, random_state=0),
    "LAS": bk.LAS(3, random_state=0),
    "FABIA": bk.FABIA(3, random_state=0),
    "SSVD": bk.SSVD(3, random_state=0),
    "ChengChurch": bk.ChengChurch(3, delta=0.5, random_state=0),
}
results = bk.benchmark.run_benchmark(methods, datasets)
print(results.head())
table = results[results.measure == "recovery"].pivot(
    index="dataset", columns="method", values="value"
)
print(table.round(2))

```

Example 10_evaluation/plot_01_benchmark:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_01_benchmark.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_01_benchmark.ipynb)

Results. The benchmark of the example has sixteen data sets: constant and additive blocks, four noise levels from 0.5 to 2 standard deviations around a block level of 3, and disjoint or overlapping blocks, three blocks in a 100×50 matrix each. Six methods are compared: ISA, Plaid, LAS, FABIA, the sparse SVD and Cheng and Church.

The table of recoveries printed by the example, and fig. [8.8], show four patterns. On disjoint blocks, LAS, Plaid, FABIA and the sparse SVD are nearly perfect up to a noise of 1.5 and remain above 0.8 at 2; ISA loses some blocks at higher noise. Overlap changes the ranking: the sparse SVD drops to about 0.25 on every overlapping data set, for the reason analysed in chapter [5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-610005); LAS falls mostly to 0.5–0.8 because it subtracts a found block before the next search, which distorts the overlapping one; Plaid and FABIA, which model overlapping layers as sums, are the most robust on average, although FABIA fails on one of the eight overlapping data sets (0.39). Cheng and Church find none of the planted blocks, as in chapter [4](https://complexsystemsintelligence.github.io/biclustkit/book/04-biclusters-in-numeric-data.html#x7-530004). And no method is best everywhere: LAS wins on disjoint constant blocks at high noise, ISA on overlapping constant blocks at low noise, FABIA on overlapping additive blocks at high noise.

![Figure 8.8](https://complexsystemsintelligence.github.io/biclustkit/book/figures/10_evaluation/plot_01_benchmark_1.png)

Figure 8.8. Mean recovery of six methods as a function of the noise, on disjoint (left) and overlapping (right) planted blocks of constant and additive kind. Overlap changes the ranking more than noise does.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_01_benchmark.ipynb)[Example `plot_01_benchmark.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_01_benchmark.html)

Lesson. No method is best everywhere. This is the rule rather than the exception in comparisons of biclustering methods [[17](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@padilha:2017), [52](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@eren:2013)], and it raises the question of the next section: how to rank methods that win on different data sets and different measures.

#### 8.5.3 Benchmarks with real data

Synthetic data control the truth but not the realism. Real data with a known structure complement them. Gene-expression data sets with known tissue classes are the most common: a biclustering whose blocks separate the classes has found the main structure, and the 35 cancer data sets of de Souto et al. [[79](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@desouto:2008)], analysed in section [10.2](https://complexsystemsintelligence.github.io/biclustkit/book/10-genes-and-cancer.html#x13-12600010.2), are a standard collection. Biological annotations such as gene ontology categories give a weaker, partial truth: the blocks are scored by the enrichment of their genes in annotated categories [[4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006), [17](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@padilha:2017)]. In every case the truth covers only part of the structure, and a method may find real blocks that the reference does not contain, so external measures on real data are lower bounds of the quality of a method.

### 8.6 Ranking methods

A benchmark produces a table of scores, one row per data set and measure, one column per method. This section explains why the column means are a poor summary of such a table, introduces the sum of ranking differences as a better one, shows how to tell real differences from chance, and ranks the methods of the benchmark.

#### 8.6.1 Why averages mislead

The obvious summary of a benchmark is the mean score of every method. It hides two things. First, scores from different data sets and measures are on different scales of difficulty: a recovery of 0.8 is excellent on a hard data set and poor on an easy one, and the mean mixes them. Second, a method can reach a good mean by being excellent on a few cases and poor on the others, while another is never the best but always close to it. Which of the two is preferable depends on the purpose, but the mean cannot tell them apart.

A small table shows the effect. Three methods are scored on four cases:

| case | A | B | C | reference (row maximum) |
|---|---|---|---|---|
| 1 | 0.9 | 0.8 | 0.5 | 0.9 |
| 2 | 0.7 | 0.9 | 0.6 | 0.9 |
| 3 | 0.4 | 0.6 | 0.8 | 0.8 |
| 4 | 0.8 | 0.5 | 0.3 | 0.8 |
| mean | 0.70 | 0.70 | 0.55 |  |

A and B have the same mean. But the cases on which B scores high are the cases on which the best method scores high; the order of the cases by B’s score follows the order of the cases by the best score. That is the idea of the sum of ranking differences.

#### 8.6.2 The sum of ranking differences

Héberger proposed to compare methods with a reference through the rankings they induce on the cases [[80](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@heberger:2010)]. The reference is the ideal method; when no gold standard exists, a consensus serves: the row-wise maximum for scores that should be high, the minimum for errors, or the row average. For every method, the cases are ranked by its scores and by the reference, and the sum of ranking differences is

| SRD⁡=∑i=1n\|rank⁡i(method)−rank⁡i(reference)\|, | (8.3) |
|---|---|

with tied values receiving their average rank [[81](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kollar:2013)]. A method that orders the cases exactly as the reference has SRD ⁡=0. The largest possible value, reached by the reverse order, is n2∕2 for even n and (n2−1)∕2 for odd n; dividing by it gives the normalised SRD ⁡%, comparable across tables of different size.

In the small example, the reference ranks the cases (3.5,3.5,1.5,1.5) (two ties). Method A ranks them (4,2,1,3), so SRD ⁡A=0.5+1.5+0.5+1.5=4; B ranks them (3,4,2,1), so SRD ⁡B=2; C ranks them (2,3,4,1), so SRD ⁡C=5. With the maximum 42∕2=8, the normalised values are 50%, 25% and 62.5%. B is closest to the reference, although its mean equals A’s.



Example 8.6: SRD by hand and with srdkit

Task. Three methods are scored on six data sets. Rank them by their sum of ranking differences from the row maximum, and compare with their means.

```
scores = pd.DataFrame(
    {
        "A": [0.95, 0.90, 0.80, 0.70, 0.55, 0.40],
        "B": [0.99, 0.60, 0.85, 0.75, 0.50, 0.45],
        "C": [0.70, 0.72, 0.65, 0.90, 0.68, 0.66],
    },
    index=[f"data set {i}" for i in range(6)],
)
scores["reference"] = scores[["A", "B", "C"]].max(axis=1)
print(scores)

```

Example 10_evaluation/plot_00_srd_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_00_srd_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_00_srd_steps.ipynb)

Computation. Every column is ranked (1 for the lowest score, ties averaged), and the absolute differences from the ranks of the reference are summed; srdkit does the same and normalises.

```
ranks = scores.apply(lambda col: rankdata(col))  # 1 = lowest score
diff = ranks[["A", "B", "C"]].sub(ranks["reference"], axis=0).abs()
print(ranks)
print("SRD:", diff.sum().to_dict(), " maximum for 6 cases:", 6**2 // 2)

```

Example 10_evaluation/plot_00_srd_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_00_srd_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_00_srd_steps.ipynb)

```
res = srdkit.srd(scores[["A", "B", "C"]].to_numpy(), reference="max")
print(res)

```

Example 10_evaluation/plot_00_srd_steps:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_00_srd_steps.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_00_srd_steps.ipynb)

![Figure 8.9](https://complexsystemsintelligence.github.io/biclustkit/book/figures/10_evaluation/plot_00_srd_steps_1.png)

Figure 8.9. Rank of every data set by each method against its rank by the reference; the grey bars are the ranking differences, whose sum is the SRD. Method C scores highest on average but orders the data sets differently from the best achievable scores.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_00_srd_steps.ipynb)[Example `plot_00_srd_steps.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_00_srd_steps.html)

Results. The reference ranks the data sets 6, 4.5, 3, 4.5, 2, 1 (data sets 1 and 3 share the reference score 0.90). Method A ranks them 6, 5, 4, 3, 2, 1 and differs by 0.5, 1 and 1.5 on three of them, SRD ⁡A=3; B differs on four data sets, SRD ⁡B=4; C ranks data set 2 lowest and data set 3 highest, SRD ⁡C=8. With the maximum 62∕2=18, the normalised values are 16.7%, 22.2% and 44.4%, the numbers that srdkit prints. Yet C has the highest mean score, 0.718, against 0.717 for A and 0.69 for B: it is good on the hard data sets and mediocre on the easy ones.

Lesson. SRD rewards a method whose scores follow the difficulty of the cases as the best achievable scores do; the mean rewards height. Both are worth reporting, and they can disagree.

#### 8.6.3 Is the difference real?

Two validation steps accompany SRD [[80](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@heberger:2010), [81](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@kollar:2013)]. The first compares every method with random rankings: the distribution of SRD for random permutations of n cases (exact for small n, by simulation or a normal approximation for large n) shows how small an SRD must be to differ from chance. A method whose SRD lies below the 5% quantile of this distribution ranks the cases significantly more like the reference than a random ranking does; one that lies between the 5% and 95% quantiles cannot be distinguished from random. The second step is cross-validation: the cases are split into folds, SRD is recomputed on every subsample, and the spread of the values shows whether two methods differ consistently or only on the full table. srdkit implements the exact distributions, the randomisation test and several cross-validation schemes; benchmark.srd_ranking turns a tidy benchmark table into the input of srdkit and returns its validated ranking, or falls back to a simple internal implementation when srdkit is not installed.

#### 8.6.4 Ranking the methods of a benchmark



Example 8.7: Ranking the methods of a benchmark

Task. Rerun the benchmark of example [8.5] with five methods and rank them over all 16 data sets and five measures (recovery, relevance, consensus, clustering error and RNIA), that is, over 80 cases, with the row maximum as reference.

```
datasets = bk.benchmark.benchmark_suite(
    kinds=("constant", "additive"),
    noise_levels=(0.5, 1.0, 1.5, 2.0),
    overlap=(False, True),
    random_state=0,
)
methods = {
    "ISA": bk.ISA(random_state=0),
    "Plaid": bk.Plaid(3, random_state=0),
    "LAS": bk.LAS(3, random_state=0),
    "FABIA": bk.FABIA(3, random_state=0),
    "SSVD": bk.SSVD(3, random_state=0),
}
results = bk.benchmark.run_benchmark(methods, datasets)

```

Example 10_evaluation/plot_02_srd:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_02_srd.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_02_srd.ipynb)

```
ranking = bk.benchmark.srd_ranking(results)
print(ranking)

```

Example 10_evaluation/plot_02_srd:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_02_srd.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_02_srd.ipynb)

Results. LAS is closest to the reference (SRD ⁡%=18.6), followed by Plaid (24.5); FABIA, the sparse SVD and ISA follow at 35–38% (fig. [8.10]). Every method is significantly closer to the reference than a random ranking (the largest of the p-values is 3⋅10−9), which says that all five capture the difficulty of the cases.

The ranking deserves a second look, because it is not the ranking by level. By the mean of each measure, Plaid is the best method on every one of the five (mean recovery 0.92, relevance 0.92, RNIA 0.93), FABIA is second, and LAS only third or fourth (recovery 0.84, relevance 0.84). SRD compares orderings, not levels: it rewards a method whose scores rise and fall across the 80 cases together with the best achievable score, whatever their height. LAS does exactly that, consistently a little below the best; Plaid is often the best itself, but where it falls behind, mainly on overlapping data sets at high noise, it falls behind on cases where another method scores well, and these cases cost it in the ranking. The two summaries answer different questions — how high, and how consistent — and both are worth reporting. Here they agree that Plaid and LAS are the safer choices and that the sparse SVD and ISA are the weaker ones for this kind of data, and they disagree on the order of the first two.

![Figure 8.10](https://complexsystemsintelligence.github.io/biclustkit/book/figures/10_evaluation/plot_02_srd_1.png)

Figure 8.10. Normalised sum of ranking differences of five methods over 16 data sets and five external measures, with the row maximum as reference; smaller is closer to the ideal.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/10_evaluation/plot_02_srd.ipynb)[Example `plot_02_srd.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/10_evaluation/plot_02_srd.html)

Lesson. Report how high and how consistent; when the two disagree, look at the cases where the leader falls behind.

### 8.7 Choosing without a ground truth

On real data the truth is unknown, and the external measures are not available. Three kinds of evidence remain. Internal measures judge each block by the pattern it was meant to have (section [8.3]): residue for additive blocks, purity for binary ones, order score for trends. They are necessary but not sufficient, because every method optimises one of them, and a block can fit its pattern perfectly by being small. Stability judges whether the method finds the same blocks on subsamples of the data (section [8.4.3]); a method whose blocks change with every subsample has found nothing reproducible. And agreement between methods judges whether different methods, built on different assumptions, find overlapping blocks; a block found by several is more credible than a block found by one. SRD combines such evidence as well: with methods as columns and data sets × internal measures as rows, and the row average as reference, it ranks the methods by their consistency with the consensus of all [[80](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@heberger:2010)]. The case study of section [10.2](https://complexsystemsintelligence.github.io/biclustkit/book/10-genes-and-cancer.html#x13-12600010.2) uses SRD in this way on real data with a partial truth.

In a nutshell: Measuring blocks and choosing methods

- All external measures start from the Jaccard similarity of two blocks, which is strict because it multiplies the row and column overlaps. Recovery asks whether every true block was found, relevance whether every found block is real; the consensus score pairs blocks one to one; CE and RNIA compare covered cells with multiplicities; cell precision and recall compare the union of the blocks.
- Controlled distortions show what each measure is blind to: extra blocks do not touch recovery, splits do not touch RNIA, fragments do not touch cell precision, and only the consensus score catches all of them.
- Internal measures check the pattern of a block but reward small blocks; efficacy and modularity judge a whole partition.
- Computed on the data that selected the block, permutation and dimension tests are optimistic; subsampling stability and held-out tests separate real blocks from artefacts.
- A benchmark varies one factor at a time; on planted blocks no method is best everywhere. The sum of ranking differences ranks methods by how their scores follow the difficulty of the cases; randomisation tests and cross-validation tell real differences from chance. Without a ground truth, combine internal measures, stability and the agreement of methods.

Measures and rankings are numbers. A reader also needs to see the blocks: which rows and columns they contain, how they overlap and how they stand out from the background. The next chapter turns blocks into pictures.

### Exercises



1.
Construct found and true block sets with recovery 1 and relevance 0.1, and with recovery 0.33 and relevance 1. What are their consensus scores?

2.
Show that keeping a share f of the rows and of the columns of every block gives a recovery of about f2. Compare with the left panel of fig. [8.5].

3.
Why can a method score higher on cell recall than on recovery? Give an example.

4.
Permute the cells of the planted-block matrix and compute the stability of the ISA modules. What is the largest stability reached?

5.
Implement the held-out test of section [8.4.4] for ISA and apply it to the noise and the planted-block matrix.

6.
How many of 93 independent tests at level 0.05 would be rejected under the null hypothesis without adjustment, and how many after Benjamini–Hochberg adjustment at FDR 0.05?

7.
Add MDMBC with a binarization at the column 0.8-quantile (the binarize argument of run_benchmark) to the benchmark. Where does it rank?

8.
Show that the maximal SRD of n cases is n2∕2 for even n. Which ranking reaches it?

9.
Use the row average instead of the row maximum as reference in example [8.6]. Does the ranking change?

10.
Add a method that returns a random block set to the benchmark. Where does its SRD fall relative to the random distribution?
