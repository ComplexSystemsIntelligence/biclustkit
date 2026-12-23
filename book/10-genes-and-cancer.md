# 10 Genes and cancer

> This chapter applies the methods of the book to gene expression, the field in which biclustering was born.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/10-genes-and-cancer.html

## Chapter 10
Genes and cancer

This chapter applies the methods of the book to gene expression, the field in which biclustering was born. The first case is the yeast cell-cycle matrix on which Cheng and Church introduced biclustering: three methods built on three views of a block — low residue, preserved order and sparse factors — are compared, and a single time point turns out to dominate the largest blocks of all three. The second case is a benchmark of 35 cancer data sets with known tissue classes, on which five co-clustering and two biclustering methods are scored and ranked by the sum of ranking differences. Together they show what a real application adds to the planted examples of the earlier chapters: the truth is partial, the preprocessing matters, and agreement between methods is worth more than any single result.

### 10.1 Gene expression: the yeast cell cycle

The yeast cell-cycle data of Cho et al., as preprocessed by Tavazoie et al., are the matrix on which Cheng and Church introduced biclustering. This chapter analyses them with three methods built on three views of a block — low residue, preserved order and sparse factors — compares what they find, and uncovers a single time point that dominates the largest blocks of all three, a reminder that a block can be a property of the measurement as well as of the biology.

| Data | 2884 genes×17 time points of the yeast cell cycle |
|---|---|
| Question | Which groups of genes respond together, and in which phases? |
| Input | Integer-scaled expression values; log-scaled and gene-standardised for the factor model |
| Result | Five blocks per method, their residues and order scores, their agreement |
| In biclustkit | datasets.load_yeast_tavazoie, ChengChurch, UniBic, FABIA |
|  |

#### 10.1.1 The data

Cho et al. measured the expression of the yeast genome at 17 time points, ten minutes apart, after synchronising the cells, which covers about two cell cycles [[82](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@cho:1998)]. Tavazoie et al. selected the 2884 genes with the most significant variation and used the data to find regulatory modules by clustering [[83](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@tavazoie:1999)]; Cheng and Church took the same matrix, scaled the values to integers between 0 and 600, and introduced biclustering on it [[1](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@cheng:2000)]. The matrix has become a standard test of biclustering methods [[4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006)]. The loader of the package downloads it once from the repository of the biclustlib library [[17](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@padilha:2017)] and caches it; missing values, coded as −1, become NaN. Two genes with missing values and a few constant genes are removed.



Example 10.1: Loading the yeast data

Task. Load the expression matrix of the yeast cell cycle and remove the genes with missing or constant values.

```
yeast = (
    bk.datasets.load_yeast_tavazoie().dropna()
)  # two genes have missing values
yeast = yeast[yeast.std(axis=1) > 0]  # and some are constant
X = yeast.values
Z = np.log2(np.maximum(X, 1))
Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
print(X.shape)

```

Example 12_cases/plot_01_yeast:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_01_yeast.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_01_yeast.ipynb)

Results. The three methods see the data differently. Cheng and Church work on the integer-scaled values, as in their paper, with the residue limit δ=300. UniBic works on the same values, but only their order within every gene matters to it. FABIA works on the logarithm of the values, standardised for every gene, so that the factors describe relative changes and not the level of expression.

Lesson. The matrix is a standard test bed of biclustering; how it is scaled decides what each method sees, so the scaling is chosen per method.



Example 10.2: Three views of the yeast data

Task. Run Cheng and Church, UniBic and FABIA, five blocks each, and compare the shapes and the gene sets of their blocks.

```
found = {
    "Cheng-Church": bk.ChengChurch(
        n_blocks=5, delta=300, random_state=0
    )
    .fit(X)
    .blocks_,
    "UniBic": bk.UniBic(n_blocks=5, min_cols=6, random_state=0)
    .fit(X)
    .blocks_,
    "FABIA": bk.FABIA(n_components=5, random_state=0).fit(Z).blocks_,
}
rows = 
for name, bs in found.items():
    for k, b in enumerate(bs):
        rows.append(
            {
                "method": name,
                "block": k,
                "genes": b.shape[0],
                "times": b.shape[1],
                "MSR (raw)": bk.metrics.msr(b, X),
                "order": bk.metrics.order_score(b, X),
            }
        )
print(pd.DataFrame(rows).round(2).to_string(index=False))

```

Example 12_cases/plot_01_yeast:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_01_yeast.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_01_yeast.ipynb)

Results. The three methods return blocks of very different shapes. Cheng and Church find large blocks over almost all time points: 611 genes over all 17, then blocks of about a hundred genes over 13–17 time points, each with a residue just below 300. They are groups of genes with a common shape over the whole time course, which is what a residue criterion on time-course data finds. UniBic finds blocks of 136–236 genes over exactly six time points, the minimum it was given, with an order score of one or nearly one: every gene of a block ranks the six time points in the same order. Their residues are higher (300–510) than those of Cheng and Church, because genes that share an order need not share a shape. FABIA finds blocks of 500–880 genes over two to six time points: sparse factors of the standardised data, each a group of genes that deviate strongly on a few time points.

```
genes = {
    name: np.flatnonzero(np.any([b.masks[0] for b in bs], axis=0))
    for name, bs in found.items()
}
for a in genes:
    jac = {
        b: len(np.intersect1d(genes[a], genes[b]))
        / len(np.union1d(genes[a], genes[b]))
        for b in genes
        if b != a
    }
    print(a, {b: round(v, 2) for b, v in jac.items()})

```

Example 12_cases/plot_01_yeast:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_01_yeast.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_01_yeast.ipynb)

The gene sets of the methods overlap only partly: the Jaccard similarity of the union of the genes of all five blocks is 0.32 between Cheng and Church and FABIA, 0.22 between UniBic and FABIA, and 0.13 between Cheng and Church and UniBic. Three methods with three notions of a block find three partly different sets of patterns, each legitimate under its own definition; this is the normal situation with real data, not a failure of one of the methods.

Lesson. Three notions of a block find three partly different sets of patterns, each legitimate under its own definition; this is the normal situation with real data.

#### 10.1.2 A time point that dominates

The profiles of the first block of every method share one feature (fig. [10.1]): a sharp dip at time point 9. The largest Cheng and Church block contains it, four of the five UniBic blocks contain it, and so do four of the five FABIA blocks. A closer look at the data explains why. At time point 9 the median expression is the lowest of all 17 time points, the spread of the log values is the largest (2.87 against 1.3–2.4 elsewhere), and 26% of the genes have their minimum there, where one in seventeen would be expected. Either a large part of the genome responds strongly at this phase of the cycle, or this measurement differs from the others in a way that affects many genes at once, for example through the hybridisation or the scaling of the array. Biclustering alone cannot tell the two apart; what it does is to make the effect impossible to overlook.

![Figure 10.1](https://complexsystemsintelligence.github.io/biclustkit/book/figures/12_cases/plot_01_yeast_1.png)

Figure 10.1. Standardised log expression of the genes of the first block of each method (at most 150 genes shown, mean in orange); the time points of the block are shaded. All three blocks are dominated by the dip at time point 9.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_01_yeast.ipynb)[Example `plot_01_yeast.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_01_yeast.html)

The observation has a practical consequence. A column effect of this kind is a property of one column, and it creates blocks out of every group of genes that happens to respond to it. Removing it before the search — centring every column of the log data, or scaling the columns to the same spread — lets the methods find the blocks that are left. Whether that is right depends on whether the effect is biology or measurement, which is a question for the experimenter. The analysis should report both versions.

Preprocessing expression data

Take logarithms of intensities and ratios. Decide whether the level of a gene matters (then keep it) or only its relative changes (then standardise every gene). Check every column for an unusual median, spread or share of extreme values before biclustering; a single unusual array or time point can dominate every method. Remove genes without variation, which every method otherwise places in every block.

#### 10.1.3 What the case shows

The case shows three things that recur in real applications. First, the method defines the block: a residue, an order and a sparse factor are different patterns, and the methods built on them find different blocks in the same data. Second, the methods agree where the data speak loudly, here at time point 9, and that agreement is worth more than any single block. Third, a block is a statement about the data, not yet about the world: a column effect, a batch, a scaling artefact produce blocks as readily as a biological programme does, and the interpretation needs the knowledge of the domain, the stability analysis of section [8.4](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-1000008.4), and if possible an independent annotation such as gene ontology categories [[4](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@prelic:2006), [17](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@padilha:2017)].

### 10.2 Choosing a method on 35 cancer data sets

The last case study turns the evaluation methods of ?? on real data. The 35 cancer gene-expression data sets of de Souto et al. come with known tissue classes, a partial truth for the samples. Five co-clustering methods are compared by how well their sample groups match the classes, two biclustering methods by how well the samples of their blocks do, and the sum of ranking differences ranks the methods over all data sets. The most useful result is not the ranking but the observation of which data sets no method can solve.

| Data | 35 gene-expression data sets, 22–248 samples, 2–14 tissue classes each |
|---|---|
| Question | Which co-clustering method recovers the tissue classes best across data sets? |
| Input | The 500 most variable genes of every data set, log-scaled and standardised per gene |
| Result | Adjusted Rand indices per method and data set; an SRD ranking |
| In biclustkit | datasets.load_cancer_benchmark, five co-clustering estimators, Plaid, FABIA, benchmark.srd_ranking |
|  |

#### 10.2.1 The benchmark

De Souto, Costa, de Araujo, Ludermir and Schliep collected 35 publicly available cancer gene-expression data sets, each with a known class for every sample — tumour types, subtypes, or tumour and normal tissue — and used them to compare clustering methods [[79](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@desouto:2008)]. The collection covers two microarray technologies, between 22 and 248 samples and between 2 and 14 classes, and it has become a standard test bed. The package downloads the data sets from the biclustlib repository [[17](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@padilha:2017)] and caches them; load_cancer_benchmark(name) returns the expression matrix (genes × samples) and the class labels, and CANCER_BENCHMARK lists the 35 names.

The classes concern the samples only. A co-clustering whose sample groups match the classes has found the main structure of the data; its gene groups cannot be checked against a truth. This is a typical situation with real data: the truth is partial, and the measures computed against it are lower bounds of quality (chapter [8](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-930008)).



Example 10.3: Preparing 35 data sets

Task. Load the 35 cancer data sets and bring them to a common form.

```
def prepare(name, n_genes=500):
    X, labels = bk.datasets.load_cancer_benchmark(name)
    A = X.values.astype(float)
    if A.min() >= 0 and A.max() > 100:  # raw intensities: log scale
        A = np.log2(np.maximum(A, 1))
    A = A[
        np.argsort(-A.var(axis=1))[:n_genes]
    ]  # the most variable genes
    A = (A - A.mean(1, keepdims=True)) / (
        A.std(1, keepdims=True) + 1e-9
    )
    return A.T, labels  # samples x genes

```

Example 12_cases/plot_04_cancer:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_04_cancer.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_04_cancer.ipynb)

Results. Every data set is prepared in the same way: raw intensities are log-scaled, the 500 genes with the largest variance are kept, and every gene is standardised. The samples become the rows of the matrix, the genes its columns.

Lesson. A common preparation makes the data sets comparable; keeping the most variable genes decides which structure the methods can see.

#### 10.2.2 Five co-clustering methods and two biclustering methods

The five partitional methods receive the number of classes as the number of row groups: k-means on the samples, as the baseline that clusters only one dimension; spectral biclustering and spectral co-clustering (chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003)), on data shifted to be positive; the Gaussian latent block model with three gene groups (chapter [3](https://complexsystemsintelligence.github.io/biclustkit/book/03-co-clustering-partitions-of-rows.html#x6-320003)); and sparse biclustering with three gene groups. Each is scored by the adjusted Rand index between its sample groups and the classes [[77](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@hubert:1985)]. Plaid and FABIA, which return overlapping blocks rather than a partition, are scored by the class match: for every class, the best Jaccard similarity between the samples of the class and the samples of a block, averaged over the classes.



Example 10.4: Seven methods on 35 data sets

Task. Score five partitional and two biclustering methods by how well their sample groups match the tissue classes.

```
def class_match(blocks, labels):
    """Mean over classes of the best Jaccard match of a block’s samples."""
    best = 
    for c in np.unique(labels):
        m = labels == c
        best.append(
            max(
                [
                    (m & b.masks[0]).sum() / (m | b.masks[0]).sum()
                    for b in blocks
                ]
                + [0]
            )
        )
    return float(np.mean(best))


def labels_of(model, S):
    return model.fit(S).row_labels_


rows = 
for name in bk.datasets.CANCER_BENCHMARK:
    S, labels = prepare(name)
    k = len(np.unique(labels))
    P = S - S.min() + 1  # positive copy for the spectral methods
    scores = {
        "k-means": ari(
            labels, KMeans(k, n_init=10, random_state=0).fit(S).labels_
        ),
        "SpectralBiclustering": ari(
            labels,
            labels_of(
                bk.SpectralBiclustering(
                    (k, k), method="log", random_state=0
                ),
                P,
            ),
        ),
        "SpectralCoclustering": ari(
            labels,
            labels_of(
                bk.SpectralCoclustering(k, random_state=0),
                S - S.min() + 1e-3,
            ),
        ),
        "LatentBlockModel": ari(
            labels,
            labels_of(
                bk.LatentBlockModel(
                    k, 3, family="gaussian", n_init=3, random_state=0
                ),
                S,
            ),
        ),
        "SparseBiclustering": ari(
            labels,
            labels_of(bk.SparseBiclustering(k, 3, random_state=0), S),
        ),
    }
    match = {
        "Plaid (match)": class_match(
            bk.Plaid(k, random_state=0).fit(S).blocks_, labels
        ),
        "FABIA (match)": class_match(
            bk.FABIA(k, random_state=0).fit(S).blocks_, labels
        ),
    }
    rows.append(
        {
            "data": name,
            "samples": S.shape[0],
            "classes": k,
            **scores,
            **match,
        }
    )
res = pd.DataFrame(rows)
print(res.round(2).head(8).to_string(index=False))
print(res.drop(columns=["data"]).mean().round(3))

```

Example 12_cases/plot_04_cancer:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_04_cancer.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_04_cancer.ipynb)

Results. The mean adjusted Rand indices are close together: 0.30 for k-means and spectral co-clustering, 0.28 for spectral biclustering, 0.27 for sparse biclustering and 0.24 for the latent block model. The biclustering methods match the classes with 0.28 (Plaid) and 0.32 (FABIA) on average, on a different scale. The means hide a wide spread (fig. [10.2], left). On six data sets the best method reaches an adjusted Rand index above 0.7 — among them the leukaemia data of Golub et al. and the lymphoma data of Alizadeh et al., which are known to be easy — while on four, the best method stays below 0.1: no method recovers those classes at all.

![Figure 10.2](https://complexsystemsintelligence.github.io/biclustkit/book/figures/12_cases/plot_04_cancer_1.png)

Figure 10.2. Left: adjusted Rand index of the sample groups of five methods with the tissue classes, data sets sorted by the result of k-means. Right: the best index of the five methods against the number of samples of the data set.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_04_cancer.ipynb)[Example `plot_04_cancer.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_04_cancer.html)

Lesson. The means are close, the spread across data sets is wide: the data set matters more than the method.

#### 10.2.3 Ranking the methods



Example 10.5: Ranking the methods by SRD

Task. Rank the five partitional methods over the 35 data sets by their sum of ranking differences from the best result per data set.

```
methods = [
    "k-means",
    "SpectralBiclustering",
    "SpectralCoclustering",
    "LatentBlockModel",
    "SparseBiclustering",
]
tidy = res.melt(
    id_vars="data",
    value_vars=methods,
    var_name="method",
    value_name="value",
)
tidy = tidy.rename(columns={"data": "dataset"}).assign(measure="ARI")
print(bk.benchmark.srd_ranking(tidy, measures=("ARI",)))

```

Example 12_cases/plot_04_cancer:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_04_cancer.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_04_cancer.ipynb)

Results. With the row maximum as reference, spectral co-clustering (SRD ⁡%=19.9) and k-means (20.3) rank first, then the latent block model (25.8), sparse biclustering (27.5) and spectral biclustering (29.7). All five are significantly closer to the reference than random rankings, which says that they all find the difficulty of the data sets: they succeed and fail on the same ones. The differences between the methods are smaller than the differences between the data sets, and no method is best on more than about a third of them. For this kind of data — standardised expression of the most variable genes, sample classes that differ in many genes at once — the co-clustering methods do not beat a k-means clustering of the samples; their gain is the gene groups that come with the sample groups, which k-means does not provide.

Lesson. When all methods succeed and fail on the same data sets, the simplest one is a sound default.

#### 10.2.4 When no method helps

The four data sets on which every method fails are the most instructive part of the result. In them the tissue classes are not the main source of variation of the 500 most variable genes: other differences between the samples — patients, batches, cell composition, subtypes not recorded as classes — dominate, and every unsupervised method finds those instead. Figure [10.2] (right) shows that the number of samples does not explain the failures: some large data sets are among them. An unsupervised method answers the question of what structure the data contain; when that structure is not the one of interest, no choice of method, and no tuning, will change the answer. A supervised selection of genes, or a biclustering method that looks for blocks among many small patterns rather than for the dominant structure, is then the better tool.

Benchmarks on real data

Report the spread across data sets, not only the mean; identify the data sets that no method solves and treat them separately; and remember that a real-data benchmark with a partial truth ranks methods by their ability to find that particular truth, which may not be the structure that the data hold most strongly.

In a nutshell: Genes and cancer

- Cheng and Church find large groups of genes with a common shape over most time points; UniBic finds groups that share the order of six time points; FABIA finds sparse deviations on a few time points.
- The gene sets of the three methods overlap only partly; different notions of a block find different patterns.
- One time point, with the lowest median and the largest spread, dominates the largest blocks of all three methods; column effects must be checked before biclustering.
- On 35 cancer data sets with known tissue classes, five co-clustering methods recover the classes with mean adjusted Rand indices of 0.24–0.30; biclustering blocks match them to a similar degree.
- SRD ranks spectral co-clustering and k-means first; all methods succeed and fail on the same data sets, and differences between data sets dominate.
- On a few data sets no method finds the classes, because they are not the dominant structure of the data.

The next chapter turns from biology to engineering and scientometrics: the alarm log of a chemical plant, where blocks pair situations with the responses of the operators, and a university ranking in four dimensions, where blocks are profiles of excellence.

### Exercises



1.
Centre every column of the log data and rerun the three methods. Does the dip at time point 9 disappear from the blocks, and what replaces it?

2.
Compute the bootstrap stability (section [8.4](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-1000008.4)) of the five UniBic blocks with subsamples of the genes.

3.
Run UniBic with min_cols=8 and min_cols=10. How do the number of genes and the time points of the blocks change?

4.
The cell cycle is periodic with a period of about eight time points. Look for blocks whose time points repeat with this period.

5.
Repeat the comparison with the 100 and the 2000 most variable genes. How do the results change, and for which data sets?

6.
Add CoclustInfo on the data shifted to be positive. Where does it rank?

7.
For one of the data sets where all methods fail, run a principal component analysis and colour the samples by class. Which component separates the classes, if any?

8.
Use the row average instead of the row maximum as the reference of SRD. Does the ranking change?
