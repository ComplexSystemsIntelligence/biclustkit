# biclustkit

[![PyPI](https://img.shields.io/pypi/v/biclustkit.svg)](https://pypi.org/project/biclustkit/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25442936.svg)](https://doi.org/10.5281/zenodo.25442936)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Book: CC BY 4.0](https://img.shields.io/badge/Book-CC%20BY%204.0-lightgrey.svg)](https://complexsystemsintelligence.github.io/biclustkit/book/)

**Biclustering, multi-way and multi-block clustering of binary, numeric and count data in Python.**

How does biclustkit compare with other packages for biclustering? See [choosing a package](https://complexsystemsintelligence.github.io/biclustkit/choosing.html).

`biclustkit` finds *blocks* in data: subsets of rows and columns of a matrix (biclusters),
subsets of every dimension of a tensor (triclusters, n-sets), groups of members spanning
several linked tables, and blocks with graded (fuzzy) memberships. Every estimator returns
the same `BlockSet` object, so evaluation, significance testing, selection, benchmarking and
visualisation work the same way for all of them.

The package is the companion of the open book *Finding Blocks in Data: Biclustering,
Multi-Way and Multi-Block Clustering in Python* (J. Abonyi, CC BY 4.0) and belongs to the
toolbox family of the [AbonyiLab](https://www.abonyilab.com) research group
([ComplexSystemsIntelligence](https://complexsystemsintelligence.github.io)).

## The book

The book is in [`book/`](book): 11 chapters in five parts (foundations, biclustering a
matrix, beyond two dimensions, evaluation, case studies), with every figure produced by an
example script of [`examples/`](examples) and every code listing cut from them. Case studies
use the yeast cell-cycle data, the alarm and operator-action log of an alkylation plant
(via *alarmkit*), the CWTS Leiden Ranking Open Edition 2026 (bundled, CC0) and the 35 cancer
data sets of de Souto et al. Build it with `book/build.sh` (PDF), `book/epub/make_epub.py`
(EPUB) and `book/web/make_web.py` (web edition).

## Why

On a 0/1 matrix an all-ones bicluster that cannot be extended is at the same time a closed
itemset, a formal concept and a Boolean factor (Király et al., 2014). `biclustkit` puts these
views behind one interface and extends them to n-way arrays (MDMBC, closed n-sets, Boolean
tensors), to linked tables and to fuzzy memberships. Many of these methods were available only
in R, MATLAB, Java or C++; here they are pure Python (NumPy/SciPy), MIT-licensed and
scikit-learn compatible.

## Install

```bash
pip install biclustkit                 # core
pip install "biclustkit[graphs]"       # + networkx loaders and lattice plots
pip install "biclustkit[toolboxes]"    # + cocross, hatvis, srdkit, fuzzyclust, easyiec
```

## Quick start

```python
import biclustkit as bk

# a binary 3-way array with three planted, overlapping blocks
X, truth = bk.datasets.make_planted_blocks((80, 40, 10), n_blocks=3, kind="binary",
                                           noise=0.05, background=0.05, random_state=5)

model = bk.MDMBC(search="population", min_purity=0.85, random_state=0).fit(X)
print(bk.metrics.external_report(model.blocks_, truth))

table, significant = bk.significance.dimension_tests(model.blocks_, X, alternative="greater")
bk.viz.plot_tensor_block(X, model.blocks_[0])
```

Two-way estimators also expose `rows_` and `columns_`, so
`sklearn.metrics.consensus_score(model.biclusters_, ...)` works directly.

## Methods

| Structure | Estimators | Origin of the method (original software) |
| --- | --- | --- |
| Binary, two-way | `ClosedBiclusters`, `Bimax`, `BiBit`, `BitTable`, `FCPMiner`, `IBBiG` | Prelić et al. 2006 (R *biclust*); Rodriguez-Baena et al. 2011; Király, Gyenesei, Abonyi 2014 (MATLAB); Király, Laiho, Abonyi, Gyenesei 2014 (Java); Gusenleitner et al. 2012 (R *iBBiG*) |
| Numeric, two-way | `ChengChurch`, `ISA`, `Plaid`, `XMotifs`, `LAS`, `UniBic`, `QUBIC` | Cheng & Church 2000; Bergmann et al. 2003; Lazzeroni & Owen 2002, Turner et al. 2005; Murali & Kasif 2003; Shabalin et al. 2009; Wang et al. 2016 (R *runibic*); Li et al. 2009 (R *QUBIC*) |
| Partitional | `SpectralCoclustering`, `SpectralBiclustering`, `CoclustMod`, `CoclustInfo` | scikit-learn wrappers; native modularity and information-theoretic co-clustering |
| Model based | `LatentBlockModel`, `BipartiteSBM`, `SparseBiclustering` | Govaert & Nadif 2003 (R *blockcluster*, *blockmodels*); Tan & Witten 2014 (R *sparseBC*) |
| Factor models | `BooleanMF`, `FABIA`, `SSVD`, `BooleanCP`, `WalkNMerge` | Bělohlávek & Vychodil 2010; Hochreiter et al. 2010 (Bioconductor *fabia*); Lee et al. 2010, Sill et al. 2011 (R *s4vd*); Miettinen 2011; Erdős & Miettinen 2013 |
| Multi-way | `MDMBC`, `ClosedNSets`, `TensorBlockModel`, `DeltaTrimax` | Kosztyán, Telcs, Abonyi 2022 (MATLAB); Cerf et al. 2009 (C++ *d-peeler*); Wang & Zeng 2019 (R *tensorsparse*); Bhar et al. 2012 |
| Multi-block | `CLUSTATIS`, `StatisRowClustering`, `LinkedBlocks` | Llobell et al. 2019–2020 (R *ClustBlock*); new in biclustkit |
| Fuzzy | `FCCM`, `FuzzyCoDoK`, `FuzzyMDMBC` | Oh, Honda, Ichihashi 2001; Kummamuru et al. 2003; Honda et al. 2017 (3-mode); new in biclustkit |

New methods of the package: population-based (memetic) MDMBC with an `accept` callback for
expert-in-the-loop search, `FuzzyMDMBC`, `LinkedBlocks`, threshold-robust closed n-sets
(`ThresholdStack` + `ClosedNSets`), dimension-wise significance with FDR control, and SRD-based
method ranking.

All re-implementations are written from the publications; no GPL source code was translated,
which keeps the package MIT-licensed. See `docs/validation.rst` for how every estimator was
checked.

## Around the estimators

* `biclustkit.binarize` – thresholds, three-state coding, threshold stacks, sensitivity analysis
* `biclustkit.metrics` – recovery, relevance, consensus, CE, RNIA, fuzzy Jaccard; MSR, purity, order score
* `biclustkit.significance` – dimension-wise t/F tests (MDMBC), permutation tests, bootstrap stability
* `biclustkit.select` – merging, containment removal, greedy and MDL tiling
* `biclustkit.benchmark` – planted-block suites, tidy result tables, SRD ranking (via *srdkit*)
* `biclustkit.viz` – reordered heatmaps (via *cocross*), profiles, memberships, lattices, bipartite graphs, hypergraphs (via *hatvis*)
* `biclustkit.ordering` – the *cocross* bridge: seriation, block orders, `Schema` conversion, cell measures, structure test; `SeriationCoclustering` builds a co-clustering on it
* scikit-learn compatible: every two-way estimator passes `check_estimator` and has the `BiclusterMixin` interface
* `biclustkit.io` – R *biclust* text format, FIMI/SPMF transactions, JSON
* `biclustkit.datasets` – generators (planted, fuzzy, linked tables, book toy example) and loaders
  (Southern Women, Les Misérables, Leiden Ranking, Erasmus mobility, event logs)

## Citing

If you use the package, please cite the book and, for MDMBC, Kosztyán Z. T., Telcs A.,
Abonyi J. (2022) A multi-block clustering algorithm for high dimensional binarized sparse data.
*Expert Systems with Applications* 191, 116219.

## License

MIT (code). The book is CC BY 4.0.

## Citing

If you use `biclustkit` or the book, please cite the software archive on Zenodo,
[doi:10.5281/zenodo.25442936](https://doi.org/10.5281/zenodo.25442936) (all versions; version 0.3.0 is
[doi:10.5281/zenodo.25567332](https://doi.org/10.5281/zenodo.25567332)):

> J. Abonyi. *biclustkit: biclustering, multi-way and multi-block clustering in Python*
> and the open book *Finding Blocks in Data*. University of Pannonia, 2026.
> https://doi.org/10.5281/zenodo.25442936

