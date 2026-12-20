# Changelog

## 0.2.0 (2026-12)
* The companion book *Finding Blocks in Data* in `book/` (LaTeX, PDF, EPUB and
  web editions; 11 chapters in five parts). Every chapter opens with a roadmap
  and ends with a summary and a transition; every example is a numbered box
  with task, computation, results and lesson; every algorithm is traced step
  by step on a small example; the imprint states in one sentence how the
  book was made; a reading guide with a map of the chapters and a list of
  notation precede the text.
* Gallery reorganised into twelve sections that follow the chapters of the book
  (39 examples; new: shopping baskets, exam points coded in bits,
  Close-by-One step by step, co-clustering a loan table step by step, the
  numeric algorithms step by step, factors and fuzzy memberships step by
  step, baskets over four weeks, customers--products--suppliers as linked
  tables, SRD by hand, biclustering vs co-clustering, seriation
  co-clustering, how the external measures react).
* Binarization: `Threshold(method="zscore")` and `method="otsu"` (Otsu's
  between-class variance criterion, also as `binarize.otsu_threshold`);
  `Discretizer(strategy="uniform" | "kmeans")` besides equal-frequency bins.
* Example scripts formatted with black to 72 columns, so that the listings fit
  the example boxes of the book.
* scikit-learn compatibility: every two-way estimator passes
  `sklearn.utils.estimator_checks.check_estimator` (input validation through
  `validate_data`, sparse input, estimator tags, capped group numbers).
* New module `biclustkit.ordering`, the bridge to the *cocross* toolbox:
  seriation by name, block orders, conversion between `LinkedTables` and the
  cocross `Schema`, cell measures, the permutation test of block structure and
  the two-layer bipartite drawing. `LinkedBlocks.fit` accepts a cocross `Schema`.
* New estimator `SeriationCoclustering`: cocross seriation followed by the
  efficacy-optimal cutting into diagonal cells.
* `viz.plot_bigraph`: blocks as bicliques of the bipartite graph;
  `viz.block_order` orders categories inside equal membership patterns by a
  cocross seriation.
* `LatentBlockModel(family="auto")` chooses Bernoulli, Poisson or Gaussian from
  the data.
* `CoclustMod` and `CoclustInfo` are native implementations (no CoClust
  dependency).
* `SSVD`: the BIC of the adaptive lasso is evaluated at every sparsity pattern,
  which fixes the over-selection of rows.
* `rv_coefficient` accepts data tables as well as configuration matrices.
* `dimension_tests` skips dimensions without a negation (``testable`` column).
* New data: `load_leiden_2026` (bundled CWTS Leiden Ranking Open Edition 2026
  extract, CC0), `load_yeast_tavazoie` and `load_cancer_benchmark` (downloaded
  once and cached).

## 0.1.0 (2026-12)
First release: 35 estimators for two-way, multi-way, multi-block and fuzzy
block discovery; binarization, metrics, significance, selection, benchmark
(SRD), visualisation, I/O and data set modules; 7 gallery examples; 62 tests.
