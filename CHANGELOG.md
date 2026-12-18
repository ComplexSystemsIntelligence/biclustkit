# Changelog

## Unreleased
* The companion book *Finding Blocks in Data* in `book/` (LaTeX, PDF, EPUB and
  web editions; 23 chapters, every figure produced by an example script).
* Gallery reorganised into twelve sections that follow the chapters of the book
  (27 examples).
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
