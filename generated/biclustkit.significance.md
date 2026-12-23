> Statistical significance and stability of blocks. dimension_tests() - the test of MDMBC (Kosztyán, Telcs and Abonyi, 2022): in every dimension the cells of the block are compared with those of its dimensional negation (same…

Source: https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.significance.html

# biclustkit.significance

Statistical significance and stability of blocks.

- `dimension_tests()` - the test of MDMBC (Kosztyán, Telcs and Abonyi, 2022): in every dimension the cells of the block are compared with those of its *dimensional negation* (same categories in the other dimensions, the complement in the tested one) by a two-sample t-test and an F-test. A block is significant only if it is significant in every dimension. Multiple-testing correction across all tests is applied.

- `permutation_test()` - p-value of a block statistic against random blocks of the same shape.

- `bootstrap_stability()` - how reproducible each block is when the estimator is refitted on subsamples.

Functions

| `adjust_pvalues`(p[, method]) | Bonferroni or Benjamini-Hochberg adjusted p-values. |
|---|---|
| `bootstrap_stability`(estimator, X[, n_boot, ...]) | Average best Jaccard match of every block across refits on subsamples. |
| `dimension_tests`(blocks, X[, alpha, ...]) | Dimension-wise t- and F-tests of every block. |
| `permutation_test`(block, X[, statistic, ...]) | Permutation p-value of a block statistic. |
