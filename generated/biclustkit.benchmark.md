> Reproducible comparison of block-discovery methods. run_benchmark() fits every estimator on every data set (with planted ground truth) and returns a tidy table of external measures and run times.

Source: https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.benchmark.html

# biclustkit.benchmark

Reproducible comparison of block-discovery methods.

`run_benchmark()` fits every estimator on every data set (with planted ground truth) and returns a tidy table of external measures and run times. `srd_ranking()` ranks the methods by the *sum of ranking differences* (Héberger, 2010) over all data sets and measures at once; if the *srdkit* package is installed its implementation and validation are used, otherwise a compact internal version with the randomization test is applied.

Functions

| `benchmark_suite`([kinds, shapes, n_blocks, ...]) | A list of (name, X, truth) synthetic data sets with planted blocks. |
|---|---|
| `run_benchmark`(estimators, datasets[, ...]) | Fit every estimator on every data set. |
| `srd`(table[, reference, n_random, random_state]) | Sum of ranking differences. |
| `srd_ranking`(results[, measures, reference]) | SRD ranking of the methods from a `run_benchmark()` table. |
