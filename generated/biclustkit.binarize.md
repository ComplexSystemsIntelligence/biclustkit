> Binarization as an explicit, recorded modelling step. Most block-discovery methods for binary data are only as good as the thresholds that produced the bits.

Source: https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.binarize.html

# biclustkit.binarize

Binarization as an explicit, recorded modelling step.

Most block-discovery methods for binary data are only as good as the thresholds that produced the bits. The transformers here keep the thresholds they used (`thresholds_`), so every block can be traced back to them, and `threshold_sensitivity()` shows how the blocks change with the threshold.

Functions

| `otsu_threshold`(x) | Otsu's threshold of a 1-D sample: the cut that maximises the between-class variance. |
|---|---|
| `threshold_sensitivity`(X, estimator[, ...]) | Refit `estimator` on the data binarized at each quantile. |

Classes

| `Discretizer`([n_bins, axis, strategy]) | Discretization into `n_bins`ordinal levels 0, ..., n_bins-1 (per column by default). |
|---|---|
| `Threshold`([method, q, value, axis, ...]) | Binarize by a threshold. |
| `ThresholdStack`([quantiles, axis, direction]) | Binarize at several thresholds and stack the results as a new last dimension. |
| `TriState`([low_q, high_q, low, high, axis]) | Three-state coding: +1 above the upper, -1 below the lower threshold, 0 between. |
