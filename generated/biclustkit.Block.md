> One block (bicluster, tricluster, n-set). masks (sequence of boolean arrays) – One membership mask per dimension. memberships (sequence of float arrays, optional) – Graded memberships per dimension (fuzzy estimators).

Source: https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html

# biclustkit.Block

classbiclustkit.Block(*masks:tuple*, *memberships:tuple|None=None*, *score:float|None=None*, *info:dict=<factory>*)[[source]](https://complexsystemsintelligence.github.io/biclustkit/_modules/biclustkit/core/block.html#Block)

One block (bicluster, tricluster, n-set).

Parameters:

- **masks** (*sequence** of **boolean arrays*) – One membership mask per dimension.

- **memberships** (*sequence** of **float arrays**, **optional*) – Graded memberships per dimension (fuzzy estimators).

- **score** (*float**, **optional*) – Estimator-specific quality value (lower or higher is better, see the estimator documentation).

- **info** (*dict*) – Free-form extra information (p-values, pattern sign, …).

__init__(*masks:tuple*, *memberships:tuple|None=None*, *score:float|None=None*, *info:dict=<factory>*)→None

Methods

| [`__init__`](masks, memberships, score, info) |  |
|---|---|
| `cell_mask`() | Dense boolean array of the data shape marking the block cells. |
| `contains`(other) |  |
| `describe`([labels, max_items]) | Human-readable listing of the selected categories. |
| `from_indices`(shape, indices, **kw) | Build a block from one index list per dimension. |
| `from_memberships`(memberships[, threshold]) | Build a fuzzy block; crisp masks are memberships >= threshold. |
| `indices`() | Index array of the selected categories, one per dimension. |
| `intersection_size`(other) |  |
| `ix`() | Open mesh usable as `X[block.ix()]`. |
| `jaccard`(other) | Cell-level Jaccard similarity of two blocks. |
| `submatrix`(X) | The sub-array of `X` covered by the block. |
| `union_size`(other) |  |
| `weights`() | Cell weights: product of the memberships (crisp: 0/1). |

Attributes

| `columns` |  |
|---|---|
| `data_shape` | Shape of the array the block lives in. |
| `is_empty` |  |
| `is_fuzzy` |  |
| `memberships` |  |
| `ndim` |  |
| `rows` |  |
| `score` |  |
| `shape` | Number of selected categories per dimension. |
| `size` | Number of cells covered by the block. |
| `masks` |  |
| `info` |  |
