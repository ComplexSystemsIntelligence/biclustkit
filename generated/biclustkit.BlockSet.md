> An ordered collection of blocks living in the same array. __init__ ([blocks, data_shape]) Share of the array cells covered by at least one block. Hard labels per category of dim (first covering block, -1 = none).

Source: https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html

# biclustkit.BlockSet

classbiclustkit.BlockSet(*blocks:Iterable[[Block](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block)]=()*, *data_shape:Sequence[int]|None=None*)[[source]](https://complexsystemsintelligence.github.io/biclustkit/_modules/biclustkit/core/block.html#BlockSet)

An ordered collection of blocks living in the same array.

__init__(*blocks:Iterable[[Block](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block)]=()*, *data_shape:Sequence[int]|None=None*)[[source]](https://complexsystemsintelligence.github.io/biclustkit/_modules/biclustkit/core/block.html#BlockSet.__init__)

Methods

| [`__init__`]([blocks, data_shape]) |  |
|---|---|
| `append`(b) |  |
| `coverage`() | Share of the array cells covered by at least one block. |
| `label_matrix`([dim]) | Hard labels per category of `dim` (first covering block, -1 = none). |
| `masks`(dim) | (n_blocks, n_categories) boolean array of dimension `dim`. |
| `overlap_matrix`() | Pairwise cell-level Jaccard similarities. |
| `sizes`() |  |
| `sorted`([key, reverse]) |  |
| `to_frame`([labels]) | One row per block with sizes, score and (abbreviated) members. |

Attributes

| `columns_` |  |
|---|---|
| `ndim` |  |
| `rows_` |  |
