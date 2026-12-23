> Entity sets and the relations (matrices) between them. add_entity (name, labels) add_relation (a, b, table[, row_labels,...]) Add the relation a x b; a DataFrame supplies its labels.

Source: https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.LinkedTables.html

# biclustkit.LinkedTables

classbiclustkit.LinkedTables[[source]](https://complexsystemsintelligence.github.io/biclustkit/_modules/biclustkit/core/linked.html#LinkedTables)

Entity sets and the relations (matrices) between them.

__init__()[[source]](https://complexsystemsintelligence.github.io/biclustkit/_modules/biclustkit/core/linked.html#LinkedTables.__init__)

Methods

| [`__init__`]() |  |
|---|---|
| `add_entity`(name, labels) |  |
| `add_relation`(a, b, table[, row_labels, ...]) | Add the relation `axb`; a DataFrame supplies its labels. |
| `relations_of`(name) | Relations touching an entity set, oriented so that it is the row set. |
| `size`(name) |  |
| `stacked`(name) | Row-wise concatenation of every relation of `name` (multi-block view). |
