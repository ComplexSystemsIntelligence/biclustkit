> Reading and writing block results and transaction data. write_biclust() / read_biclust() - plain-text bicluster lists (one block per three lines: header, rows, columns) as written by the R package biclust (writeBiclusterResults)…

Source: https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.io.html

# biclustkit.io

Reading and writing block results and transaction data.

- `write_biclust()` / `read_biclust()` - plain-text bicluster lists (one block per three lines: header, rows, columns) as written by the R package *biclust* (`writeBiclusterResults`), so results can be compared with R.

- `write_fimi()` / `read_fimi()` - FIMI / SPMF transaction format (one line per row with the indices of its ones).

- `blocks_to_json()` / `blocks_from_json()` - lossless storage of a BlockSet of any dimension.

Functions

| `blocks_from_json`(s_or_path) |  |
|---|---|
| `blocks_to_frame`(blocks[, labels]) | Long table: one row per (block, dimension, member). |
| `blocks_to_json`(blocks[, path]) |  |
| `read_biclust`(path, row_names, col_names[, sep]) |  |
| `read_fimi`(path[, n_items]) |  |
| `write_biclust`(path, blocks[, row_names, ...]) |  |
| `write_fimi`(path, X) |  |
