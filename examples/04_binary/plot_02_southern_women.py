"""
Davis' Southern Women
=====================

The classic two-mode data set of Davis, Gardner and Gardner (1941), also
used by *cocross*: eighteen women and the fourteen social events they
attended. Which groups of women attended the same events? The closed
biclusters are all candidate answers; a minimum-description-length tiling
keeps the few that summarise the matrix.
"""

import matplotlib.pyplot as plt

import biclustkit as bk

# [snippet:fit]
df = bk.datasets.load_southern_women()
closed = bk.ClosedBiclusters(min_rows=4, min_cols=3).fit(df).blocks_
tiles = bk.select.mdl_tiling(closed, df.values)
print(len(closed), "closed biclusters,", len(tiles), "in the MDL tiling")
for b in tiles:
    print(b.describe([list(df.index), list(df.columns)]), "\n")
# [/snippet:fit]

fig, ax = plt.subplots(figsize=(7, 6))
bk.viz.plot_blocks(df.values, tiles, ax=ax, labels=[list(df.index),
                                                    list(df.columns)],
                   title="MDL tiling of the Southern Women data")
plt.tight_layout()
