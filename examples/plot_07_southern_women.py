"""
Davis' Southern Women
=====================

The classic two-mode data set (also used by *cocross*): which groups of
women attended the same events?
"""
import matplotlib.pyplot as plt

import biclustkit as bk

df = bk.datasets.load_southern_women()
model = bk.ClosedBiclusters(min_rows=4, min_cols=4).fit(df)
tiles = bk.select.mdl_tiling(model.blocks_, df.values)
for b in tiles:
    print(b.describe([list(df.index), list(df.columns)]), "\n")
bk.viz.plot_blocks(df.values, tiles, labels=[list(df.index), list(df.columns)])
plt.tight_layout()
