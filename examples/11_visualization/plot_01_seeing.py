"""
Seeing blocks
=============

A list of index sets is hard to read. Four pictures help: the matrix with
its rows and columns reordered so that the blocks come together, the overlap matrix of the blocks,
the blocks as a hypergraph over the rows (drawn with *hatvis*) and the
containment order of closed blocks.
"""

import matplotlib.pyplot as plt

import biclustkit as bk

# [snippet:fit]
df = bk.datasets.load_southern_women()
closed = bk.ClosedBiclusters(min_rows=3, min_cols=3).fit(df).blocks_
tiles = bk.select.greedy_tiling(closed, k=5)
ro, co = bk.viz.block_order(df.values, tiles)
print("row order:", [df.index[i].split()[0] for i in ro][:8], "...")
# [/snippet:fit]

# [snippet:hypergraph]
H = bk.viz.to_hypergraph(tiles, dim=0, labels=[n.split()[0] for n in df.index])
print(H)
# [/snippet:hypergraph]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
bk.viz.plot_blocks(df.values, tiles, ax=ax[0],
                   labels=[list(df.index), list(df.columns)],
                   title="Five tiles, rows and columns reordered")
bk.viz.plot_overlap(tiles, ax=ax[1])
ax[1].set_title("Shared cells of the tiles")
plt.tight_layout()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
import hatvis.plotting as hp  # noqa: E402

hp.draw_hypergraph(H, ax=ax[0], title="Tiles as hyperedges over the women")
bk.viz.plot_lattice(closed, ax=ax[1], max_blocks=30)
ax[1].set_title("Containment order of the closed biclusters")
plt.tight_layout()
