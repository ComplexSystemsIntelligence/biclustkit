"""Generate the cover artwork of the book from a real biclustkit run.

A binary matrix with planted, overlapping blocks is analysed with MDMBC; the
rows and columns are reordered so that the members of the blocks come
together, and every one of the matrix is drawn as a small square coloured by
the block it belongs to (grey: ones outside every block). Output:
``cover_art.png`` (transparent background).

Usage: python book/cover/make_cover_art.py
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import biclustkit as bk  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
COLORS = ["#56B4E9", "#F07B3F", "#2BC08E", "#E69F00", "#CC79A7", "#0072B2"]


def main(out=HERE / "cover_art.png", W=21.0, H=19.0):
    X, truth = bk.datasets.make_planted_blocks((70, 76), n_blocks=6, kind="binary", noise=0.04,
                                               background=0.06, block_size=[(10, 22), (10, 24)],
                                               overlap=True, shuffle=True, random_state=11)
    blocks = bk.MDMBC(min_purity=0.8, n_cores=40, random_state=0).fit(X).blocks_[:6]
    ro, co = bk.viz.block_order(X, blocks)
    Xr = X[np.ix_(ro, co)]
    fig = plt.figure(figsize=(W / 2.54, H / 2.54), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    for i in range(Xr.shape[0]):
        for j in range(Xr.shape[1]):
            if not Xr[i, j]:
                continue
            color, alpha = "#9CC3E6", 0.35
            for k, b in enumerate(blocks):
                if b.masks[0][ro[i]] and b.masks[1][co[j]]:
                    color, alpha = COLORS[k % len(COLORS)], 0.95
                    break
            ax.add_patch(plt.Rectangle((j + 0.08, i + 0.08), 0.84, 0.84, color=color, alpha=alpha, lw=0))
    ax.set_xlim(0, Xr.shape[1])
    ax.set_ylim(Xr.shape[0], 0)
    ax.axis("off")
    fig.savefig(out, transparent=True)
    print("wrote", out, int(X.sum()), "ones,", len(blocks), "blocks")


if __name__ == "__main__":
    main()
