"""Seeing blocks: reordering, heatmaps, profiles, memberships, hypergraphs.

Given blocks, the categories are ordered lexicographically by their
membership pattern, so that the members of every block are contiguous as far
as the overlaps allow; without blocks, the barycentric seriation of *cocross*
reorders the raw matrix when it is installed (Chapter 19 of the book).  :func:`to_hypergraph` hands the blocks to
*hatvis* as hyperedges.
"""
from __future__ import annotations

import numpy as np

from .core.block import BlockSet

__all__ = ["block_order", "plot_blocks", "plot_profiles", "plot_memberships", "plot_overlap",
           "plot_tensor_block", "to_hypergraph", "plot_lattice"]

_COLORS = ["#285780", "#e07a1f", "#2a9d8f", "#c0392b", "#8e44ad", "#7f8c8d", "#b8860b", "#16a085"]


def block_order(X, blocks: BlockSet, dims=(0, 1), use_cocross=True):
    """Orders of the categories that bring block members next to each other."""
    X = np.asarray(X)
    orders = []
    for d in dims:
        M = blocks.masks(d) if len(blocks) else np.zeros((0, X.shape[d]), bool)
        keys = [tuple((~M[:, i]).astype(int)) for i in range(X.shape[d])]
        base = sorted(range(X.shape[d]), key=lambda i: keys[i])
        orders.append(np.array(base))
    if use_cocross and X.ndim == 2 and len(blocks) == 0:
        try:
            from cocross.seriate import seriate

            r = seriate(X, "barycenter", random_state=0)
            return [np.asarray(r.row_order), np.asarray(r.col_order)]
        except Exception:
            pass
    return orders


def plot_blocks(X, blocks: BlockSet, ax=None, reorder=True, labels=None, cmap="Greys",
                max_blocks=8, title=None, alpha=0.35):
    """Heatmap of a matrix with the blocks overlaid in colour (overlaps blend)."""
    import matplotlib.pyplot as plt

    X = np.asarray(X, float)
    if X.ndim != 2:
        raise ValueError("plot_blocks draws matrices; use plot_tensor_block for n-way blocks")
    ro, co = block_order(X, blocks[:max_blocks]) if reorder else (np.arange(X.shape[0]), np.arange(X.shape[1]))
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    Xo = X[np.ix_(ro, co)]
    binary = np.isin(Xo[~np.isnan(Xo)], (0, 1)).all()
    if binary and cmap == "Greys":
        # ones in a mid grey, so that the block colours stay readable on them
        ax.imshow(Xo, cmap=cmap, vmin=0, vmax=2.4, aspect="auto", interpolation="nearest")
        alpha = max(alpha, 0.6)
    else:
        ax.imshow(Xo, cmap=cmap, aspect="auto", interpolation="nearest")
    if max(X.shape) <= 40:
        ax.set_xticks(np.arange(-0.5, len(co)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ro)), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="minor", length=0)
    for k, b in enumerate(list(blocks)[:max_blocks]):
        mask = np.outer(b.masks[0][ro], b.masks[1][co])
        rgba = np.zeros(mask.shape + (4,))
        c = plt.matplotlib.colors.to_rgb(_COLORS[k % len(_COLORS)])
        rgba[mask] = (*c, alpha)
        ax.imshow(rgba, aspect="auto", interpolation="nearest")
        ys, xs = np.nonzero(mask)
        if len(ys):
            import matplotlib.patheffects as pe

            ax.text(xs.mean(), ys.mean(), str(k), color="white", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    path_effects=[pe.withStroke(linewidth=2.5, foreground=_COLORS[k % len(_COLORS)])])
    if labels is not None:
        ax.set_yticks(range(len(ro)), [labels[0][i] for i in ro], fontsize=7)
        ax.set_xticks(range(len(co)), [labels[1][i] for i in co], fontsize=7, rotation=90)
    ax.set_xlabel("columns (reordered)" if reorder else "columns")
    ax.set_ylabel("rows (reordered)" if reorder else "rows")
    if title:
        ax.set_title(title)
    return ax


def plot_profiles(X, block, ax=None, show_others=True):
    """Parallel-coordinate profiles of the block rows over all columns (block columns shaded)."""
    import matplotlib.pyplot as plt

    X = np.asarray(X, float)
    ax = ax or plt.subplots(figsize=(7, 3))[1]
    cols = np.flatnonzero(block.masks[1])
    order = np.concatenate([cols, np.flatnonzero(~block.masks[1])]) if show_others else cols
    ax.axvspan(-0.5, len(cols) - 0.5, color="#285780", alpha=0.08)
    for r in np.flatnonzero(block.masks[0]):
        ax.plot(X[r, order], color="#285780", alpha=0.4, lw=1)
    ax.set_xlabel("columns (block columns first)")
    ax.set_ylabel("value")
    return ax


def plot_memberships(block, ax=None, labels=None):
    """Bar charts of the (fuzzy) memberships of a block, one panel per dimension."""
    import matplotlib.pyplot as plt

    mem = block.memberships if block.is_fuzzy else tuple(m.astype(float) for m in block.masks)
    nd = len(mem)
    if ax is None:
        _, ax = plt.subplots(1, nd, figsize=(3.2 * nd, 2.6))
    ax = np.atleast_1d(ax)
    for d in range(nd):
        u = mem[d]
        order = np.argsort(-u)
        ax[d].bar(range(len(u)), u[order], color="#285780")
        ax[d].set_title(f"dimension {d}")
        ax[d].set_ylim(0, 1.05)
        if labels is not None:
            ax[d].set_xticks(range(len(u)), [labels[d][i] for i in order], rotation=90, fontsize=6)
    return ax


def plot_overlap(blocks: BlockSet, ax=None):
    """Heatmap of the pairwise cell-level Jaccard similarities of the blocks."""
    import matplotlib.pyplot as plt

    J = blocks.overlap_matrix()
    ax = ax or plt.subplots(figsize=(4, 3.5))[1]
    im = ax.imshow(J, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, label="cell Jaccard")
    ax.set_xticks(range(len(J)))
    ax.set_yticks(range(len(J)))
    ax.set_xlabel("block")
    ax.set_ylabel("block")
    return ax


def plot_tensor_block(X, block, dims=(0, 1), ax=None):
    """Show an n-way block: the sub-matrix of two dimensions averaged over the others."""
    import matplotlib.pyplot as plt

    X = np.asarray(X, float)
    sub = block.submatrix(X)
    other = tuple(a for a in range(X.ndim) if a not in dims)
    M = sub.mean(axis=other) if other else sub
    ax = ax or plt.subplots(figsize=(4, 3))[1]
    im = ax.imshow(M, cmap="Blues", aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xlabel(f"dimension {dims[1]} (block members)")
    ax.set_ylabel(f"dimension {dims[0]} (block members)")
    ax.set_title(f"block {block.shape}, mean over the other dimensions")
    return ax


def to_hypergraph(blocks: BlockSet, dim=0, labels=None):
    """Blocks as hyperedges over the categories of dimension ``dim``.

    Returns a :class:`hatvis.Hypergraph` (fuzzy blocks give weighted
    incidences) if *hatvis* is installed, otherwise a dict
    ``edge -> list of vertices``.
    """
    names = labels if labels is not None else list(range(blocks.data_shape[dim]))
    edges = {}
    for k, b in enumerate(blocks):
        if b.is_fuzzy:
            u = b.memberships[dim]
            edges[f"B{k}"] = {names[i]: float(u[i]) for i in np.flatnonzero(u > 0.01)}
        else:
            edges[f"B{k}"] = [names[i] for i in np.flatnonzero(b.masks[dim])]
    try:
        import hatvis

        return hatvis.Hypergraph(edges, nodes=list(names))
    except ImportError:
        return edges


def plot_lattice(blocks: BlockSet, ax=None, max_blocks=40):
    """Hasse diagram of the containment order of the blocks (concept lattice for closed patterns)."""
    import matplotlib.pyplot as plt

    try:
        import networkx as nx
    except ImportError as e:  # pragma: no cover
        raise ImportError("plot_lattice needs networkx") from e
    bl = list(blocks)[:max_blocks]
    G = nx.DiGraph()
    for i, b in enumerate(bl):
        G.add_node(i, size=b.size, level=b.shape[1] if b.ndim > 1 else 0)
    for i, a in enumerate(bl):
        for j, b in enumerate(bl):
            # edge a -> b if b's intent contains a's intent (b more specific)
            if i != j and np.all(a.masks[1] <= b.masks[1]) and a.masks[1].sum() < b.masks[1].sum():
                G.add_edge(i, j)
    H = nx.transitive_reduction(G) if G.number_of_edges() else G
    levels = {i: bl[i].shape[1] for i in G.nodes}
    pos = {}
    by_level = {}
    for i, lv in levels.items():
        by_level.setdefault(lv, []).append(i)
    for lv, nodes in by_level.items():
        for k, i in enumerate(sorted(nodes)):
            pos[i] = (k - len(nodes) / 2, -lv)
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    nx.draw_networkx(H, pos, ax=ax, node_color="#285780", font_color="white", node_size=300, arrows=False)
    ax.set_axis_off()
    return ax
