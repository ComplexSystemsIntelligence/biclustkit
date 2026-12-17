"""Synthetic data with planted blocks (ground truth for benchmarks).

All generators work for any number of dimensions and return the data array
together with the planted :class:`~biclustkit.core.BlockSet`.  The design
follows the properties used by G-Bic / G-Tric (pattern type, overlap, noise,
background distribution) so that benchmarks are reproducible.
"""
from __future__ import annotations

import numpy as np

from ..core.base import check_random_state
from ..core.block import Block, BlockSet
from ..core.linked import LinkedBlock, LinkedTables

__all__ = ["make_planted_blocks", "make_fuzzy_blocks", "make_linked_tables", "make_toy"]


def _draw_masks(rng, shape, size_ranges, n_blocks, overlap):
    masks_all = []
    used = [np.zeros(n, bool) for n in shape]
    for _ in range(n_blocks):
        masks = []
        for d, n in enumerate(shape):
            lo, hi = size_ranges[d]
            k = int(rng.integers(lo, hi + 1))
            k = min(k, n)
            if overlap:
                idx = rng.choice(n, k, replace=False)
            else:
                free = np.flatnonzero(~used[d])
                if len(free) < k:
                    raise ValueError("not enough free categories for disjoint blocks; reduce sizes")
                idx = rng.choice(free, k, replace=False)
                used[d][idx] = True
            m = np.zeros(n, bool)
            m[idx] = True
            masks.append(m)
        masks_all.append(masks)
    return masks_all


def make_planted_blocks(shape=(100, 50), n_blocks=3, block_size=None, kind="binary",
                        overlap=True, noise=0.0, background=0.1, signal=3.0,
                        shuffle=False, random_state=None):
    """Plant ``n_blocks`` blocks in an array of the given shape.

    Parameters
    ----------
    shape : tuple of int
        Data shape; its length sets the number of dimensions.
    block_size : list of (min, max) per dimension, optional
        Default: 10-25 % of every dimension.
    kind : {'binary', 'constant', 'additive', 'multiplicative', 'order', 'count'}
        Pattern inside the blocks.

        * binary: background ~ Bernoulli(``background``), blocks all ones;
          ``noise`` is the probability of flipping a block cell.
        * constant: background N(0, 1), block cells ``signal`` + noise.
        * additive / multiplicative: ``signal`` plus per-category effects
          combined additively or multiplicatively (shift / scale patterns).
        * order: order-preserving rows - every row of the block follows the
          same ranking of the block columns (2-D only).
        * count: background Poisson(``background``), blocks Poisson(``signal``).
    overlap : bool
        Allow blocks to share categories.
    shuffle : bool
        Randomly permute every dimension (the truth is permuted too).

    Returns
    -------
    X : ndarray
    truth : BlockSet
    """
    rng = check_random_state(random_state)
    shape = tuple(int(s) for s in shape)
    nd = len(shape)
    if block_size is None:
        block_size = [(max(2, n // 10), max(2, n // 4)) for n in shape]
    masks_all = _draw_masks(rng, shape, block_size, n_blocks, overlap)

    if kind == "binary":
        X = (rng.random(shape) < background).astype(float)
    elif kind == "count":
        X = rng.poisson(background, size=shape).astype(float)
    else:
        X = rng.standard_normal(shape)

    blocks = []
    for k, masks in enumerate(masks_all):
        ix = np.ix_(*[np.flatnonzero(m) for m in masks])
        bshape = tuple(int(m.sum()) for m in masks)
        if kind == "binary":
            vals = (rng.random(bshape) >= noise).astype(float)
        elif kind == "count":
            vals = rng.poisson(signal, size=bshape).astype(float)
        elif kind == "constant":
            vals = signal + noise * rng.standard_normal(bshape)
        elif kind in ("additive", "multiplicative"):
            effects = [rng.uniform(0.5, 1.5, s) for s in bshape]
            if kind == "additive":
                vals = np.full(bshape, signal)
                for d, e in enumerate(effects):
                    sh = [1] * nd
                    sh[d] = -1
                    vals = vals + e.reshape(sh)
            else:
                vals = np.full(bshape, signal)
                for d, e in enumerate(effects):
                    sh = [1] * nd
                    sh[d] = -1
                    vals = vals * e.reshape(sh)
            vals = vals + noise * rng.standard_normal(bshape)
        elif kind == "order":
            if nd != 2:
                raise ValueError("order-preserving blocks are defined for matrices")
            base = np.sort(rng.standard_normal((bshape[0], bshape[1])) * signal, axis=1)
            perm = rng.permutation(bshape[1])
            vals = base[:, np.argsort(perm)] + noise * rng.standard_normal(bshape)
        else:
            raise ValueError(f"unknown kind {kind!r}")
        X[ix] = vals
        blocks.append(Block(masks, info={"kind": kind, "id": k}))

    truth = BlockSet(blocks, shape)
    if shuffle:
        perms = [rng.permutation(n) for n in shape]
        X = X[np.ix_(*perms)]
        truth = BlockSet([Block([m[p] for m, p in zip(b.masks, perms)], info=b.info) for b in truth], shape)
    return X, truth


def make_fuzzy_blocks(shape=(80, 40), n_blocks=3, core_fraction=0.15, spread=0.1,
                      signal=1.0, noise=0.1, kind="count", random_state=None):
    """Blocks with graded memberships.

    Every block has a core (membership 1) and a fuzzy rim whose membership
    decays with the distance from the core along each dimension.  The cell
    intensity is ``signal * max_k prod_d u_kd`` plus noise.

    Returns
    -------
    X : ndarray (non-negative for ``kind='count'``)
    truth : BlockSet of fuzzy blocks
    """
    rng = check_random_state(random_state)
    shape = tuple(shape)
    blocks, field = [], np.zeros(shape)
    for k in range(n_blocks):
        mem = []
        for n in shape:
            pos = np.arange(n)
            c = rng.integers(0, n)
            half = max(1, int(core_fraction * n / 2))
            dist = np.abs((pos - c + n // 2) % n - n // 2)  # circular distance
            u = np.clip(1 - np.maximum(dist - half, 0) / max(1.0, spread * n), 0, 1)
            mem.append(u)
        b = Block.from_memberships(mem, threshold=0.5, info={"id": k})
        blocks.append(b)
        field = np.maximum(field, b.weights())
    X = signal * field + noise * rng.standard_normal(shape)
    if kind == "count":
        X = rng.poisson(np.clip(X, 0, None) * 5 + 0.05).astype(float)
    return X, BlockSet(blocks, shape)


def make_linked_tables(entity_sizes=None, relations=None, n_blocks=2, block_fraction=0.2,
                       background=0.08, noise=0.05, random_state=None):
    """Binary linked tables with planted blocks spanning several relations.

    Parameters
    ----------
    entity_sizes : dict name -> size
    relations : list of (a, b) entity pairs
    """
    rng = check_random_state(random_state)
    entity_sizes = entity_sizes or {"alarm": 60, "unit": 30, "action": 25}
    relations = relations or [("alarm", "unit"), ("alarm", "action")]
    truth = []
    for k in range(n_blocks):
        masks = {}
        for name, n in entity_sizes.items():
            m = np.zeros(n, bool)
            m[rng.choice(n, max(2, int(block_fraction * n)), replace=False)] = True
            masks[name] = m
        truth.append(LinkedBlock(masks, info={"id": k}))
    lt = LinkedTables()
    for name, n in entity_sizes.items():
        lt.add_entity(name, [f"{name}{i}" for i in range(n)])
    for a, b in relations:
        T = (rng.random((entity_sizes[a], entity_sizes[b])) < background).astype(float)
        for blk in truth:
            ix = np.ix_(np.flatnonzero(blk.masks[a]), np.flatnonzero(blk.masks[b]))
            T[ix] = (rng.random(T[ix].shape) >= noise).astype(float)
        lt.add_relation(a, b, T)
    return lt, truth


def make_toy():
    """The 8 x 6 binary teaching example of the book: two overlapping blocks.

    Block A: rows 0-3 x columns 0-2; block B: rows 2-5 x columns 2-4;
    plus three isolated ones (noise).
    """
    X = np.zeros((8, 6))
    X[0:4, 0:3] = 1
    X[2:6, 2:5] = 1
    X[6, 5] = X[7, 0] = X[7, 4] = 1
    A = Block.from_indices(X.shape, [range(0, 4), range(0, 3)], info={"name": "A"})
    B = Block.from_indices(X.shape, [range(2, 6), range(2, 5)], info={"name": "B"})
    return X, BlockSet([A, B], X.shape)
