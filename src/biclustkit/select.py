"""Selecting a small, informative set of blocks from many candidates.

Exhaustive methods return thousands of overlapping patterns; these
functions turn them into a readable summary.

* :func:`remove_contained` - drop blocks contained in another block.
* :func:`merge_similar` - merge blocks whose Jaccard similarity exceeds a
  threshold (the aggregation step of FCPMiner and of MDMBC).
* :func:`aggregate_patterns` - merging plus containment removal.
* :func:`greedy_tiling` - pick blocks by the number of *new* cells they cover.
* :func:`mdl_tiling` - pick blocks that shorten the description of a binary
  array (minimum description length).
* :func:`filter_blocks` - size, purity and score filters.
"""
from __future__ import annotations

import numpy as np

from .core.block import Block, BlockSet

__all__ = ["remove_contained", "merge_similar", "aggregate_patterns", "greedy_tiling",
           "mdl_tiling", "filter_blocks"]


def remove_contained(blocks: BlockSet) -> BlockSet:
    bs = blocks.sorted("size")
    kept = []
    for b in bs:
        if not any(k.contains(b) for k in kept):
            kept.append(b)
    return BlockSet(kept, blocks.data_shape)


def _union(a: Block, b: Block) -> Block:
    masks = tuple(x | y for x, y in zip(a.masks, b.masks))
    info = dict(a.info)
    info["merged"] = info.get("merged", 1) + b.info.get("merged", 1)
    return Block(masks, info=info)


def merge_similar(blocks: BlockSet, threshold=0.7, X=None, min_purity=None) -> BlockSet:
    """Greedily merge blocks whose cell Jaccard similarity is >= ``threshold``.

    With ``X`` and ``min_purity`` a merge is accepted only if the merged
    block still has at least that share of ones (binary data).
    """
    bs = blocks.sorted("size")
    kept: list[Block] = []
    for b in bs:
        merged = False
        for i, k in enumerate(kept):
            if k.jaccard(b) >= threshold:
                u = _union(k, b)
                if X is not None and min_purity is not None:
                    if np.mean(np.asarray(u.submatrix(X)) != 0) < min_purity:
                        continue
                kept[i] = u
                merged = True
                break
        if not merged:
            kept.append(b)
    return BlockSet(kept, blocks.data_shape)


def aggregate_patterns(blocks: BlockSet, X=None, threshold=0.7, min_purity=None) -> BlockSet:
    """Merge similar patterns, then remove contained ones; score = size x purity."""
    bs = remove_contained(merge_similar(blocks, threshold, X, min_purity))
    if X is not None:
        X = np.asarray(X)
        out = []
        for b in bs:
            pur = float(np.mean(b.submatrix(X) != 0))
            out.append(Block(b.masks, b.memberships, score=b.size * pur, info={**b.info, "purity": pur}))
        bs = BlockSet(out, bs.data_shape).sorted("score")
    return bs


def greedy_tiling(blocks: BlockSet, k=None, min_gain=1) -> BlockSet:
    """Choose blocks one by one, each time the one adding most uncovered cells."""
    if not len(blocks):
        return blocks
    cand = list(blocks)
    cover = np.zeros(blocks.data_shape, bool)
    chosen = []
    while cand and (k is None or len(chosen) < k):
        gains = [np.sum(b.cell_mask() & ~cover) for b in cand]
        i = int(np.argmax(gains))
        if gains[i] < min_gain:
            break
        b = cand.pop(i)
        cover |= b.cell_mask()
        chosen.append(b)
    return BlockSet(chosen, blocks.data_shape)


def mdl_tiling(blocks: BlockSet, X) -> BlockSet:
    """Select tiles that reduce the total description length of a binary array.

    Code length = cost of the tiles (every member index coded with
    log2 of its dimension size) + cost of the error cells (positions where
    the union of tiles disagrees with the data, each coded with
    log2 of the number of cells).
    """
    X = np.asarray(X) != 0
    cell_bits = np.log2(X.size)
    dims_bits = [np.log2(n) for n in X.shape]

    def cost(model_cover, tiles):
        err = np.sum(model_cover ^ X)
        t = sum(sum(s * b for s, b in zip(tl.shape, dims_bits)) for tl in tiles)
        return t + err * cell_bits

    cover = np.zeros(X.shape, bool)
    chosen = []
    best = cost(cover, chosen)
    cand = list(blocks)
    improved = True
    while improved and cand:
        improved = False
        costs = [cost(cover | b.cell_mask(), chosen + [b]) for b in cand]
        i = int(np.argmin(costs))
        if costs[i] < best:
            best = costs[i]
            b = cand.pop(i)
            cover |= b.cell_mask()
            chosen.append(b)
            improved = True
    out = BlockSet(chosen, blocks.data_shape)
    out.description_length = best
    return out


def filter_blocks(blocks: BlockSet, min_shape=None, min_size=None, X=None, min_purity=None,
                  min_score=None) -> BlockSet:
    keep = []
    for b in blocks:
        if min_shape is not None and any(s < m for s, m in zip(b.shape, min_shape)):
            continue
        if min_size is not None and b.size < min_size:
            continue
        if min_score is not None and (b.score is None or b.score < min_score):
            continue
        if min_purity is not None and X is not None:
            if np.mean(np.asarray(b.submatrix(X)) != 0) < min_purity:
                continue
        keep.append(b)
    return BlockSet(keep, blocks.data_shape)
