"""Block and BlockSet: the common result objects of every biclustkit estimator.

A *block* is the Cartesian product of one subset per dimension of an
n-dimensional array.  For an ordinary data matrix (n = 2) a block is a
bicluster: a set of rows times a set of columns.  For a tensor it is a
tricluster or, in general, an n-set.  Fuzzy estimators attach graded
memberships in [0, 1] to every dimension; the crisp masks are then obtained
by thresholding the memberships.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = ["Block", "BlockSet"]


def _as_mask(m, n: int | None = None) -> np.ndarray:
    m = np.asarray(m)
    if m.dtype == bool:
        return m.copy()
    if n is None:
        raise ValueError("an index list needs the dimension size")
    mask = np.zeros(n, dtype=bool)
    mask[m.astype(int)] = True
    return mask


@dataclass
class Block:
    """One block (bicluster, tricluster, n-set).

    Parameters
    ----------
    masks : sequence of boolean arrays
        One membership mask per dimension.
    memberships : sequence of float arrays, optional
        Graded memberships per dimension (fuzzy estimators).
    score : float, optional
        Estimator-specific quality value (lower or higher is better,
        see the estimator documentation).
    info : dict
        Free-form extra information (p-values, pattern sign, ...).
    """

    masks: tuple
    memberships: tuple | None = None
    score: float | None = None
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.masks = tuple(np.asarray(m, dtype=bool) for m in self.masks)
        if self.memberships is not None:
            self.memberships = tuple(np.asarray(u, dtype=float) for u in self.memberships)

    # --- construction -------------------------------------------------
    @classmethod
    def from_indices(cls, shape: Sequence[int], indices: Sequence[Iterable[int]], **kw) -> "Block":
        """Build a block from one index list per dimension."""
        if len(shape) != len(indices):
            raise ValueError("shape and indices must have the same length")
        masks = tuple(_as_mask(np.asarray(list(ix), dtype=int), n) for ix, n in zip(indices, shape))
        return cls(masks, **kw)

    @classmethod
    def from_memberships(cls, memberships: Sequence[np.ndarray], threshold: float = 0.5, **kw) -> "Block":
        """Build a fuzzy block; crisp masks are memberships >= threshold."""
        mem = tuple(np.asarray(u, dtype=float) for u in memberships)
        masks = tuple(u >= threshold for u in mem)
        return cls(masks, memberships=mem, **kw)

    # --- basic properties ---------------------------------------------
    @property
    def ndim(self) -> int:
        return len(self.masks)

    @property
    def data_shape(self) -> tuple:
        """Shape of the array the block lives in."""
        return tuple(len(m) for m in self.masks)

    @property
    def shape(self) -> tuple:
        """Number of selected categories per dimension."""
        return tuple(int(m.sum()) for m in self.masks)

    @property
    def size(self) -> int:
        """Number of cells covered by the block."""
        return int(np.prod(self.shape)) if self.ndim else 0

    @property
    def is_fuzzy(self) -> bool:
        return self.memberships is not None

    @property
    def is_empty(self) -> bool:
        return any(s == 0 for s in self.shape)

    def indices(self) -> tuple:
        """Index array of the selected categories, one per dimension."""
        return tuple(np.flatnonzero(m) for m in self.masks)

    @property
    def rows(self) -> np.ndarray:
        return np.flatnonzero(self.masks[0])

    @property
    def columns(self) -> np.ndarray:
        return np.flatnonzero(self.masks[1])

    # --- data access --------------------------------------------------
    def ix(self):
        """Open mesh usable as ``X[block.ix()]``."""
        return np.ix_(*self.indices())

    def submatrix(self, X) -> np.ndarray:
        """The sub-array of ``X`` covered by the block."""
        X = np.asarray(X)
        return X[self.ix()]

    def cell_mask(self) -> np.ndarray:
        """Dense boolean array of the data shape marking the block cells."""
        out = self.masks[0]
        for m in self.masks[1:]:
            out = np.multiply.outer(out, m)
        return out.astype(bool)

    def weights(self) -> np.ndarray:
        """Cell weights: product of the memberships (crisp: 0/1)."""
        mem = self.memberships if self.is_fuzzy else tuple(m.astype(float) for m in self.masks)
        out = mem[0]
        for u in mem[1:]:
            out = np.multiply.outer(out, u)
        return out

    # --- comparison ---------------------------------------------------
    def intersection_size(self, other: "Block") -> int:
        return int(np.prod([np.sum(a & b) for a, b in zip(self.masks, other.masks)]))

    def union_size(self, other: "Block") -> int:
        return self.size + other.size - self.intersection_size(other)

    def jaccard(self, other: "Block") -> float:
        """Cell-level Jaccard similarity of two blocks."""
        u = self.union_size(other)
        return self.intersection_size(other) / u if u else 0.0

    def contains(self, other: "Block") -> bool:
        return all(np.all(b <= a) for a, b in zip(self.masks, other.masks))

    def __eq__(self, other):  # masks decide equality
        if not isinstance(other, Block):
            return NotImplemented
        return self.ndim == other.ndim and all(np.array_equal(a, b) for a, b in zip(self.masks, other.masks))

    def __hash__(self):
        return hash(tuple(np.packbits(m).tobytes() for m in self.masks))

    def __repr__(self):
        s = f"Block(shape={self.shape}"
        if self.score is not None:
            s += f", score={self.score:.4g}"
        if self.is_fuzzy:
            s += ", fuzzy"
        return s + ")"

    def describe(self, labels: Sequence[Sequence[Any]] | None = None, max_items: int = 10) -> str:
        """Human-readable listing of the selected categories."""
        parts = []
        for d, idx in enumerate(self.indices()):
            names = [labels[d][i] for i in idx] if labels is not None else list(idx)
            more = "" if len(names) <= max_items else f", ... (+{len(names) - max_items})"
            parts.append(f"dim {d} [{len(names)}]: " + ", ".join(map(str, names[:max_items])) + more)
        return "\n".join(parts)


class BlockSet:
    """An ordered collection of blocks living in the same array."""

    def __init__(self, blocks: Iterable[Block] = (), data_shape: Sequence[int] | None = None):
        self.blocks = list(blocks)
        if data_shape is None and self.blocks:
            data_shape = self.blocks[0].data_shape
        self.data_shape = tuple(data_shape) if data_shape is not None else None
        for b in self.blocks:
            if self.data_shape is not None and b.data_shape != self.data_shape:
                raise ValueError("all blocks must live in an array of the same shape")

    # list-like behaviour
    def __len__(self):
        return len(self.blocks)

    def __iter__(self):
        return iter(self.blocks)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return BlockSet(self.blocks[i], self.data_shape)
        return self.blocks[i]

    def append(self, b: Block):
        if self.data_shape is None:
            self.data_shape = b.data_shape
        self.blocks.append(b)

    def __repr__(self):
        return f"BlockSet(n_blocks={len(self)}, data_shape={self.data_shape})"

    @property
    def ndim(self) -> int:
        return len(self.data_shape) if self.data_shape else 0

    # sklearn BiclusterMixin compatible views ------------------------
    def masks(self, dim: int) -> np.ndarray:
        """(n_blocks, n_categories) boolean array of dimension ``dim``."""
        if not self.blocks:
            n = self.data_shape[dim] if self.data_shape else 0
            return np.zeros((0, n), dtype=bool)
        return np.vstack([b.masks[dim] for b in self.blocks])

    @property
    def rows_(self) -> np.ndarray:
        return self.masks(0)

    @property
    def columns_(self) -> np.ndarray:
        return self.masks(1)

    # summaries -------------------------------------------------------
    def coverage(self) -> float:
        """Share of the array cells covered by at least one block."""
        if not self.blocks:
            return 0.0
        cov = np.zeros(self.data_shape, dtype=bool)
        for b in self.blocks:
            cov |= b.cell_mask()
        return float(cov.mean())

    def overlap_matrix(self) -> np.ndarray:
        """Pairwise cell-level Jaccard similarities."""
        k = len(self)
        J = np.eye(k)
        for i in range(k):
            for j in range(i + 1, k):
                J[i, j] = J[j, i] = self.blocks[i].jaccard(self.blocks[j])
        return J

    def sizes(self) -> np.ndarray:
        return np.array([b.shape for b in self.blocks]) if self.blocks else np.zeros((0, self.ndim), int)

    def sorted(self, key: str = "size", reverse: bool = True) -> "BlockSet":
        if key == "size":
            f = lambda b: b.size
        elif key == "score":
            f = lambda b: (b.score if b.score is not None else -np.inf)
        else:
            raise ValueError("key must be 'size' or 'score'")
        return BlockSet(sorted(self.blocks, key=f, reverse=reverse), self.data_shape)

    def to_frame(self, labels: Sequence[Sequence[Any]] | None = None):
        """One row per block with sizes, score and (abbreviated) members."""
        import pandas as pd

        rows = []
        for k, b in enumerate(self.blocks):
            r = {"block": k, "cells": b.size, "score": b.score}
            for d, idx in enumerate(b.indices()):
                r[f"n_dim{d}"] = len(idx)
                names = [labels[d][i] for i in idx] if labels is not None else list(idx)
                r[f"dim{d}"] = names
            rows.append(r)
        return pd.DataFrame(rows)

    def label_matrix(self, dim: int = 0) -> np.ndarray:
        """Hard labels per category of ``dim`` (first covering block, -1 = none)."""
        M = self.masks(dim)
        lab = np.full(M.shape[1], -1)
        for k in range(M.shape[0] - 1, -1, -1):
            lab[M[k]] = k
        return lab
