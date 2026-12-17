"""Linked tables: several matrices sharing entity sets (multi-block data).

The structure mirrors the ``Schema`` of the *cocross* package: entity sets
(e.g. alarms, units, operator actions) and relations between pairs of them,
each given as a matrix.  A *linked block* selects a subset of every entity
set it touches and is homogeneous in every relation between those sets.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["LinkedTables", "LinkedBlock"]


@dataclass
class LinkedBlock:
    masks: dict  # entity set -> boolean mask
    score: float | None = None
    info: dict = field(default_factory=dict)

    @property
    def shape(self):
        return {k: int(v.sum()) for k, v in self.masks.items()}

    def __repr__(self):
        return f"LinkedBlock({self.shape}" + (f", score={self.score:.4g})" if self.score is not None else ")")


class LinkedTables:
    """Entity sets and the relations (matrices) between them."""

    def __init__(self):
        self.entities: dict[str, list] = {}
        self.relations: dict[tuple[str, str], np.ndarray] = {}

    def add_entity(self, name: str, labels):
        self.entities[name] = list(labels)
        return self

    def add_relation(self, a: str, b: str, table, row_labels=None, col_labels=None):
        """Add the relation ``a x b``; a DataFrame supplies its labels."""
        if hasattr(table, "index") and hasattr(table, "columns"):
            row_labels = list(table.index) if row_labels is None else row_labels
            col_labels = list(table.columns) if col_labels is None else col_labels
            table = table.values
        table = np.asarray(table, dtype=float)
        for name, n, lab in ((a, table.shape[0], row_labels), (b, table.shape[1], col_labels)):
            if name not in self.entities:
                self.entities[name] = list(lab) if lab is not None else list(range(n))
            elif len(self.entities[name]) != n:
                raise ValueError(f"entity set {name!r} has {len(self.entities[name])} members, table has {n}")
        self.relations[(a, b)] = table
        return self

    def size(self, name):
        return len(self.entities[name])

    def relations_of(self, name):
        """Relations touching an entity set, oriented so that it is the row set."""
        out = []
        for (a, b), T in self.relations.items():
            if a == name:
                out.append((b, T))
            elif b == name:
                out.append((a, T.T))
        return out

    def stacked(self, name):
        """Row-wise concatenation of every relation of ``name`` (multi-block view)."""
        parts = [T for _, T in self.relations_of(name)]
        return np.hstack(parts) if parts else np.zeros((self.size(name), 0))

    def __repr__(self):
        ent = ", ".join(f"{k}[{len(v)}]" for k, v in self.entities.items())
        rel = ", ".join(f"{a}x{b}" for a, b in self.relations)
        return f"LinkedTables(entities: {ent}; relations: {rel})"
