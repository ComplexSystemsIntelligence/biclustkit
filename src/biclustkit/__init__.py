"""biclustkit: biclustering, multi-way and multi-block clustering in Python.

The package unifies four views of the same object - the bicluster, the
closed itemset, the formal concept and the Boolean factor - and extends it
to n-dimensional arrays (MDMBC, closed n-sets, Boolean tensors), to linked
tables (multi-block data) and to graded (fuzzy) memberships.

Every estimator returns a :class:`BlockSet`; evaluation (:mod:`metrics`),
significance (:mod:`significance`), selection (:mod:`select`), benchmarking
(:mod:`benchmark`) and visualisation (:mod:`viz`) work on that common object;
:mod:`ordering` connects it to the *cocross* toolbox (orders, cells, schemas).

Companion book: *Finding Blocks in Data: Biclustering, Multi-Way and
Multi-Block Clustering in Python* (J. Abonyi), CC BY 4.0.
"""
from . import benchmark, binarize, datasets, io, metrics, models, ordering, select, significance, viz
from .binarize import Discretizer, Threshold, ThresholdStack, TriState, threshold_sensitivity
from .core import BaseBlockEstimator, Block, BlockSet, LinkedTables
from .models import *  # noqa: F401,F403
from .models import __all__ as _models_all

__version__ = "0.2.0"

__all__ = ["Block", "BlockSet", "LinkedTables", "BaseBlockEstimator", "Threshold", "TriState",
           "Discretizer", "ThresholdStack", "threshold_sensitivity", "metrics", "significance",
           "select", "benchmark", "viz", "io", "datasets", "binarize", "models", "ordering"] + list(_models_all)
