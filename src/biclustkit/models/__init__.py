"""All block-discovery estimators of biclustkit, grouped by data structure."""
from .binary import BiBit, Bimax, BitTable, ClosedBiclusters, FCPMiner, IBBiG, enumerate_concepts
from .factor import FABIA, SSVD, BooleanCP, BooleanMF, WalkNMerge
from .fuzzy import FCCM, FuzzyCoDoK, FuzzyMDMBC
from .model_based import BipartiteSBM, LatentBlockModel, SparseBiclustering
from .multiblock import CLUSTATIS, LinkedBlocks, StatisRowClustering, rv_coefficient, statis_compromise
from .multiway import MDMBC, ClosedNSets, DeltaTrimax, TensorBlockModel, slice_density
from .numeric import ISA, LAS, QUBIC, ChengChurch, Plaid, UniBic, XMotifs
from .partition import (CoclustInfo, CoclustMod, SeriationCoclustering, SpectralBiclustering,
                        SpectralCoclustering)

__all__ = [
    # two-way, binary
    "ClosedBiclusters", "Bimax", "BiBit", "BitTable", "FCPMiner", "IBBiG", "enumerate_concepts",
    # two-way, numeric
    "ChengChurch", "ISA", "Plaid", "XMotifs", "LAS", "UniBic", "QUBIC",
    # partitional and model based
    "SpectralCoclustering", "SpectralBiclustering", "CoclustMod", "CoclustInfo",
    "SeriationCoclustering",
    "LatentBlockModel", "BipartiteSBM", "SparseBiclustering",
    # factor models
    "BooleanMF", "FABIA", "SSVD", "BooleanCP", "WalkNMerge",
    # multi-way
    "MDMBC", "ClosedNSets", "TensorBlockModel", "DeltaTrimax", "slice_density",
    # multi-block
    "CLUSTATIS", "StatisRowClustering", "LinkedBlocks", "rv_coefficient", "statis_compromise",
    # fuzzy
    "FCCM", "FuzzyCoDoK", "FuzzyMDMBC",
]
