import numpy as np
import pandas as pd
import pytest

import biclustkit as bk
from biclustkit.core import Block


def test_block_basics():
    b = Block.from_indices((5, 4), [[0, 1, 2], [1, 3]])
    assert b.shape == (3, 2) and b.size == 6 and b.data_shape == (5, 4)
    assert list(b.rows) == [0, 1, 2] and list(b.columns) == [1, 3]
    X = np.arange(20).reshape(5, 4)
    assert b.submatrix(X).tolist() == [[1, 3], [5, 7], [9, 11]]
    assert b.cell_mask().sum() == 6


def test_block_jaccard_and_containment():
    a = Block.from_indices((6, 6), [range(0, 4), range(0, 4)])
    b = Block.from_indices((6, 6), [range(2, 6), range(2, 6)])
    assert a.intersection_size(b) == 4
    assert a.jaccard(b) == pytest.approx(4 / 28)
    c = Block.from_indices((6, 6), [range(0, 2), range(0, 2)])
    assert a.contains(c) and not c.contains(a)


def test_fuzzy_block():
    u = [np.array([1.0, 0.6, 0.2]), np.array([0.9, 0.1])]
    b = Block.from_memberships(u, threshold=0.5)
    assert b.is_fuzzy and b.shape == (2, 1)
    assert b.weights().shape == (3, 2)


def test_blockset_views_and_sklearn_consensus():
    from sklearn.metrics import consensus_score

    X, truth = bk.datasets.make_toy()
    est = bk.ClosedBiclusters(2, 2).fit(X)
    assert est.rows_.shape[1] == X.shape[0]
    assert est.columns_.shape[1] == X.shape[1]
    s = consensus_score(est.biclusters_, (truth.rows_, truth.columns_))
    assert 0 <= s <= 1
    assert truth.coverage() == pytest.approx(22 / 48)  # 12 + 12 - 2 shared cells


def test_dataframe_labels_are_kept():
    X, _ = bk.datasets.make_toy()
    df = pd.DataFrame(X, index=[f"r{i}" for i in range(8)], columns=list("abcdef"))
    est = bk.Bimax(3, 3).fit(df)
    assert est.labels_[1] == list("abcdef")
    assert "r0" in est.describe()


def test_nan_input_is_rejected():
    X = np.ones((4, 4))
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        bk.Bimax().fit(X)


def test_linked_tables():
    lt, truth = bk.datasets.make_linked_tables(random_state=0)
    assert set(lt.entities) == {"alarm", "unit", "action"}
    assert lt.stacked("alarm").shape == (60, 55)


def test_leiden_bundled():
    X, labels = bk.datasets.load_leiden_2026(min_publications=100)
    assert X.shape == (812, 10, 5, 3)
    assert labels[1] == bk.datasets.LEIDEN_INDICATORS
    df = bk.datasets.load_leiden_2026(as_frame=True)
    assert {"University", "Country", "Field", "Period", "P"} <= set(df.columns)
