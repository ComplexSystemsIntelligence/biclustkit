"""Base class shared by all biclustkit estimators."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, BiclusterMixin

from .block import BlockSet

__all__ = ["BaseBlockEstimator", "check_array_nd", "check_random_state", "labels_of"]


def check_random_state(seed):
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, np.random.RandomState):
        return np.random.default_rng(seed.randint(0, 2**31 - 1))
    return np.random.default_rng(seed)


def labels_of(X):
    """Axis labels of a pandas object or xarray DataArray, else None."""
    try:
        import pandas as pd

        if isinstance(X, pd.DataFrame):
            return [list(X.index), list(X.columns)]
        if isinstance(X, pd.Series):
            return [list(X.index)]
    except ImportError:  # pragma: no cover
        pass
    if hasattr(X, "coords") and hasattr(X, "dims"):  # xarray
        return [list(X.coords[d].values) if d in X.coords else list(range(n))
                for d, n in zip(X.dims, X.shape)]
    return None


def check_array_nd(X, ndim=None, min_ndim=2, dtype=float, allow_nan=False):
    """Convert input to a dense ndarray and check its dimensionality."""
    if hasattr(X, "toarray"):  # scipy.sparse
        X = X.toarray()
    if hasattr(X, "values") and not isinstance(X, np.ndarray):
        X = X.values
    X = np.asarray(X, dtype=dtype)
    if ndim is not None and X.ndim != ndim:
        raise ValueError(f"expected a {ndim}-dimensional array, got shape {X.shape}")
    if X.ndim < min_ndim:
        raise ValueError(f"expected at least {min_ndim} dimensions, got shape {X.shape}")
    if not allow_nan and dtype is not bool and np.issubdtype(X.dtype, np.floating) and np.isnan(X).any():
        raise ValueError("input contains NaN; impute or use an estimator that accepts missing values")
    return X


class BaseBlockEstimator(BiclusterMixin, BaseEstimator):
    """Common interface.

    After ``fit`` every estimator exposes

    * ``blocks_`` - a :class:`BlockSet`,
    * ``rows_`` / ``columns_`` - boolean (n_blocks, n) arrays, as in
      :class:`sklearn.base.BiclusterMixin`, so that
      :func:`sklearn.metrics.consensus_score` works directly,
    * ``labels_`` - axis labels taken from a DataFrame input, if any.
    """

    _ndim = 2  # expected input dimensionality (None = any >= 2)
    _allow_nan = False
    _positive_only = False

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True       # sparse input is accepted and densified
        tags.input_tags.allow_nan = self._allow_nan
        tags.input_tags.positive_only = self._positive_only
        tags.non_deterministic = False
        return tags

    def _validate(self, X, dtype=float, allow_nan=None):
        """Validate the input as scikit-learn does and return a dense array.

        Two-way input goes through :func:`sklearn.utils.validation.validate_data`
        (finite numeric values, at least two rows and columns, sparse input
        densified, ``n_features_in_`` and ``feature_names_in_`` set); arrays
        with more dimensions are checked by :func:`check_array_nd`.
        """
        from sklearn.utils.validation import validate_data

        allow_nan = self._allow_nan if allow_nan is None else allow_nan
        self.labels_ = labels_of(X)
        nd = getattr(X, "ndim", None)
        if nd is None:
            nd = np.ndim(X) if not hasattr(X, "toarray") else 2
        if self._ndim == 2 or nd == 2:
            X = validate_data(self, X, accept_sparse=True, dtype="numeric",
                              ensure_all_finite="allow-nan" if allow_nan else True,
                              ensure_min_samples=2, ensure_min_features=2)
            if hasattr(X, "toarray"):
                X = X.toarray()
            X = np.asarray(X, dtype=dtype)
        else:
            X = check_array_nd(X, ndim=self._ndim, dtype=dtype, allow_nan=allow_nan)
            self.n_features_in_ = X.shape[1]
        if self._positive_only:
            from sklearn.utils.validation import check_non_negative

            check_non_negative(X, type(self).__name__)
        self.data_shape_ = X.shape
        return X

    def _cap(self, k, n):
        """Number of groups capped at the number of elements (tiny inputs)."""
        return int(max(1, min(int(k), n)))

    def _set_blocks(self, blocks):
        self.blocks_ = blocks if isinstance(blocks, BlockSet) else BlockSet(blocks, self.data_shape_)
        if self.blocks_.data_shape is None:
            self.blocks_.data_shape = self.data_shape_
        return self

    # BiclusterMixin-compatible API ------------------------------------
    @property
    def rows_(self):
        return self.blocks_.masks(0)

    @property
    def columns_(self):
        return self.blocks_.masks(1)

    @property
    def biclusters_(self):
        return self.rows_, self.columns_

    @property
    def n_blocks_(self):
        return len(self.blocks_)

    def get_indices(self, i):
        return self.blocks_[i].indices()

    def get_shape(self, i):
        return self.blocks_[i].shape

    def get_submatrix(self, i, X):
        return self.blocks_[i].submatrix(X)

    def fit_blocks(self, X, y=None):
        """Fit and return the BlockSet."""
        return self.fit(X, y).blocks_

    def describe(self, max_items=10):
        """Text summary of the blocks found, using DataFrame labels if present."""
        out = []
        for k, b in enumerate(self.blocks_):
            out.append(f"Block {k}: {b!r}\n" + b.describe(self.labels_, max_items))
        return "\n\n".join(out)
