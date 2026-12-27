"""Target Encoder."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

import category_encoders.utils as util
from category_encoders.ordinal import OrdinalEncoder

__author__ = 'chappers'


class TargetEncoder( util.SupervisedTransformerMixin,util.BaseEncoder):
    """Target encoding for categorical features.

    Supported targets: binomial and continuous.
    For polynomial target support, see PolynomialWrapper.

    For the case of categorical target: features are replaced with a blend of posterior
    probability of the target given particular categorical value and the prior probability
    of the target over all the training data.

    For the case of continuous target: features are replaced with a blend of the expected value
    of the target given particular categorical value and the expected value of the
    target over all the training data.

    Parameters
    ----------
    verbose: int
        integer indicating verbosity of the output. 0 for none.
    cols: list
        a list of columns to encode, if None, all string columns will be encoded.
    drop_invariant: bool
        boolean for whether or not to drop columns with 0 variance.
    return_df: bool
        boolean for whether to return a pandas DataFrame from transform
        (otherwise it will be a numpy array).
    handle_missing: str, int, float or callable
        options are 'error', 'return_nan'  and 'value', defaults to 'value',
        which returns the target mean. A number is used as the encoded value
        for missing values that were not seen at fit time, and a callable
        fn(value, mapping) is evaluated once per column when the mapping is
        finalized during fit.
    handle_unknown: str, int, float or callable
        options are 'error', 'return_nan' and 'value', defaults to 'value',
        which returns the target mean. A number is used as the encoded value
        for unseen categories, and a callable fn(value, mapping) is evaluated
        once per column when the mapping is finalized during fit.
    min_samples_leaf: int
        For regularization the weighted average between category mean and global mean is taken.
        The weight is an S-shaped curve between 0 and 1 with the number of samples for a category
        on the x-axis. The curve reaches 0.5 at min_samples_leaf.
        (parameter k in the original paper)
    smoothing: float
        smoothing effect to balance categorical average vs prior. Higher value means stronger
        regularization. The value must be strictly bigger than 0.
        Higher values mean a flatter S-curve (see min_samples_leaf).
    hierarchy: dict or dataframe
        A dictionary or a dataframe to define the hierarchy for mapping.

        If a dictionary, this contains a dict of columns to map into hierarchies.
        Dictionary key(s) should be the column name from X which requires mapping.
        For multiple hierarchical maps, this should be a dictionary of dictionaries.

        If dataframe: a dataframe defining columns to be used for the hierarchies.
        Column names must take the form:
            HIER_colA_1, ... HIER_colA_N, HIER_colB_1, ... HIER_colB_M, ...
        where [colA, colB, ...] are given columns in cols list.
        1:N and 1:M define the hierarchy for each column where 1 is the highest hierarchy
        (top of the tree).  A single column or multiple can be used, as relevant.
        Rows are matched to the rows of X by index, so the dataframe must contain
        every index label of the X passed to fit.

    min_group_size: int or float, optional
        minimum group size needed for a category to be encoded as its own
        group; smaller categories are lumped into a single "leftovers" group
        before fitting. An int is an absolute group size, a float is a
        fraction of the number of rows. Default None, which disables lumping.
    min_group_name: str, optional
        name of the leftovers group created by `min_group_size`. Default
        None, in which case the names of the lumped categories are joined
        alphabetically with a `_` delimiter. The generated name is suffixed
        with `#` as needed to keep it distinct from retained categories. An
        explicit name that matches a retained category raises `ValueError`.
    combine_min_nan_groups: bool or 'force', optional
        whether the missing-values group is folded into the leftovers group
        created by `min_group_size`. True folds it in when it is itself below
        the threshold (the default), 'force' always folds it in, and False
        never does. 'force' requires `handle_missing` != 'return_nan'.

    Examples
    --------
    >>> from category_encoders import *
    >>> import pandas as pd
    >>> from sklearn.datasets import fetch_openml
    >>> display_cols = [
    ...     'Id',
    ...     'MSSubClass',
    ...     'MSZoning',
    ...     'LotFrontage',
    ...     'YearBuilt',
    ...     'Heating',
    ...     'CentralAir',
    ... ]
    >>> bunch = fetch_openml(name='house_prices', as_frame=True)
    >>> y = bunch.target > 200000
    >>> X = pd.DataFrame(bunch.data, columns=bunch.feature_names)[display_cols]
    >>> enc = TargetEncoder(cols=['CentralAir', 'Heating'], min_samples_leaf=20, smoothing=10).fit(
    ...     X, y
    ... )
    >>> numeric_dataset = enc.transform(X)
    >>> print(numeric_dataset.info())
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 1460 entries, 0 to 1459
    Data columns (total 7 columns):
     #   Column       Non-Null Count  Dtype
    ---  ------       --------------  -----
     0   Id           1460 non-null   float64
     1   MSSubClass   1460 non-null   float64
     2   MSZoning     1460 non-null   object
     3   LotFrontage  1201 non-null   float64
     4   YearBuilt    1460 non-null   float64
     5   Heating      1460 non-null   float64
     6   CentralAir   1460 non-null   float64
    dtypes: float64(6), object(1)
    memory usage: 80.0+ KB
    None

    >>> from category_encoders.datasets import load_compass
    >>> X, y = load_compass()
    >>> hierarchical_map = {'compass': {'N': ('N', 'NE'), 'S': ('S', 'SE'), 'W': 'W'}}
    >>> enc = TargetEncoder(
    ...     verbose=1, smoothing=2, min_samples_leaf=2, hierarchy=hierarchical_map, cols=['compass']
    ... ).fit(X.loc[:, ['compass']], y)
    >>> hierarchy_dataset = enc.transform(X.loc[:, ['compass']])
    >>> print(hierarchy_dataset['compass'].values)
    [0.62263617 0.62263617 0.90382995 0.90382995 0.90382995 0.17660024
     0.17660024 0.46051953 0.46051953 0.46051953 0.46051953 0.40332791
     0.40332791 0.40332791 0.40332791 0.40332791]
    >>> X, y = load_postcodes('binary')
    >>> cols = ['postcode']
    >>> HIER_cols = ['HIER_postcode_1', 'HIER_postcode_2', 'HIER_postcode_3', 'HIER_postcode_4']
    >>> enc = TargetEncoder(
    ...     verbose=1, smoothing=2, min_samples_leaf=2, hierarchy=X[HIER_cols], cols=['postcode']
    ... ).fit(X['postcode'], y)
    >>> hierarchy_dataset = enc.transform(X['postcode'])
    >>> print(hierarchy_dataset.loc[0:10, 'postcode'].values)
    [0.75063473 0.90208756 0.88328833 0.77041254 0.68891504 0.85012847
    0.76772574 0.88742357 0.7933824  0.63776756 0.9019973 ]

    References
    ----------

    .. [1] A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification
    and Prediction Problems, from https://dl.acm.org/citation.cfm?id=507538

    """

    prefit_ordinal = True
    encoding_relation = util.EncodingRelation.ONE_TO_ONE

    def __init__(
        self,
        verbose: int = 0,
        cols: list[str] = None,
        drop_invariant: bool = False,
        return_df: bool = True,
        handle_missing: str = 'value',
        handle_unknown: str = 'value',
        min_samples_leaf: int = 20,
        smoothing: float = 10,
        hierarchy: dict = None,
        min_group_size: int | float | None = None,
        min_group_name: str | None = None,
        combine_min_nan_groups: bool | str | None = None,
        composite_cols: list[tuple[str, ...]] | None = None,
        keep_components: bool = False,
    ) -> None:
        super().__init__(
            verbose=verbose,
            cols=cols,
            drop_invariant=drop_invariant,
            return_df=return_df,
            handle_unknown=handle_unknown,
            handle_missing=handle_missing,
            min_group_size=min_group_size,
            min_group_name=min_group_name,
            combine_min_nan_groups=combine_min_nan_groups,
            composite_cols=composite_cols,
            keep_components=keep_components,
        )
        self.min_samples_leaf = min_samples_leaf
        self.smoothing = smoothing
        self.hierarchy = hierarchy
        self.ordinal_encoder = None
        self.mapping = None
        self._mean = None
        # Call this in the constructor only for the possible side effect of raising an exception.
        self._generate_inverted_hierarchy()

    @staticmethod
    def _check_dict_key_tuples(dict_to_check: dict[Any, tuple]) -> tuple[bool, int]:
        """Check if all tuples in the dict values have the same length.

        Parameters
        ----------
        dict_to_check: dictionary to check

        Returns
        -------
        tuple: first entry if all sizes are equal, second minimum size.
        """
        min_tuple_size = min(len(v) for v in dict_to_check.values())
        max_tuple_size = max(len(v) for v in dict_to_check.values())
        return min_tuple_size == max_tuple_size, min_tuple_size

    def _fit(self, X: util.X_type, y: util.y_type, **kwargs) -> None:
        util.validate_numeric_param(self.smoothing, 'smoothing', exclusive_minimum=True)
        util.validate_numeric_param(self.min_samples_leaf, 'min_samples_leaf')
        inverted_hierarchy, self.hierarchy_depth = self._generate_inverted_hierarchy()
        if isinstance(inverted_hierarchy, dict):
            X_hier = pd.DataFrame()
            for switch in inverted_hierarchy:
                if switch in self.cols:
                    colnames = [
                        f'HIER_{str(switch)}_{str(i + 1)}'
                        for i in range(self.hierarchy_depth[switch])
                    ]
                    df = pd.DataFrame(
                        X[switch].map(inverted_hierarchy[switch]).tolist(),
                        index=X.index,
                        columns=colnames,
                    )
                    X_hier = pd.concat([X_hier, df], axis=1)
        elif isinstance(inverted_hierarchy, pd.DataFrame):
            X_hier = inverted_hierarchy
            # Hierarchy rows are joined to X by index label; a row of X without
            # a hierarchy row would silently lose its parent levels.
            if not X.index.isin(X_hier.index).all():
                raise ValueError(
                    'The hierarchy dataframe has no rows for some of the index labels of X. '
                    'Its rows are matched to the rows of X by index.'
                )
            if not X_hier.index.equals(X.index):
                X_hier = self._align_hierarchy_to_index(X_hier, X.index)

        if isinstance(inverted_hierarchy, (dict, pd.DataFrame)):
            enc_hier = OrdinalEncoder(
                verbose=self.verbose,
                cols=X_hier.columns,
                handle_unknown='value',
                handle_missing='value',
            )
            enc_hier = enc_hier.fit(X_hier)
            X_hier_ordinal = enc_hier.transform(X_hier)

        self.ordinal_encoder = OrdinalEncoder(
            verbose=self.verbose, cols=self.cols, handle_unknown='value', handle_missing='value'
        )
        self.ordinal_encoder = self.ordinal_encoder.fit(X)
        X_ordinal = self.ordinal_encoder.transform(X)
        if inverted_hierarchy is not None:
            self.mapping = self.fit_target_encoding(
                pd.concat([X_ordinal, X_hier_ordinal], axis=1), y
            )
        else:
            self.mapping = self.fit_target_encoding(X_ordinal, y)

    @staticmethod
    def _is_lossy_int64_pair(left: pd.Index, right: pd.Index) -> bool:
        def _kind(idx: pd.Index) -> tuple[str | None, int | None]:
            if isinstance(idx, pd.CategoricalIndex):
                idx = idx.categories
            return getattr(idx.dtype, 'kind', None), getattr(idx.dtype, 'itemsize', None)

        lk, ls = _kind(left)
        rk, rs = _kind(right)
        if lk == rk:
            return False
        left_i64 = ls == 8 and lk in ('i', 'u')
        right_i64 = rs == 8 and rk in ('i', 'u')
        if left_i64 and right_i64:
            return True
        return (left_i64 and rk == 'f') or (right_i64 and lk == 'f')

    @classmethod
    def _join_indexers(
        cls, left: pd.Index, right: pd.Index
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if isinstance(left, pd.MultiIndex) and not isinstance(right, pd.MultiIndex):
            try:
                right = pd.MultiIndex.from_tuples(right)
            except (TypeError, ValueError):
                left = left.to_flat_index()
        elif isinstance(right, pd.MultiIndex) and not isinstance(left, pd.MultiIndex):
            try:
                left = pd.MultiIndex.from_tuples(left)
            except (TypeError, ValueError):
                right = right.to_flat_index()

        if isinstance(left, pd.MultiIndex) and isinstance(right, pd.MultiIndex):
            if left.nlevels == right.nlevels:
                left = left.rename([None] * left.nlevels)
                right = right.rename([None] * right.nlevels)
                for level in range(left.nlevels):
                    if cls._is_lossy_int64_pair(left.levels[level], right.levels[level]):
                        left = left.set_levels(left.levels[level].astype(object), level=level)
                        right = right.set_levels(right.levels[level].astype(object), level=level)
        elif cls._is_lossy_int64_pair(left, right):
            left = left.astype(object)
            right = right.astype(object)

        try:
            _, lidx, ridx = left.join(right, how='left', sort=False, return_indexers=True)
        except ValueError:
            if isinstance(left, pd.MultiIndex) and isinstance(right, pd.MultiIndex):
                left = left.set_levels([lvl.astype(object) for lvl in left.levels])
                right = right.set_levels([lvl.astype(object) for lvl in right.levels])
            else:
                if isinstance(left, pd.MultiIndex):
                    left = left.to_flat_index()
                else:
                    left = left.astype(object)
                if isinstance(right, pd.MultiIndex):
                    right = right.to_flat_index()
                else:
                    right = right.astype(object)
            _, lidx, ridx = left.join(right, how='left', sort=False, return_indexers=True)
        return lidx, ridx

    @classmethod
    def _align_hierarchy_to_index(cls, X_hier: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
        if len(index) == 0:
            return X_hier.iloc[:0].set_axis(index)

        if not X_hier.index.is_unique:
            _, ridx = cls._join_indexers(index.unique(), X_hier.index)
            if ridx is not None and (ridx != -1).all():
                keep = np.zeros(len(X_hier), dtype=bool)
                keep[ridx] = True
                X_hier = X_hier.iloc[keep]

        if X_hier.index.is_unique:
            if X_hier.index.equals(index):
                return X_hier.set_axis(index)
            lidx, ridx = cls._join_indexers(index, X_hier.index)
            if ridx is None and lidx is None and len(X_hier) == len(index):
                X_hier = X_hier.set_axis(index)
            elif ridx is not None and len(ridx) == len(index) and (ridx != -1).all():
                if lidx is not None:
                    order = np.empty(len(index), dtype=np.intp)
                    order[lidx] = ridx
                    ridx = order
                X_hier = X_hier.take(ridx).set_axis(index)

        return X_hier

    def fit_target_encoding(self, X: util.X_type, y: util.y_type) -> dict[str, np.ndarray]:
        """Fit the target encoding mapping.

        Parameters
        ----------
        X: training data to fit on.
        y: training target.

        Returns
        -------
        dictionary: column -> encoding values for column

        """
        mapping = {}
        # Widen before computing the prior and all group means to avoid
        # losing small contributions or overflowing the intermediate sums.
        if y.dtype.kind == 'f' and y.dtype.itemsize < 8:
            y = y.astype(float)
        prior = self._mean = y.mean()

        for switch in self.ordinal_encoder.category_mapping:
            col = switch.get('col')
            if 'HIER_' not in str(col):
                values = switch.get('mapping')

                scalar = prior
                if (isinstance(self.hierarchy, dict) and col in self.hierarchy) or (
                    isinstance(self.hierarchy, pd.DataFrame)
                ):
                    # Compare partitions, not ordinal labels: ordered categoricals can
                    # number the same groups differently. Skip aliases before mapping
                    # priors so each parent is keyed by its next informative child.
                    leaf_codes, _ = pd.factorize(X[col])
                    levels = []
                    for i in range(1, self.hierarchy_depth[col] + 1):
                        level = f'HIER_{col}_{i}'
                        codes, groups = pd.factorize(X[level])
                        if len(groups) > 1 and not np.array_equal(codes, leaf_codes):
                            levels.append(level)

                    for col_hier, child in pairwise([*levels, col]):
                        stats_hier = y.groupby(X[col_hier]).agg(['count', 'mean'])
                        smoove_hier = self._weighting(stats_hier['count'])
                        scalar_hier = (
                            scalar * (1 - smoove_hier) + stats_hier['mean'] * smoove_hier
                        )
                        # key the parent prior by child ordinal code (codes need not follow
                        # row order); a child seen under several parents in a columnwise
                        # hierarchy gets the mean prior over its rows
                        scalar = X[col_hier].map(scalar_hier).groupby(X[child]).mean()

                stats = y.groupby(X[col]).agg(['count', 'mean'])
                smoove = self._weighting(stats['count'])

                smoothing = scalar * (1 - smoove) + stats['mean'] * smoove

                smoothing = util.finalize_encoding_mapping(
                    smoothing, values, self.handle_unknown, self.handle_missing, prior
                )

                mapping[col] = smoothing

        return mapping

    def _transform(self, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        # Now X is the correct dimensions it works with pre fitted ordinal encoder
        X = self.ordinal_encoder.transform(X)

        if self.handle_unknown == 'error':
            util.raise_if_unknown_categories(
                X,
                self.cols,
                known_categories={
                    m['col']: m['mapping'].to_numpy() for m in self.ordinal_encoder.mapping
                },
            )

        X = self.target_encode(X)
        return X

    def target_encode(self, X_in: pd.DataFrame) -> pd.DataFrame:
        """Apply target encoding via encoder mapping."""
        X = X_in.copy(deep=True)

        # Was not mapping extra columns as self.feature_names_in did not include new column
        for col in self.cols:
            X[col] = X[col].map(self.mapping[col])

        return X

    def _weighting(self, n: int) -> float:
        # monotonically increasing function of n bounded between 0 and 1
        # sigmoid in this case, using scipy.expit for numerical stability
        return expit((n - self.min_samples_leaf) / self.smoothing)

    def _generate_inverted_hierarchy(self) -> tuple[dict | pd.DataFrame | None, dict]:
        if isinstance(self.hierarchy, (dict, pd.DataFrame)) and self.cols is None:
            raise ValueError('Hierarchy is defined but no columns are named for encoding')
        if isinstance(self.hierarchy, dict):
            inverted_hierarchy = {}
            hierarchy_depth = {}
            for switch in self.hierarchy:
                flattened_hierarchy = util.flatten_reverse_dict(self.hierarchy[switch])
                hierarchy_check = self._check_dict_key_tuples(flattened_hierarchy)
                hierarchy_depth[switch] = hierarchy_check[1]
                if not hierarchy_check[0]:
                    raise ValueError(
                        f'Hierarchy mapping contains different levels for key "{switch}"'
                    )
                inverted_hierarchy[switch] = {
                    (k if isinstance(t, tuple) else t): v
                    for t, v in flattened_hierarchy.items()
                    for k in t
                }
        elif isinstance(self.hierarchy, pd.DataFrame):
            inverted_hierarchy = self.hierarchy
            hierarchy_depth = {}
            for col in self.cols:
                HIER_cols = inverted_hierarchy.columns[
                    inverted_hierarchy.columns.str.startswith(f'HIER_{col}')
                ].tolist()
                HIER_levels = [int(i.replace(f'HIER_{col}_', '')) for i in HIER_cols]
                if np.array_equal(sorted(HIER_levels), np.arange(1, max(HIER_levels) + 1)):
                    hierarchy_depth[col] = max(HIER_levels)
                else:
                    raise ValueError(f'Hierarchy columns are not complete for column {col}')
        elif self.hierarchy is None:
            inverted_hierarchy = None
            hierarchy_depth = {}
        else:
            raise ValueError('Given hierarchy mapping is neither a dictionary nor a dataframe')
        return inverted_hierarchy, hierarchy_depth

