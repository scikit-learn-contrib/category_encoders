"""One-hot or dummy coding."""

import warnings

import numpy as np
import pandas as pd

import category_encoders.utils as util
from category_encoders.ordinal import OrdinalEncoder

__author__ = 'willmcginnis'


class OneHotEncoder( util.UnsupervisedTransformerMixin,util.BaseEncoder):
    """Onehot (or dummy) coding for categorical features, produces a binary feature per category.

    Parameters
    ----------
    verbose: int
        integer indicating verbosity of the output. 0 for none.
    cols: list
        a list of columns to encode, if None, all string columns will be encoded.
    drop_invariant: bool
        boolean for whether to drop columns with 0 variance.
    return_df: bool
        boolean for whether to return a pandas DataFrame from transform
        (otherwise it will be a numpy array).
    use_cat_names: bool
        if True, category values will be included in the encoded column names.
        Since this can result in duplicate column names, duplicates are suffixed with '#'
        symbol until a unique name is generated.
        If False, category indices will be used instead of the category values.
    handle_unknown: str
        options are 'error', 'return_nan', 'value', and 'indicator'. The default is 'value'.

        'error' will raise a `ValueError` at transform time if there are new categories.
        'return_nan' will encode a new value as `np.nan` in every dummy column.
        'value' will encode a new value as 0 in every dummy column.
        'indicator' will add an additional dummy column (in both training and test data).
    handle_missing: str
        options are 'error', 'return_nan', 'value', 'indicator', and 'ignore'. The default is
        'value'.

        'error' will raise a `ValueError` if a missing value is encountered.
        'return_nan' will encode a missing value as `np.nan` in every dummy column.
        'value' will treat a missing value seen during fit as its own category, adding a dummy
        column for it if the training data contained missing values (matching the treatment of
        any other category). See 'ignore' below to zero-fill missing values instead.
        'indicator' will treat missingness as its own category, adding an additional dummy column
        (whether there are missing values in the training set or not).
        'ignore' will encode missing values as 0 in every dummy column,
        NOT adding an additional category.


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

    Example
    -------
    >>> from category_encoders import *
    >>> import pandas as pd
    >>> from sklearn.datasets import fetch_openml
    >>> bunch = fetch_openml(name='house_prices', as_frame=True)
    >>> display_cols = [
    ...     'Id',
    ...     'MSSubClass',
    ...     'MSZoning',
    ...     'LotFrontage',
    ...     'YearBuilt',
    ...     'Heating',
    ...     'CentralAir',
    ... ]
    >>> y = bunch.target
    >>> X = pd.DataFrame(bunch.data, columns=bunch.feature_names)[display_cols]
    >>> enc = OneHotEncoder(cols=['CentralAir', 'Heating'], handle_unknown='indicator').fit(X, y)
    >>> numeric_dataset = enc.transform(X)
    >>> print(numeric_dataset.info())
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 1460 entries, 0 to 1459
    Data columns (total 15 columns):
     #   Column         Non-Null Count  Dtype
    ---  ------         --------------  -----
     0   Id             1460 non-null   float64
     1   MSSubClass     1460 non-null   float64
     2   MSZoning       1460 non-null   object
     3   LotFrontage    1201 non-null   float64
     4   YearBuilt      1460 non-null   float64
     5   Heating_1      1460 non-null   int64
     6   Heating_2      1460 non-null   int64
     7   Heating_3      1460 non-null   int64
     8   Heating_4      1460 non-null   int64
     9   Heating_5      1460 non-null   int64
     10  Heating_6      1460 non-null   int64
     11  Heating_-1     1460 non-null   int64
     12  CentralAir_1   1460 non-null   int64
     13  CentralAir_2   1460 non-null   int64
     14  CentralAir_-1  1460 non-null   int64
    dtypes: float64(4), int64(10), object(1)
    memory usage: 171.2+ KB
    None

    References
    ----------

    .. [1] Contrast Coding Systems for Categorical Variables, from
    https://stats.idre.ucla.edu/r/library/r-library-contrast-coding-systems-for-categorical-variables/

    .. [2] Gregory Carey (2003). Coding Categorical Variables, from
    http://ibgwww.colorado.edu/~carey/p5741ndir/Coding_Categorical_Variables.pdf

    """

    prefit_ordinal = True
    encoding_relation = util.EncodingRelation.ONE_TO_N_UNIQUE
    _VALID_HANDLE_MISSING = ('error', 'return_nan', 'value', 'ignore', 'indicator')
    _VALID_HANDLE_UNKNOWN = ('error', 'return_nan', 'value', 'indicator')

    def __init__(
        self,
        verbose: int = 0,
        cols: list[str] | None = None,
        drop_invariant: bool = False,
        return_df: bool = True,
        handle_missing: str = 'value',
        handle_unknown: str = 'value',
        use_cat_names: bool = False,
        min_group_size: int | float | None = None,
        min_group_name: str | None = None,
        combine_min_nan_groups: bool | str | None = None,
    ):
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
        )
        self.mapping: list[dict[str, pd.DataFrame]] | None = None
        self.ordinal_encoder = None
        self.use_cat_names = use_cat_names

    @property
    def category_mapping(self) -> list[dict[str, pd.DataFrame]] | None:
        """Return the mapping."""
        return self.mapping

    def _fit(self, X, y=None, **kwargs):
        oe_missing_strat = {
            'error': 'error',
            'return_nan': 'return_nan',
            'value': 'value',
            'indicator': 'return_nan',
            'ignore': 'return_nan',
        }[self.handle_missing]
        self.ordinal_encoder = OrdinalEncoder(
            verbose=self.verbose,
            cols=self.cols,
            handle_unknown='value',
            handle_missing=oe_missing_strat,
        )
        self.ordinal_encoder = self.ordinal_encoder.fit(X)
        self.mapping = self.generate_mapping()

    def generate_mapping(self) -> list[dict[str, str | pd.DataFrame]] | None:
        """Generate one-hot-encoding mapping.

        The mapping is a list [
        {'col': '<column name 1>', 'mapping': mapping_df},
        ...
        ]
        """
        mapping = []
        found_column_names: set[str] = set()

        for switch in self.ordinal_encoder.mapping:
            col = switch.get('col')
            values = switch.get('mapping').copy(deep=True)

            if self.handle_missing == 'value':
                values = values[values > 0]

            if len(values) == 0:
                continue

            index = []
            new_columns = []

            append_nan_to_index = False
            for cat_name, class_ in values.items():
                if pd.isna(cat_name) and self.handle_missing in ['return_nan', 'ignore']:
                    # we don't want a mapping column if return_nan
                    # but do add the index to the end
                    append_nan_to_index = class_
                    continue
                if self.use_cat_names:
                    n_col_name = util.get_unique_column_name(
                        f'{col}_{cat_name}', found_column_names
                    )
                else:
                    n_col_name = f'{col}_{class_}'

                index.append(class_)
                new_columns.append(n_col_name)

            if self.handle_unknown == 'indicator':
                n_col_name = f'{col}_-1'
                if self.use_cat_names:
                    n_col_name = util.get_unique_column_name(n_col_name, found_column_names)
                new_columns.append(n_col_name)
                index.append(util.UNKNOWN_SENTINEL)

            if append_nan_to_index:
                index.append(append_nan_to_index)

            base_matrix = np.eye(N=len(index), M=len(new_columns), dtype=int)
            base_df = pd.DataFrame(data=base_matrix, columns=new_columns, index=index)
            if not new_columns:
                # An all-missing column may have no dummies to fill with sentinel values.
                mapping.append({'col': col, 'mapping': base_df})
                continue

            if self.handle_unknown == 'value':
                base_df = util.append_sentinel_row(base_df, util.UNKNOWN_SENTINEL, 0)
            elif self.handle_unknown == 'return_nan':
                base_df = util.append_sentinel_row(base_df, util.UNKNOWN_SENTINEL, np.nan)

            if self.handle_missing == 'return_nan':
                base_df = util.append_sentinel_row(base_df, util.MISSING_SENTINEL, np.nan)
            elif self.handle_missing in ['value', 'ignore']:
                base_df = util.append_sentinel_row(base_df, util.MISSING_SENTINEL, 0)

            mapping.append({'col': col, 'mapping': base_df})

        return mapping

    def _transform(self, X):
        # X is the private copy made by the transformer API (the #503 contract):
        # ordinal-encode it in place instead of stacking another wrapper copy.
        OrdinalEncoder.ordinal_encoding(
            X,
            mapping=self.ordinal_encoder.mapping,
            cols=self.ordinal_encoder.cols,
            handle_unknown=self.ordinal_encoder.handle_unknown,
            handle_missing=self.ordinal_encoder.handle_missing,
            index_start=self.ordinal_encoder.index_start,
        )

        if self.handle_unknown == 'error':
            util.raise_if_unknown_categories(
                X,
                self.cols,
                known_categories={
                    m['col']: m['mapping'].to_numpy() for m in self.ordinal_encoder.mapping
                },
            )

        X = self.get_dummies(X)
        return X

    def inverse_transform(self, X_in: util.X_type) -> pd.DataFrame | np.ndarray:
        """
        Perform the inverse transformation to encoded data.

        Parameters
        ----------
        X_in : array-like, shape = [n_samples, n_features]

        Returns
        -------
        p: array, the same size of X_in

        """
        X, _ = self._inverse_transform_prologue(X_in)

        if self.drop_invariant and self.invariant_cols:
            raise ValueError(
                f'Unexpected input dimension {X.shape[1]}, the attribute drop_invariant '
                'should be False when calling inverse_transform'
            )

        X = self.reverse_dummies(X, self.mapping)
        # Columns without any dummies have no output position to decode from.
        # Restore them in input order after the other dummy blocks are collapsed.
        empty = {m['col'] for m in self.mapping if m['mapping'].columns.empty}
        if empty:
            for position, col in enumerate(self.feature_names_in_):
                if col in empty:
                    X.insert(position, col, util.MISSING_SENTINEL)

        if X.shape[1] != self._dim:
            raise ValueError(f'Unexpected input dimension {X.shape[1]}, expected {self._dim}')

        if not list(self.cols):
            return self._inverse_transform_output(X)

        for switch in self.ordinal_encoder.mapping:
            column_mapping = switch.get('mapping')
            inverse = pd.Series(data=column_mapping.index, index=column_mapping.values)
            X[switch.get('col')] = util.restore_decoded_dtype(
                X[switch.get('col')].map(inverse), switch.get('data_type')
            )

            if self.handle_unknown == 'return_nan' and self.handle_missing == 'return_nan':
                for col in self.cols:
                    if X[switch.get('col')].isna().any():
                        warnings.warn(
                            'inverse_transform is not supported because transform impute '
                            f'the unknown category nan when encode {col}',
                            stacklevel=4,
                        )

        return self._inverse_transform_output(X)

    def get_dummies(self, X_in: pd.DataFrame) -> pd.DataFrame:
        """
        Convert numerical variable into dummy variables.

        Parameters
        ----------
        X_in: DataFrame

        Returns
        -------
        dummies : DataFrame

        """
        mapping_by_col = {switch.get('col'): switch.get('mapping') for switch in self.mapping}

        missing_cols = [col for col in mapping_by_col if col not in X_in.columns]
        if missing_cols:
            raise KeyError(missing_cols[0])

        # Dummy blocks are built per input column, in input order, so a single
        # pd.concat produces the final column layout directly. The previous
        # accumulator re-concatenated the growing frame once per column and
        # then reindexed, which transiently allocates a multiple of the output
        # size and dominates the memory profile of transform on wide or
        # high-cardinality inputs (GH #362).
        blocks = []
        for col in X_in.columns:
            if col in mapping_by_col:
                mod = mapping_by_col[col]
                if mod.columns.empty:
                    continue
                base_df = mod.reindex(X_in[col].fillna(util.MISSING_SENTINEL))
                blocks.append(base_df.set_index(X_in.index))
            else:
                blocks.append(X_in[[col]])

        X = pd.concat(blocks, axis=1) if blocks else pd.DataFrame(index=X_in.index)
        if X.columns.has_duplicates:
            # A dummy column name collided with another output column;
            # the final reindex this replaces raised the same error.
            raise ValueError('cannot reindex on an axis with duplicate labels')

        return X

    @staticmethod
    def reverse_dummies(
        X: pd.DataFrame, mapping: list[dict[str, str | pd.DataFrame]]
    ) -> pd.DataFrame:
        """
        Convert dummy variable into numerical variables.

        Parameters
        ----------
        X : DataFrame
        mapping: list-like
              Contains mappings of column to be transformed to it's new columns and
              value represented.

        Returns
        -------
        numerical: DataFrame

        """
        out_cols = X.columns.tolist()
        mapped_columns = []
        for switch in mapping:
            col = switch.get('col')
            mod = switch.get('mapping')
            if mod.columns.empty:
                continue
            insert_at = out_cols.index(mod.columns[0])

            X.insert(insert_at, col, 0)
            positive_indexes = mod.index[mod.index > 0]
            for i in range(positive_indexes.shape[0]):
                existing_col = mod.columns[i]
                val = positive_indexes[i]
                X.loc[X[existing_col] == 1, col] = val
                mapped_columns.append(existing_col)
            X = X.drop(mod.columns, axis=1)
            out_cols = X.columns.tolist()

        return X
