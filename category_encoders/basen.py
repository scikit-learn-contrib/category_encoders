"""BaseX encoding."""

import warnings
from typing import Any

import numpy as np
import pandas as pd

import category_encoders.utils as util
from category_encoders.ordinal import OrdinalEncoder

__author__ = 'willmcginnis'


def _ceillogint(n, base):
    """
    Returns ceil(log(n, base)) for integers n and base.

    Uses integer math, so the result is not subject to floating point rounding errors.

    base must be >= 2 and n must be >= 1.
    """
    if base < 2:
        raise ValueError('base must be >= 2')
    if n < 1:
        raise ValueError('n must be >= 1')

    n -= 1
    ret = 0
    while n > 0:
        ret += 1
        n //= base
    return ret


class BaseNEncoder( util.UnsupervisedTransformerMixin,util.BaseEncoder):
    """Base-N encoder encodes the categories into arrays of their base-N representation.

    A base of 1 is equivalent to one-hot encoding (not really base-1, but useful),
    a base of 2 is equivalent to binary encoding.
    N=number of actual categories is equivalent to vanilla ordinal encoding.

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
    base: int
        when the downstream model copes well with nonlinearities (like decision tree),
        use higher base.
    handle_unknown: str
        options are 'error', 'return_nan', 'value', and 'indicator'. The default is 'value'.
        Warning: if indicator is used, an extra column will be added in if the transform matrix
        has unknown categories. This can cause unexpected changes in dimension in some cases.
    handle_missing: str
        options are 'error', 'return_nan', 'value', and 'indicator'. The default is 'value'.
        Warning: if indicator is used, an extra column will be added in if the transform matrix
        has nan values. This can cause unexpected changes in dimension in some cases.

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
    >>> enc = BaseNEncoder(cols=['CentralAir', 'Heating']).fit(X, y)
    >>> numeric_dataset = enc.transform(X)
    >>> print(numeric_dataset.info())
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 1460 entries, 0 to 1459
    Data columns (total 10 columns):
     #   Column        Non-Null Count  Dtype
    ---  ------        --------------  -----
     0   Id            1460 non-null   float64
     1   MSSubClass    1460 non-null   float64
     2   MSZoning      1460 non-null   object
     3   LotFrontage   1201 non-null   float64
     4   YearBuilt     1460 non-null   float64
     5   Heating_0     1460 non-null   int64
     6   Heating_1     1460 non-null   int64
     7   Heating_2     1460 non-null   int64
     8   CentralAir_0  1460 non-null   int64
     9   CentralAir_1  1460 non-null   int64
    dtypes: float64(4), int64(5), object(1)
    memory usage: 114.2+ KB
    None

    """

    prefit_ordinal = True
    encoding_relation = util.EncodingRelation.N_TO_M
    _VALID_HANDLE_MISSING = ('error', 'return_nan', 'value', 'indicator')
    _VALID_HANDLE_UNKNOWN = ('error', 'return_nan', 'value', 'indicator')

    def __init__(
        self,
        verbose=0,
        cols=None,
        mapping=None,
        drop_invariant=False,
        return_df=True,
        base=2,
        handle_unknown='value',
        handle_missing='value',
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
        self.mapping = mapping
        self.ordinal_encoder = None
        self.base = base

    def _fit(self, X, y=None, **kwargs):
        if (
            isinstance(self.base, bool)
            or not isinstance(self.base, (int, np.integer))
            or self.base < 1
        ):
            raise ValueError(
                f"'base' must be a positive integer (got {self.base!r}); "
                'base=1 is one-hot encoding and base=2 is binary encoding.'
            )
        # train an ordinal pre-encoder
        self.ordinal_encoder = OrdinalEncoder(
            verbose=self.verbose, cols=self.cols, handle_unknown='value', handle_missing='value'
        )
        self.ordinal_encoder = self.ordinal_encoder.fit(X)

        self.mapping = self.fit_base_n_encoding()

    def fit_base_n_encoding(self) -> list[dict[str, Any]]:
        """Fit the base n encoder.

        Returns
        -------
        list[dict[str, Any]]
            List containing encoding mappings for each column.

        """
        mappings_out = []

        for switch in self.ordinal_encoder.category_mapping:
            col = switch.get('col')
            values = switch.get('mapping')

            if self.handle_missing == 'value':
                values = values[values > 0]

            if self.handle_unknown == 'indicator':
                values = util.append_unknown_sentinel(values)

            digits = self.calc_required_digits(values)
            X_unique = pd.DataFrame(
                index=values,
                columns=[f'{col}_{x}' for x in range(digits)],
                data=np.array([self.col_transform(x, digits) for x in range(1, len(values) + 1)]),
            )

            # pass the fitted ordinal mapping: `values` may be a plain array here
            # after the indicator code was appended, and has no category labels
            X_unique = util.finalize_encoding_mapping(
                X_unique, switch.get('mapping'), self.handle_unknown, self.handle_missing, 0
            )

            mappings_out.append({'col': col, 'mapping': X_unique})

        return mappings_out

    def _transform(self, X):
        X_out = self.ordinal_encoder.transform(X)

        if self.handle_unknown == 'error':
            util.raise_if_unknown_categories(
                X_out,
                self.cols,
                known_categories={
                    m['col']: m['mapping'].to_numpy() for m in self.ordinal_encoder.mapping
                },
            )

        X_out = self.basen_encode(X_out, cols=self.cols)
        return X_out

    def inverse_transform(self, X_in):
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

        X = self.basen_to_integer(X, self.cols, self.base)

        if X.shape[1] != self._dim:
            raise ValueError(f'Unexpected input dimension {X.shape[1]}, expected {self._dim}')

        if not list(self.cols):
            return self._inverse_transform_output(X)

        for switch in self.ordinal_encoder.mapping:
            column_mapping = switch.get('mapping')
            inverse = pd.Series(data=column_mapping.index, index=column_mapping.array)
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

    def calc_required_digits(self, values: list) -> int:
        """Figure out how many digits we need to represent the classes present.

        Parameters
        ----------
        values: list
            list of values.

        Returns
        -------
        int
            number of digits necessary for encoding.
        """
        if self.base == 1:
            digits = len(values) + 1
        else:
            digits = _ceillogint(len(values) + 1, self.base)

        return digits

    def basen_encode(self, X_in: pd.DataFrame, cols=None):
        """
        Basen encoding encodes the integers as basen code with one column per digit.

        Parameters
        ----------
        X_in: DataFrame
        cols: list-like, default None
            Column names in the DataFrame to be encoded

        Returns
        -------
        dummies : DataFrame

        """
        X = X_in.copy(deep=True)

        cols = X.columns.tolist()

        for switch in self.mapping:
            col = switch.get('col')
            mod = switch.get('mapping')

            base_df = mod.reindex(X[col])
            base_df = base_df.set_index(X.index)
            X = pd.concat([base_df, X], axis=1)

            old_column_index = cols.index(col)
            cols[old_column_index : old_column_index + 1] = mod.columns

        return X.reindex(columns=cols)

    def basen_to_integer(self, X: pd.DataFrame, cols, base):
        """
        Convert basen code as integers.

        Parameters
        ----------
        X : DataFrame
            encoded data
        cols : list-like
            Column names in the DataFrame that be encoded
        base : int
            The base of transform

        Returns
        -------
        numerical: DataFrame

        """
        out_cols = X.columns.tolist()

        for col in cols:
            col_mapping = next(m['mapping'] for m in self.mapping if m['col'] == col)
            col_list = col_mapping.columns.tolist()
            insert_at = out_cols.index(col_list[0])

            decoded = self._decode_digits(X[col_list], col_mapping, base)
            X.insert(insert_at, col, decoded)
            X = X.drop(col_list, axis=1)
            out_cols = X.columns.tolist()

        return X

    def _decode_digits(self, X_digits: pd.DataFrame, col_mapping: pd.DataFrame, base: int):
        """Decode one column's digit matrix back to its ordinal values.

        Subclasses whose code words are not positional values (Gray) override
        this to inject their own code-word-to-value decode.

        Parameters
        ----------
        X_digits : DataFrame
            The digit columns of one encoded column, in order.
        col_mapping : DataFrame
            The fitted mapping for the column, indexed by ordinal value.
        base : int
            The base of the transform.

        Returns
        -------
        numerical: array-like of ordinal values, one per row of ``X_digits``

        """
        if base == 1:
            value_array = np.array([int(col0.split('_')[-1]) for col0 in X_digits.columns])
        else:
            len0 = len(X_digits.columns)
            value_array = np.array([base ** (len0 - 1 - i) for i in range(len0)])
        return np.dot(X_digits.values, value_array.T)

    def col_transform(self, col, digits):
        """The lambda body to transform the column values."""
        if col is None or float(col) < 0.0:
            return None
        else:
            col = self.number_to_base(int(col), self.base, digits)
            if len(col) == digits:
                return col
            else:
                return [0 for _ in range(digits - len(col))] + col

    @staticmethod
    def number_to_base(n: int, b: int, limit: int) -> list[int]:
        """Convert number to base n representation (as list of digits).

        The list will be of length `limit`.

        Parameters
        ----------
        n: int
            number to convert
        b: int
            base
        limit: int
            length of representation.

        Returns
        -------
        list[int]
            base n representation as list of length limit containing the digits.
        """
        if b == 1:
            return [0 if n != _ else 1 for _ in range(limit)]

        if n == 0:
            return [0 for _ in range(limit)]

        digits = []
        for _ in range(limit):
            digits.append(int(n % b))
            n, _ = divmod(n, b)

        return digits[::-1]
