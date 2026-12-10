"""Gray encoding."""

from functools import partialmethod
from typing import List

import numpy as np
import pandas as pd

from category_encoders import utils
from category_encoders.basen import BaseNEncoder

__author__ = 'paulwestenthanner'


class GrayEncoder(BaseNEncoder):
    """Gray encoding for categorical variables.

    Gray encoding is a form of binary encoding where consecutive values only differ by a single bit.
    Hence, gray encoding only makes sense for ordinal features.
    Levels are coded in sorted label order, or in the declared category order
    for an ordered pandas Categorical.
    This has benefits in privacy preserving data publishing.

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
    >>> from category_encoders import GrayEncoder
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
    >>> enc = GrayEncoder(cols=['CentralAir', 'Heating']).fit(X, y)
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

    References
    ----------

    .. [1] https://en.wikipedia.org/wiki/Gray_code
    .. [2] Jun Zhang, Graham Cormode, Cecilia M. Procopiuc, Divesh Srivastava, and Xiaokui Xiao.
    2017. PrivBayes: Private Data Release via Bayesian Networks. ACM Trans. Database Syst. 42, 4,
    Article 25 (October 2017)
    """

    encoding_relation = utils.EncodingRelation.ONE_TO_M
    __init__ = partialmethod(BaseNEncoder.__init__, base=2)

    @staticmethod
    def gray_code(n: int, n_bit: int) -> List[int]:
        """Calculate the n-bit gray code for a value n.

        Parameters
        ----------
        n: int
            Value to encode (ordinal value of a category).
        n_bit: int
            Number of bits to encode to.

        Returns
        -------
        List[int]
            gray encoding of the input value.
        """
        gray = n ^ (n >> 1)
        gray_formatted = '{0:0{1}b}'.format(gray, n_bit)
        return [int(bit) for bit in gray_formatted]

    def _fit(self, X, y=None, **kwargs):
        super(GrayEncoder, self)._fit(X, y, **kwargs)
        gray_mapping = []
        # convert binary mapping to Gray mapping and reorder
        for col_to_encode in self.mapping:
            col = col_to_encode['col']
            bin_mapping = col_to_encode['mapping']
            n_cols_out = bin_mapping.shape[1]
            null_cond = (bin_mapping.index < 0) | (bin_mapping.isna().all(axis=1))
            map_null = bin_mapping[null_cond].copy()
            map_non_null = bin_mapping[~null_cond].copy()
            ordinal_mapping = [m for m in self.ordinal_encoder.mapping if m.get('col') == col]
            if len(ordinal_mapping) != 1:
                raise ValueError('Cannot find ordinal encoder mapping of Gray encoder')
            data_type = ordinal_mapping[0].get('data_type')
            ordinal_mapping = ordinal_mapping[0]['mapping']
            reverse_ordinal_mapping = {v: k for k, v in ordinal_mapping.to_dict().items()}
            map_non_null['orig_value'] = map_non_null.index.to_series().map(reverse_ordinal_mapping)
            if utils.is_category(data_type) and data_type.ordered:
                # an ordered Categorical declares the level order, and the ordinal
                # codes already follow it; sorting by label would discard that order
                map_non_null = map_non_null.sort_index()
            else:
                map_non_null = map_non_null.sort_values(by='orig_value')
            gray_encoding = [
                self.gray_code(i + 1, n_cols_out) for i in range(map_non_null.shape[0])
            ]
            gray_encoding = pd.DataFrame(
                data=gray_encoding, index=map_non_null.index, columns=bin_mapping.columns
            )
            for sentinel, strategy in (
                (utils.UNKNOWN_SENTINEL, self.handle_unknown),
                (utils.MISSING_SENTINEL, self.handle_missing),
            ):
                if strategy == 'indicator' and sentinel in map_null.index:
                    # BaseN assigns one-based codes in mapping row order.
                    code = bin_mapping.index.get_loc(sentinel) + 1
                    map_null.loc[sentinel] = self.gray_code(code, n_cols_out)
            gray_encoding = pd.concat([gray_encoding, map_null])
            gray_mapping.append({'col': col, 'mapping': gray_encoding})
        self.mapping = gray_mapping

    def _decode_digits(self, X_digits: pd.DataFrame, col_mapping: pd.DataFrame, base: int):
        """Convert Gray-encoded columns back to their ordinal integers.

        The positional base-N decoding used by :class:`BaseNEncoder` cannot invert
        a Gray code: consecutive code words differ only by a single bit and do not
        represent a positional value, so the positional decoder recovers the wrong
        category. Instead, every Gray code word is looked up in the fitted mapping
        to recover the original ordinal value, mirroring the table lookup used in
        the forward transform. ``base`` is unused for Gray.

        Parameters
        ----------
        X_digits : DataFrame
            The digit columns of one encoded column, in order.
        col_mapping : DataFrame
            The fitted Gray mapping for the column, indexed by ordinal value.
        base : int
            The base of the transform. Unused, kept for signature compatibility
            with :meth:`BaseNEncoder._decode_digits`.

        Returns
        -------
        numerical: array-like of ordinal values, one per row of ``X_digits``
        """
        # forward encoding is a table lookup, so invert it the same way:
        # map each Gray code word back to its ordinal value.
        code_word_to_value = {}
        for ordinal_value, code_word in zip(
            col_mapping.index, col_mapping.to_numpy(), strict=False
        ):
            code_word_to_value.setdefault(tuple(code_word), ordinal_value)
        return [code_word_to_value.get(tuple(row), np.nan) for row in X_digits.to_numpy()]
