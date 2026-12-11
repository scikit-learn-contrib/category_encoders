"""Rank Hot encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd

import category_encoders.utils as util
from category_encoders import OrdinalEncoder


class RankHotEncoder( util.UnsupervisedTransformerMixin,util.BaseEncoder):
    """Rank Hot Encoder.

    The rank-hot encoder is similar to a one-hot encoder,
    except every feature up to and including the current rank is hot.
    This is also called thermometer encoding.

    Parameters
    ----------
    verbose: int
        integer indicating verbosity of the output. 0 for none.
    cols: list
        a list of columns to encode, if None, all string columns will be encoded.
    drop_invariant: bool
        boolean for whether or not to drop columns with 0 variance.
    use_cat_names: bool
        if True, category values will be included in the encoded column names.
           Since this can result in duplicate column names,
           duplicates are suffixed with '#' symbol until a unique name is generated.
        If False, category indices will be used instead of the category values.
    handle_unknown: str
        options are 'error', 'value', 'return_nan'.
        The default is 'value'.
        'value': If an unknown label occurs, it is represented as 0 array.
        'error': If an unknown label occurs, error message is displayed.
        'return_nan': If an unknown label occurs, np.nan is returned in all columns.
    handle_missing: str
        options are 'error', 'return_nan', 'value', and 'ignore'. The default is 'value'.

        'error' will raise a `ValueError` if a missing value is encountered.
        'return_nan' will encode a missing value as `np.nan` in every rank column.
        'value' will treat a missing value seen during fit as its own category, adding a rank
        column for it if the training data contained missing values (matching the treatment of
        any other category). See 'ignore' below to zero-fill missing values instead.
        'ignore' will encode missing values as 0 in every rank column,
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
     >>> enc = RankHotEncoder(cols=['CentralAir', 'Heating']).fit(X, y)
     >>> numeric_dataset = enc.transform(X)
     >>> print(numeric_dataset.info())
     <class 'pandas.core.frame.DataFrame'>
     RangeIndex: 1460 entries, 0 to 1459
     Data columns (total 13 columns):
      #   Column        Non-Null Count  Dtype
     ---  ------        --------------  -----
      0   Id            1460 non-null   float64
      1   MSSubClass    1460 non-null   float64
      2   MSZoning      1460 non-null   object
      3   LotFrontage   1201 non-null   float64
      4   YearBuilt     1460 non-null   float64
      5   Heating_1     1460 non-null   int64
      6   Heating_2     1460 non-null   int64
      7   Heating_3     1460 non-null   int64
      8   Heating_4     1460 non-null   int64
      9   Heating_5     1460 non-null   int64
      10  Heating_6     1460 non-null   int64
      11  CentralAir_1  1460 non-null   int64
      12  CentralAir_2  1460 non-null   int64
     dtypes: float64(4), int64(8), object(1)
     memory usage: 148.4+ KB
     None
    """

    prefit_ordinal = True
    encoding_relation = util.EncodingRelation.ONE_TO_N_UNIQUE
    _VALID_HANDLE_MISSING = ('error', 'return_nan', 'value', 'ignore')

    def __init__(
        self,
        verbose: int = 0,
        cols: list[str] = None,
        drop_invariant: bool = False,
        return_df: bool = True,
        handle_missing: str = 'value',
        handle_unknown: str = 'value',
        use_cat_names: bool = False,
        min_group_size: int | float | None = None,
        min_group_name: str | None = None,
        combine_min_nan_groups: bool | str | None = None,
    ) -> None:
        super().__init__(
            verbose=verbose,
            cols=cols,
            drop_invariant=drop_invariant,

from __future__ import annotations

import numpy as np
import pandas as pd

import category_encoders.utils as util
from category_encoders import OrdinalEncoder


class RankHotEncoder( util.UnsupervisedTransformerMixin,util.BaseEncoder):
    """Rank Hot Encoder.

    The rank-hot encoder is similar to a one-hot encoder,
    except every feature up to and including the current rank is hot.
    This is also called thermometer encoding.

    Parameters
    ----------
    verbose: int
        integer indicating verbosity of the output. 0 for none.
    cols: list
        a list of columns to encode, if None, all string columns will be encoded.
    drop_invariant: bool
        boolean for whether or not to drop columns with 0 variance.
    use_cat_names: bool
        if True, category values will be included in the encoded column names.
           Since this can result in duplicate column names,
           duplicates are suffixed with '#' symbol until a unique name is generated.
        If False, category indices will be used instead of the category values.
    handle_unknown: str
        options are 'error', 'value', 'return_nan'.
        The default is 'value'.
        'value': If an unknown label occurs, it is represented as 0 array.
        'error': If an unknown label occurs, error message is displayed.
        'return_nan': If an unknown label occurs, np.nan is returned in all columns.
    handle_missing: str
        options are 'error', 'return_nan', 'value', and 'ignore'. The default is 'value'.

        'error' will raise a `ValueError` if a missing value is encountered.
        'return_nan' will encode a missing value as `np.nan` in every rank column.
        'value' will treat a missing value seen during fit as its own category, adding a rank
        column for it if the training data contained missing values (matching the treatment of
        any other category). See 'ignore' below to zero-fill missing values instead.
        'ignore' will encode missing values as 0 in every rank column,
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
     >>> enc = RankHotEncoder(cols=['CentralAir', 'Heating']).fit(X, y)
     >>> numeric_dataset = enc.transform(X)
     >>> print(numeric_dataset.info())
     <class 'pandas.core.frame.DataFrame'>
     RangeIndex: 1460 entries, 0 to 1459
     Data columns (total 13 columns):
      #   Column        Non-Null Count  Dtype
     ---  ------        --------------  -----
      0   Id            1460 non-null   float64
      1   MSSubClass    1460 non-null   float64
      2   MSZoning      1460 non-null   object
      3   LotFrontage   1201 non-null   float64
      4   YearBuilt     1460 non-null   float64
      5   Heating_1     1460 non-null   int64
      6   Heating_2     1460 non-null   int64
      7   Heating_3     1460 non-null   int64
      8   Heating_4     1460 non-null   int64
      9   Heating_5     1460 non-null   int64
      10  Heating_6     1460 non-null   int64
      11  CentralAir_1  1460 non-null   int64
      12  CentralAir_2  1460 non-null   int64
     dtypes: float64(4), int64(8), object(1)
     memory usage: 148.4+ KB
     None
    """

    prefit_ordinal = True
    encoding_relation = util.EncodingRelation.ONE_TO_N_UNIQUE
    _VALID_HANDLE_MISSING = ('error', 'return_nan', 'value', 'ignore')

    def __init__(
        self,
        verbose: int = 0,
        cols: list[str] = None,
        drop_invariant: bool = False,
        return_df: bool = True,
        handle_missing: str = 'value',
        handle_unknown: str = 'value',
        use_cat_names: bool = False,
        min_group_size: int | float | None = None,
        min_group_name: str | None = None,
        combine_min_nan_groups: bool | str | None = None,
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
        )
        self._dim = None
        self.mapping = None
        self.use_cat_names = use_cat_names

    def _fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> RankHotEncoder:
        oe_missing_strat = {
            'error': 'error',
            'return_nan': 'return_nan',
            'value': 'value',
            'indicator': 'return_nan',
            'ignore': 'return_nan',
        }[self.handle_missing]
        # supply custom mapping in order to assure order of ordinal variable
        ordered_mapping = []
        for col in self.cols:
            oe_col = OrdinalEncoder(
                verbose=self.verbose,
                cols=[col],
                handle_unknown='value',
                handle_missing=oe_missing_strat,
            )
            oe_col.fit(X[col].sort_values().to_frame(name=col))
            ordered_mapping += oe_col.mapping

        self.ordinal_encoder = OrdinalEncoder(
            verbose=self.verbose,
            cols=self.cols,
            handle_unknown='value',
            handle_missing=oe_missing_strat,
            mapping=ordered_mapping,
        )
        self.ordinal_encoder = self.ordinal_encoder.fit(X)

        self.mapping = self.generate_mapping()

        return self

    def _transform(self, X_in: pd.DataFrame, override_return_df: bool = False) -> pd.DataFrame:
        X = X_in.copy(deep=True)
        X = self.ordinal_encoder.transform(X)
        input_cols = X.columns.tolist()

        if self.handle_unknown == 'error':
            if X[self.cols].isin([util.UNKNOWN_SENTINEL]).any().any():
                raise ValueError('Columns to be encoded cannot contain new values')

        for switch, _ordinal_switch in zip(
            self.mapping, self.ordinal_encoder.category_mapping, strict=False
        ):
            col = switch.get('col')
            mod = switch.get('mapping')
            encode_feature_series = X[col]

            unknow_elements = encode_feature_series[encode_feature_series == util.UNKNOWN_SENTINEL]

            encoding_dict = {
                i: list(row.values()) for i, row in mod.to_dict(orient='index').items()
            }
            if self.handle_unknown == 'value':
                default_value = [0] * len(encoding_dict)
            elif self.handle_unknown == 'return_nan':
                default_value = [np.nan] * len(encoding_dict)
            elif self.handle_unknown == 'error':
                if not unknow_elements.empty:
                    unknowns_str = ', '.join([str(x) for x in unknow_elements.unique()])
                    msg = f'Unseen values {unknowns_str} during transform in column {col}.'
                    raise ValueError(msg)
                default_value = [0] * len(encoding_dict)
            else:
                raise ValueError(
                    f"invalid option for 'handle_unknown' parameter: {self.handle_unknown}"
                )

            def apply_coding(row: pd.Series):
                val = row.iloc[0]
                if pd.isna(val):
                    if self.handle_missing in ('value', 'ignore'):
                        return default_value
                    elif self.handle_missing == 'return_nan':
                        return [np.nan] * len(default_value)
                    else:
                        raise ValueError('Unhandled nan')
                return encoding_dict.get(row.iloc[0], default_value)

            if encode_feature_series.empty:
                # DataFrame.apply cannot infer the output columns without any rows
                encoded = pd.DataFrame(
                    {c: pd.Series(dtype=int) for c in mod.columns},
                    index=encode_feature_series.index,
                )
            else:
                encoded = encode_feature_series.to_frame().apply(
                    apply_coding, axis=1, result_type='expand'
                )
                encoded.columns = mod.columns

            X = pd.concat([encoded, X], axis=1)

            old_column_index = input_cols.index(col)
            input_cols[old_column_index : old_column_index + 1] = mod.columns
        X = X.reindex(columns=input_cols)

        return X

    def _create_dataframe(self, X, encoded, key_col) -> pd.DataFrame:
        # todo find the correct types here, key col does not seem
        #  like a list, probably this is not needed
        if not (isinstance(encoded, pd.DataFrame) or isinstance(encoded, pd.Series)):
            encoded = pd.DataFrame(encoded, columns=key_col)

        X_ = pd.concat([encoded, X], axis=1)
        return X_

    def inverse_transform(self, X_in: util.X_type) -> pd.DataFrame:
        """Inverse transformation.

        This takes encoded data and gives back non-encoded data.

        Parameters
        ----------
        X_in: array-like, shape = [n_samples, n_features]
            rank-hot-encoded data. Arraylike input carries no column names, so the
            fitted output names are re-attached positionally, the same way
            ``transform`` names arraylike input.

        Returns
        -------
        non-encoded data as a data frame.

        """
        if self._dim is None:
            raise ValueError('Must train encoder before it can be used to inverse_transform data')

        expected_width = len(self.feature_names_out_)
        shape = getattr(X_in, 'shape', None)
        if shape is not None and len(shape) == 2 and shape[1] != expected_width:
            raise ValueError(f'Unexpected input dimension {shape[1]}, expected {expected_width}')

        # unite the input into a DataFrame and deep-copy it; a plain ndarray has no
        # column names, so the fitted output names are re-attached positionally (GH #406)
        X = util.convert_input(X_in, columns=self.feature_names_out_, deep=True)
        cols = X.columns.tolist()

        for switch, ordinal_mapping in zip(
            self.mapping, self.ordinal_encoder.category_mapping, strict=False
        ):
            col = switch.get('col')
            cats = switch.get('mapping')
            if col != ordinal_mapping.get('col'):
                raise ValueError('Column order of OrdinalEncoder and RankHotEncoder do not match')
            inv_map = {v: k for k, v in ordinal_mapping.get('mapping').to_dict().items()}

            arrs = X[cats.columns]
            reencode = arrs.sum(axis=1).rename(col)

            orig_dtype = ordinal_mapping.get('data_type')
            reencode2 = reencode.replace(0, np.nan).replace(inv_map).astype(orig_dtype)

            X = self._create_dataframe(X, reencode2, col)

            first_inex = cols.index(cats.columns[0])
            last_index = cols.index(cats.columns[-1]) + 1

            del cols[first_inex:last_index]
            # the encoded block replaced the original column in place, so restore it there
            cols.insert(first_inex, col)

        X = X.reindex(columns=cols)

        return X

    def generate_mapping(self) -> list[dict[str, str | pd.DataFrame]]:
        """Generate the mapping for rankhot encoding.

        Returns
        -------
        List of dict containing colnames and their respective encoding.

        """
        mapping = []
        found_column_names: set[str] = set()

        for switch in self.ordinal_encoder.mapping:
            col: str = switch.get('col')
            values: pd.Series = switch.get('mapping').copy(deep=True)

            if self.handle_missing in ('value', 'ignore'):
                values = values[values > 0]

            if len(values) == 0:
                continue

            index = []
            new_columns = []

            for cat_name, class_ in values.items():
                if self.use_cat_names:
                    n_col_name = util.get_unique_column_name(
                        f'{col}_{cat_name}', found_column_names
                    )
                else:
                    n_col_name = f'{col}_{class_}'

                index.append(class_)
                new_columns.append(n_col_name)

            base_matrix = np.tril(np.ones((len(index), len(index)), dtype=int))
            base_df = pd.DataFrame(data=base_matrix, columns=new_columns, index=index)

            mapping.append({'col': col, 'mapping': base_df})
        return mapping
