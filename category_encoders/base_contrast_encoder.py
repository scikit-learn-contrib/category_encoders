"""Base encoder for various contrast coding schemes."""

from abc import abstractmethod

import numpy as np
import pandas as pd

import category_encoders.utils as util
from category_encoders._contrasts import ContrastMatrix
from category_encoders.ordinal import OrdinalEncoder

__author__ = 'paulwestenthanner'


class BaseContrastEncoder(util.UnsupervisedTransformerMixin, util.BaseEncoder):
    """Base class for various contrast encoders.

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

    References
    ----------

    .. [1] Contrast Coding Systems for Categorical Variables, from
    https://stats.idre.ucla.edu/r/library/r-library-contrast-coding-systems-for-categorical-variables/

    .. [2] Gregory Carey (2003). Coding Categorical Variables, from
    http://ibgwww.colorado.edu/~carey/p5741ndir/Coding_Categorical_Variables.pdf

    """

    prefit_ordinal = True
    encoding_relation = util.EncodingRelation.ONE_TO_N_UNIQUE
    _VALID_HANDLE_MISSING = ('error', 'return_nan', 'value', 'indicator')
    _VALID_HANDLE_UNKNOWN = ('error', 'return_nan', 'value', 'indicator')

    def __init__(
        self,
        verbose=0,
        cols=None,
        mapping=None,
        drop_invariant=False,
        return_df=True,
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

    def _fit(self, X, y=None, **kwargs):
        # train an ordinal pre-encoder
        self.ordinal_encoder = OrdinalEncoder(
            verbose=self.verbose, cols=self.cols, handle_unknown='value', handle_missing='value'
        )
        self.ordinal_encoder = self.ordinal_encoder.fit(X)

        ordinal_mapping = self.ordinal_encoder.category_mapping

        mappings_out = []
        for switch in ordinal_mapping:
            values: pd.Series = switch.get('mapping')
            col = switch.get('col')

            column_mapping = self.fit_contrast_coding(
                col, values, self.handle_missing, self.handle_unknown
            )
            mappings_out.append(
                {
                    'col': col,
                    'mapping': column_mapping,
                }
            )

        self.mapping = mappings_out

    def _transform(self, X) -> pd.DataFrame:
        X = self.ordinal_encoder.transform(X)
        if self.handle_unknown == 'error':
            util.raise_if_unknown_categories(
                X,
                self.cols,
                known_categories={
                    m['col']: m['mapping'].to_numpy() for m in self.ordinal_encoder.mapping
                },
            )

        X = self.transform_contrast_coding(X, mapping=self.mapping)
        return X

    @abstractmethod
    def get_contrast_matrix(self, values_to_encode: np.ndarray) -> ContrastMatrix:
        """Get the contrast matrix for the encoder."""
        raise NotImplementedError

    def fit_contrast_coding(
        self, col: str, values: pd.Series, handle_missing: str, handle_unknown: str
    ) -> pd.DataFrame:
        """Fit contrast coding for a column.

        Parameters
        ----------
        col: str
            Column name to fit contrast coding for.
        values: str
            Ordinal encoding mapping of column.
        handle_missing: str
            How to handle missing values.
        handle_unknown: str
            How to handle unknown values.

        Returns
        -------
        pd.DataFrame
            Contrast coding matrix.
        """
        orig_values = values
        if handle_missing in ('value', 'error'):
            values = values[values > 0]
        elif handle_missing == 'return_nan':
            values = values[~values.index.isna()]

        values_to_encode = values.to_numpy()

        if handle_unknown == 'indicator':
            values_to_encode = util.append_unknown_sentinel(values_to_encode)

        # the unknown indicator is a level too, so one fitted category still gets a column
        if len(values_to_encode) < 2:
            return pd.DataFrame(index=values_to_encode)

        contrast_matrix = self.get_contrast_matrix(values_to_encode)
        df = pd.DataFrame(
            data=contrast_matrix.matrix,
            index=values_to_encode,
            columns=[f'{col}_{i}' for i in range(len(contrast_matrix.column_suffixes))],
        )

        df = util.finalize_encoding_mapping(df, orig_values, handle_unknown, handle_missing, 0)

        return df

    @staticmethod
    def transform_contrast_coding(
        X: pd.DataFrame, mapping: list[dict[str, str | pd.DataFrame]]
    ) -> pd.DataFrame:
        """Apply contrast coding scheme.

        Parameters
        ----------
        X: pd.DataFrame
            Data to apply contrast coding to.
        mapping: list[dict[str, str | pd.DataFrame]]
            List of contrast coding schemes to apply for each column.

        Returns
        -------
        pd.DataFrame
            Encoded data.
        """
        cols = X.columns.tolist()

        for switch in mapping:
            col = switch.get('col')
            mod = switch.get('mapping')

            # reindex actually applies the mapping
            base_df = mod.reindex(X[col])
            base_df = base_df.set_index(X.index)
            X = pd.concat([base_df, X], axis=1)

            old_column_index = cols.index(col)
            cols[old_column_index : old_column_index + 1] = mod.columns

        return X.reindex(columns=cols)
