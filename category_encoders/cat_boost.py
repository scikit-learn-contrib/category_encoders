"""CatBoost coding."""

import numpy as np
import pandas as pd
from sklearn.utils.random import check_random_state

import category_encoders.utils as util

__author__ = 'Jan Motl'


class CatBoostEncoder(util.SupervisedTransformerMixin, util.BaseEncoder):
    """CatBoost Encoding for categorical features.

    Supported targets: binomial and continuous.
    For polynomial target support, see PolynomialWrapper.

    CatBoostEncoder is the variation of target encoding. It supports
    time-aware encoding, regularization, and online learning.

    This implementation is time-aware (similar to CatBoost's parameter 'has_time=True'),
    so no random permutations are used. It makes this encoder sensitive to
    ordering of the data and suitable for time series problems. If your data
    does not have time dependency, it should still work just fine, assuming
    sorting of the data won't leak any information outside the training scope
    (i.e., no data leakage). When data leakage is a possibility, it is wise to
    eliminate it first (for example, shuffle or resample the data).

    NOTE: behavior of the transformer would differ in transform and fit_transform
    methods depending if y values are passed. If no target is passed, then
    encoder will map the last value of the running mean to each category. If y is passed
    then it will map all values of the running mean to each category's occurrences.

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
    handle_missing: str
        options are 'error', 'return_nan'  and 'value', defaults to 'value',
        which returns the target mean.
    handle_unknown: str
        options are 'error', 'return_nan' and 'value', defaults to 'value',
        which returns the target mean.
    sigma: float
        adds Gaussian regularization noise to the encoded values during fit
        to decrease overfitting. The noise is multiplicative — encoded values
        are scaled by ``N(1, sigma)`` — so it is centered on 1, not 0
        (testing data are untouched).
        sigma gives the standard deviation (spread or "width") of the normal distribution.
    a: float
        additive smoothing (it is the same variable as "m" in m-probability estimate).
        By default, set to 1.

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
    >>> enc = CatBoostEncoder(cols=['CentralAir', 'Heating']).fit(X, y)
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

    References
    ----------

    .. [1] Transforming categorical features to numerical features, from
    https://tech.yandex.com/catboost/doc/dg/concepts/algorithm-main-stages_cat-to-numberic-docpage/

    .. [2] CatBoost: unbiased boosting with categorical features, from
    https://arxiv.org/abs/1706.09516

    """

    prefit_ordinal = False
    encoding_relation = util.EncodingRelation.ONE_TO_ONE

    def __init__(
        self,
        verbose=0,
        cols=None,
        drop_invariant=False,
        return_df=True,
        handle_unknown='value',
        handle_missing='value',
        random_state=None,
        sigma=None,
        a=1,
        min_group_size: int | float | None = None,
        min_group_name: str | None = None,
        combine_min_nan_groups: bool | str | None = None,
        composite_cols=None,
        keep_components=False,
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
            composite_cols=composite_cols,
            keep_components=keep_components,
        )
        self.mapping = None
        self._mean = None
        self.random_state = random_state
        self.sigma = sigma
        self.a = a

    def _fit(self, X, y, **kwargs):
        util.validate_numeric_param(self.a, 'a', exclusive_minimum=True)
        if self.sigma is not None:
            util.validate_numeric_param(self.sigma, 'sigma')
        X = X.copy(deep=True)
        y = util.prepare_target_for_sum(y)
        if y.dtype.kind in 'iuO' and len(y):
            # Series.mean can round before summing, even for object arrays.
            self._mean = y.sum() / len(y)
        else:
            self._mean = y.mean()
        self.mapping = {col: util.fit_category_target_map(X[col], y) for col in self.cols}
        if y.dtype == object:
            for colmap in self.mapping.values():
                colmap['sum'] = colmap['sum'].astype(float)

    def _transform(self, X, y=None):
        random_state_ = check_random_state(self.random_state)

        if y is not None:
            # Preserve integer targets until their category prefixes have been summed.
            y = util.prepare_target_for_sum(y) if y.dtype.kind in 'iu' else y.astype(float)

        for col, colmap in self.mapping.items():
            level_notunique = colmap['count'] > 1

            unique_train = colmap.index
            is_nan = X[col].isna()
            if isinstance(X[col].dtype, pd.CategoricalDtype):
                X[col] = X[col].astype(object)
            # None and pd.NA must find the NaN key of the fitted statistics
            X[col] = util.normalize_missing(X[col])
            # Compare as objects to preserve exact labels across input dtypes.
            is_unknown_value = util.get_unknown_categories_mask(X[col], unique_train)

            if self.handle_unknown == 'error' and is_unknown_value.any():
                raise ValueError(util.UNKNOWN_CATEGORY_MESSAGE.format(column=col))

            if (
                y is None
            ):  # Replace level with its mean target; if level occurs only once, use global mean
                level_means = (
                    (colmap['sum'] + self._mean * self.a) / (colmap['count'] + self.a)
                ).where(level_notunique, self._mean)
                X[col] = X[col].map(level_means)
            else:
                # Simulation of CatBoost implementation, which calculates leave-one-out on the fly.
                # The nice thing about this is that it helps to prevent overfitting. The bad thing
                # is that CatBoost uses many iterations over the data.
                # But we run just one iteration.
                # Still, it works better than leave-one-out without any noise.
                # See:
                #   https://tech.yandex.com/catboost/doc/dg/concepts/algorithm-main-stages_cat-to-numberic-docpage/
                # Factorize preserves category identity and groups all missing values under -1.
                # String conversion can merge distinct levels such as 1 and '1'.
                codes, levels = pd.factorize(X[col])
                grouped = y.groupby(codes)
                if y.dtype == object:
                    # Prefixes can exceed int64. Keep Python integers in one pass, with
                    # an extra slot for the -1 code used by missing values.
                    totals = [0] * (len(levels) + 1)
                    previous_sum = np.empty(len(y))
                    for i, (code, target) in enumerate(zip(codes, y, strict=True)):
                        previous_sum[i] = totals[code]
                        totals[code] += int(target)
                else:
                    # Subtracting a large current target can erase the previous sum by rounding.
                    sums = grouped.cumsum().astype(float)
                    previous_sum = sums.groupby(codes).shift(fill_value=0.0)
                X[col] = (previous_sum + self._mean * self.a) / (grouped.cumcount() + self.a)

            if self.handle_unknown == 'value':
                X.loc[is_unknown_value, col] = self._mean
            elif self.handle_unknown == 'return_nan':
                X.loc[is_unknown_value, col] = np.nan

            if self.handle_missing == 'value':
                # only set value if there are actually missing values.
                # In case of pd.Categorical columns setting values that are not seen in
                # pd.Categorical gives an error.
                nan_cond = is_nan & (not unique_train.isna().any())
                if nan_cond.any():
                    X.loc[nan_cond, col] = self._mean
            elif self.handle_missing == 'return_nan':
                X.loc[is_nan, col] = np.nan

            if self.sigma is not None and y is not None:
                X[col] = X[col] * random_state_.normal(1.0, self.sigma, X[col].shape[0])

        return X

    def __sklearn_tags__(self) -> util.EncoderTags:
        """Set scikit transformer tags."""
        tags = super().__sklearn_tags__()
        tags.predict_depends_on_y = True
        return tags
