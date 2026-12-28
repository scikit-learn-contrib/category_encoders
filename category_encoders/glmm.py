"""Generalized linear mixed model."""

import inspect
import re
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.utils.random import check_random_state
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

import category_encoders.utils as util
from category_encoders.ordinal import OrdinalEncoder

__author__ = 'Jan Motl'

_FIT_SEED = 2001

# statsmodels >= 0.15 draws the variational-Bayes starting values from its own
# ``rng`` argument (fresh OS entropy by default) instead of the global numpy RNG, so
# seeding ``np.random`` alone no longer makes ``fit_vb`` deterministic.
_FIT_VB_KWARGS = (
    {'rng': _FIT_SEED}
    if 'rng' in inspect.signature(BinomialBayesMixedGLM.fit_vb).parameters
    else {}
)


class GLMMEncoder( util.SupervisedTransformerMixin ,util.BaseEncoder):
    """Generalized linear mixed model.

    Supported targets: binomial and continuous.
    For polynomial target support, see PolynomialWrapper.

    This is a supervised encoder similar to TargetEncoder or MEstimateEncoder,
    but there are some advantages:

        1. Solid statistical theory behind the technique.
           Mixed effects models are a mature branch of statistics.
        2. No hyper-parameters to tune. The amount of shrinkage is automatically determined
           through the estimation process. In short, the less observations a category has and/or
           the more that outcome varies for a category, the higher the regularization
           towards "the prior" or "grand mean".
        3. The technique is applicable for both continuous and binomial targets.
           If the target is continuous, the encoder returns regularized difference of the
           observation's category from the global mean.

    If the target is binomial, the encoder returns regularized log odds per category.

    In comparison to JamesSteinEstimator, this encoder utilizes generalized linear mixed models
    from statsmodels library.

    Note: This is an alpha implementation. The API of the method may change in the future.

    Parameters
    ----------
    verbose: int
        integer indicating verbosity of the output. 0 for none.
    cols: list
        a list of columns to encode, if None, all string columns will be encoded.
    drop_invariant: bool
        boolean for whether or not to drop encoded columns with 0 variance.
    return_df: bool
        boolean for whether to return a pandas DataFrame from transform
        (otherwise it will be a numpy array).
    handle_missing: str, int, float or callable
        options are 'return_nan', 'error' and 'value', defaults to 'value', which returns 0.
        A number is used as the encoded value for missing values that were not seen at fit time,
        and a callable fn(value, mapping) is evaluated once per column when the mapping is
        finalized during fit.
    handle_unknown: str, int, float or callable
        options are 'return_nan', 'error' and 'value', defaults to 'value', which returns 0.
        A number is used as the encoded value for unseen categories, and a callable
        fn(value, mapping) is evaluated once per column when the mapping is finalized during fit.
    randomized: bool,
        adds Gaussian regularization noise to the encoded values during fit
        to decrease overfitting. The noise is multiplicative — encoded values
        are scaled by ``N(1, sigma)`` — so it is centered on 1, not 0
        (testing data are untouched).
    random_state: int, RandomState instance or None
        seed controlling the Gaussian noise drawn when ``randomized=True``.
        Pass an int for reproducible encoding. Note on determinism: with
        ``randomized=False`` (the default), encodings are deterministic only
        with ``statsmodels >= 0.15``, which seeds the variational fit
        internally; older statsmodels draw the variational-Bayes starting
        values from the global NumPy RNG, so fits are reproducible only right
        after ``numpy.random.seed``.
    sigma: float
        standard deviation (spread or "width") of the normal distribution.
    binomial_target: bool
        if True, the target must be binomial with values {0, 1} and Binomial mixed model is used.
        If False, the target must be continuous and Linear mixed model is used.
        If None (the default), a heuristic is applied to estimate the target type.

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
    >>> y = bunch.target > 200000
    >>> X = pd.DataFrame(bunch.data, columns=bunch.feature_names)[display_cols]
    >>> enc = GLMMEncoder(cols=['CentralAir', 'Heating']).fit(X, y)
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

    .. [1] Data Analysis Using Regression and Multilevel/Hierarchical Models, page 253, from
    https://faculty.psau.edu.sa/filedownload/doc-12-pdf-a1997d0d31f84d13c1cdc44ac39a8f2c-original.pdf

    """

    prefit_ordinal = True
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
        randomized=False,
        sigma=0.05,
        binomial_target=None,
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
        self.ordinal_encoder = None
        self.mapping = None
        self.random_state = random_state
        self.randomized = randomized
        self.sigma = sigma
        self.binomial_target = binomial_target

    def _fit(self, X, y, **kwargs):
        util.validate_numeric_param(self.sigma, 'sigma')
        y = y.astype(float)

        self.ordinal_encoder = OrdinalEncoder(
            verbose=self.verbose, cols=self.cols, handle_unknown='value', handle_missing='value'
        )
        self.ordinal_encoder = self.ordinal_encoder.fit(X)
        X_ordinal = util.transform_internal(self.ordinal_encoder.transform, X)

        # Training
        self.mapping = self._train(X_ordinal, y)

    def _transform(self, X, y=None):
        X = util.transform_internal(self.ordinal_encoder.transform, X)

        if self.handle_unknown == 'error':
            util.raise_if_unknown_categories(
                X,
                self.cols,
                known_categories={
                    m['col']: m['mapping'].to_numpy() for m in self.ordinal_encoder.mapping
                },
            )

        # Loop over the columns and replace the nominal values with the numbers
        X = self._score(X, y)
        return X

    def __sklearn_tags__(self) -> util.EncoderTags:
        """Set scikit transformer tags."""
        tags = super().__sklearn_tags__()
        tags.predict_depends_on_y = True
        return tags

    def _train(self, X, y):
        # Initialize the output
        mapping = {}

        # Estimate target type, if necessary
        if self.binomial_target is None:
            if len(y.unique()) <= 2:
                binomial_target = True
                # The binomial model needs {0, 1}: code the larger label as 1, like the
                # label encoding of a non-numeric target, so that e.g. {1, 2} also works.
                y = (y == y.max()).astype(float)
            else:
                binomial_target = False
        else:
            binomial_target = self.binomial_target

        # The estimation does not have to converge -> at least converge to the same value.
        original_state = np.random.get_state()
        np.random.seed(_FIT_SEED)  # statsmodels < 0.15 uses the global RNG

        # Reset random state on completion
        try:
            for switch in self.ordinal_encoder.category_mapping:
                col = switch.get('col')
                values = switch.get('mapping')
                data = self._rename_and_merge(X, y, col)

                try:
                    if y.nunique() < 2:
                        # A constant target has no between-category signal and neither
                        # statsmodels model can be fitted to it.
                        raise np.linalg.LinAlgError('constant target')
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore')
                        if binomial_target:
                            # Classification, returns (regularized) log odds per category as
                            # stored in vc_mean
                            # Note: md.predict() returns:
                            # output = fe_mean + vcp_mean + vc_mean[category]
                            md = BinomialBayesMixedGLM.from_formula(
                                'target ~ 1', {'a': '0 + C(feature)'}, data
                            ).fit_vb(**_FIT_VB_KWARGS)
                            index_names = [
                                int(float(re.sub(r'C\(feature\)\[(\S+)\]', r'\1', index_name)))
                                for index_name in md.model.vc_names
                            ]
                            estimate = pd.Series(md.vc_mean, index=index_names)
                        else:
                            # Regression, returns (regularized) mean deviation of the
                            # observation's category from the global mean
                            md = smf.mixedlm('target ~ 1', data, groups=data['feature']).fit()
                            if not np.asarray(md.cov_re).any():
                                # The categories do not differ more than expected by chance.
                                # statsmodels cannot predict the random effects then.
                                raise np.linalg.LinAlgError('no variance between categories')
                            tmp = {}
                            for key, value in md.random_effects.items():
                                tmp[key] = value.iloc[0]
                            estimate = pd.Series(tmp)
                except np.linalg.LinAlgError:
                    # Singular matrix, constant target or no signal -> just return all zeros
                    estimate = pd.Series(np.zeros(len(values)), index=values)

                # Ignore unique columns. This helps to prevent overfitting on id-like columns
                if len(X[col].unique()) == len(y):
                    estimate[:] = 0

                estimate = util.finalize_encoding_mapping(
                    estimate, values, self.handle_unknown, self.handle_missing, 0
                )

                mapping[col] = estimate
        finally:
            np.random.set_state(original_state)

        return mapping

    def _score(self, X, y):
        rng = check_random_state(self.random_state) if self.randomized and y is not None else None
        for col in self.cols:
            # Score the column
            X[col] = X[col].map(self.mapping[col])

            if rng is not None:
                X[col] = X[col] * rng.normal(1.0, self.sigma, X[col].shape[0])

        return X

    def _rename_and_merge(self, X: pd.DataFrame, y: pd.Series, col: str) -> pd.DataFrame:
        """Create a new DataFrame combining the column and target.

         This is needed as statsmodels requires:
            1) unique column names
            2) non-numeric columns names
        Solution: internally rename the columns.
        """
        merged = pd.DataFrame()
        merged['feature'] = X[col]
        merged['target'] = y

        return merged
