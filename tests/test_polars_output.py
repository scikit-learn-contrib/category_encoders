"""Output configuration for encoders that combine intermediate results."""

import category_encoders as ce
import numpy as np
import pandas as pd
import pytest
from category_encoders.wrapper import NestedCVWrapper, PolynomialWrapper
from sklearn import config_context
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

pl = pytest.importorskip('polars')


@pytest.fixture
def data():
    """A categorical column, a passthrough column and a binary target."""
    X = pd.DataFrame({'city': list('aabbccabcabc'), 'num': range(12)})
    return X, [0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1]


@pytest.mark.parametrize(
    'name',
    [
        'BackwardDifferenceEncoder',
        'BaseNEncoder',
        'BinaryEncoder',
        'CountEncoder',
        'CountTargetEncoder',
        'GLMMEncoder',
        'GrayEncoder',
        'HelmertEncoder',
        'JamesSteinEncoder',
        'MEstimateEncoder',
        'PolynomialEncoder',
        'QuantileEncoder',
        'RankHotEncoder',
        'SummaryEncoder',
        'SumEncoder',
        'TargetEncoder',
    ],
)
def test_global_polars(name, data):
    """Both training and switching output after fit preserve values and column order."""
    X, y = data
    if name == 'GLMMEncoder':
        pytest.importorskip('statsmodels')
    cls = getattr(ce, name)
    fitted = cls().fit(X, y)
    expected = fitted.transform(X)
    with config_context(transform_output='polars'):
        for result in (cls().fit_transform(X, y), fitted.transform(X)):
            assert isinstance(result, pl.DataFrame)
            assert result.columns == list(expected.columns)
            np.testing.assert_allclose(result.to_numpy(), expected.to_numpy())


def test_polars_input_is_rejected(data):
    """Only the output can be Polars."""
    X, y = data
    with config_context(transform_output='polars'):
        with pytest.raises(ValueError, match='Unexpected input type'):
            ce.TargetEncoder().fit(pl.DataFrame(X.to_dict('list')), y)
        with pytest.raises(ValueError, match='Unexpected input type'):
            make_pipeline(ce.OrdinalEncoder(), ce.TargetEncoder()).fit(X, y)


def test_summary_switch_to_pandas(data):
    """Switching after fit restores the inner column count check."""
    X, y = data
    with config_context(transform_output='polars'):
        encoder = ce.SummaryEncoder().fit(X, y)
        with pytest.raises(ValueError):
            encoder.transform(X.assign(revenue=1))
    with config_context(transform_output='pandas'):
        with pytest.raises(ValueError):
            encoder.transform(X.assign(revenue=1))


def test_hierarchy_and_local_output(data):
    """The outer encoder can override the global setting in either direction."""
    X, y = data
    hierarchy = pd.DataFrame({'HIER_city_1': list('nnnnssnnsnns')})
    encoder = ce.TargetEncoder(cols=['city'], hierarchy=hierarchy, return_df=False)
    expected = encoder.fit_transform(X, y)
    with config_context(transform_output='polars'):
        result = encoder.set_output(transform='pandas').fit_transform(X, y)
        assert isinstance(result, pd.DataFrame)
        np.testing.assert_array_equal(result.to_numpy(), expected)
        assert isinstance(encoder.set_output(transform='default').transform(X), np.ndarray)
    result = encoder.set_output(transform='polars').transform(X)
    assert isinstance(result, pl.DataFrame)
    np.testing.assert_array_equal(result.to_numpy(), expected)


@pytest.mark.parametrize('return_df', [True, False])
def test_polynomial_wrapper(data, return_df):
    """Class encoders use pandas even when the supplied encoder requests Polars."""
    X, y = data
    expected = PolynomialWrapper(ce.CatBoostEncoder()).fit_transform(X, y)
    feature = ce.CatBoostEncoder(return_df=return_df).set_output(transform='polars')
    wrapper = PolynomialWrapper(feature)
    with config_context(transform_output='polars'):
        result = wrapper.fit_transform(X, y)
        assert isinstance(result, pd.DataFrame if return_df else np.ndarray)
        np.testing.assert_array_equal(np.asarray(result), expected.to_numpy())
        assert isinstance(feature.fit_transform(X, y), pl.DataFrame)
        with pytest.raises(ValueError):
            wrapper.transform(X, [2] * len(X))


@pytest.mark.parametrize('return_df', [True, False])
def test_nested_cv_wrapper(data, return_df):
    """The out-of-fold rows come back as Polars, in input order, like the test data."""
    X, y = data
    expected = NestedCVWrapper(ce.TargetEncoder(), cv=3, random_state=0).fit_transform(X, y)
    wrapper = NestedCVWrapper(ce.TargetEncoder(return_df=return_df), cv=3, random_state=0)
    with config_context(transform_output='polars'):
        folds, test = wrapper.fit_transform(X, y, X_test=X)
        assert isinstance(folds, pl.DataFrame)
        assert folds.columns == list(expected.columns)
        np.testing.assert_array_equal(folds.to_numpy(), expected.to_numpy())
        assert isinstance(test, pl.DataFrame)
        assert test.equals(wrapper.transform(X))


def test_nested_cv_wrapper_keeps_pandas_step(data):
    """A step set to pandas still feeds the encoder pandas when the result is Polars."""
    X, y = data
    to_pandas = ColumnTransformer(
        [('all', 'passthrough', ['city', 'num'])], verbose_feature_names_out=False
    ).set_output(transform='pandas')
    wrapper = NestedCVWrapper(make_pipeline(to_pandas, ce.TargetEncoder()), cv=3, random_state=0)
    expected = wrapper.fit_transform(X, y)
    with config_context(transform_output='polars'):
        result = wrapper.fit_transform(X, y)
    assert isinstance(result, pl.DataFrame)
    np.testing.assert_array_equal(result.to_numpy(), expected.to_numpy())


def test_nested_cv_wrapper_mixed_fold_dtypes():
    """A column that is integer in one fold and float in another can be combined."""
    pytest.importorskip('pyarrow')
    X = pd.DataFrame({'city': list('abab'), 'num': pd.Series([1, 2, 3, 0.5], dtype=object)})
    encoder = ce.TargetEncoder(cols=['city']).set_output(transform='polars')
    result = NestedCVWrapper(encoder, cv=2, shuffle=False).fit_transform(X, [0, 0, 1, 1])
    assert result['num'].to_list() == [1, 2, 3, 0.5]
