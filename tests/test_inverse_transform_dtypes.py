"""Dtype preservation on inverse_transform when unknown or missing rows decode to NA."""

import warnings

import category_encoders as encoders
import numpy as np
import pandas as pd
import pytest

CASES = [
    ('OrdinalEncoder', {}),
    ('OneHotEncoder', {}),
    ('BaseNEncoder', {'base': 2}),
    ('BinaryEncoder', {}),
    ('GrayEncoder', {}),
    ('RankHotEncoder', {}),
]


@pytest.mark.parametrize('encoder_name,kwargs', CASES)
@pytest.mark.parametrize(
    'strategy,test_values',
    [
        ({'handle_unknown': 'value'}, [1, 99]),
        ({'handle_unknown': 'return_nan'}, [1, 99]),
        ({'handle_missing': 'return_nan'}, [1, np.nan]),
    ],
    ids=['unknown-value', 'unknown-return-nan', 'missing-return-nan'],
)
def test_inverse_transform_nonnullable_integer_with_na(
    encoder_name, kwargs, strategy, test_values
):
    """Non-nullable integer columns decode unmapped rows as NaN without crashing."""
    train = pd.DataFrame({'x': pd.Series([1, 2], dtype='int64')})
    enc = getattr(encoders, encoder_name)(cols=['x'], **strategy, **kwargs).fit(train)
    encoded = enc.transform(pd.DataFrame({'x': test_values}))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        decoded = enc.inverse_transform(encoded)
    assert decoded['x'].iloc[0] == 1
    assert pd.isna(decoded['x'].iloc[1])


@pytest.mark.parametrize('encoder_name,kwargs', CASES)
def test_inverse_transform_bool_missing_does_not_become_true(encoder_name, kwargs):
    """Non-nullable bool columns must not coerce NaN decoded rows into True."""
    train = pd.DataFrame({'x': pd.Series([True, False], dtype='bool')})
    enc = getattr(encoders, encoder_name)(
        cols=['x'], handle_missing='return_nan', **kwargs
    ).fit(train)
    encoded = enc.transform(pd.DataFrame({'x': [False, np.nan]}))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        decoded = enc.inverse_transform(encoded)
    assert isinstance(decoded['x'].iloc[0], (bool, np.bool_))
    assert not decoded['x'].iloc[0]
    assert pd.isna(decoded['x'].iloc[1])


@pytest.mark.parametrize('encoder_name,kwargs', CASES)
@pytest.mark.parametrize(
    'values,dtype',
    [
        ([1, 2], 'int64'),
        ([True, False], 'bool'),
    ],
)
def test_inverse_transform_clean_roundtrip_restores_exact_dtype(
    encoder_name, kwargs, values, dtype
):
    """Bijective integer and bool round-trips still restore the fitted dtype."""
    train = pd.DataFrame({'x': pd.Series(values, dtype=dtype)})
    enc = getattr(encoders, encoder_name)(cols=['x'], **kwargs).fit(train)
    decoded = enc.inverse_transform(enc.transform(train))
    pd.testing.assert_frame_equal(decoded, train)


@pytest.mark.parametrize('encoder_name,kwargs', CASES)
@pytest.mark.parametrize(
    'train_vals,test_vals,expected_dtype',
    [
        (pd.Series([1, 2], dtype='Int64'), pd.Series([1, 99], dtype='Int64'), 'Int64'),
        (
            pd.Series([True, False], dtype='boolean'),
            pd.Series([True, pd.NA], dtype='boolean'),
            'boolean',
        ),
        (pd.Series(['a', 'b'], dtype='string'), pd.Series(['a', 'z'], dtype='string'), 'string'),
        (
            pd.Categorical(['a', 'b']),
            pd.Categorical(['a', 'z'], categories=['a', 'b', 'z']),
            'category',
        ),
    ],
    ids=['Int64', 'boolean', 'string', 'category'],
)
def test_inverse_transform_nullable_and_categorical_keep_dtype(
    encoder_name, kwargs, train_vals, test_vals, expected_dtype
):
    """Dtypes that natively represent NA keep their fitted dtype when NA occurs."""
    train = pd.DataFrame({'x': train_vals})
    enc = getattr(encoders, encoder_name)(
        cols=['x'], handle_unknown='return_nan', handle_missing='return_nan', **kwargs
    ).fit(train)
    encoded = enc.transform(pd.DataFrame({'x': test_vals}))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        decoded = enc.inverse_transform(encoded)
    assert decoded['x'].dtype == train['x'].dtype
    assert decoded['x'].iloc[0] == train['x'].iloc[0]
    assert pd.isna(decoded['x'].iloc[1])


@pytest.mark.parametrize('encoder_name,kwargs', CASES)
def test_array_inverse_preserves_integer_labels_with_float_column(encoder_name, kwargs):
    """A decoded float column must not merge distinct integer labels."""
    first = 2**53
    train = pd.DataFrame({'x': [first, first + 1, first + 2], 'weight': [0.25, 0.5, 0.75]})
    encoder = getattr(encoders, encoder_name)(cols=['x', 'weight'], return_df=False, **kwargs)
    encoded = encoder.fit_transform(train)

    decoded = encoder.inverse_transform(encoded)

    assert isinstance(decoded, np.ndarray)
    assert [int(value) for value in decoded[:, 0]] == train['x'].tolist()
    np.testing.assert_array_equal(decoded[:, 1], train['weight'])
    exact = encoder.inverse_transform(encoded[[0, 2]])
    assert exact.dtype == train.iloc[[0, 2]].to_numpy().dtype


def test_array_inverse_preserves_nullable_integer_labels():
    """Missing values must not force known integer labels through float64."""
    first = 10**17
    train = pd.DataFrame({'x': pd.Series([first, first + 1, None], dtype='Int64')})
    encoder = encoders.OneHotEncoder(cols=['x'], return_df=False)

    decoded = encoder.inverse_transform(encoder.fit_transform(train))

    assert [int(value) for value in decoded[:2, 0]] == [first, first + 1]
    assert pd.isna(decoded[2, 0])
