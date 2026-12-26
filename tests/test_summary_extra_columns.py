"""Tests for SummaryEncoder's DataFrame superset support."""

import numpy as np
import pandas as pd
import pytest
from category_encoders import SummaryEncoder
from sklearn import config_context


@pytest.mark.parametrize('return_df', [True, False])
@pytest.mark.parametrize('drop_invariant', [True, False])
def test_summary_encoder_retains_extra_columns(return_df, drop_invariant):
    """Unencoded columns added since fit must appear once, after fitted features."""
    X = pd.DataFrame(
        {'city': ['a', 'a', 'b', 'b'], 'constant': ['s'] * 4, 'base': [1, 2, 3, 4]},
        index=[4, 4, 2, 9],
    )
    y = pd.Series([0, 1, 2, 3], index=X.index)
    enc = SummaryEncoder(
        cols=['city', 'constant'], return_df=return_df, drop_invariant=drop_invariant
    ).fit(X, y)
    original = X.assign(quality=[0.1, 0.2, 0.3, 0.4], weight=[9, 8, 7, 6])[
        ['weight', 'base', 'quality', 'constant', 'city']
    ]
    before = original.copy(deep=True)
    names_before = list(enc.get_feature_names_out())
    fitted_output = enc.transform(X, override_return_df=True)
    expected = pd.concat([fitted_output, original[['weight', 'quality']]], axis=1)

    actual = enc.transform(original)
    if return_df:
        pd.testing.assert_frame_equal(actual, expected)
    else:
        np.testing.assert_array_equal(actual, expected.to_numpy())
    pd.testing.assert_frame_equal(original, before)
    assert list(enc.get_feature_names_out()) == names_before


def test_summary_encoder_extra_column_collision():
    """A new passthrough cannot silently duplicate a fitted quantile feature label."""
    X = pd.DataFrame({'city': ['a', 'a', 'b', 'b'], 'base': [1, 2, 3, 4]})
    enc = SummaryEncoder(cols=['city']).fit(X, [0, 1, 2, 3])
    with pytest.raises(ValueError, match='city_25'):
        enc.transform(X.assign(city_25=[5, 6, 7, 8]))


@pytest.mark.parametrize('return_df', [True, False])
def test_summary_encoder_pandas_output_rejects_extra_columns(return_df):
    """Named scikit-learn output has a fixed schema; don't silently drop new columns."""
    X = pd.DataFrame({'city': ['a', 'a', 'b', 'b']})
    enc = SummaryEncoder(cols=['city'], return_df=return_df).set_output(transform='pandas')
    enc.fit(X, [0, 1, 2, 3])
    assert list(enc.transform(X).columns) == ['city_25', 'city_75']
    test = X.assign(extra=[5, 6, 7, 8])
    with pytest.raises(ValueError, match='default output'):
        enc.transform(test)
    enc.set_output(transform='default')
    encoded = enc.transform(test)
    assert encoded.shape == (4, 3)


def test_summary_encoder_global_named_output_rejects_extra_columns():
    """The scikit-learn global output setting follows the same fixed schema."""
    X = pd.DataFrame({'city': ['a', 'a', 'b', 'b']})
    enc = SummaryEncoder(cols=['city']).fit(X, [0, 1, 2, 3])
    with (
        config_context(transform_output='pandas'),
        pytest.raises(ValueError, match='default output'),
    ):
        enc.transform(X.assign(extra=1))
    enc.set_output(transform='default')
    with config_context(transform_output='pandas'):
        assert list(enc.transform(X.assign(extra=1)).columns) == ['city_25', 'city_75', 'extra']
