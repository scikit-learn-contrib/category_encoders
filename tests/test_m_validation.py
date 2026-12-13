"""Fit-time validation of numeric hyperparameters (m, sigma, regularization, smoothing)."""

import numpy as np
import pandas as pd
import pytest
from category_encoders import (
    CatBoostEncoder,
    CountTargetEncoder,
    GLMMEncoder,
    JamesSteinEncoder,
    LeaveOneOutEncoder,
    MEstimateEncoder,
    QuantileEncoder,
    SummaryEncoder,
    TargetEncoder,
    WOEEncoder,
)

SIGMA_ENCODERS = [
    CatBoostEncoder,
    GLMMEncoder,
    JamesSteinEncoder,
    LeaveOneOutEncoder,
    MEstimateEncoder,
    WOEEncoder,
]
# CatBoostEncoder and LeaveOneOutEncoder treat sigma=None as 'no randomization';
# the other four require a real number.
NONE_SIGMA_ENCODERS = [CatBoostEncoder, LeaveOneOutEncoder]


@pytest.mark.parametrize('encoder_class', [MEstimateEncoder, QuantileEncoder, SummaryEncoder])
@pytest.mark.parametrize('m', [-2, -0.5, np.nan, np.inf, -np.inf, '1', None, 1j, [1]])
def test_invalid_m_is_rejected_at_fit(encoder_class, m):
    """Reject invalid smoothing strengths before constructing a fitted mapping."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = [1.0, 3.0, 8.0, 10.0, 12.0]
    encoder = encoder_class().set_params(m=m)

    with pytest.raises(ValueError, match='m must be a finite non-negative number'):
        encoder.fit(X, y)


@pytest.mark.parametrize('encoder_class', [MEstimateEncoder, QuantileEncoder, SummaryEncoder])
@pytest.mark.parametrize('m', [0, 0.5, 1, np.int64(2), np.float64(2)])
def test_valid_m_preserves_smoothed_estimates(encoder_class, m):
    """Keep zero smoothing and finite real-valued strengths working."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = pd.Series([1.0, 3.0, 8.0, 10.0, 12.0])
    encoder = encoder_class(m=m)
    if encoder_class is SummaryEncoder:
        encoder.set_params(quantiles=[0.5])

    result = encoder.fit_transform(X, y)
    prior = y.mean() if encoder_class is MEstimateEncoder else y.median()
    expected_a = (4.0 + m * prior) / (2 + m)
    expected_b = (30.0 + m * prior) / (3 + m)
    np.testing.assert_allclose(result.iloc[:, 0], [expected_a] * 2 + [expected_b] * 3)


@pytest.mark.parametrize('encoder_class', SIGMA_ENCODERS)
@pytest.mark.parametrize('sigma', [-0.5, np.nan, np.inf, -np.inf, '1', 1j, [1]])
def test_invalid_sigma_is_rejected_at_fit(encoder_class, sigma):
    """Reject non-numeric, non-finite, or negative sigma at fit time."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = pd.Series([0, 1, 0, 1, 1])
    encoder = encoder_class(sigma=sigma)

    with pytest.raises(ValueError, match='sigma must be a finite non-negative number'):
        encoder.fit(X, y)


@pytest.mark.parametrize('encoder_class', SIGMA_ENCODERS)
@pytest.mark.parametrize('sigma', [0, 0.05, 1, np.int64(2), np.float64(2)])
def test_valid_sigma_fits(encoder_class, sigma):
    """Keep zero and finite non-negative sigma values fitting cleanly."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = pd.Series([0, 1, 0, 1, 1])
    encoder = encoder_class(sigma=sigma)

    result = encoder.fit(X, y).transform(X)
    assert result.shape == X.shape


@pytest.mark.parametrize('encoder_class', NONE_SIGMA_ENCODERS)
def test_sigma_none_means_no_randomization(encoder_class):
    """sigma=None stays a valid 'no randomization' setting where it is documented."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = pd.Series([0, 1, 0, 1, 1])
    encoder = encoder_class(sigma=None)

    result = encoder.fit(X, y).transform(X)
    assert result.shape == X.shape


@pytest.mark.parametrize('regularization', [-1, -0.5, np.nan, np.inf, -np.inf, '1', None, 1j, [1]])
def test_invalid_regularization_is_rejected_at_fit(regularization):
    """Reject invalid WOE regularization at fit time."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = pd.Series([0, 1, 0, 1, 1])
    encoder = WOEEncoder(regularization=regularization)

    with pytest.raises(ValueError, match='regularization must be a finite non-negative number'):
        encoder.fit(X, y)


@pytest.mark.parametrize('regularization', [0, 0.5, 1, np.int64(2), np.float64(2)])
def test_valid_regularization_fits(regularization):
    """Keep zero and finite non-negative WOE regularization fitting cleanly."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = pd.Series([0, 1, 0, 1, 1])
    encoder = WOEEncoder(regularization=regularization)

    result = encoder.fit(X, y).transform(X)
    assert result.shape == X.shape


@pytest.mark.parametrize(
    'smoothing', [-2, -0.5, 0, np.nan, np.inf, -np.inf, '1', None, 1j, [1]]
)
def test_invalid_target_encoder_smoothing_is_rejected_at_fit(smoothing):
    """Reject invalid TargetEncoder smoothing at fit time."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = pd.Series([1.0, 3.0, 8.0, 10.0, 12.0])
    encoder = TargetEncoder(smoothing=smoothing)

    with pytest.raises(
        ValueError, match='smoothing must be a finite number strictly bigger than 0'
    ):
        encoder.fit(X, y)


@pytest.mark.parametrize('smoothing', [0.5, 10, np.int64(2), np.float64(2)])
def test_valid_target_encoder_smoothing_fits(smoothing):
    """Keep finite positive TargetEncoder smoothing fitting cleanly."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = pd.Series([1.0, 3.0, 8.0, 10.0, 12.0])
    encoder = TargetEncoder(smoothing=smoothing)

    result = encoder.fit(X, y).transform(X)
    assert result.shape == X.shape


@pytest.mark.parametrize('smoothing', [-2, 0, np.nan, np.inf, -np.inf, '1', None, 1j, [1]])
def test_invalid_count_target_smoothing_is_rejected_at_fit(smoothing):
    """CountTargetEncoder keeps its strictly-positive smoothing contract."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = pd.Series([0, 1, 1, 1, 0])
    encoder = CountTargetEncoder(smoothing=smoothing)

    with pytest.raises(
        ValueError, match='smoothing must be a finite number strictly bigger than 0'
    ):
        encoder.fit(X, y)


@pytest.mark.parametrize('smoothing', [0.5, 10, np.int64(2), np.float64(2)])
def test_valid_count_target_smoothing_fits(smoothing):
    """Keep finite positive CountTargetEncoder smoothing fitting cleanly."""
    X = pd.DataFrame({'category': ['a', 'a', 'b', 'b', 'b']})
    y = pd.Series([0, 1, 1, 1, 0])
    encoder = CountTargetEncoder(smoothing=smoothing)

    result = encoder.fit(X, y).transform(X)
    assert result.shape == X.shape
