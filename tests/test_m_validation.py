"""Fit-time validation of numeric and integer hyperparameters.

Numeric: m, sigma, regularization, smoothing. Integer: base, n_components.
"""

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
from category_encoders.utils import validate_positive_int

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


@pytest.mark.parametrize('value', [True, False, 2.5, None, 0, -1, '2', np.float64(2)])
def test_validate_positive_int_rejects_non_positive_integers(value):
    """The bool type is rejected even though it subclasses int; nothing below 1 passes."""
    with pytest.raises(ValueError, match='n must be a positive integer'):
        validate_positive_int(value, 'n')


@pytest.mark.parametrize('value', [1, 7, np.int64(3)])
def test_validate_positive_int_accepts_positive_integers(value):
    """Genuine ints and numpy integers of at least 1 pass silently."""
    validate_positive_int(value, 'n')


def test_validate_positive_int_appends_message_suffix():
    """The suffix composes onto the generic message, preserving call-site wording."""
    with pytest.raises(ValueError) as excinfo:
        validate_positive_int(0, 'n', message_suffix='extra context')

    assert str(excinfo.value) == 'n must be a positive integer (got 0); extra context'


def test_validate_positive_int_preserves_basen_message_verbatim():
    """Compose the exact #643 'base' message the basen call site must keep."""
    with pytest.raises(ValueError) as excinfo:
        validate_positive_int(
            True,
            "'base'",
            message_suffix='base=1 is one-hot encoding and base=2 is binary encoding.',
        )

    assert str(excinfo.value) == (
        "'base' must be a positive integer (got True); "
        'base=1 is one-hot encoding and base=2 is binary encoding.'
    )

