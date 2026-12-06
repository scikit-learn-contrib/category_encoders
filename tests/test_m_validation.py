"""Validation of smoothing strengths for m-estimate encoders."""

import numpy as np
import pandas as pd
import pytest
from category_encoders import MEstimateEncoder, QuantileEncoder, SummaryEncoder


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
