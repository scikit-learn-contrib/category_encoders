"""Tests for the MEstimateEncoder."""
from unittest import TestCase  # or `from unittest import ...` if on Python 3.4+

import category_encoders as encoders
import numpy as np
import pandas as pd
import pytest

x = ['A', 'A', 'B', 'B']
y = [1, 1, 0, 1]
x_t = ['A', 'B', 'C']


class TestMEstimateEncoder(TestCase):
    """Tests for the MEstimateEncoder."""

    def test_reference_m0(self):
        """Test the MEstimateEncoder with m=0, i.e. no shrinking."""
        encoder = encoders.MEstimateEncoder(m=0, handle_unknown='value', handle_missing='value')
        encoder.fit(x, y)
        scored = encoder.transform(x_t)

        expected = [[1], [0.5], [3.0 / 4.0]]  # The prior probability
        self.assertEqual(scored.to_numpy().tolist(), expected)

    def test_reference_m1(self):
        """Test the MEstimateEncoder with m=1."""
        encoder = encoders.MEstimateEncoder(m=1, handle_unknown='value', handle_missing='value')
        encoder.fit(x, y)
        scored = encoder.transform(x_t)

        expected = [
            [(2 + 3.0 / 4.0) / (2 + 1)],
            [(1 + 3.0 / 4.0) / (2 + 1)],
            [3.0 / 4.0],
        ]
        self.assertEqual(scored.to_numpy().tolist(), expected)


@pytest.mark.parametrize(
    ('dtype', 'target'),
    [('int64', 2**62), ('Int64', -(2**62)), ('uint64', 2**63), ('UInt64', 2**63)],
)
def test_m_estimate_constant_target_survives_aggregation(dtype, target):
    """A constant target must also be the fitted encoding of every level."""
    X = pd.DataFrame({'col': ['a', 'a', 'b', 'a']})
    y = pd.Series([target] * len(X), dtype=dtype)

    result = encoders.MEstimateEncoder(cols=['col']).fit(X, y).transform(X)

    np.testing.assert_allclose(result['col'], float(target), rtol=1e-12)


def test_m_estimate_large_integer_target_sums():
    """Sums of large int64 targets must not wrap before smoothing."""
    X = pd.DataFrame({'col': ['a', 'a', 'b', 'b']})
    y = pd.Series([2**62, 2**62, 0, 0], dtype='int64')

    result = encoders.MEstimateEncoder(cols=['col'], m=1.0).fit_transform(X, y)

    prior = 2**61
    a = (2**63 + prior) / 3
    b = prior / 3
    np.testing.assert_allclose(result['col'], [a, a, b, b], rtol=1e-12)


@pytest.mark.parametrize('magnitude', [2**54, 2**62])
def test_m_estimate_sums_large_integer_targets_before_rounding(magnitude):
    """Casting each target to float would discard the difference of one."""
    X = pd.DataFrame({'col': ['a', 'a', 'b', 'b']})
    y = pd.Series([magnitude + 1, -magnitude, 0, 0], dtype='int64')

    result = encoders.MEstimateEncoder(cols=['col'], m=1.0).fit_transform(X, y)

    # The prior is 1/4 and the two level sums are 1 and 0.
    np.testing.assert_allclose(result['col'], [5 / 12, 5 / 12, 1 / 12, 1 / 12])
