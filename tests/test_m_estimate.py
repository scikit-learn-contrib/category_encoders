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


def test_half_precision_binary_target():
    """A binary prior can be finite even when the number of positives overflows float16."""
    X = pd.DataFrame({'group': np.tile(['a', 'a', 'b', 'b'], 24000)})
    target = np.tile(np.array([1, 0, 1, 1], dtype=np.float16), 24000)
    encoder = encoders.MEstimateEncoder().fit(X, target)

    scored = encoder.transform(pd.DataFrame({'group': ['a', 'b', 'unseen']}))

    expected = [(24000 + 0.75) / 48001, (48000 + 0.75) / 48001, 0.75]
    np.testing.assert_allclose(scored['group'], expected)


@pytest.mark.parametrize('dtype', ['int64', 'Int64'])
def test_large_opposite_group_sums(dtype):
    """The global sum fits in int64, but one group sum does not."""
    magnitude = 2**62
    target = pd.Series([magnitude, magnitude, -magnitude, -magnitude], dtype=dtype)
    scored = encoders.MEstimateEncoder().fit(x, target).transform(x_t)

    np.testing.assert_allclose(scored.iloc[:, 0], [2 * magnitude / 3, -2 * magnitude / 3, 0])


@pytest.mark.parametrize('magnitude', [2**54, 2**62])
def test_sum_integer_targets_before_rounding(magnitude):
    """Converting the individual targets to float would lose the difference of one."""
    target = [magnitude + 1, -magnitude, 0, 0]
    scored = encoders.MEstimateEncoder().fit(x, target).transform(x_t)

    np.testing.assert_allclose(scored.iloc[:, 0], [5 / 12, 1 / 12, 1 / 4])


@pytest.mark.parametrize('dtype', ['uint64', 'UInt64', 'float32'])
def test_constant_target_survives_aggregation(dtype):
    """Both fitted categories and unseen ones should receive the constant target."""
    value = 2**126 if dtype == 'float32' else 2**63
    target = pd.Series([value] * len(x), dtype=dtype)
    scored = encoders.MEstimateEncoder().fit(x, target).transform(x_t)

    np.testing.assert_allclose(scored.iloc[:, 0], float(value))
