"""Tests for counting binary targets in log-odds encoders."""

import numpy as np
import pandas as pd
import pytest
from category_encoders import JamesSteinEncoder, WOEEncoder
from sklearn.base import clone


@pytest.mark.parametrize('encoder', [WOEEncoder(), JamesSteinEncoder(model='binary')])
@pytest.mark.parametrize('repeats', [683, 22_000])
def test_half_precision_binary_counts(encoder, repeats):
    """The 2,049 or 66,000 positives would round down or overflow in float16."""
    X = pd.DataFrame({'group': np.tile(['a', 'a', 'b', 'b'], repeats)})
    y = np.tile([0, 1, 1, 1], repeats)
    query = pd.DataFrame({'group': ['a', 'b']})

    expected = clone(encoder).fit(X, y).transform(query)
    actual = clone(encoder).fit(X, y.astype(np.float16)).transform(query)

    np.testing.assert_allclose(actual, expected)
