"""Binary-target encoders accept pyarrow-backed targets."""

import category_encoders as encoders
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('pyarrow')

ENCODERS = [
    lambda: encoders.WOEEncoder(),
    lambda: encoders.JamesSteinEncoder(model='binary'),
]


@pytest.mark.parametrize('make_encoder', ENCODERS)
@pytest.mark.parametrize(
    'dtype', ['int8[pyarrow]', 'int64[pyarrow]', 'double[pyarrow]', 'bool[pyarrow]']
)
def test_pyarrow_target_matches_numpy_target(make_encoder, dtype):
    """A pyarrow-backed 0/1 target encodes like the int64 one."""
    X = pd.DataFrame({'cat': ['a', 'a', 'b', 'b', 'c', 'c']})
    y = pd.Series([1, 0, 1, 1, 0, 0])

    expected = make_encoder().fit_transform(X, y)
    result = make_encoder().fit_transform(X, y.astype(dtype))

    np.testing.assert_allclose(result.to_numpy(float), expected.to_numpy(float))


@pytest.mark.parametrize('make_encoder', ENCODERS)
def test_pyarrow_target_keeps_the_zero_one_check(make_encoder):
    """A pyarrow-backed target with other labels is still rejected."""
    X = pd.DataFrame({'cat': ['a', 'a', 'b', 'b']})
    y = pd.Series([0, 2, 0, 2], dtype='int64[pyarrow]')

    with pytest.raises(ValueError, match=r'values \{0, 1\}'):
        make_encoder().fit(X, y)
