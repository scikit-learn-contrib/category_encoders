"""Width validation shared by every inverse_transform implementation."""

import pandas as pd
import pytest

import category_encoders as encoders

CASES = [
    ('OneHotEncoder', {}),
    ('OrdinalEncoder', {}),
    ('BaseNEncoder', {'base': 2}),
    ('RankHotEncoder', {}),
]


def _fitted(encoder_name, kwargs):
    X = pd.DataFrame({'a': ['x', 'y', 'z', 'x'], 'b': ['p', 'q', 'p', 'r']})
    enc = getattr(encoders, encoder_name)(**kwargs).fit(X)
    return X, enc, enc.transform(X)


@pytest.mark.parametrize('encoder_name,kwargs', CASES)
def test_arraylike_roundtrip_matches_frame(encoder_name, kwargs):
    """ndarray and list input decode to the same frame as DataFrame input."""
    X, enc, encoded = _fitted(encoder_name, kwargs)
    from_frame = enc.inverse_transform(encoded)
    for arraylike in (encoded.to_numpy(), encoded.to_numpy().tolist()):
        decoded = enc.inverse_transform(arraylike)
        pd.testing.assert_frame_equal(decoded, from_frame)
    pd.testing.assert_frame_equal(from_frame[['a', 'b']], X)


@pytest.mark.parametrize('encoder_name,kwargs', CASES)
def test_wrong_width_names_actual_and_expected(encoder_name, kwargs):
    """A narrow frame, ndarray or list reports the actual and expected width."""
    _, enc, encoded = _fitted(encoder_name, kwargs)
    expected = len(enc.feature_names_out_)
    narrow = encoded.iloc[:, :-1]
    message = rf'^Unexpected input dimension {expected - 1}, expected {expected}$'
    for bad in (narrow, narrow.to_numpy(), narrow.to_numpy().tolist()):
        with pytest.raises(ValueError, match=message):
            enc.inverse_transform(bad)
