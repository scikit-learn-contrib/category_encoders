"""Round-trip inverse_transform contract for the encoders with a decode loop.

Parametrized over the four encoders whose ``inverse_transform`` shares the
``BaseEncoder`` prologue (fittedness check -> ``convert_input`` -> column list):
input kind (DataFrame / ndarray), fit index (default / non-default / duplicate),
and ``return_df`` on/off.

SummaryEncoder is excluded by design: it is not a ``BaseEncoder`` subclass and
has no ``inverse_transform`` of its own; its delegation behavior is covered by
the quantile-encoder tests.
"""

import category_encoders as encoders
import numpy as np
import pandas as pd
import pytest

ENCODERS = [
    (encoders.BaseNEncoder, {'base': 2}),
    (encoders.OneHotEncoder, {}),
    (encoders.OrdinalEncoder, {}),
    (encoders.RankHotEncoder, {}),
]

INDEX_CASES = {
    'default-index': None,
    'non-default-index': [10, 11, 12, 13],
    'duplicate-index': [7, 7, 8, 8],
}


@pytest.mark.parametrize('as_frame', [True, False], ids=['df-in', 'ndarray-in'])
@pytest.mark.parametrize('return_df', [True, False])
@pytest.mark.parametrize('index_label,index', list(INDEX_CASES.items()))
@pytest.mark.parametrize(
    'encoder_cls,kwargs',
    ENCODERS,
    ids=[cls.__name__ for cls, _ in ENCODERS],
)
def test_inverse_transform_round_trip(encoder_cls, kwargs, index_label, index, return_df, as_frame):
    """Encoded data round-trips to the original values for every matrix cell."""
    data = pd.DataFrame({'cat': ['a', 'b', 'c', 'a'], 'num': [1, 2, 3, 4]})
    df = data if index is None else data.set_index(pd.Index(index, name=None))

    encoder = encoder_cls(cols=['cat'], return_df=return_df, **kwargs)
    encoded = encoder.fit_transform(df)

    if as_frame:
        if isinstance(encoded, pd.DataFrame):
            X_in = encoded
        else:
            X_in = pd.DataFrame(encoded, columns=encoder.feature_names_out_)
    else:
        X_in = encoded.to_numpy() if isinstance(encoded, pd.DataFrame) else np.asarray(encoded)

    restored = encoder.inverse_transform(X_in)

    if return_df:
        # a DataFrame input keeps its own index; arraylike input is positionally
        # united on a RangeIndex, mirroring transform's arraylike semantics
        expected_index = X_in.index if isinstance(X_in, pd.DataFrame) else pd.RangeIndex(len(df))
        expected = df.copy()
        expected.index = expected_index
        assert isinstance(restored, pd.DataFrame)
        pd.testing.assert_frame_equal(restored, expected)
    else:
        assert isinstance(restored, np.ndarray)
        np.testing.assert_array_equal(restored, df.to_numpy())
