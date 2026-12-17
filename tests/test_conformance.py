"""Parametrized conformance suite over every encoder in ``category_encoders.__all__``.

Each test runs once per encoder class so a contract regression in any single
encoder names that encoder. The axes follow the OD-3 spec (input kind, index
handling, handle_unknown x handle_missing, return_df, sklearn estimator
contract, degenerate targets, refit cleanliness) with the hazards the spec
locks in:

- HashingEncoder has no handle_unknown/handle_missing parameters (it supports
  new values by design), so it is exempt from the handle-strategy axes.
- CountTargetEncoder accepts classification targets only: its targets here are
  integer-coded and it is expected to reject continuous y with
  NotImplementedError.
- WOEEncoder requires a {0, 1} target, so the degenerate-target tests expect
  its ValueError there instead of finite output.
- GLMMEncoder needs the optional statsmodels extra and its fit saves/restores
  the global numpy RNG; the suite runs it sequentially (pytest is not
  parallelized here) and skips collection when the extra is missing.
- SummaryEncoder is not a BaseEncoder subclass; it participates in every axis
  it supports and the suite makes no base-class assumptions about it.
"""

import category_encoders
import numpy as np
import pandas as pd
import pytest

from tests.conftest import (
    build_dataset,
    build_dataset_with_categorical_dtype,
    build_transform_frame,
    build_transform_frame_with_categorical_dtype,
    encoder_class,
    is_supervised,
    make_target,
)

ALL_ENCODERS = []
for _name in category_encoders.__all__:
    try:
        encoder_class(_name)
    except ImportError:
        # GLMMEncoder without the optional statsmodels extra: the remaining
        # encoders still conform; CI installs the extra and covers GLMM.
        continue
    ALL_ENCODERS.append(_name)

# Encoders whose fit needs a target, derived from the sklearn tags rather than
# a hand-maintained list.
SUPERVISED = tuple(name for name in ALL_ENCODERS if is_supervised(name))

# HashingEncoder supports new values by design and has no handle_* parameters.
HASHING = 'HashingEncoder'
HANDLE_STRATEGY_ENCODERS = tuple(name for name in ALL_ENCODERS if name != HASHING)

# GLMMEncoder requires the optional statsmodels extra.
GLMM = 'GLMMEncoder'

HANDLE_STRATEGIES = [
    ('value', 'value'),
    ('value', 'return_nan'),
    ('value', 'error'),
    ('error', 'value'),
    ('return_nan', 'value'),
]

BINARY_Y = [0, 1, 0, 1, 1, 0]


def _fit_args(name, X, y=None, index=None):
    """Positional fit arguments honoring each encoder's target contract.

    The target inherits the fit frame's index: convert_inputs rejects a
    pandas X and y whose indexes disagree.
    """
    if name in SUPERVISED:
        return (X, make_target(name, y if y is not None else BINARY_Y, index=index))
    return (X,)


def _as_frame(out):
    """The DataFrame view of a transform result (return_df=False returns arrays)."""
    if isinstance(out, pd.DataFrame):
        return out
    return pd.DataFrame(out)


def _assert_finite(out):
    arr = _as_frame(out).to_numpy(dtype=float)
    assert np.isfinite(arr).all()


@pytest.mark.parametrize(
    'encoder_name',
    [name for name in SUPERVISED if 'randomized' in encoder_class(name)().get_params()],
)
def test_seeded_noise_advances_between_columns(encoder_name):
    """An integer seed should reproduce a single random stream across columns."""
    values = list('aaaabbbbccccdddd')
    X = pd.DataFrame({'first': values, 'second': values})
    y = [0, 0, 1, 0, 1, 0, 1, 1] * 2
    encoder = encoder_class(encoder_name)(randomized=True, random_state=7).fit(X, y)
    plain = encoder.transform(X)
    rng = np.random.RandomState(7)
    expected = plain * rng.normal(1.0, encoder.sigma, size=(2, len(X))).T
    training = encoder.transform(X, y)
    pd.testing.assert_frame_equal(training, expected)
    pd.testing.assert_frame_equal(encoder.transform(X, y), training)


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_fit_returns_self(encoder_name):
    """Fit returns the encoder itself, per the sklearn transformer contract."""
    encoder = encoder_class(encoder_name)()
    result = encoder.fit(*_fit_args(encoder_name, build_dataset()))
    assert result is encoder


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_set_params_round_trip(encoder_name):
    """get_params feeds back through set_params without changing any value."""
    encoder = encoder_class(encoder_name)()
    params = encoder.get_params()
    encoder.set_params(**params)
    assert encoder.get_params() == params


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_input_not_mutated(encoder_name):
    """Fit and transform leave the caller's frame untouched."""
    X = build_dataset()
    original = X.copy(deep=True)
    encoder = encoder_class(encoder_name)()
    encoder.fit(*_fit_args(encoder_name, X))
    encoder.transform(X)
    pd.testing.assert_frame_equal(X, original)


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
@pytest.mark.parametrize(
    'index',
    [None, list(range(100, 100 + 6)), [0, 1, 0, 1, 0, 1]],
    ids=['default', 'non-default', 'duplicate'],
)
def test_index_handling(encoder_name, index):
    """Fit and transform work on default, shifted, and duplicated indexes."""
    X = build_dataset(index=index)
    encoder = encoder_class(encoder_name)()
    encoder.fit(*_fit_args(encoder_name, X, index=index))
    X_test = build_transform_frame(index=[7, 8, 9])
    out = encoder.transform(X_test)
    if hasattr(out, 'index'):
        assert out.index.tolist() == [7, 8, 9]


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_ndarray_input(encoder_name):
    """Encoders accept a plain ndarray and return the type return_df promises."""
    X = build_dataset().to_numpy()
    encoder = encoder_class(encoder_name)()
    y = BINARY_Y if encoder_name in SUPERVISED else None
    encoder.fit(X, y)
    out = encoder.transform(X)
    expected_type = pd.DataFrame if encoder.return_df else np.ndarray
    assert isinstance(out, expected_type)


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_categorical_dtype_input(encoder_name):
    """A Categorical-dtype column encodes like its object-dtype twin."""
    X = build_dataset_with_categorical_dtype()
    encoder = encoder_class(encoder_name)()
    encoder.fit(*_fit_args(encoder_name, X))
    out = encoder.transform(build_transform_frame_with_categorical_dtype(index=[7, 8, 9]))
    _assert_finite(out)


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
@pytest.mark.parametrize('return_df', [True, False], ids=['df', 'array'])
def test_return_df_contract(encoder_name, return_df):
    """return_df selects between DataFrame and ndarray transform output."""
    encoder = encoder_class(encoder_name)(return_df=return_df)
    out = encoder.fit(*_fit_args(encoder_name, build_dataset())).transform(build_dataset())
    expected_type = pd.DataFrame if return_df else np.ndarray
    assert isinstance(out, expected_type)


@pytest.mark.parametrize('encoder_name', HANDLE_STRATEGY_ENCODERS)
@pytest.mark.parametrize('handle_unknown,handle_missing', HANDLE_STRATEGIES)
def test_handle_strategies_with_unseen_values(encoder_name, handle_unknown, handle_missing):
    """Every strategy pair transforms unseen values or raises the contract error."""
    encoder = encoder_class(encoder_name)(
        handle_unknown=handle_unknown, handle_missing=handle_missing
    )
    X = build_dataset()
    supervised = encoder_name in SUPERVISED
    encoder.fit(X, make_target(encoder_name, BINARY_Y) if supervised else None)
    X_test = build_transform_frame(index=[7, 8, 9])
    X_test['cat'] = ['a', 'zzz', 'a']  # 'zzz' is unseen at fit time
    if handle_unknown == 'error':
        with pytest.raises(ValueError):
            encoder.transform(X_test)
        return
    out = encoder.transform(X_test)
    if handle_unknown != 'return_nan':
        # return_nan encodes unseen values as NaN by contract; the imputing
        # strategies must not leak NaN into the encoded columns.
        _assert_finite(out)


@pytest.mark.parametrize('encoder_name', HANDLE_STRATEGY_ENCODERS)
def test_handle_missing_error_rejects_nan(encoder_name):
    """handle_missing='error' raises ValueError on missing values at transform."""
    encoder = encoder_class(encoder_name)(handle_missing='error')
    X = build_dataset()
    supervised = encoder_name in SUPERVISED
    encoder.fit(X, make_target(encoder_name, BINARY_Y) if supervised else None)
    X_test = pd.DataFrame({'cat': ['a', None, 'a'], 'num': [1.0, np.nan, 3.0]})
    with pytest.raises(ValueError):
        encoder.transform(X_test)


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_degenerate_target_constant(encoder_name, request):
    """A constant target transforms to finite output (or the contract error)."""
    if encoder_name == 'WOEEncoder':
        with pytest.raises(ValueError, match='binary'):
            encoder_class(encoder_name)().fit(
                *_fit_args(encoder_name, build_dataset(), [1, 1, 1, 1, 1, 1])
            )
        return
    if encoder_name == 'CountTargetEncoder':
        # A continuous target is outside CountTargetEncoder's classification
        # contract; make_target would coerce it to int, so pass floats raw.
        with pytest.raises(NotImplementedError, match='classification'):
            encoder_class(encoder_name)().fit(build_dataset(), pd.Series([1.0] * 6))
        return
    encoder = encoder_class(encoder_name)()
    encoder.fit(*_fit_args(encoder_name, build_dataset(), [1] * 6))
    _assert_finite(encoder.transform(build_dataset()))


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_degenerate_target_single_class(encoder_name, request):
    """A single-class target transforms to finite output (or the contract error)."""
    if encoder_name == 'WOEEncoder':
        with pytest.raises(ValueError, match='binary'):
            encoder_class(encoder_name)().fit(*_fit_args(encoder_name, build_dataset(), [0] * 6))
        return
    if encoder_name == 'CountTargetEncoder':
        # A single class is a valid classification target for CountTargetEncoder.
        encoder = encoder_class(encoder_name)()
        encoder.fit(*_fit_args(encoder_name, build_dataset(), [0] * 6))
        _assert_finite(encoder.transform(build_dataset()))
        return
    encoder = encoder_class(encoder_name)()
    encoder.fit(*_fit_args(encoder_name, build_dataset(), [0] * 6))
    _assert_finite(encoder.transform(build_dataset()))


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_degenerate_target_huge_counts(encoder_name):
    """Huge target magnitudes still produce finite output (or the contract error)."""
    if encoder_name == 'WOEEncoder':
        with pytest.raises(ValueError, match='binary'):
            encoder_class(encoder_name)().fit(
                *_fit_args(encoder_name, build_dataset(), [1e12, -1e12, 1e12, -1e12, 1e12, -1e12])
            )
        return
    if encoder_name == 'CountTargetEncoder':
        # Huge integer counts are valid classification targets for CountTargetEncoder.
        encoder = encoder_class(encoder_name)()
        encoder.fit(
            *_fit_args(
                encoder_name,
                build_dataset(),
                [10**12, -10**12, 10**12, -10**12, 10**12, -10**12],
            )
        )
        _assert_finite(encoder.transform(build_dataset()))
        return
    encoder = encoder_class(encoder_name)()
    encoder.fit(*_fit_args(encoder_name, build_dataset(), [1e12, -1e12, 1e12, -1e12, 1e12, -1e12]))
    _assert_finite(encoder.transform(build_dataset()))


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_refit_cleanliness(encoder_name):
    """A second fit reproduces a fresh encoder's output exactly."""
    X_first = build_dataset()
    y_first = BINARY_Y
    X_second = pd.DataFrame({
        'cat': ['x', 'y', 'x', 'y', 'z', 'x'],
        'num': [9.0, 8.0, 7.0, 6.0, 5.0, 4.0],
    })
    y_second = [1, 0, 1, 0, 0, 1]

    refit = encoder_class(encoder_name)()
    refit.fit(*_fit_args(encoder_name, X_first, y_first))
    refit.fit(*_fit_args(encoder_name, X_second, y_second))

    fresh = encoder_class(encoder_name)()
    fresh.fit(*_fit_args(encoder_name, X_second, y_second))

    pd.testing.assert_frame_equal(
        _as_frame(refit.transform(X_second)),
        _as_frame(fresh.transform(X_second)),
    )
