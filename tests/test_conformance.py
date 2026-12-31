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

The OD-4 axes add numeric and missing-representation regression guards, each
verified to pass on the base commit they pin (upstream f19a1d9):

- CountEncoder is exempt from the huge-label and missing-marker axes: on
  f19a1d9 it collapses 2**53+1 onto 2**53 at transform (float64 coercion of
  integer labels) and leaves pd.NaT outside its missing-marker handling. Both
  divergences are recorded for follow-up product work; this suite pins the
  base-class and HashingEncoder contracts.
- CountTargetEncoder accepts classification targets only, so the
  sub-float64 target axis expects its NotImplementedError.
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

# CountEncoder's transform coerces integer labels to float64, collapsing
# 2**53+1 onto 2**53, and does not normalize pd.NaT with the other missing
# markers (both on f19a1d9). It is exempt from the huge-label and
# missing-marker axes until those divergences are fixed in product code.
HUGE_LABEL = 2 ** 53
PRECISION_SENSITIVE_ENCODERS = tuple(
    name for name in HANDLE_STRATEGY_ENCODERS if name != 'CountEncoder'
)


def _accepts_indicator(name):
    """Whether fit accepts handle_unknown='indicator' (a per-encoder contract)."""
    cls = encoder_class(name)
    if 'handle_unknown' not in cls().get_params():
        return False
    try:
        cls(handle_unknown='indicator').fit(pd.DataFrame({'cat': ['x'] * 6}))
    except (ImportError, TypeError, ValueError):
        # ImportError: GLMMEncoder without the optional statsmodels extra.
        # TypeError: a supervised encoder needs y for the probe fit.
        # ValueError: the encoder does not support the 'indicator' strategy.
        return False
    return True


# Encoders implementing handle_unknown='indicator': the contrast and
# one-hot-style families (probe-fitted at import so the list follows the
# encoders rather than a hand-maintained membership list).
INDICATOR_ENCODERS = tuple(name for name in ALL_ENCODERS if _accepts_indicator(name))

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


def _single_row(encoder, value):
    """Transform a one-row object-dtype frame and return its first output row."""
    return _as_frame(
        encoder.transform(pd.DataFrame({'cat': pd.Series([value], dtype=object)}))
    ).iloc[0]


@pytest.mark.parametrize('encoder_name', PRECISION_SENSITIVE_ENCODERS)
def test_huge_integer_labels_stay_distinct(encoder_name):
    """Labels beyond float64 precision stay distinct from each other and missing.

    Integer category labels 2**53 and 2**53+1 are neighbors in float64 but
    distinct integers; a transform that coerces labels to float64 collapses
    them (#633, #642, #616). The fit frame carries the labels as object dtype
    so pandas itself cannot narrow them before the encoder sees them, and the
    target keeps every group's encoding away from the global prior, which is
    what the missing sentinel encodes to.
    """
    X = pd.DataFrame({
        'cat': pd.Series(
            [HUGE_LABEL, HUGE_LABEL + 1, HUGE_LABEL + 1, HUGE_LABEL + 1, HUGE_LABEL, None],
            dtype=object,
        ),
    })
    encoder = encoder_class(encoder_name)()
    encoder.fit(*_fit_args(encoder_name, X, [0, 1, 1, 0, 0, 1]))
    X_test = pd.DataFrame({'cat': pd.Series([HUGE_LABEL, HUGE_LABEL + 1, None], dtype=object)})
    rows = _as_frame(encoder.transform(X_test))
    assert not rows.iloc[0].equals(rows.iloc[1])
    assert not rows.iloc[0].equals(rows.iloc[2])
    assert not rows.iloc[1].equals(rows.iloc[2])


@pytest.mark.parametrize('encoder_name', SUPERVISED)
@pytest.mark.parametrize('as_list', [False, True], ids=['series', 'single_column_list'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32], ids=['float16', 'float32'])
def test_sub_float64_targets_are_not_narrowed(encoder_name, dtype, as_list):
    """float16/float32 targets fit without narrowing and transform finitely.

    Widening a sub-float64 target is the encoders' own job (#648, #652):
    CountTargetEncoder rejects the continuous target by contract, and
    WOEEncoder accepts the {0.0, 1.0} labels it requires as floats. The
    single-column list form exercises convert_input_vector's list branch,
    which must not pin the first element's dtype either.
    """
    values = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    if as_list:
        y = [[dtype(v)] for v in values]
    else:
        y = pd.Series(values, dtype=dtype)
    if encoder_name == 'CountTargetEncoder':
        with pytest.raises(NotImplementedError, match='classification'):
            encoder_class(encoder_name)().fit(build_dataset(), y)
        return
    encoder = encoder_class(encoder_name)()
    encoder.fit(build_dataset(), y)
    _assert_finite(encoder.transform(build_dataset()))


@pytest.mark.parametrize('encoder_name', SUPERVISED)
def test_huge_int64_targets_sum_exactly(encoder_name):
    """Grouped sums of int64 targets that overflow int64 stay exact.

    Unless an encoder widens the target before summing (prepare_target_for_sum,
    #648), a grouped sum of huge int64 targets wraps int64, and a float cast
    rounds the values themselves above 2**53. LeaveOneOutEncoder used to cast
    the target to float eagerly, silently rounding; the exact-sum assertion
    pins its fitted mapping.
    """
    y = pd.Series([2**62, 2**62 + 1] * 3, dtype='int64')
    if encoder_name == 'WOEEncoder':
        with pytest.raises(ValueError, match='binary'):
            encoder_class(encoder_name)().fit(build_dataset(), y)
        return
    encoder = encoder_class(encoder_name)()
    encoder.fit(build_dataset(), y)
    _assert_finite(encoder.transform(build_dataset()))
    if encoder_name == 'LeaveOneOutEncoder':
        sums = dict(encoder.mapping['cat']['sum'].items())
        # cat groups a/b/c against the alternating target: the sums are
        # exact Python integers, not the rounded float 1.3835058055282164e+19
        # every group collapsed to under the eager cast.
        assert sums['a'] == 3 * 2**62 + 1
        assert sums['b'] == 2 * (2**62 + 1)
        assert sums['c'] == 2**62


@pytest.mark.parametrize('encoder_name', SUPERVISED)
def test_int_first_mixed_target_list(encoder_name):
    """A single-column list target starting with an int infers float.

    convert_input_vector used to pin the first element's type, so a target
    like [[1, 2.5, 3.7]] raised pandas' raw coercion error (#652's sibling);
    the branch now infers like the flat-list form.
    """
    y_list = [[1, 2.5, 3.7, 1, 2.5, 3.7]]
    if encoder_name == 'WOEEncoder':
        with pytest.raises(ValueError, match='binary'):
            encoder_class(encoder_name)().fit(build_dataset(), y_list)
        return
    if encoder_name == 'CountTargetEncoder':
        with pytest.raises(NotImplementedError, match='classification'):
            encoder_class(encoder_name)().fit(build_dataset(), y_list)
        return
    encoder = encoder_class(encoder_name)()
    encoder.fit(build_dataset(), y_list)
    _assert_finite(encoder.transform(build_dataset()))


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_list_of_lists_input(encoder_name):
    """A list of row lists fits and transforms like the equivalent frame."""
    X = [['a', 1.0], ['b', 2.0], ['a', 3.0], ['b', 4.0], ['c', 5.0], ['a', 6.0]]
    encoder = encoder_class(encoder_name)()
    out = encoder.fit(*_fit_args(encoder_name, X)).transform(X)
    assert isinstance(out, pd.DataFrame)
    _assert_finite(out)


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_reordered_columns_at_transform(encoder_name):
    """Transform restores the fitted column order whatever order arrives.

    The feature names fitted at fit time (#644) drive the encoding, so a
    transform frame whose columns arrive in a different order produces the
    same output as the fitted-order twin (#649).
    """
    X = build_dataset()
    encoder = encoder_class(encoder_name)()
    encoder.fit(*_fit_args(encoder_name, X))
    assert list(encoder.feature_names_in_) == ['cat', 'num']
    reference = _as_frame(encoder.transform(build_transform_frame()))
    reordered = build_transform_frame()[['num', 'cat']]
    pd.testing.assert_frame_equal(_as_frame(encoder.transform(reordered)), reference)


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_extra_column_at_transform_is_pass_through(encoder_name):
    """Columns unseen at fit ride along unchanged after the fitted output.

    The fitted feature set (#644) defines the encoded prefix of the output in
    fitted order; extra transform-time columns are passed through appended
    (#649). SummaryEncoder instead emits exactly its fitted summary columns,
    so the appended-columns assertion is scoped to the base encoders.
    """
    X = build_dataset()
    encoder = encoder_class(encoder_name)()
    encoder.fit(*_fit_args(encoder_name, X))
    reference = _as_frame(encoder.transform(build_transform_frame()))
    X_extra = build_transform_frame().assign(extra=['p', 'q', 'r'])
    out = _as_frame(encoder.transform(X_extra))
    pd.testing.assert_frame_equal(out.iloc[:, :reference.shape[1]], reference)
    if encoder_name != 'SummaryEncoder':
        assert list(out.columns)[reference.shape[1]:] == ['extra']
        assert out['extra'].tolist() == ['p', 'q', 'r']


@pytest.mark.parametrize('encoder_name', INDICATOR_ENCODERS)
def test_single_level_column_keeps_indicator(encoder_name):
    """One fitted category under handle_unknown='indicator' keeps the indicator.

    A single-level column is the degenerate case where the unknown indicator
    was historically dropped (#645), making the fitted value and an unseen
    value indistinguishable; the two must still encode differently.
    """
    X = pd.DataFrame({'cat': ['x'] * 6})
    encoder = encoder_class(encoder_name)(handle_unknown='indicator')
    encoder.fit(*_fit_args(encoder_name, X))
    out = _as_frame(encoder.transform(pd.DataFrame({'cat': ['x', 'unseen']})))
    assert out.shape[1] > 0
    assert not out.iloc[0].equals(out.iloc[1])


MISSING_MARKERS = [
    ('none', None),
    ('np_nan', np.nan),
    ('pd_na', pd.NA),
    ('pd_nat', pd.NaT),
]


@pytest.mark.parametrize('encoder_name', PRECISION_SENSITIVE_ENCODERS)
def test_missing_marker_representations_converge(encoder_name):
    """None, np.nan, pd.NA and pd.NaT encode identically; literal 'nan' does not.

    Base-class encoders canonicalize every pandas missing representation to
    the fitted NaN key (normalize_missing, #609), while the string 'nan' stays
    an ordinary category. The fit frame gives the missing group an encoding
    away from the global prior so the marker rows cannot coincide with any
    category's encoding by accident.
    """
    X = pd.DataFrame(
        {'cat': pd.Series(['a', None, 'nan', 'nan', 'nan', 'b', 'b', 'a'], dtype=object)}
    )
    encoder = encoder_class(encoder_name)()
    encoder.fit(*_fit_args(encoder_name, X, [1, 1, 0, 0, 1, 1, 1, 0]))
    rows = {
        label: _single_row(encoder, value)
        for label, value in [*MISSING_MARKERS, ('nan_str', 'nan'), ('a', 'a')]
    }
    for label, _ in MISSING_MARKERS[1:]:
        assert rows[label].equals(rows['none'])
    assert not rows['nan_str'].equals(rows['none'])
    assert not rows['a'].equals(rows['none'])


@pytest.mark.parametrize('encoder_name', ALL_ENCODERS)
def test_missing_datetimes_encode_the_same_without_other_rows(encoder_name):
    """A missing datetime gets the same encoding when no valid datetime is in the batch."""
    dates = pd.to_datetime(['2024-01-01', '2024-01-02', None, '2024-01-01', '2024-01-02', None])
    X = pd.DataFrame({'date': dates})
    y = pd.Series([0, 1, 1, 0, 1, 0])
    encoder = encoder_class(encoder_name)(cols=['date']).fit(X, y)
    expected = encoder.transform(X).iloc[[2, 5]]
    result = encoder.transform(X.iloc[[2, 5]])
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


@pytest.mark.parametrize('encoder_name', ['LeaveOneOutEncoder', 'CatBoostEncoder'])
@pytest.mark.parametrize('kind', ['datetime', 'datetime_tz', 'period', 'timedelta'])
def test_missing_time_category_keeps_target_statistics(encoder_name, kind):
    """Scoring only missing time categories must still find the fitted statistics."""
    dates = pd.Series(pd.to_datetime(['2024-01-01', None, None, '2024-01-01']))
    values = {
        'datetime': dates,
        'datetime_tz': dates.dt.tz_localize('UTC'),
        'period': dates.dt.to_period('D'),
        'timedelta': dates - dates.iloc[0],
    }
    X = pd.DataFrame({'date': values[kind].astype('category')})
    y = pd.Series([0, 1, 1, 0])
    encoder = encoder_class(encoder_name)(cols=['date'], handle_unknown='error').fit(X, y)

    missing = X.iloc[[1]]
    expected = 1.0 if encoder_name == 'LeaveOneOutEncoder' else 2.5 / 3
    assert encoder.transform(missing).iloc[0, 0] == pytest.approx(expected)
    if encoder_name == 'LeaveOneOutEncoder':
        assert encoder.transform(missing, y.iloc[[1]]).iloc[0, 0] == 1.0


def test_hashing_missing_markers_map_to_all_zero_row():
    """HashingEncoder sends every missing marker to the same all-zero row.

    HashingEncoder has no missing handling of its own; hash_chunk guards the
    hash loop with pd.isna (#657), so every representation of missing hashes
    to the all-zero row and the literal 'nan' string stays a hashed category.
    """
    encoder = encoder_class(HASHING)()
    encoder.fit(pd.DataFrame({'cat': ['a', 'b']}))
    rows = {
        label: _single_row(encoder, value)
        for label, value in [*MISSING_MARKERS, ('nan_str', 'nan')]
    }
    for label, _ in MISSING_MARKERS[1:]:
        assert rows[label].equals(rows['none'])
    assert (rows['none'] == 0).all()
    assert not rows['nan_str'].equals(rows['none'])
