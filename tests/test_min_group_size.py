"""Tests for min_group_size lumping: the shared helper and the base-level hooks.

CountEncoder's own lumping is exercised (unchanged) by tests/test_count.py; these
tests cover the extracted helper and the BaseEncoder-level parameters on
non-count encoders.
"""

from unittest import TestCase

import category_encoders as encoders
import numpy as np
import pandas as pd
import pytest
from category_encoders.utils import build_min_group_map
from sklearn.base import clone

import tests.helpers as th

# 20 rows: A=8, B=4, C=2, D=1, missing=5; every group has both target classes
X_LUMP = pd.DataFrame(
    {
        'cat': [
            'A',
            'A',
            'A',
            'A',
            'A',
            'A',
            'A',
            'A',
            'B',
            'B',
            'B',
            'B',
            'C',
            'C',
            'D',
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        ],
        'num': list(range(20)),
    }
)
X_LUMP_T = pd.DataFrame({'cat': ['A', 'B', 'C', 'D', np.nan, 'C', 'E'], 'num': list(range(7))})
Y_LUMP = pd.Series([1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1])

GROUP_SIZES = pd.Series({'A': 8, 'B': 4, 'C': 2, 'D': 1, np.nan: 5})


class TestBuildMinGroupMap(TestCase):
    """Unit tests for the pure lumping helper."""

    def test_int_threshold_lumps_small_groups(self):
        """Groups below the threshold are folded into an alphabetically named leftovers group."""
        sizes, lumping_map = build_min_group_map(GROUP_SIZES, 4, None, True)

        self.assertEqual({'C': 'C_D', 'D': 'C_D'}, lumping_map)
        self.assertEqual({'A': 8, 'B': 4, 'C_D': 3, np.nan: 5}, dict(sizes))

    def test_missing_label_joins_into_leftovers_name(self):
        """A missing-values group below the threshold is folded in and named 'nan'."""
        sizes, lumping_map = build_min_group_map(GROUP_SIZES, 6, None, True)

        self.assertEqual(
            {'B': 'B_C_D_nan', 'C': 'B_C_D_nan', 'D': 'B_C_D_nan', np.nan: 'B_C_D_nan'},
            lumping_map,
        )
        self.assertEqual({'A': 8, 'B_C_D_nan': 12}, dict(sizes))

    def test_force_folds_big_missing_group(self):
        """'force' folds the missing group in even when it is above the threshold."""
        sizes = pd.Series({'A': 8, 'B': 2, np.nan: 9})

        sizes_force, map_force = build_min_group_map(sizes, 3, None, 'force')
        self.assertEqual({'B': 'B_nan', np.nan: 'B_nan'}, map_force)
        self.assertEqual({'A': 8, 'B_nan': 11}, dict(sizes_force))

        # without force, the missing group stays on its own and no lumping happens
        sizes_false, map_false = build_min_group_map(sizes, 3, None, False)
        self.assertEqual({}, map_false)
        self.assertEqual({'A': 8, 'B': 2, np.nan: 9}, dict(sizes_false))

    def test_no_lumping_when_all_groups_are_small(self):
        """Lumping requires at least one surviving group, even with 'force'."""
        sizes, lumping_map = build_min_group_map(pd.Series({'A': 2, 'B': 1}), 3, None, True)

        self.assertEqual({}, lumping_map)
        self.assertEqual({'A': 2, 'B': 1}, dict(sizes))

    def test_no_lumping_with_single_small_group(self):
        """A single small group is not folded anywhere."""
        sizes, lumping_map = build_min_group_map(pd.Series({'A': 8, 'B': 4, 'C': 1}), 2, None, True)

        self.assertEqual({}, lumping_map)
        self.assertEqual({'A': 8, 'B': 4, 'C': 1}, dict(sizes))

    def test_custom_leftovers_name(self):
        """A custom min_group_name overrides the joined default."""
        _, lumping_map = build_min_group_map(GROUP_SIZES, 4, 'dave', True)

        self.assertEqual({'C': 'dave', 'D': 'dave'}, lumping_map)

    def test_custom_name_can_reuse_lumped_label(self):
        """A label being removed is available as the leftovers name."""
        sizes, lumping_map = build_min_group_map(GROUP_SIZES, 4, 'C', True)

        self.assertEqual({'C': 'C', 'D': 'C'}, lumping_map)
        self.assertEqual({'A': 8, 'B': 4, 'C': 3, np.nan: 5}, dict(sizes))

    def test_input_series_is_not_modified(self):
        """The helper is pure: the passed group sizes are left untouched."""
        sizes = pd.Series({'A': 8, 'B': 4, 'C': 2, 'D': 1})
        expected = dict(sizes)

        build_min_group_map(sizes, 4, None, True)

        self.assertEqual(expected, dict(sizes))


class TestMinGroupSizeBase(TestCase):
    """BaseEncoder-level min_group_size / min_group_name / combine_min_nan_groups."""

    def test_target_encoder_merges_rare_groups(self):
        """Lumped encodings equal encoding a manually relabeled column with a plain encoder."""
        enc = encoders.TargetEncoder(min_group_size=4)
        out = enc.fit_transform(X_LUMP[['cat']], Y_LUMP)

        self.assertEqual({'cat': {'C': 'C_D', 'D': 'C_D'}}, enc.min_group_lumping_)

        X_manual = X_LUMP[['cat']].replace({'C': 'C_D', 'D': 'C_D'})
        plain = encoders.TargetEncoder().fit(X_manual, Y_LUMP)
        np.testing.assert_allclose(plain.transform(X_manual)['cat'], out['cat'], rtol=1e-12)

    def test_transform_falls_through_for_unseen_labels(self):
        """Labels unseen at fit are not remapped at transform time."""
        enc = encoders.TargetEncoder(min_group_size=4)
        enc.fit(X_LUMP[['cat']], Y_LUMP)
        out = enc.transform(X_LUMP_T[['cat']])

        self.assertEqual(7, len(out))
        self.assertTrue(out['cat'].notna().all())

    def test_missing_group_semantics(self):
        """True folds a small missing group, 'force' a big one, False never."""
        # missing count is 5; threshold 4 leaves it above the threshold
        enc_true = encoders.WOEEncoder(min_group_size=4)
        enc_true.fit(X_LUMP[['cat']], Y_LUMP)
        self.assertEqual({'C', 'D'}, set(enc_true.min_group_lumping_['cat']))

        enc_force = encoders.WOEEncoder(min_group_size=4, combine_min_nan_groups='force')
        out_force = enc_force.fit(X_LUMP[['cat']], Y_LUMP).transform(X_LUMP_T[['cat']])
        force_keys = set(enc_force.min_group_lumping_['cat'])
        self.assertEqual({'C', 'D'}, {key for key in force_keys if key == key})
        self.assertEqual(3, len(force_keys))  # plus one NaN key
        self.assertEqual(
            out_force.loc[[0, 2, 3, 4], 'cat'].tolist(),  # A, C, D and missing rows
            [
                out_force.loc[0, 'cat'],
                out_force.loc[2, 'cat'],
                out_force.loc[2, 'cat'],
                out_force.loc[2, 'cat'],
            ],
        )

        enc_false = encoders.WOEEncoder(min_group_size=4, combine_min_nan_groups=False)
        out_false = enc_false.fit(X_LUMP[['cat']], Y_LUMP).transform(X_LUMP_T[['cat']])
        self.assertEqual({'C', 'D'}, set(enc_false.min_group_lumping_['cat']))
        self.assertNotEqual(out_false.loc[4, 'cat'], out_false.loc[2, 'cat'])

    def test_ordinal_encoder_shares_code_for_lumped_labels(self):
        """Lumped labels are encoded as one ordinal code."""
        enc = encoders.OrdinalEncoder(min_group_size=4)
        out = enc.fit(X_LUMP[['cat']]).transform(X_LUMP_T[['cat']])
        codes = dict(zip(X_LUMP_T['cat'], out['cat'], strict=True))

        self.assertEqual(4, enc.transform(X_LUMP[['cat']])['cat'].nunique())
        self.assertEqual(codes['C'], codes['D'])
        # lumping is lossy on inverse_transform: the leftovers name comes back
        self.assertEqual('C_D', enc.inverse_transform(out).loc[2, 'cat'])

    def test_one_hot_encoder_creates_single_leftovers_column(self):
        """The leftovers group occupies one output column."""
        enc = encoders.OneHotEncoder(min_group_size=4)
        enc.fit(X_LUMP[['cat']])

        self.assertEqual(4, len(enc.get_feature_names_out()))

    def test_lumping_applies_across_encoders(self):
        """The base-level hook drives the same lumping on every label-mapped encoder."""
        encoders_under_test = [
            encoders.TargetEncoder,
            encoders.MEstimateEncoder,
            encoders.JamesSteinEncoder,
            encoders.WOEEncoder,
            encoders.CatBoostEncoder,
            encoders.LeaveOneOutEncoder,
        ]
        for encoder_cls in encoders_under_test:
            with self.subTest(encoder_name=encoder_cls.__name__):
                enc = encoder_cls(min_group_size=4)
                enc.fit(X_LUMP[['cat']], Y_LUMP)
                out = enc.transform(X_LUMP_T[['cat']])

                self.assertEqual({'C': 'C_D', 'D': 'C_D'}, enc.min_group_lumping_['cat'])
                self.assertEqual(out.loc[2, 'cat'], out.loc[3, 'cat'])

    def test_ordered_categorical_keeps_its_order(self):
        """Merging rare bins gives the same result as merging them by hand."""
        ages = pd.Series([43, 47, 25, 28, 34, 38, 71, 85])
        X = pd.DataFrame({'age': pd.cut(ages, [20, 30, 40, 50, 80, 90])})
        labels = ['40s', '40s', '20s', '20s', '30s', '30s', '50+', '50+']
        X_manual = pd.DataFrame({'age': pd.Categorical(labels, ordered=True)})

        for name in ('OrdinalEncoder', 'RankHotEncoder', 'GrayEncoder', 'PolynomialEncoder'):
            with self.subTest(encoder_name=name):
                encoder = getattr(encoders, name)
                out = encoder(min_group_size=2).fit_transform(X)
                pd.testing.assert_frame_equal(encoder().fit_transform(X_manual), out)

    def test_leftovers_take_the_place_of_their_lowest_level(self):
        """Rare low levels of an ordered Categorical are coded before the retained levels."""
        levels = ['never', 'rarely', 'sometimes', 'often']
        answers = ['often', 'often', 'sometimes', 'sometimes', 'rarely', 'never']
        X = pd.DataFrame({'answer': pd.Categorical(answers, categories=levels, ordered=True)})

        out = encoders.OrdinalEncoder(min_group_size=2).fit_transform(X)

        self.assertEqual([3, 3, 2, 2, 1, 1], out['answer'].tolist())

    def test_missing_values_join_leftovers_without_a_rare_level(self):
        """Missing values are folded in when the transform data declares no rare level."""
        X = pd.DataFrame({'cat': pd.Categorical(['a', 'a', 'b', 'b', 'c', None], ordered=True)})
        dtype = pd.CategoricalDtype(['a', 'b'], ordered=True)
        X_new = pd.DataFrame({'cat': pd.Series(['b', None], dtype=dtype)})

        enc = encoders.OrdinalEncoder(min_group_size=2).fit(X)

        self.assertEqual([2, 3], enc.transform(X_new)['cat'].tolist())

    def test_off_by_default_matches_plain_output(self):
        """Default and explicitly-None parameters produce identical output."""
        X = th.create_dataset(n_rows=100)
        y = pd.Series(np.random.RandomState(42).randn(100) > 0)

        plain = encoders.TargetEncoder().fit(X[['categorical']], y)
        explicit = encoders.TargetEncoder(
            min_group_size=None, min_group_name=None, combine_min_nan_groups=None
        ).fit(X[['categorical']], y)

        np.testing.assert_allclose(
            plain.transform(X[['categorical']])['categorical'],
            explicit.transform(X[['categorical']])['categorical'],
        )

    def test_refit_resets_lumping(self):
        """A refit without min_group_size drops the previously learned lumping."""
        enc = encoders.TargetEncoder(min_group_size=4)
        enc.fit(X_LUMP[['cat']], Y_LUMP)
        self.assertTrue(enc.min_group_lumping_)

        enc.set_params(min_group_size=None)
        enc.fit(X_LUMP[['cat']], Y_LUMP)
        self.assertEqual({}, enc.min_group_lumping_)

    def test_fit_does_not_mutate_the_callers_frame(self):
        """Lumping the training data leaves the passed DataFrame untouched."""
        X = X_LUMP.copy(deep=True)

        encoders.TargetEncoder(min_group_size=4).fit(X, Y_LUMP)

        pd.testing.assert_frame_equal(X_LUMP, X)

    def test_float_threshold_is_a_fraction_of_rows(self):
        """A float min_group_size is resolved as a fraction of the row count."""
        enc = encoders.TargetEncoder(min_group_size=0.25)  # 0.25 * 20 = 5
        enc.fit(X_LUMP[['cat']], Y_LUMP)

        self.assertEqual({'B', 'C', 'D'}, set(enc.min_group_lumping_['cat']))

    def test_parameters_survive_clone(self):
        """The new parameters round-trip through get_params / clone."""
        enc = encoders.TargetEncoder(min_group_size=4, min_group_name='dave')
        params = clone(enc).get_params()

        self.assertEqual(4, params['min_group_size'])
        self.assertEqual('dave', params['min_group_name'])

    def test_invalid_parameters_raise(self):
        """Parameter conflicts raise a ValueError at fit time."""
        cases = [
            (
                {'min_group_name': 'dave'},
                '`min_group_name` only works when `min_group_size` is set.',
            ),
            (
                {'min_group_size': 4, 'combine_min_nan_groups': 'banana'},
                "'combine_min_nan_groups' should be one of: ['force', True, False, None].",
            ),
            (
                {
                    'min_group_size': 4,
                    'combine_min_nan_groups': 'force',
                    'handle_missing': 'return_nan',
                },
                "Cannot have `handle_missing` == 'return_nan' and "
                "'combine_min_nan_groups' == 'force'.",
            ),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError) as ctx:
                    encoders.TargetEncoder(**kwargs).fit(X_LUMP[['cat']], Y_LUMP)
                self.assertEqual(message, str(ctx.exception))


def _missing_group_frame(missing=np.nan, dtype='object'):
    """Build a frame with two rare categories and one missing value."""
    return pd.DataFrame({'cat': pd.Series(['A'] * 5 + ['B', 'C', missing], dtype=dtype)})


@pytest.mark.parametrize('combine_nan', [None, True, False])
@pytest.mark.parametrize(
    ('missing', 'dtype'),
    [
        pytest.param(None, 'object', id='none'),
        pytest.param(np.nan, 'object', id='nan'),
        pytest.param(pd.NA, 'object', id='pd-na'),
        pytest.param(np.nan, 'category', id='categorical'),
    ],
)
def test_target_lumping_preserves_missing_policy(combine_nan, missing, dtype):
    """Missing rows keep NaN output and contribute only to the global prior."""
    X = _missing_group_frame(missing, dtype)
    y = [0, 0, 0, 0, 0, 0, 2, 10]
    enc = encoders.TargetEncoder(
        min_group_size=2,
        combine_min_nan_groups=combine_nan,
        handle_missing='return_nan',
        min_samples_leaf=2,
        smoothing=1,
    )
    out = enc.fit_transform(X, y)['cat']

    # The pooled mean is 1 and the global mean is 1.5. Two pooled rows give
    # exactly 0.5 weight to each when min_samples_leaf=2.
    np.testing.assert_allclose(out.iloc[5:], [1.25, 1.25, np.nan])
    assert enc.min_group_lumping_ == {'cat': {'B': 'B_C', 'C': 'B_C'}}


@pytest.mark.parametrize('combine_nan', [None, True, False])
@pytest.mark.parametrize(
    ('handle_missing', 'missing_row'),
    [('return_nan', [np.nan, np.nan]), ('ignore', [0, 0]), ('indicator', [0, 0, 1])],
)
def test_one_hot_lumping_preserves_missing_policy(combine_nan, handle_missing, missing_row):
    """A missing row receives the requested one-hot encoding."""
    out = encoders.OneHotEncoder(
        min_group_size=2,
        combine_min_nan_groups=combine_nan,
        handle_missing=handle_missing,
        use_cat_names=True,
    ).fit_transform(_missing_group_frame())

    expected_columns = ['cat_A', 'cat_B_C']
    rare_row = [0, 1]
    if handle_missing == 'indicator':
        expected_columns.append('cat_nan')
        rare_row.append(0)
    assert out.columns.tolist() == expected_columns
    np.testing.assert_array_equal(out.iloc[5:].to_numpy(), [rare_row, rare_row, missing_row])


@pytest.mark.parametrize('combine_nan', [None, True, False])
def test_rank_hot_lumping_keeps_missing_rows_zero(combine_nan):
    """Ignoring a missing row leaves all its rank-hot columns at zero."""
    out = encoders.RankHotEncoder(
        min_group_size=2,
        combine_min_nan_groups=combine_nan,
        handle_missing='ignore',
        use_cat_names=True,
    ).fit_transform(_missing_group_frame())

    assert out.columns.tolist() == ['cat_A', 'cat_B_C']
    np.testing.assert_array_equal(out.iloc[5:].to_numpy(), [[1, 1], [1, 1], [0, 0]])


@pytest.mark.parametrize('combine_nan', [None, True, False])
@pytest.mark.parametrize(
    ('encoder', 'rare_row', 'indicator_row'),
    [
        (encoders.BaseNEncoder, [1, 0], [1, 1]),
        (encoders.BinaryEncoder, [1, 0], [1, 1]),
        (encoders.GrayEncoder, [1, 1], [1, 0]),
    ],
)
@pytest.mark.parametrize('handle_missing', ['return_nan', 'indicator'])
def test_digit_lumping_preserves_missing_policy(
    combine_nan, encoder, rare_row, indicator_row, handle_missing
):
    """Missing rows get their own digit code or NaNs, depending on the strategy."""
    out = encoder(
        min_group_size=2, combine_min_nan_groups=combine_nan, handle_missing=handle_missing
    ).fit_transform(_missing_group_frame())

    missing_row = indicator_row if handle_missing == 'indicator' else [np.nan, np.nan]
    np.testing.assert_array_equal(out.iloc[5:].to_numpy(), [rare_row, rare_row, missing_row])


@pytest.mark.parametrize('combine_nan', [None, True, False])
def test_ordinal_and_count_keep_one_rare_category_separate_from_missing(combine_nan):
    """A single rare category stays on its own when missing output is NaN."""
    X = pd.DataFrame({'cat': ['A'] * 5 + ['B', np.nan]})
    probe = X.iloc[[0, 5, 6]]
    kwargs = {
        'min_group_size': 2,
        'combine_min_nan_groups': combine_nan,
        'handle_missing': 'return_nan',
    }
    ordinal = encoders.OrdinalEncoder(**kwargs).fit(X)
    count = encoders.CountEncoder(**kwargs).fit(X)

    ordinal_out = ordinal.transform(probe)
    count_out = count.transform(probe)
    np.testing.assert_array_equal(count_out['cat'], [5, 1, np.nan])
    np.testing.assert_array_equal(ordinal_out['cat'], [1, 2, np.nan])
    assert ordinal.inverse_transform(ordinal_out).loc[5, 'cat'] == 'B'


@pytest.mark.parametrize('combine_nan', [None, True, False, 'force'])
def test_ordinal_lumping_rejects_missing_values(combine_nan):
    """Null inputs raise during fit and transform even when they are rare."""
    X = _missing_group_frame()
    enc = encoders.OrdinalEncoder(
        min_group_size=2, combine_min_nan_groups=combine_nan, handle_missing='error'
    )

    with pytest.raises(ValueError, match='cannot contain null'):
        enc.fit(X)
    enc.fit(X.iloc[:-1])
    with pytest.raises(ValueError, match='cannot contain null'):
        enc.transform(X)


@pytest.mark.parametrize('handle_missing', ['ignore', 'indicator'])
def test_one_hot_force_lumps_missing_values(handle_missing):
    """An explicit force setting folds missing groups even above the threshold."""
    X = pd.DataFrame({'cat': ['A'] * 5 + ['B', 'C'] + [np.nan] * 3})
    out = encoders.OneHotEncoder(
        min_group_size=2,
        combine_min_nan_groups='force',
        handle_missing=handle_missing,
        use_cat_names=True,
    ).fit_transform(X)

    np.testing.assert_array_equal(out['cat_B_C_nan'].iloc[5:], [1, 1, 1, 1, 1])


@pytest.mark.parametrize('missing_count', [1, 3])
@pytest.mark.parametrize('combine_nan', [None, True, False, 'force'])
def test_ordinal_value_preserves_missing_lumping_options(combine_nan, missing_count):
    """Value mode keeps its default, opt-out, and force behavior."""
    X = pd.DataFrame({'cat': ['A'] * 5 + ['B', 'C'] + [np.nan] * missing_count})
    enc = encoders.OrdinalEncoder(
        min_group_size=2, combine_min_nan_groups=combine_nan, handle_missing='value'
    )
    decoded = enc.inverse_transform(enc.fit_transform(X))['cat']

    if combine_nan == 'force' or (combine_nan is not False and missing_count == 1):
        assert decoded.iloc[5:].tolist() == ['B_C_nan'] * (2 + missing_count)
    else:
        assert decoded.iloc[5:7].tolist() == ['B_C', 'B_C']
        assert decoded.iloc[7:].isna().all()


class TestCountEncoderOptOut(TestCase):
    """CountEncoder keeps its own lumping and opts out of the base-level hooks."""

    def test_count_encoder_does_not_double_lump(self):
        """CountEncoder's fit never triggers the base-level hook."""
        enc = encoders.CountEncoder(min_group_size=7)
        enc.fit(X_LUMP[['cat']])

        self.assertFalse(enc._min_group_hooks_enabled)
        self.assertEqual({}, enc.min_group_lumping_)
        self.assertTrue(enc._min_group_categories)


class TestLeftoversNameCollision(TestCase):
    """Keep common values separate from a synthesized rare category."""

    def setUp(self):
        """Use two real categories that match the first two candidate labels."""
        self.X = pd.DataFrame({'grade': ['A_B'] * 4 + ['A_B#'] * 3 + ['A', 'B']})
        self.y = [1, 1, 1, 0, 0, 0, 0, 0, 0]
        self.probe = pd.DataFrame({'grade': ['A_B', 'A_B#', 'A', 'B', 'unseen']})

    def test_count_encoder_preserves_counts_and_proportions(self):
        """The count and normalized mappings both retain the full training sample."""
        for normalize in (False, True):
            with self.subTest(normalize=normalize):
                enc = encoders.CountEncoder(min_group_size=3, normalize=normalize)
                enc.fit(self.X.astype('category'))
                expected = np.array([4, 3, 2, 2, 0]) / (len(self.X) if normalize else 1)

                np.testing.assert_allclose(enc.transform(self.probe)['grade'], expected)
                self.assertAlmostEqual(1 if normalize else len(self.X), enc.mapping['grade'].sum())

    def test_woe_encoder_preserves_event_rates(self):
        """The common and pooled categories each get their own weight of evidence."""
        enc = encoders.WOEEncoder(min_group_size=3).fit(self.X, self.y)

        # With regularization 1, the global event and non-event denominators are 5 and 8.
        expected = np.log([3.2, 0.4, 8 / 15, 8 / 15, 1])
        actual = enc.transform(self.probe.to_numpy())['grade']
        np.testing.assert_allclose(actual, expected)
        self.assertEqual({'A': 'A_B##', 'B': 'A_B##'}, enc.min_group_lumping_['grade'])

    def test_explicit_name_cannot_replace_a_retained_category(self):
        """An explicit collision raises before it can change fitted statistics."""
        for encoder in (encoders.CountEncoder, encoders.WOEEncoder):
            with self.subTest(encoder=encoder.__name__):
                with self.assertRaisesRegex(ValueError, r"min_group_name='A_B'.*retained"):
                    encoder(min_group_size=3, min_group_name='A_B').fit(self.X, self.y)


@pytest.mark.parametrize('dtype', ['Int64', 'UInt64', 'Float64'])
def test_min_group_lumping_folds_pd_na_on_nullable_numeric_dtypes(dtype):
    """Nullable numeric dtypes with pd.NA fold missing rows into leftovers."""
    X = pd.DataFrame({'c': pd.Series([1, 1, 1, 2, 3, pd.NA], dtype=dtype)})
    y = pd.Series([0, 0, 0, 0, 0, 10])

    X_obj = pd.DataFrame({'c': pd.Series([1, 1, 1, 2, 3, np.nan], dtype='object')})
    expected_te = encoders.TargetEncoder(
        cols=['c'], min_group_size=2, min_samples_leaf=1, smoothing=1
    ).fit_transform(X_obj, y)['c']

    te = encoders.TargetEncoder(cols=['c'], min_group_size=2, min_samples_leaf=1, smoothing=1)
    out_te = te.fit_transform(X, y)['c']
    np.testing.assert_allclose(out_te, expected_te)
    assert any(pd.isna(k) for k in te.min_group_lumping_['c'])

    oe = encoders.OrdinalEncoder(cols=['c'], min_group_size=2).fit(X)
    assert oe.transform(X)['c'].tolist() == [1, 1, 1, 2, 2, 2]
    # Cross-dtype transform with None/np.nan matches the canonical NaN lumping key.
    probe = pd.DataFrame({'c': pd.Series([1, None, np.nan], dtype='object')})
    assert oe.transform(probe)['c'].tolist() == [1, 2, 2]

    ohe = encoders.OneHotEncoder(cols=['c'], min_group_size=2, use_cat_names=True).fit_transform(X)
    assert len(ohe.columns) == 2
    assert 'c_nan' not in ohe.columns
    np.testing.assert_array_equal(ohe.iloc[3:].to_numpy(), [[0, 1], [0, 1], [0, 1]])
