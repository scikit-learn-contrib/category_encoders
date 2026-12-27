

"""Tests for the Ordinal encoder."""
import warnings
from unittest import TestCase  # or `from unittest import ...` if on Python 3.4+

import category_encoders as encoders
import category_encoders.utils as util
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

import tests.helpers as th

np_X = th.create_array(n_rows=100)
np_X_t = th.create_array(n_rows=50, extras=True)
np_y = np.random.randn(np_X.shape[0]) > 0.5
np_y_t = np.random.randn(np_X_t.shape[0]) > 0.5
X = th.create_dataset(n_rows=100)
X_t = th.create_dataset(n_rows=50, extras=True)
y = pd.DataFrame(np_y)
y_t = pd.DataFrame(np_y_t)


class TestOrdinalEncoder(TestCase):
    """Unit tests for the Ordinal encoder."""

    def test_ordinal(self):
        """Test some basic functionality."""
        enc = encoders.OrdinalEncoder(verbose=1, return_df=True)
        enc.fit(X)
        out = enc.transform(X_t)
        self.assertEqual(len(set(out['extra'].values)), 4)
        self.assertIn(-1, set(out['extra'].values))
        self.assertFalse(enc.mapping is None)
        self.assertTrue(len(enc.mapping) > 0)

        enc = encoders.OrdinalEncoder(verbose=1, mapping=enc.mapping, return_df=True)
        enc.fit(X)
        out = enc.transform(X_t)
        self.assertEqual(len(set(out['extra'].values)), 4)
        self.assertIn(-1, set(out['extra'].values))
        self.assertTrue(len(enc.mapping) > 0)

        enc = encoders.OrdinalEncoder(verbose=1, return_df=True, handle_unknown='return_nan')
        enc.fit(X)
        out = enc.transform(X_t)
        out_cats = [x for x in set(out['extra'].values) if np.isfinite(x)]
        self.assertEqual(len(out_cats), 3)
        self.assertFalse(enc.mapping is None)

    def test_ordinal_dist(self):
        """Test that the encoder works with multiple columns and all encodings are distinct."""
        data = np.array([['apple', 'lemon'], ['peach', None]])
        encoder = encoders.OrdinalEncoder()
        result = encoder.fit_transform(data)
        self.assertEqual(2, len(result[0].unique()))
        self.assertEqual(2, len(result[1].unique()))
        self.assertFalse(np.isnan(result.iloc[1, 1]))

        encoder = encoders.OrdinalEncoder(handle_missing='return_nan')
        result = encoder.fit_transform(data)
        self.assertEqual(2, len(result[0].unique()))
        self.assertEqual(2, len(result[1].unique()))

    def test_pandas_categorical(self):
        """Test that the encoder works with pandas Categorical data."""
        X = pd.DataFrame(
            {
                'Str': ['a', 'c', 'c', 'd'],
                'Categorical': pd.Categorical(
                    list('bbea'), categories=['e', 'a', 'b'], ordered=True
                ),
            }
        )

        enc = encoders.OrdinalEncoder()
        out = enc.fit_transform(X)

        th.verify_numeric(out)
        self.assertEqual(3, out['Categorical'][0])
        self.assertEqual(3, out['Categorical'][1])
        self.assertEqual(1, out['Categorical'][2])
        self.assertEqual(2, out['Categorical'][3])

    def test_handle_missing_have_nan_fit_time_expect_as_category(self):
        """Test that missing values are encoded with 1 if handle_missing='value'."""
        train = pd.DataFrame(
            {
                'city': ['chicago', np.nan],
                'city_cat': pd.Categorical(['chicago', np.nan]),
            }
        )

        enc = encoders.OrdinalEncoder(handle_missing='value')
        out = enc.fit_transform(train)

        self.assertListEqual([1, 2], out['city'].tolist())
        self.assertListEqual([1, 2], out['city_cat'].tolist())

    def test_handle_missing_have_nan_transform_time_expect_negative_2(self):
        """Test that missing values in the test set are encoded with -2 if no missing in training.

        This is for handle_missing='value'.
        """
        train = pd.DataFrame(
            {
                'city': ['chicago', 'st louis'],
                'city_cat': pd.Categorical(['chicago', 'st louis']),
            }
        )
        test = pd.DataFrame(
            {
                'city': ['chicago', np.nan],
                'city_cat': pd.Categorical(['chicago', np.nan]),
            }
        )

        enc = encoders.OrdinalEncoder(handle_missing='value')
        enc.fit(train)
        out = enc.transform(test)

        self.assertListEqual([1, -2], out['city'].tolist())
        self.assertListEqual([1, -2], out['city_cat'].tolist())

    def test_handle_unknown_have_new_value_expect_negative_1(self):
        """Test that unknown values are encoded with -1 if missing values are left missing."""
        # See issue #238
        train = pd.DataFrame({'city': ['chicago', 'st louis']})
        test = pd.DataFrame({'city': ['chicago', 'los angeles']})
        expected = [1.0, -1.0]

        enc = encoders.OrdinalEncoder(handle_missing='return_nan')
        enc.fit(train)
        result = enc.transform(test)['city'].tolist()

        self.assertEqual(expected, result)

    def test_handle_unknown_have_new_value_expect_negative_1_categorical(self):
        """Test that unknown values are encoded with -1."""
        cities = ['st louis', 'chicago', 'los angeles']
        train = pd.DataFrame({'city': pd.Categorical(cities[:-1], categories=cities)})
        test = pd.DataFrame({'city': pd.Categorical(cities[1:], categories=cities)})

        expected = [2.0, -1.0]

        enc = encoders.OrdinalEncoder(handle_missing='return_nan')
        enc.fit(train)
        result = enc.transform(test)['city'].tolist()

        self.assertEqual(expected, result)

    def test_set_params_mapping(self):
        """A supplied mapping replaces a learned mapping and survives refitting."""
        X = pd.DataFrame({'size': ['high', 'low', 'medium']})
        mapping = [{'col': 'size', 'mapping': {'low': 1, 'medium': 2, 'high': 3}}]
        enc = encoders.OrdinalEncoder().fit(X)
        self.assertIs(enc.set_params(mapping=mapping), enc)
        self.assertIsInstance(mapping[0]['mapping'], dict)
        self.assertEqual(enc.fit_transform(X)['size'].tolist(), [3, 1, 2])
        self.assertEqual(enc.fit_transform(X.iloc[::-1])['size'].tolist(), [2, 1, 3])

    def test_set_params_clear_mapping(self):
        """Clearing a supplied mapping restores learning in order of appearance."""
        X = pd.DataFrame({'size': ['high', 'low']})
        enc = encoders.OrdinalEncoder(mapping=[{'col': 'size', 'mapping': {'high': 2, 'low': 1}}])
        enc.set_params(mapping=None)
        self.assertEqual(enc.fit_transform(X)['size'].tolist(), [1, 2])

    def test_set_params_invalid_mapping(self):
        """Validate mappings supplied through set_params just as in the constructor."""
        with self.assertRaisesRegex(KeyError, 'mapping'):
            encoders.OrdinalEncoder().set_params(mapping=[{'col': 'size'}])

    def test_learned_mapping_round_trip(self):
        """Reusing fitted parameters must not freeze the categories of the first fit."""
        X = pd.DataFrame({'size': ['a', 'b', 'c', 'd']})
        for same in (True, False):
            for pipeline in (False, True):
                with self.subTest(same=same, pipeline=pipeline):
                    source = encoders.OrdinalEncoder().fit(X.iloc[:2])
                    target = source if same else encoders.OrdinalEncoder()
                    if pipeline:
                        source = Pipeline([('enc', source)])
                        target = Pipeline([('enc', target)])
                    params = source.get_params()
                    if pipeline and not same:
                        params = {k: v for k, v in params.items() if k.startswith('enc__')}
                    target.set_params(**params)
                    result = target.fit_transform(X)
                    self.assertEqual(result['size'].tolist(), [1, 2, 3, 4])

    def test_invalid_parameter_keeps_mapping(self):
        """A rejected parameter update must not clear an existing mapping."""
        enc = encoders.OrdinalEncoder(mapping=[{'col': 'size', 'mapping': {'a': 10}}])
        with self.assertRaisesRegex(ValueError, 'bogus'):
            enc.set_params(mapping=None, bogus=1)
        self.assertEqual(enc.fit_transform(pd.DataFrame({'size': ['a']}))['size'].tolist(), [10])

    def test_grid_search_mapping(self):
        """Grid search scores each candidate with its own category order."""
        X = pd.DataFrame({'size': ['high', 'low', 'medium'] * 3})
        mappings = [
            [{'col': 'size', 'mapping': {'high': 1, 'low': 2, 'medium': 3}}],
            [{'col': 'size', 'mapping': {'high': 3, 'low': 1, 'medium': 2}}],
        ]
        pipe = Pipeline([('enc', encoders.OrdinalEncoder()), ('reg', LinearRegression())])
        search = GridSearchCV(pipe, {'enc__mapping': mappings}, cv=3, error_score='raise')
        search.fit(X, [3, 1, 2] * 3)
        np.testing.assert_allclose(search.cv_results_['mean_test_score'], [0.25, 1.0])
        self.assertEqual(search.best_index_, 1)

    def test_custom_mapping(self):
        """Test that custom mapping is correctly applied."""
        # See issue 193
        custom_mapping = [
            {
                'col': 'col1',
                'mapping': {np.nan: 0, 'a': 1, 'b': 2},
            },  # The mapping from the documentation
            {'col': 'col2', 'mapping': {np.nan: -3, 'x': 11, 'y': 2}},
        ]
        custom_mapping_series = [
            {
                'col': 'col1',
                'mapping': pd.Series({np.nan: 0, 'a': 1, 'b': 2}),
            },  # The mapping from the documentation
            {'col': 'col2', 'mapping': pd.Series({np.nan: -3, 'x': 11, 'y': 2})},
        ]

        train = pd.DataFrame({'col1': ['a', 'a', 'b', np.nan], 'col2': ['x', 'y', np.nan, np.nan]})

        for mapping in [custom_mapping, custom_mapping_series]:
            with self.subTest():
                enc = encoders.OrdinalEncoder(handle_missing='value', mapping=mapping)
                # We have to first 'fit' before 'transform'
                out = enc.fit_transform(
                    train
                )

                self.assertListEqual([1, 1, 2, 0], out['col1'].tolist())
                self.assertListEqual([11, 2, -3, -3], out['col2'].tolist())

    def test_integers_are_encoded(self):
        """Should encode integers, also negative ones as categories."""
        train = pd.DataFrame({'city': [-1]})
        expected = [1]

        enc = encoders.OrdinalEncoder(cols=['city'])
        result = enc.fit_transform(train)['city'].tolist()

        self.assertEqual(expected, result)

    def test_nan_in_training(self):
        """Test that NaN values are encoded the same way as non-missing the default setting."""
        train = pd.DataFrame({'city': [np.nan]})
        expected = [1]

        enc = encoders.OrdinalEncoder(cols=['city'])
        result = enc.fit_transform(train)['city'].tolist()

        self.assertEqual(expected, result)

    def test_timestamp(self):
        """Test that the ordinal encoder works with pandas timestamps."""
        df = pd.DataFrame(
            {
                'timestamps': {
                    0: pd.Timestamp('1997-09-03 00:00:00'),
                    1: pd.Timestamp('1997-09-03 00:00:00'),
                    2: pd.Timestamp('2000-09-03 00:00:00'),
                    3: pd.Timestamp('1997-09-03 00:00:00'),
                    4: pd.Timestamp('1999-09-04 00:00:00'),
                    5: pd.Timestamp('2001-09-03 00:00:00'),
                },
            }
        )
        enc = encoders.OrdinalEncoder(cols=['timestamps'])
        encoded_df = enc.fit_transform(df)
        expected_index = [
            pd.Timestamp('1997-09-03 00:00:00'),
            pd.Timestamp('2000-09-03 00:00:00'),
            pd.Timestamp('1999-09-04 00:00:00'),
            pd.Timestamp('2001-09-03 00:00:00'),
            pd.NaT,
        ]
        expected_mapping = pd.Series([1, 2, 3, 4, -2], index=expected_index)
        expected_values = [1, 1, 2, 1, 3, 4]

        pd.testing.assert_series_equal(expected_mapping, enc.mapping[0]['mapping'])
        self.assertListEqual(expected_values, encoded_df['timestamps'].tolist())

    def test_only_missing_time_values_at_transform(self):
        """Missing time values are not unknown, even if the batch has no other values."""
        dates = pd.Series(pd.to_datetime(['2024-01-01', None, '2024-01-02']))
        columns = {
            'datetime': dates,
            'datetime_tz': dates.dt.tz_localize('UTC'),
            'timedelta': dates - pd.Timestamp('2024-01-01'),
            'period': dates.dt.to_period('D'),
        }
        for name, column in columns.items():
            X = pd.DataFrame({'col': column})
            missing = X.iloc[[1]]
            with self.subTest(dtype=name, missing='seen in training'):
                enc = encoders.OrdinalEncoder(handle_unknown='error', cols=['col']).fit(X)
                self.assertEqual(enc.transform(missing)['col'].tolist(), [3])
            with self.subTest(dtype=name, missing='not seen in training'):
                enc = encoders.OrdinalEncoder(cols=['col']).fit(X.dropna())
                self.assertEqual(enc.transform(missing)['col'].tolist(), [-2])
            with self.subTest(dtype=name, handle_missing='return_nan'):
                enc = encoders.OrdinalEncoder(
                    handle_unknown='error', handle_missing='return_nan', cols=['col']
                ).fit(X)
                self.assertTrue(enc.transform(missing)['col'].isna().all())

    def test_no_gaps(self):
        """Test that the ordinal mapping does not have gaps."""
        train = pd.DataFrame({'city': ['New York', np.nan, 'Rio', None, 'Rosenheim']})
        expected_mapping_value = pd.Series(
            [1, 2, 3, 4], index=['New York', 'Rio', 'Rosenheim', np.nan]
        )
        expected_mapping_return_nan = pd.Series(
            [1, 2, 3, -2], index=['New York', 'Rio', 'Rosenheim', np.nan]
        )

        enc_value = encoders.OrdinalEncoder(cols=['city'], handle_missing='value')
        enc_value.fit(train)
        pd.testing.assert_series_equal(expected_mapping_value, enc_value.mapping[0]['mapping'])
        enc_return_nan = encoders.OrdinalEncoder(cols=['city'], handle_missing='return_nan')
        enc_return_nan.fit(train)
        pd.testing.assert_series_equal(
            expected_mapping_return_nan, enc_return_nan.mapping[0]['mapping']
        )

    def test_default_index_start_is_one(self):
        """Test that the default ordinal labels start at 1 (issue #291)."""
        train = pd.DataFrame({'city': ['chicago', 'st louis', 'detroit']})
        enc = encoders.OrdinalEncoder(cols=['city'])
        result = enc.fit_transform(train)['city'].tolist()
        self.assertEqual([1, 2, 3], result)

    def test_index_start_zero(self):
        """Test that index_start=0 produces zero-indexed ordinal labels (issue #291)."""
        train = pd.DataFrame({'city': ['chicago', 'st louis', 'detroit']})
        enc = encoders.OrdinalEncoder(cols=['city'], index_start=0)
        result = enc.fit_transform(train)['city'].tolist()
        self.assertEqual([0, 1, 2], result)

        expected_mapping = pd.Series(
            [0, 1, 2, -2], index=['chicago', 'st louis', 'detroit', np.nan]
        )
        pd.testing.assert_series_equal(expected_mapping, enc.mapping[0]['mapping'])

    def test_nan_and_none_is_encoded_the_same(self):
        """Test that NaN and None are encoded the same."""
        train = pd.DataFrame({'city': [np.nan, None]})
        expected = [1, 1]

        enc = encoders.OrdinalEncoder(cols=['city'])
        result = enc.fit_transform(train)['city'].tolist()

        self.assertEqual(expected, result)

        new_nan = pd.DataFrame(
            {
                'city': [
                    np.nan,
                ]
            }
        )
        result_new_nan = enc.transform(new_nan)['city'].tolist()
        expected_new_nan = [1]
        self.assertEqual(expected_new_nan, result_new_nan)

        new_none = pd.DataFrame(
            {
                'city': [
                    None,
                ]
            }
        )
        result_new_none = enc.transform(new_none)['city'].tolist()
        expected_new_none = [1]
        self.assertEqual(expected_new_none, result_new_none)

    def test_inverse_transform_unknown_value(self):
        """Test the inverse transform with handle_unknown='value'.

        This should raise a warning as the unknown category cannot be inverted.
        """
        train = pd.DataFrame({'city': ['chicago', 'st louis']})
        test = pd.DataFrame({'city': ['chicago', 'los angeles']})

        enc = encoders.OrdinalEncoder(handle_missing='value', handle_unknown='value')
        enc.fit(train)
        result = enc.transform(test)

        message = (
            'inverse_transform is not supported because transform impute '
            'the unknown category -1 when encode city'
        )

        with self.assertWarns(UserWarning, msg=message):
            enc.inverse_transform(result)

    def test_inverse_transform_missing_value( self ):
        """Test the inverse transform with handle_missing='value'.

        This should output the original data if the input data is inverse transformed.
        """
        train = pd.DataFrame({'city': ['chicago', np.nan]})

        enc = encoders.OrdinalEncoder(handle_missing='value', handle_unknown='value')
        result = enc.fit_transform(train)
        original = enc.inverse_transform(result)

        pd.testing.assert_frame_equal(train, original)

    def test_inverse_transform_missing_return_nan(self):
        """Test the inverse transform with handle_missing='return_nan'.

        This should output the original data if the input data is inverse transformed.
        """
        train = pd.DataFrame({'city': ['chicago', np.nan]})

        enc = encoders.OrdinalEncoder(handle_missing='return_nan', handle_unknown='value')
        result = enc.fit_transform(train)
        original = enc.inverse_transform(result)

        pd.testing.assert_frame_equal(train, original)

    def test_inverse_transform_missing_and_unknown_return_nan(self):
        """Test the inverse transform with handle_missing and handle_unknown='return_nan'.

        This should raise a warning as the unknown category cannot be inverted.
        """
        train = pd.DataFrame({'city': ['chicago', np.nan]})
        test = pd.DataFrame({'city': ['chicago', 'los angeles']})

        enc = encoders.OrdinalEncoder(handle_missing='return_nan', handle_unknown='return_nan')
        enc.fit(train)
        result = enc.transform(test)

        message = (
            'inverse_transform is not supported because transform impute '
            'the unknown category nan when encode city'
        )

        with self.assertWarns(UserWarning, msg=message):
            enc.inverse_transform(result)

    def test_inverse_transform_handle_missing_value(self):
        """Test that the inverse transform works with handle_missing='value'."""
        train = pd.DataFrame({'city': ['chicago', np.nan]})
        enc = encoders.OrdinalEncoder(handle_missing='value', handle_unknown='return_nan')
        enc.fit(train)
        with self.subTest("Should treat unknown values as NaN values in the inverse."):
            test = pd.DataFrame({'city': ['chicago', 'los angeles']})
            result = enc.transform(test)
            original = enc.inverse_transform(result)
            pd.testing.assert_frame_equal(train, original)

        with self.subTest("Should treat unknown and NaN values as NaN in the inverse."):
            test = pd.DataFrame({'city': ['chicago', np.nan, 'los angeles']})
            expected = pd.DataFrame({'city': ['chicago', np.nan, np.nan]})
            result = enc.transform(test)
            original = enc.inverse_transform(result)
            pd.testing.assert_frame_equal(expected, original)

    def test_inverse_with_mapping(self):
        """Test that the inverse transform works with a custom mapping."""
        df = X.copy(deep=True)
        categoricals = [
            'unique_int',
            'unique_str',
            'invariant',
            'underscore',
            'none',
            'extra',
        ]
        mappings = {
            'as Series': [
                {
                    'col': c,
                    'mapping': pd.Series(data=range(len(df[c].unique())), index=df[c].unique()),
                    'data_type': X[c].dtype,
                }
                for c in categoricals
            ],
            'as Dict': [
                {'col': c, 'mapping': {k: idx for idx, k in enumerate(df[c].unique())}}
                for c in categoricals
            ],
        }
        for msg, mapping in mappings.items():
            with self.subTest(msg):
                df = X.copy(deep=True)
                enc = encoders.OrdinalEncoder(
                    cols=categoricals,
                    handle_unknown='value',
                    mapping=mapping,
                    return_df=True,
                )
                df[categoricals] = enc.fit_transform(df[categoricals])
                recovered = enc.inverse_transform(df[categoricals])
                pd.testing.assert_frame_equal(X[categoricals], recovered)

    def test_custom_mapping_missing_key_spellings(self):
        """A missing-value key in a supplied mapping matches missing values however it is spelled.

        The documented example uses ``None`` as the key. On pandas < 3 that key used to stay
        ``None`` in an object index and never matched NaN, so missing values were treated as
        unknown (-1) instead of getting the supplied code, unlike on pandas >= 3.
        """
        train = pd.DataFrame({'col1': ['a', 'b', np.nan, None, 'c']})
        expected = [1, 2, 0, 0, -1]
        for missing_key in [None, np.nan, pd.NA, float('nan')]:
            for as_series in [False, True]:
                with self.subTest(missing_key=missing_key, as_series=as_series):
                    col_mapping = {missing_key: 0, 'a': 1, 'b': 2}
                    if as_series:
                        col_mapping = pd.Series(col_mapping)
                    enc = encoders.OrdinalEncoder(mapping=[{'col': 'col1', 'mapping': col_mapping}])
                    out = enc.fit_transform(train)
                    self.assertListEqual(out['col1'].tolist(), expected)

    def test_validate_mapping(self):
        """Test that the mapping is validated correctly."""
        custom_mapping = [
            {
                'col': 'col1',
                'mapping': {np.nan: 0, 'a': 1, 'b': 2},
            },  # The mapping from the documentation
            {'col': 'col2', 'mapping': {np.nan: -3, 'x': 11, 'y': 2}},
        ]
        expected_valid_mapping = [
            {
                'col': 'col1',
                'mapping': pd.Series({np.nan: 0, 'a': 1, 'b': 2}),
            },  # The mapping from the documentation
            {'col': 'col2', 'mapping': pd.Series({np.nan: -3, 'x': 11, 'y': 2})},
        ]
        enc = encoders.OrdinalEncoder()
        actual_valid_mapping = enc._validate_supplied_mapping(custom_mapping)
        self.assertEqual(len(actual_valid_mapping), len(expected_valid_mapping))
        for idx in range(len(actual_valid_mapping)):
            self.assertEqual(actual_valid_mapping[idx]['col'], expected_valid_mapping[idx]['col'])
            pd.testing.assert_series_equal(
                actual_valid_mapping[idx]['mapping'], expected_valid_mapping[idx]['mapping']
            )


class TestOrdinalMutationHardening(TestCase):
    """Targeted tests for survivors of the mutation-testing campaign in ordinal."""

    def test_inverse_transform_round_trip_emits_no_warning_on_clean_data(self):
        """A clean fit/transform/inverse round trip must not emit any UserWarning.

        Kills ordinal.xǁOrdinalEncoderǁinverse_transform__mutmut_29 (UNKNOWN_SENTINEL
        equality flipped, warning on every clean row).
        """
        df = pd.DataFrame({'x': ['a', 'b', 'c'], 'num': [1.0, 2.0, 3.0]})
        encoder = encoders.OrdinalEncoder(cols=['x', 'num'])
        encoder.fit(df)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            restored = encoder.inverse_transform(encoder.transform(df))
        self.assertEqual(
            [], [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        )
        pd.testing.assert_frame_equal(df, restored)

    def test_inverse_transform_accepts_arraylike_input(self):
        """inverse_transform accepts the ndarray produced by return_df=False transforms.

        Kills ordinal.xǁOrdinalEncoderǁinverse_transform__mutmut_8 (columns=None for
        arraylike input).
        """
        df = pd.DataFrame({'x': ['a', 'b', 'c'], 'num': [1.5, 2.5, 3.5]})
        encoder = encoders.OrdinalEncoder(cols=['x', 'num'])
        encoder.fit(df)
        encoded_array = encoder.transform(df).to_numpy()
        restored = encoder.inverse_transform(encoded_array)
        pd.testing.assert_frame_equal(df, restored)

    def test_inverse_transform_does_not_mutate_encoded_input(self):
        """inverse_transform must not modify the encoded frame it receives.

        Kills the deep-copy mutants of ordinal.xǁOrdinalEncoderǁinverse_transform
        (mutmut_9/-11/-12/-13).
        """
        df = pd.DataFrame({'x': ['a', 'b', 'c']})
        encoder = encoders.OrdinalEncoder(cols=['x'])
        encoder.fit(df)
        encoded = encoder.transform(df)
        snapshot = encoded.copy()
        encoder.inverse_transform(encoded)
        pd.testing.assert_frame_equal(snapshot, encoded)

    def test_inverse_transform_warns_when_unknown_values_were_imputed(self):
        """Unknown values imputed by handle_unknown='value' must warn on inverse.

        Pins the warning contract next to the mixed-config guard mutants
        (ordinal inverse_transform mutmut_37 cluster).
        """
        train = pd.DataFrame({'x': ['a', 'b']})
        encoder = encoders.OrdinalEncoder(handle_unknown='value', handle_missing='return_nan')
        encoder.fit(train)
        result = encoder.transform(pd.DataFrame({'x': ['a', 'unseen']}))
        with self.assertWarns(UserWarning):
            encoder.inverse_transform(result)


@pytest.mark.skipif(not hasattr(pd.errors, 'Pandas4Warning'), reason='pandas without Pandas4Warning')
@pytest.mark.parametrize('encoder', [encoders.OrdinalEncoder, encoders.GrayEncoder])
def test_no_pandas4_warnings(encoder):
    """Fitting and transforming emits no pandas 4 deprecation warnings (issue #553)."""
    X = pd.DataFrame({'c': ['a', 'b', 'a', None], 'd': ['x', 'x', 'y', 'z']})
    with warnings.catch_warnings():
        warnings.simplefilter('error', pd.errors.Pandas4Warning)
        encoder().fit(X).transform(X)


def test_inverse_transform_before_fit_exact_message():
    enc = encoders.OrdinalEncoder(cols=['c'])
    with pytest.raises(
        ValueError,
        match=r'^Must train encoder before it can be used to inverse_transform data$',
    ):
        enc.inverse_transform(pd.DataFrame({'c': [1]}))


def test_inverse_transform_wrong_dimension_message():
    X = pd.DataFrame({'col1': ['a', 'b', 'c'], 'col2': ['x', 'y', 'x']})
    enc = encoders.OrdinalEncoder(cols=['col1', 'col2']).fit(X)
    bad = pd.DataFrame({'col1': [1], 'col2': [1], 'col3': [2]})
    with pytest.raises(
        ValueError,
        match=r'^Unexpected input dimension 3, expected 2$',
    ):
        enc.inverse_transform(bad)


def test_inverse_transform_wrong_dimension_with_drop_invariant_message():
    X = pd.DataFrame({'col1': ['a', 'b', 'c'], 'col2': ['x', 'y', 'x']})
    enc = encoders.OrdinalEncoder(cols=['col1', 'col2']).fit(X)
    enc.drop_invariant = True
    bad = pd.DataFrame({'col1': [1], 'col2': [1], 'col3': [2]})
    with pytest.raises(
        ValueError,
        match=r'^Unexpected input dimension 3, the attribute drop_invariant should be False when transforming the data$',
    ):
        enc.inverse_transform(bad)


def test_inverse_transform_roundtrip_multiple_columns():
    X = pd.DataFrame({
        'col1': ['a', 'b', 'c', 'a', 'b'],
        'col2': ['x', 'y', 'x', 'y', 'x'],
    })
    y = pd.Series([0, 1, 1, 0, 1])
    enc = encoders.OrdinalEncoder(cols=['col1', 'col2'])
    out = enc.fit_transform(X, y)
    back = enc.inverse_transform(out)
    pd.testing.assert_frame_equal(back, X)


def test_inverse_transform_return_ndarray():
    X = pd.DataFrame({'col1': ['a', 'b', 'c']})
    enc = encoders.OrdinalEncoder(cols=['col1'], return_df=False)
    out = enc.fit_transform(X)
    assert isinstance(out, np.ndarray)
    back = enc.inverse_transform(out)
    assert isinstance(back, np.ndarray)
    np.testing.assert_array_equal(back, X.to_numpy())


def test_inverse_transform_unknown_sentinel_warns():
    X = pd.DataFrame({'col1': ['a', 'b', 'c']})
    y = pd.Series([0, 1, 1])
    enc = encoders.OrdinalEncoder(cols=['col1'], handle_unknown='value')
    out = enc.fit_transform(X, y)
    unseen = out.iloc[[0]].copy()
    unseen['col1'] = util.UNKNOWN_SENTINEL
    with pytest.warns(UserWarning) as record:
        enc.inverse_transform(unseen)
    messages = [str(w.message) for w in record]
    assert messages == [
        'inverse_transform is not supported because transform impute '
        f'the unknown category {util.UNKNOWN_SENTINEL} when encode col1'
    ]


def test_inverse_transform_missing_no_warning_when_handle_missing_is_value():
    """With only handle_unknown set to 'return_nan', a missing value round-trip
    must not warn: the unsupported-combination warning requires BOTH settings
    to be 'return_nan'."""
    train = pd.DataFrame({'city': ['chicago', 'st louis', np.nan]})
    enc = encoders.OrdinalEncoder(
        cols=['city'], handle_unknown='return_nan', handle_missing='value'
    )
    result = enc.fit_transform(train)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        back = enc.inverse_transform(result)
    pd.testing.assert_frame_equal(back, train)


class TestOrdinalLargeIntegerCategories(TestCase):
    """Integer category labels beyond float64 precision keep their identity in the mapping."""

    def test_distinct_large_integer_categories_receive_distinct_codes(self):
        """Distinct labels beyond float64 precision get distinct ordinal codes."""
        labels = [2**60 + 1, 2**60 + 2, 2**60 + 3, 2**60 + 4]
        df = pd.DataFrame({'x': labels * 2})
        out = encoders.OrdinalEncoder(cols=['x']).fit_transform(df)
        self.assertEqual([1, 2, 3, 4] * 2, out['x'].tolist())

    def test_large_uint64_categories_receive_distinct_codes(self):
        """uint64 labels above the int64 range also keep distinct codes."""
        labels = [2**63 + 1, 2**63 + 2]
        df = pd.DataFrame({'x': pd.Series(labels, dtype='uint64')})
        out = encoders.OrdinalEncoder(cols=['x']).fit_transform(df)
        self.assertEqual([1, 2], out['x'].tolist())

    def test_inverse_transform_recovers_exact_large_integer_labels(self):
        """inverse_transform restores the exact original large integer labels."""
        labels = [2**60 + 1, 2**60 + 2, 2**60 + 3]
        df = pd.DataFrame({'x': labels})
        encoder = encoders.OrdinalEncoder(cols=['x'])
        restored = encoder.inverse_transform(encoder.fit_transform(df))
        self.assertEqual(labels, restored['x'].tolist())

    def test_large_integer_categories_with_missing_values_at_fit(self):
        """A missing row must not turn a fitted integer label into an unknown category."""
        cases = [('Int64', 2**53), ('UInt64', 2**63), (object, 2**60), ('category', 2**60)]
        for dtype, first in cases:
            with self.subTest(dtype=dtype):
                missing = np.nan if dtype is object else pd.NA
                labels = pd.Series([first, missing, first + 1, first], dtype=dtype)
                df = pd.DataFrame({'x': labels})
                encoder = encoders.OrdinalEncoder(cols=['x'])
                encoded = encoder.fit_transform(df)
                self.assertEqual([1, 3, 2, 1], encoded['x'].tolist())
                pd.testing.assert_frame_equal(encoder.inverse_transform(encoded), df)

    def test_transform_time_missing_uses_sentinel_code(self):
        """A transform-time missing value maps to the missing sentinel code."""
        labels = [2**60 + 1, 2**60 + 2]
        encoder = encoders.OrdinalEncoder(cols=['x'], handle_missing='value')
        encoder.fit(pd.DataFrame({'x': labels}))
        query = pd.DataFrame({'x': pd.Series([labels[0], pd.NA, labels[1]], dtype='Int64')})
        out = encoder.transform(query)
        self.assertEqual([1, util.MISSING_SENTINEL, 2], out['x'].tolist())

    def test_return_nan_missing_keeps_large_integer_identity(self):
        """handle_missing='return_nan' keeps large integer identity and returns NaN for missing."""
        labels = [2**60 + 1, 2**60 + 2]
        df = pd.DataFrame({'x': labels})
        encoder = encoders.OrdinalEncoder(cols=['x'], handle_missing='return_nan')
        out = encoder.fit_transform(df)
        self.assertEqual([1, 2], out['x'].tolist())
        query = pd.DataFrame({'x': pd.Series([pd.NA, labels[1]], dtype='Int64')})
        out = encoder.transform(query)
        self.assertTrue(pd.isna(out['x'].iloc[0]))
        self.assertEqual(2, out['x'].iloc[1])

    def test_supervised_encoders_accept_large_integer_categories(self):
        """Supervised encoders map each large integer label deterministically."""
        labels = [2**60 + 1, 2**60 + 2, 2**60 + 3, 2**60 + 4]
        X = pd.DataFrame({'x': labels * 3})
        y = pd.Series([0, 1, 1, 0] * 3)
        for name in (
            'TargetEncoder',
            'WOEEncoder',
            'MEstimateEncoder',
            'CatBoostEncoder',
            'QuantileEncoder',
            'JamesSteinEncoder',
            'GLMMEncoder',
            'SummaryEncoder',
        ):
            with self.subTest(encoder=name):
                cls = getattr(encoders, name, None)
                if cls is None:
                    continue
                encoder = cls(cols=['x'])
                out = encoder.fit_transform(X, y)
                if name == 'CatBoostEncoder':
                    out = encoder.transform(X)
                encoded = [c for c in out.columns if c == 'x' or c.startswith('x_')]
                self.assertTrue(encoded)
                per_label = out[encoded[0]].groupby(X['x'].to_numpy()).nunique().max()
                self.assertEqual(1, per_label)

    def test_target_encoder_keeps_large_integer_groups_distinct(self):
        """TargetEncoder keeps the per-label statistics of large integer groups distinct."""
        labels = [2**60 + 1, 2**60 + 2, 2**60 + 3, 2**60 + 4]
        X = pd.DataFrame({'x': labels * 3})
        y = pd.Series([0, 1, 2, 3] * 3)
        out = encoders.TargetEncoder(cols=['x']).fit_transform(X, y)
        self.assertEqual(4, out['x'].nunique())
