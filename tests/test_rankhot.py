"""Tests for the RankHotEncoder."""
from unittest import TestCase

import category_encoders as encoders
import numpy as np
import pandas as pd

import tests.helpers as th

np_X = th.create_array(n_rows=100)
np_X_t = th.create_array(n_rows=50, extras=True)
np_y = np.random.randn(np_X.shape[0]) > 0.5
np_y_t = np.random.randn(np_X_t.shape[0]) > 0.5
X = th.create_dataset(n_rows=100)
X_t = th.create_dataset(n_rows=50, extras=True)
y = pd.DataFrame(np_y)
y_t = pd.DataFrame(np_y_t)


class TestRankHotEncoder(TestCase):
    """Tests for the RankHotEncoder."""

    def test_handle_nan_value(self):
        """Test that the NaN values are handled correctly."""
        # @ToDo this test rather checks the behaviour of handle_unknown than handle_missing.
        enc = encoders.RankHotEncoder(handle_unknown='value', cols=['none'])
        enc.fit(X)
        t_f = enc.transform(X)
        inv_tf = enc.inverse_transform(t_f)
        self.assertEqual(t_f.shape[1] - (X.shape[1] - 1), len(X.none.unique()))
        self.assertTupleEqual(inv_tf.shape, X.shape)

    def test_handle_pandas_categorical(self):
        """Test that the RankHotEncoder works with pandas Categorical data."""
        enc = encoders.RankHotEncoder(cols=['categorical'])
        enc.fit(X)
        t_f = enc.transform(X)
        inv_tf = enc.inverse_transform(t_f)
        self.assertEqual(t_f.shape[1] - (X.shape[1] - 1), len(X.categorical.unique()))
        self.assertTupleEqual(inv_tf.shape, X.shape)

    def test_na_categorical(self):
        """Test also NAs on pandas categorical are handled correctly."""
        enc = encoders.RankHotEncoder(handle_unknown='value', cols=['na_categorical'])
        enc.fit(X)
        t_f = enc.transform(X)
        inv_tf = enc.inverse_transform(t_f)
        self.assertTupleEqual(inv_tf.shape, X.shape)

    def test_unknown_value(self):
        """Test that the extra columns are handled correctly."""
        train = pd.DataFrame({'city': ['chicago', 'st louis', 'chicago', 'st louis']})
        test = pd.DataFrame({'city': ['chicago', 'los angeles']})
        enc = encoders.RankHotEncoder(handle_unknown='value')
        train_out = enc.fit_transform(train)
        expected_mapping = pd.DataFrame(
            [
                [1, 0],
                [1, 1],
            ],
            columns=['city_1', 'city_2'],
            index=[1, 2],
        )
        expected_out_train = pd.DataFrame(
            [
                [1, 0],
                [1, 1],
                [1, 0],
                [1, 1],
            ],
            columns=['city_1', 'city_2'],
        )
        expected_out_test = pd.DataFrame(
            [
                [1, 0],
                [0, 0],
            ],
            columns=['city_1', 'city_2'],
        )
        pd.testing.assert_frame_equal(train_out, expected_out_train)
        pd.testing.assert_frame_equal(
            enc.mapping[0]['mapping'], expected_mapping, check_dtype=False
        )
        t_f = enc.transform(test)
        pd.testing.assert_frame_equal(t_f, expected_out_test)
        inv_tf = enc.inverse_transform(t_f)
        expected_inverse_test = pd.DataFrame({'city': ['chicago', np.nan]})
        th.verify_inverse_transform(expected_inverse_test, inv_tf)

    def test_invariant(self):
        """Test that the invariant columns are dropped."""
        enc = encoders.RankHotEncoder(cols=['invariant'], drop_invariant=True)
        enc.fit(X)
        self.assertFalse(any(c.startswith('invariant') for c in enc.feature_names_out_))
        self.assertTrue(any(c.startswith('invariant') for c in enc.invariant_cols))

    def test_categorical_naming(self):
        """Test that the categorical names are used in the output."""
        train = pd.DataFrame({'city': ['chicago', 'st louis']})
        enc = encoders.RankHotEncoder(use_cat_names=True)
        enc.fit(train)
        tf = enc.transform(train)
        self.assertListEqual(['city_chicago', 'city_st louis'], list(tf.columns))

    def test_rank_names_avoid_other_input_columns(self):
        """Rank columns must not shadow another encoded input or a passthrough column."""
        for use_cat_names, name in [(False, 'grade_1'), (True, 'grade_A')]:
            with self.subTest(use_cat_names=use_cat_names):
                df = pd.DataFrame(
                    {'grade': ['A', 'B'], name: ['low', 'high'], name + '#': [10, 20]}
                )
                enc = encoders.RankHotEncoder(cols=['grade', name], use_cat_names=use_cat_names)
                encoded = enc.fit_transform(df)

                self.assertEqual(encoded.columns[0], name + '##')
                pd.testing.assert_series_equal(encoded[name + '#'], df[name + '#'])
                np.testing.assert_array_equal(enc.get_feature_names_out(), encoded.columns)
                pd.testing.assert_frame_equal(enc.inverse_transform(encoded), df)

    def test_inverse_transform(self):
        """Test that the inverse transform is the inverse of the transform."""
        enc = encoders.RankHotEncoder(verbose=1)
        enc.fit(X)
        t_f = enc.transform(X)
        inv_tf = enc.inverse_transform(t_f)
        th.verify_inverse_transform(X, inv_tf)

    def test_inverse_transform_arraylike(self):
        """Inverse transform accepts the ndarray produced by ``return_df=False``."""
        df = pd.DataFrame(
            {'a': ['x', 'y', 'z', 'x'], 'b': ['p', 'q', 'p', 'r'], 'keep': [1, 2, 3, 4]}
        )
        enc = encoders.RankHotEncoder(cols=['a', 'b'], return_df=False)
        encoded = enc.fit_transform(df)
        self.assertIsInstance(encoded, np.ndarray)
        restored = enc.inverse_transform(encoded)
        self.assertIsInstance(restored, np.ndarray)
        np.testing.assert_array_equal(restored, df.to_numpy())
        restored_list = enc.inverse_transform(encoded.tolist())
        self.assertIsInstance(restored_list, np.ndarray)
        np.testing.assert_array_equal(restored_list, df.to_numpy())

    def test_inverse_transform_cols_not_in_frame_order(self):
        """Inverse transform restores every column when cols differ from the frame order."""
        df = pd.DataFrame(
            {'a': ['x', 'y', 'z', 'x'], 'b': ['p', 'q', 'p', 'r'], 'keep': [1, 2, 3, 4]}
        )
        enc = encoders.RankHotEncoder(cols=['b', 'a'])
        restored = enc.inverse_transform(enc.fit_transform(df))
        pd.testing.assert_frame_equal(restored, df)

    def test_order(self):
        """Test that the mapping is independent of the order of the input data.

        Since RankHotEncoding respects the order in ordinal variables,
        the mapping should be independent of input order
        """
        train_order_1 = pd.DataFrame(
            {'grade': ['B', 'A', 'C', 'F', 'D', 'C', 'F', 'D'], 'ord_var': [1, 3, 2, 2, 2, 1, 3, 1]}
        )
        train_order_2 = pd.DataFrame(
            {'grade': ['A', 'D', 'C', 'B', 'C', 'F', 'F', 'D'], 'ord_var': [3, 1, 2, 2, 2, 1, 3, 1]}
        )
        enc = encoders.RankHotEncoder(cols=['grade', 'ord_var'])
        enc.fit(train_order_1)
        mapping_order_1 = enc.ordinal_encoder.mapping
        enc.fit(train_order_2)
        mapping_order_2 = enc.ordinal_encoder.mapping
        for m1, m2 in zip(mapping_order_1, mapping_order_2, strict=False):
            self.assertEqual(m1['col'], m2['col'])
            pd.testing.assert_series_equal(m1['mapping'], m2['mapping'])

    def test_handle_missing_ignore(self):
        """handle_missing='ignore' should zero-fill a missing value, adding no rank column."""
        train = pd.DataFrame({'grade': ['A', 'B', 'C', np.nan]})

        with_missing = encoders.RankHotEncoder(handle_missing='ignore').fit_transform(train)
        without_missing = encoders.RankHotEncoder(handle_missing='ignore').fit_transform(
            train.dropna()
        )

        self.assertListEqual(list(with_missing.columns), list(without_missing.columns))
        self.assertTrue((with_missing.iloc[3] == 0).all())

    def test_handle_missing_ignore_inverse_transform(self):
        """A missing value zero-filled by 'ignore' round-trips through inverse_transform."""
        train = pd.DataFrame({'grade': ['A', 'B', 'C', np.nan]})
        enc = encoders.RankHotEncoder(handle_missing='ignore')
        encoded = enc.fit_transform(train)
        decoded = enc.inverse_transform(encoded)

        self.assertTrue(pd.isna(decoded['grade'].iloc[3]))
        pd.testing.assert_series_equal(
            decoded['grade'].iloc[:3], train['grade'].iloc[:3], check_dtype=False
        )

    def test_handle_missing_value_still_gets_own_column(self):
        """handle_missing='value' (default) still gives a fit-time missing its own category."""
        train = pd.DataFrame({'grade': ['A', 'B', 'C', np.nan]})

        with_missing = encoders.RankHotEncoder(handle_missing='value').fit_transform(train)
        without_missing = encoders.RankHotEncoder(handle_missing='value').fit_transform(
            train.dropna()
        )

        self.assertEqual(len(with_missing.columns), len(without_missing.columns) + 1)

    def test_handle_missing_return_nan_omits_sentinel_column(self):
        """handle_missing='return_nan' does not add a rank column for the missing sentinel."""
        train = pd.DataFrame({'grade': ['A', 'B']})
        test = pd.DataFrame({'grade': ['A', 'B', np.nan]})

        enc = encoders.RankHotEncoder(handle_missing='return_nan')
        enc.fit(train)
        out = enc.transform(test)

        self.assertListEqual(list(out.columns), ['grade_1', 'grade_2'])
        np.testing.assert_array_equal(out.iloc[0].to_numpy(), [1.0, 0.0])
        np.testing.assert_array_equal(out.iloc[1].to_numpy(), [1.0, 1.0])
        self.assertTrue(out.iloc[2].isna().all())

        enc_named = encoders.RankHotEncoder(handle_missing='return_nan', use_cat_names=True)
        out_named = enc_named.fit_transform(train)
        self.assertListEqual(list(out_named.columns), ['grade_A', 'grade_B'])

    def test_handle_missing_ignore_with_unknown_return_nan(self):
        """handle_missing='ignore' zero-fills NaN even when handle_unknown='return_nan'."""
        train = pd.DataFrame({'grade': ['A', 'B', np.nan]})
        test = pd.DataFrame({'grade': ['A', 'unseen', np.nan]})

        enc = encoders.RankHotEncoder(handle_missing='ignore', handle_unknown='return_nan')
        enc.fit(train)
        out = enc.transform(test)

        np.testing.assert_array_equal(out.iloc[0].to_numpy(), [1.0, 0.0])
        self.assertTrue(out.iloc[1].isna().all())
        np.testing.assert_array_equal(out.iloc[2].to_numpy(), [0.0, 0.0])

    def test_handle_missing_value_clean_fit_with_unknown_return_nan(self):
        """Unseen NaN with handle_missing='value' zero-fills when handle_unknown='return_nan'."""
        train = pd.DataFrame({'grade': ['A', 'B']})
        test = pd.DataFrame({'grade': ['A', 'unseen', np.nan]})

        enc = encoders.RankHotEncoder(handle_missing='value', handle_unknown='return_nan')
        enc.fit(train)
        out = enc.transform(test)

        np.testing.assert_array_equal(out.iloc[0].to_numpy(), [1.0, 0.0])
        self.assertTrue(out.iloc[1].isna().all())
        np.testing.assert_array_equal(out.iloc[2].to_numpy(), [0.0, 0.0])

    def test_all_missing_column_has_no_rank_columns(self):
        """A column without categories is dropped by transform and restored by its inverse."""
        train = pd.DataFrame(
            {'city': [np.nan, np.nan], 'id': [11, 12], 'grade': ['A', 'B']}, index=[7, 3]
        )
        for policy in ('return_nan', 'ignore'):
            with self.subTest(handle_missing=policy):
                enc = encoders.RankHotEncoder(cols=['grade', 'city'], handle_missing=policy)
                out = enc.fit_transform(train)

                self.assertListEqual(list(out.columns), ['id', 'grade_1', 'grade_2'])
                self.assertListEqual(list(enc.get_feature_names_out()), list(out.columns))
                pd.testing.assert_frame_equal(enc.inverse_transform(out), train)

    def test_all_missing_column_does_not_leak_ordinal_codes(self):
        """A value first seen at transform does not show up as the unknown code -1."""
        train = pd.DataFrame({'city': [None, None], 'grade': ['A', 'B']})
        test = pd.DataFrame({'city': ['unseen', None], 'grade': ['A', 'B']})

        enc = encoders.RankHotEncoder(cols=['city', 'grade'], handle_missing='return_nan')
        out = enc.fit(train).transform(test)
        self.assertListEqual(list(out.columns), ['grade_1', 'grade_2'])

        enc.set_params(handle_unknown='error')
        with self.assertRaises(ValueError):
            enc.fit(train).transform(test)

    def test_only_missing_columns(self):
        """Keep the index when none of the input columns produce rank columns."""
        train = pd.DataFrame({'a': [np.nan, np.nan], 'b': [np.nan, np.nan]}, index=[3, 7])
        enc = encoders.RankHotEncoder(cols=['b', 'a'], handle_missing='return_nan')
        out = enc.fit_transform(train)
        self.assertEqual(out.shape, (2, 0))
        pd.testing.assert_frame_equal(enc.inverse_transform(out), train)


class TestRankHotHardening(TestCase):
    """Hardening tests for RankHotEncoder mutation survivors."""

    def test_inverse_round_trip_preserves_values_and_input(self):
        """Inverse rank-hot output restores the original frame, input untouched.

        Mutants category_encoders/rankhot.py::_create_dataframe mutmut_3/5/6
        (dropping the encoded data or its column names) corrupt the restored
        frame, and the input frame must stay unmodified.
        """
        df = pd.DataFrame({'x': ['a', 'b', 'c', 'a'], 'keep': [1, 2, 3, 4]})
        enc = encoders.RankHotEncoder()
        enc.fit(df)
        encoded = enc.transform(df)
        snapshot = encoded.copy(deep=True)
        restored = enc.inverse_transform(encoded)
        pd.testing.assert_frame_equal(restored, df)
        pd.testing.assert_frame_equal(encoded, snapshot)

    def test_unknown_rank_row_decodes_to_nan(self):
        """An all-zero rank block decodes to NaN, not zero and not None.

        Mutants category_encoders/rankhot.py::inverse_transform mutmut_50
        (any(x == 0) -> any(x != 0)) and mutmut_52 (np.nan -> None) break the
        unknown-value decoding: a NaN fails an equality check with itself,
        while 0 and None do not.
        """
        df = pd.DataFrame({'x': ['a', 'b', 'c', 'a']})
        enc = encoders.RankHotEncoder()
        enc.fit(df)
        encoded = enc.transform(df)
        block_cols = [c for c in encoded.columns if c.startswith('x_')]
        unknown = encoded.iloc[[0]].copy()
        unknown[block_cols] = 0
        restored = enc.inverse_transform(unknown)
        self.assertNotEqual(restored['x'].iloc[0], restored['x'].iloc[0])

    def test_transform_empty_frame(self):
        """Transforming a frame with no rows returns an empty frame with the encoded columns."""
        df = pd.DataFrame({'x': ['a', 'b', 'c', 'a'], 'y': ['p', 'q', 'p', 'q']})
        enc = encoders.RankHotEncoder(cols=['x', 'y'])
        enc.fit(df)
        expected_columns = enc.transform(df).columns
        encoded = enc.transform(df.iloc[:0])
        self.assertEqual(len(encoded), 0)
        self.assertListEqual(list(encoded.columns), list(expected_columns))
