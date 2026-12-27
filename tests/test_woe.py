"""Unit tests for the Weight of Evidence encoder."""
from unittest import TestCase  # or `from unittest import ...` if on Python 3.4+

import category_encoders as encoders
import numpy as np
import pandas as pd
import pytest

import tests.helpers as th

np_X = th.create_array(n_rows=100)
np_X_t = th.create_array(n_rows=50, extras=True)
np_y = np.random.randn(np_X.shape[0]) > 0.5
np_y_t = np.random.randn(np_X_t.shape[0]) > 0.5
X = th.create_dataset(n_rows=100)
X_t = th.create_dataset(n_rows=50, extras=True)
y = pd.DataFrame(np_y)
y_t = pd.DataFrame(np_y_t)


class TestWeightOfEvidenceEncoder(TestCase):
    """Unit tests for the Weight of Evidence encoder."""

    def test_rejects_labels_other_than_zero_and_one(self):
        """Reject two numeric classes unless they are exactly zero and one."""
        X = pd.DataFrame({'cat': ['a', 'a', 'b', 'b']})
        for labels in ([-1, 1], [0, 2]):
            with (
                self.subTest(labels=labels),
                self.assertRaisesRegex(ValueError, r'values \{0, 1\}'),
            ):
                encoders.WOEEncoder(cols=['cat']).fit(X, labels * 2)

    def test_woe(self):
        """Test the Weight of Evidence encoder."""
        cols = [
            'unique_str',
            'underscore',
            'extra',
            'none',
            'invariant',
            'categorical',
            'na_categorical',
            'categorical_int',
        ]

        # balanced label with balanced features
        X_balanced = pd.DataFrame(data=['1', '1', '1', '2', '2', '2'], columns=['col1'])
        y_balanced = [True, False, True, False, True, False]
        enc = encoders.WOEEncoder()
        enc.fit(X_balanced, y_balanced)
        X1 = enc.transform(X_balanced)
        self.assertTrue(
            all(X1.sum() < 0.001),
            'When the class label is balanced, WoE should sum to 0 in each transformed column',
        )

        enc = encoders.WOEEncoder(cols=cols)
        enc.fit(X, np_y)
        X1 = enc.transform(X_t)
        th.verify_numeric(X1[cols])
        self.assertTrue(
            np.isfinite(X1[cols].to_numpy()).all(),
            'There must not be any nan, inf or -inf in the transformed columns',
        )
        self.assertEqual(len(list(X_t)), len(list(X1)), 'The count of attributes must not change')
        self.assertEqual(len(X_t), len(X1), 'The count of rows must not change')
        X2 = enc.transform(X_t, np_y_t)
        th.verify_numeric(X2)
        self.assertTrue(
            np.isfinite(X2[cols].to_numpy()).all(),
            'There must not be any nan, inf or -inf in the transformed columns',
        )
        self.assertEqual(len(list(X_t)), len(list(X2)), 'The count of attributes must not change')
        self.assertEqual(len(X_t), len(X2), 'The count of rows must not change')
        X3 = enc.transform(X, np_y)
        th.verify_numeric(X3)
        self.assertTrue(
            np.isfinite(X3[cols].to_numpy()).all(),
            'There must not be any nan, inf or -inf in the transformed columns',
        )
        self.assertEqual(len(list(X)), len(list(X3)), 'The count of attributes must not change')
        self.assertEqual(len(X), len(X3), 'The count of rows must not change')
        self.assertTrue(
            X3['unique_str'].var() < 0.001,
            'The unique string column must not be predictive of the label',
        )
        X4 = enc.fit_transform(X, np_y)
        th.verify_numeric(X4)
        self.assertTrue(
            np.isfinite(X4[cols].to_numpy()).all(),
            'There must not be any nan, inf or -inf in the transformed columns',
        )
        self.assertEqual(len(list(X)), len(list(X4)), 'The count of attributes must not change')
        self.assertEqual(len(X), len(X4), 'The count of rows must not change')
        self.assertTrue(
            X4['unique_str'].var() < 0.001,
            'The unique string column must not be predictive of the label',
        )

        enc = encoders.WOEEncoder()
        enc.fit(X, np_y)
        X1 = enc.transform(X_t)
        self.assertEqual(len(list(X_t)), len(list(X1)), 'The count of attributes must not change')
        self.assertEqual(len(X_t), len(X1), 'The count of rows must not change')
        th.verify_numeric(X1)
        X2 = enc.transform(X_t, np_y_t)
        th.verify_numeric(X2)
        self.assertEqual(len(list(X_t)), len(list(X2)), 'The count of attributes must not change')
        self.assertEqual(len(X_t), len(X2), 'The count of rows must not change')

        # seed
        enc = encoders.WOEEncoder(cols=cols, random_state=2001, randomized=True)
        enc.fit(X, np_y)
        X1 = enc.transform(X_t, np_y_t)
        X2 = enc.transform(X_t, np_y_t)
        self.assertTrue(X1.equals(X2), 'When the seed is given, the results must be identical')
        th.verify_numeric(X1)
        th.verify_numeric(X2)

        # invariant target
        y_invariant = [True, True, True, True, True, True]
        enc = encoders.WOEEncoder()
        with self.assertRaises(ValueError):
            enc.fit(X_balanced, y_invariant)

        # branch coverage unit tests - no cols
        enc = encoders.WOEEncoder(cols=[])
        enc.fit(X, np_y)
        self.assertTrue(enc.transform(X_t).equals(X_t))

        # missing values in the target
        y_missing = [True, True, None, True, True, True]
        enc = encoders.WOEEncoder()
        with self.assertRaises(ValueError):
            enc.fit(X_balanced, y_missing)

        # impute missing
        enc = encoders.WOEEncoder(handle_missing='return_nan')
        enc.fit(X, np_y)
        X1 = enc.transform(X_t)
        th.verify_numeric(X1)
        self.assertTrue(X1.isna().any(axis=None))
        self.assertEqual(len(list(X_t)), len(list(X1)), 'The count of attributes must not change')
        self.assertEqual(len(X_t), len(X1), 'The count of rows must not change')

        X2 = enc.transform(X_t, np_y_t)
        th.verify_numeric(X2)
        self.assertTrue(X1.isna().any(axis=None))
        self.assertEqual(len(list(X_t)), len(list(X2)), 'The count of attributes must not change')
        self.assertEqual(len(X_t), len(X2), 'The count of rows must not change')

    def test_ordinal_encoding_does_not_copy_twice(self):
        """WOE's ordinal encoding reuses the private copy made by the transformer API."""
        data = pd.DataFrame({'feature': ['a', 'b', 'a']})
        original = data.copy()
        encoder = encoders.WOEEncoder().fit(data, [0, 1, 0])

        working_copy = data.copy()
        result = encoder.ordinal_encoder._transform(working_copy)

        self.assertIs(result, working_copy)
        pd.testing.assert_frame_equal(data, original)

    def test_fit_does_not_mutate_input(self):
        """WOE fit leaves the caller's frame untouched."""
        data = pd.DataFrame({'feature': ['a', 'b', 'a', 'b'], 'numeric': [1.0, 2.0, 3.0, 4.0]})
        original = data.copy()

        encoders.WOEEncoder().fit(data, [0, 1, 0, 1])

        pd.testing.assert_frame_equal(data, original)

    def test_ordinal_helper_encoder_remains_fitted(self):
        """The internal ordinal encoder stays a fully fitted transformer."""
        data = pd.DataFrame({'feature': ['a', 'b', 'a', 'b']})
        encoder = encoders.WOEEncoder().fit(data, [0, 1, 0, 1])
        helper = encoder.ordinal_encoder

        self.assertEqual(helper.n_features_in_, data.shape[1])
        self.assertIsNotNone(helper.get_feature_names_out())
        expected = pd.DataFrame({'feature': [1, 2, 1, 2]})
        pd.testing.assert_frame_equal(helper.transform(data), expected)

    def test_transform_reuses_the_transformer_api_copy(self):
        """WOE's ordinal pass encodes the transformer-API copy in place (#503 contract)."""
        data = pd.DataFrame({'feature': ['a', 'b', 'a', 'b']})
        original = data.copy()
        seen = {}

        class SpyWOEEncoder(encoders.WOEEncoder):
            def _transform(self, X, y=None):
                seen['frame'] = X
                return super()._transform(X, y)

        result = SpyWOEEncoder().fit(data, [0, 1, 0, 1]).transform(data)

        self.assertIs(result, seen['frame'])
        pd.testing.assert_frame_equal(data, original)

    def test_expect_calculated_properly(self):
        """Test that the expected value for the following tests is calculated properly."""
        X = ['a', 'a', 'b', 'b']
        y = [1, 0, 0, 0]
        enc = encoders.WOEEncoder()

        result = enc.fit_transform(X, y)

        expected = pd.Series(
            [0.5108256237659906, 0.5108256237659906, -0.587786664902119, -0.587786664902119], name=0
        )
        pd.testing.assert_series_equal(expected, result[0])

    def test_handle_missing_value(self):
        """Test that missing values in the training set are encoded with the mean of the target."""
        with self.subTest("with NaN in the training set."):
            X = ['a', 'a', np.nan, np.nan]
            y = [1, 0, 0, 0]
            enc = encoders.WOEEncoder(handle_missing='value')

            result = enc.fit_transform(X, y)

            expected = pd.Series(
                [0.5108256237659906, 0.5108256237659906, -0.587786664902119, -0.587786664902119],
                name=0
            )
            pd.testing.assert_series_equal(expected, result[0])

        with self.subTest("without NaN in the training set."):
            X = ['a', 'a', 'b', 'b']
            y = [1, 0, 0, 0]
            test = ['a', np.nan]
            enc = encoders.WOEEncoder(handle_missing='value')

            enc.fit(X, y)
            result = enc.transform(test)

            expected = pd.Series([0.5108256237659906, 0], name=0)
            pd.testing.assert_series_equal(expected, result[0])

    def test_unknown_value_is_zero(self):
        """Test that unknown values are encoded with zero."""
        X = ['a', 'a', 'b', 'b']
        y = [1, 0, 0, 0]
        test = ['a', 'c']
        enc = encoders.WOEEncoder(handle_unknown='value')

        enc.fit(X, y)
        result = enc.transform(test)

        expected = pd.Series([0.5108256237659906, 0], name=0)
        pd.testing.assert_series_equal(expected, result[0])

    def test_regularization_must_be_finite_and_non_negative(self):
        """Negative or non-finite regularization silently yields NaN encodings.

        The regularized rates are (sum + r) / (total + 2r); r < 0 can make a
        rate negative or zero, so log(rate ratio) is NaN, and r = NaN/inf
        propagates NaN to every category. r = 0 stays allowed (documented:
        it may encounter division by zero for pure categories).
        """
        X = pd.DataFrame({'cat': ['a', 'a', 'b', 'b'] * 5})
        y = [1, 0, 0, 1] * 5
        for regularization in (-1, -0.5, float('nan'), float('inf')):
            with (
                self.subTest(regularization=regularization),
                self.assertRaisesRegex(ValueError, 'regularization'),
            ):
                encoders.WOEEncoder(cols=['cat'], regularization=regularization).fit(X, y)

        result = encoders.WOEEncoder(cols=['cat'], regularization=0).fit_transform(X, y)
        self.assertFalse(result['cat'].isna().any())


@pytest.mark.parametrize('repeats', [683, 22_000])
def test_half_precision_binary_target(repeats):
    """Counting 2,049 or 66,000 positives in float16 would round down or overflow."""
    X = pd.DataFrame({'group': np.tile(['a', 'a', 'b', 'b'], repeats)})
    y = np.tile([0, 1, 1, 1], repeats)
    query = pd.DataFrame({'group': ['a', 'b']})

    expected = encoders.WOEEncoder().fit(X, y).transform(query)
    actual = encoders.WOEEncoder().fit(X, y.astype(np.float16)).transform(query)

    np.testing.assert_allclose(actual, expected)
