"""Tests for quantile encoder."""

import unittest
from unittest.mock import patch

import category_encoders as encoders
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError


class TestQuantileEncoder(unittest.TestCase):
    """Tests for percentile encoder."""

    def setUp(self):
        """Create dataframe with categories and a target variable."""
        self.df = pd.DataFrame({'categories': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b']})
        self.target = np.array([1, 2, 0, 4, 5, 0, 6, 7])

    def test_median_works(self):
        """Test that median encoder works.

        Expected output of percentile 50 in df:
            - a median is 4 (a values are 1, 4, 6)
            - b median is 5 (b values are 2, 5, 7)
            - c median is 0 (c values are 0)
        """
        expected_output_median = pd.DataFrame({'categories': [4.0, 5, 0, 4, 5, 0, 4, 5]})

        pd.testing.assert_frame_equal(
            encoders.QuantileEncoder(quantile=0.5, m=0.0).fit_transform(self.df, self.target),
            expected_output_median,
        )

    def test_max_works(self):
        """Test that maximum (=percentile 100) encoder works.

        Expected output of percentile 100 in df:
            - a max is 6
            - b max is 7
            - c max is 0
        """
        expected_output_max = pd.DataFrame({'categories': [6.0, 7, 0, 6, 7, 0, 6, 7]})

        pd.testing.assert_frame_equal(
            encoders.QuantileEncoder(quantile=1, m=0.0).fit_transform(self.df, self.target),
            expected_output_max,
        )

    def test_new_category(self):
        """Test that unknown values are encoded with global mean.

        The global median of the target is 3. If new categories are passed to
        the transformer, then the output should be 3
        """
        transformer_median = encoders.QuantileEncoder(quantile=0.5, m=0.0)
        transformer_median.fit(self.df, self.target)

        new_df = pd.DataFrame({'categories': ['d', 'e']})

        new_medians = pd.DataFrame({'categories': [3.0, 3.0]})

        pd.testing.assert_frame_equal(transformer_median.transform(new_df), new_medians)

    def test_unique_column_collapses_to_prior(self):
        """Test that a fully unique (id-like) column encodes every category to the prior.

        With the default m=1.0, singleton levels used to blend their own target
        quantile 50/50 with the prior, which made id-like columns predictive of
        the label. See issue #327.
        """
        df = pd.DataFrame({'id': [f'row{i}' for i in range(6)]})
        target = np.array([1, 0, 1, 0, 1, 0])

        for quantile in [0.25, 0.5, 0.75]:
            enc = encoders.QuantileEncoder(quantile=quantile)
            result = enc.fit_transform(df, target)
            np.testing.assert_allclose(
                result['id'],
                np.quantile(target, quantile),
                err_msg=f'quantile={quantile}: a unique column must encode to the prior',
            )
            self.assertTrue(all(result.var() < 0.001))

    def test_unique_column_skips_group_quantiles(self):
        """Only the prior is needed for an identifier column, even with a missing ID."""
        X = pd.DataFrame({'id': ['b', 'a', None, 'c']})
        encoder = encoders.QuantileEncoder(quantile=0.25, handle_missing='return_nan')

        with patch('category_encoders.quantile_encoder.np.quantile', wraps=np.quantile) as quantile:
            encoded = encoder.fit_transform(X, [1, 2, 3, 4])

        quantile.assert_called_once()
        np.testing.assert_allclose(encoded['id'], [1.75, 1.75, np.nan, 1.75])

    def test_repeated_groups_use_a_single_numpy_quantile_for_the_prior(self):
        """Compute interpolated quantiles without calling NumPy once per category."""
        X = pd.DataFrame({'key': ['b', 'a', 'b', 'a', 'a', 'c']}, index=[7, 4, 5, 3, 6, 2])
        y = pd.Series([8, 3, 0, 7, 1, 9], index=X.index)
        encoder = encoders.QuantileEncoder(quantile=0.25, m=2)

        with patch('category_encoders.quantile_encoder.np.quantile', wraps=np.quantile) as quantile:
            result = encoder.fit_transform(X, y)

        quantile.assert_called_once()
        prior = np.quantile(y, 0.25)
        expected = {
            'a': (3 * 2 + 2 * prior) / 5,
            'b': (2 * 2 + 2 * prior) / 4,
            'c': (9 + 2 * prior) / 3,
        }
        pd.testing.assert_series_equal(result['key'], X['key'].map(expected))

    def test_column_with_repeated_categories_is_not_collapsed(self):
        """Test that the collapse changes outputs only for fully unique columns.

        The fixture mixes repeated levels with a singleton ('d', target 7).
        The column as a whole is not unique, so no level collapses to the
        prior 3.0: 'a', 'b' and 'c' keep their smoothed statistics and the
        singleton 'd' keeps its own smoothed value 5.0. See issue #327.
        """
        df = pd.DataFrame({'categories': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'd']})
        target = np.array([1, 2, 0, 4, 5, 0, 6, 7])
        expected_output = pd.DataFrame(
            {'categories': [3.75, 10 / 3, 1.0, 3.75, 10 / 3, 1.0, 3.75, 5.0]}
        )

        pd.testing.assert_frame_equal(
            encoders.QuantileEncoder(quantile=0.5).fit_transform(df, target),
            expected_output,
        )

    def test_m_still_controls_shrinkage_after_collapse(self):
        """Test that m keeps controlling shrinkage for non-unique columns.

        A large m pulls every level of a repeated-category column close to
        the prior (3.0 for this fixture).
        """
        result = encoders.QuantileEncoder(quantile=0.5, m=1000).fit_transform(self.df, self.target)

        np.testing.assert_allclose(result['categories'], 3.0, atol=0.01)


class TestSummaryEncoder(unittest.TestCase):
    """Tests for summary encoder."""

    def setUp(self):
        """Create dataframe with categories and a target variable."""
        self.df = pd.DataFrame({'categories': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b']})
        self.target = np.array([1, 2, 0, 4, 5, 0, 6, 7])
        self.col = 'categories'

    def assert_same_quantile(self, quantile):
        """Check the summary encoder with a single quantile coincides with the quantile encoder."""
        quantile_results = encoders.QuantileEncoder(
            cols=[self.col], quantile=quantile
        ).fit_transform(self.df, self.target)

        summary_results = encoders.SummaryEncoder(
            cols=[self.col], quantiles=[quantile]
        ).fit_transform(self.df, self.target)

        percentile = round(quantile * 100)
        col_name = str(self.col) + '_' + str(percentile)
        np.testing.assert_allclose(
            quantile_results[self.col].values,
            summary_results[col_name].values,
        )

    def test_several_quantiles(self):
        """Check that all quantiles of the QE are in the summary encoder."""
        for quantile in [0.1, 0.5, 0.9]:
            self.assert_same_quantile(quantile)

    def test_several_quantiles_reverse(self):
        """Check that all quantiles of summary encoder are in the quantile encoder."""
        quantile_list = [0.2, 0.1, 0.8]

        summary_results = encoders.SummaryEncoder(
            cols=[self.col], quantiles=quantile_list
        ).fit_transform(self.df, self.target)

        for quantile in quantile_list:
            quantile_results = encoders.QuantileEncoder(
                cols=[self.col], quantile=quantile
            ).fit_transform(self.df, self.target)

            percentile = round(quantile * 100)
            col_name = str(self.col) + '_' + str(percentile)

            np.testing.assert_allclose(
                quantile_results[self.col].values,
                summary_results[col_name].values,
            )

    def test_quantile_names_colliding_with_passthrough_columns(self):
        """Neither the first nor a later quantile should shadow an existing feature."""
        X = pd.DataFrame(
            {
                'city': ['a', 'a', 'b', 'b'],
                'city_25': [8, 9, 8, 7],
                'city_25#': [101, 102, 103, 104],
                'city_75': [10, 20, 30, 40],
            },
            index=[3, 1, 3, 2],
        )
        expected = X.drop(columns='city')
        expected.insert(0, 'city_25##', [1.0, 1.0, 5.0, 5.0])
        expected.insert(1, 'city_75#', [3.0, 3.0, 7.0, 7.0])
        encoder = encoders.SummaryEncoder(cols=['city'], m=0)
        result = encoder.fit_transform(X, [0, 4, 4, 8])

        pd.testing.assert_frame_equal(result, expected)
        np.testing.assert_array_equal(encoder.get_feature_names_out(), expected.columns)
        pd.testing.assert_frame_equal(encoder.transform(X.iloc[::-1]), expected.iloc[::-1])

    def test_set_output(self):
        """SummaryEncoder supports set_output, also inside scikit-learn compositions."""
        X = self.df.assign(num=np.arange(len(self.df), dtype=float))
        X.index = X.index + 10

        encoder = encoders.SummaryEncoder(cols=[self.col], return_df=False)
        encoder.set_output(transform='pandas')
        result = encoder.fit_transform(X, self.target)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertListEqual(list(result.columns), list(encoder.get_feature_names_out()))
        pd.testing.assert_index_equal(result.index, X.index)

        encoder.set_output(transform='default')
        self.assertIsInstance(encoder.transform(X), np.ndarray)

        transformer = ColumnTransformer(
            [('summary', encoders.SummaryEncoder(), [self.col])], remainder='passthrough'
        ).set_output(transform='pandas')
        result = transformer.fit_transform(X, self.target)
        self.assertListEqual(
            list(result.columns),
            ['summary__categories_25', 'summary__categories_75', 'remainder__num'],
        )

    def test_transform_ndarray_matches_dataframe_after_dataframe_fit(self):
        """Fit on a DataFrame, then transform(ndarray) equals transform(DataFrame) (GH #406)."""
        X = pd.DataFrame(
            {
                'str_col': ['a', 'b', 'c', 'a', 'b', 'c'],
                'cat_col': pd.Categorical(['x', 'y', 'x', 'z', 'y', 'z']),
                'num_col': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        y = pd.Series([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
        queries = pd.DataFrame(
            {
                'str_col': ['a', 'new', None],
                'cat_col': ['x', 'new', None],
                'num_col': [1.0, 2.0, 3.0],
            }
        )
        encoder = encoders.SummaryEncoder().fit(X, y)
        for values in (X, queries):
            pd.testing.assert_frame_equal(
                encoder.transform(values.to_numpy()), encoder.transform(values), check_dtype=False
            )

    def test_transform_ndarray_with_wrong_width_raises(self):
        """Arraylike input keeps the strict positional width check."""
        encoder = encoders.SummaryEncoder().fit(self.df, self.target)
        with self.assertRaisesRegex(ValueError, 'Unexpected input dimension'):
            encoder.transform(np.zeros((2, 3)))

    def test_drop_cols_lists_each_invariant_column_once_across_refits(self):
        """drop_cols names each dropped column once, however many quantiles or fits."""
        X = pd.DataFrame({'a': ['x', 'y', 'x', 'y'], 'c': ['k', 'k', 'k', 'k']})
        y = pd.Series([1.0, 2.0, 3.0, 4.0])
        encoder = encoders.SummaryEncoder(
            cols=['a', 'c'], drop_invariant=True, quantiles=[0.25, 0.75]
        )
        encoder.fit(X, y)
        self.assertEqual(encoder.drop_cols, ['c'])
        encoder.fit(X, y)
        self.assertEqual(encoder.drop_cols, ['c'])

    def test_bad_handle_strategy_error_names_summary_encoder(self):
        """A bad handle_missing or handle_unknown is reported for SummaryEncoder."""
        for param in ('handle_missing', 'handle_unknown'):
            with self.subTest(param=param):
                encoder = encoders.SummaryEncoder(**{param: 'bogus'})
                with self.assertRaisesRegex(
                    ValueError, f'Unexpected {param} value .bogus. for SummaryEncoder'
                ):
                    encoder.fit(self.df, self.target)


class TestSummaryEncoderHardening(unittest.TestCase):
    """Hardening tests for SummaryEncoder mutation survivors."""

    def setUp(self):
        """Shared six-row fixture with three categories and a float target."""
        self.df = pd.DataFrame({'c': ['a', 'a', 'b', 'b', 'c', 'c']})
        self.target = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    def test_fit_transform_matches_fit_then_transform_with_target(self):
        """fit_transform must pass the target through to transform.

        Mutant in category_encoders/quantile_encoder.py::SummaryEncoder
        fit_transform (transform(X, None)) drops y, silently producing
        unsupervised output instead of the fit-then-transform result.
        """
        fit_transform_out = encoders.SummaryEncoder(quantiles=[0.25, 0.75]).fit_transform(
            self.df, self.target
        )
        encoder = encoders.SummaryEncoder(quantiles=[0.25, 0.75])
        encoder.fit(self.df, self.target)
        transform_out = encoder.transform(self.df, self.target)
        pd.testing.assert_frame_equal(fit_transform_out, transform_out)

    def test_get_feature_names_in_requires_fit(self):
        """get_feature_names_in before fit raises NotFittedError.

        Mutant dropping the getattr default in get_feature_names_in turns
        the documented NotFittedError into a bare AttributeError.
        """
        encoder = encoders.SummaryEncoder(quantiles=[0.25, 0.75])
        with self.assertRaises(NotFittedError):
            encoder.get_feature_names_in()

    def test_feature_names_out_is_object_array(self):
        """Feature names come back as an object-dtype numpy array.

        Mutant np.array(out_feats, dtype=object) -> dtype=None returns a
        '<U...' unicode array instead of object dtype.
        """
        encoder = encoders.SummaryEncoder(quantiles=[0.25, 0.75]).fit(self.df, self.target)
        names = encoder.get_feature_names_out()
        self.assertIsInstance(names, np.ndarray)
        self.assertEqual(names.dtype, object)

    def test_transform_before_fit_raises_notfittederror(self):
        """Unfitted transform raises NotFittedError like the BaseEncoder contract.

        SummaryEncoder raises NotFittedError (a ValueError subclass), so callers
        catching the old bare ValueError keep working.
        """
        with self.assertRaises(NotFittedError):
            encoders.SummaryEncoder(quantiles=[0.25, 0.75]).transform(self.df)
