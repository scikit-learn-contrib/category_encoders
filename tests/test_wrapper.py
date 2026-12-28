"""Tests for the wrapper module."""

from unittest import TestCase

import category_encoders as encoders
import numpy as np
import pandas as pd
from category_encoders.wrapper import NestedCVWrapper, PolynomialWrapper
from sklearn import config_context
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

import tests.helpers as th


class TestMultiClassWrapper(TestCase):
    """Tests for the PolynomialWrapper class."""

    def test_invariance_to_data_types(self):
        """Test that the wrapper is invariant to data types."""
        x = np.array(
            [
                ['a', 'b', 'c'],
                ['a', 'b', 'c'],
                ['b', 'b', 'c'],
                ['b', 'b', 'b'],
                ['b', 'b', 'b'],
                ['a', 'b', 'a'],
            ]
        )
        y = [1, 2, 3, 3, 3, 3]
        wrapper = PolynomialWrapper(encoders.TargetEncoder())
        result = wrapper.fit_transform(x, y)
        th.verify_numeric(result)

        x = pd.DataFrame(
            [
                ['a', 'b', 'c'],
                ['a', 'b', 'c'],
                ['b', 'b', 'c'],
                ['b', 'b', 'b'],
                ['b', 'b', 'b'],
                ['a', 'b', 'a'],
            ],
            columns=['f1', 'f2', 'f3'],
        )
        y = ['bee', 'cat', 'dog', 'dog', 'dog', 'dog']
        wrapper = PolynomialWrapper(encoders.TargetEncoder())
        result2 = wrapper.fit_transform(x, y)

        self.assertTrue(
            (result.to_numpy() == result2.to_numpy()).all(),
            'The content should be the same regardless whether we pass Numpy or Pandas data type.',
        )

    def test_drop_invariant_per_class(self):
        """A column can be predictive for only one of the binary targets."""
        x = pd.DataFrame({'store': ['A'] * 3 + ['B'] * 3, 'amount': range(6)})
        y = ['red', 'green', 'red', 'blue', 'green', 'blue']
        wrapper = PolynomialWrapper(encoders.MEstimateEncoder(m=1, drop_invariant=True))

        # Both stores have the same rate for green, but only B has blue sales.
        expected = pd.DataFrame({'amount': range(6), 'store_blue': [1 / 12] * 3 + [7 / 12] * 3})
        pd.testing.assert_frame_equal(wrapper.fit_transform(x, y), expected)
        pd.testing.assert_frame_equal(wrapper.transform(x.iloc[:2]), expected.iloc[:2])

    def test_transform_only_selected(self):
        """Test that the wrapper only transforms the selected columns."""
        x = pd.DataFrame(
            [
                ['a', 'b', 'c'],
                ['a', 'a', 'c'],
                ['b', 'a', 'c'],
                ['b', 'c', 'b'],
                ['b', 'b', 'b'],
                ['a', 'b', 'a'],
            ],
            columns=['f1', 'f2', 'f3'],
        )
        y = ['bee', 'cat', 'dog', 'dog', 'dog', 'dog']
        wrapper = PolynomialWrapper(encoders.LeaveOneOutEncoder(cols=['f2']))

        # combination fit() + transform()
        wrapper.fit(x, y)
        result = wrapper.transform(x, y)
        self.assertEqual(
            len(result.columns),
            4,
            'We expect 2 untouched features + f2 target encoded into 2 features',
        )

        # directly fit_transform()
        wrapper = PolynomialWrapper(encoders.LeaveOneOutEncoder(cols=['f2']))
        result2 = wrapper.fit_transform(x, y)
        self.assertEqual(
            len(result2.columns),
            4,
            'We expect 2 untouched features + f2 target encoded into 2 features',
        )

        pd.testing.assert_frame_equal(result, result2)

    def test_encoders_that_rename_columns(self):
        """Encoders whose output columns are not named like the input columns work too."""
        x = pd.DataFrame(
            {
                'size': ['s', 'm', 's', 'l', 'm', 'l', 's', 'm'],
                'price': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                'color': ['r', 'r', 'g', 'g', 'r', 'g', 'g', 'r'],
            }
        )
        y = pd.Series(['a', 'b', 'c', 'a', 'b', 'c', 'c', 'a'])
        for encoder, columns in [
            (
                encoders.SummaryEncoder(cols=['size', 'color'], quantiles=[0.25, 0.75]),
                ['size_25', 'size_75', 'color_25', 'color_75'],
            ),
            (
                encoders.TargetEncoder(cols=['color'], composite_cols=[('size', 'color')]),
                ['size|color'],
            ),
        ]:
            with self.subTest(encoder=type(encoder).__name__):
                wrapper = PolynomialWrapper(encoder)
                result = wrapper.fit_transform(x, y)

                expected = {'price': x['price']}
                for label in ['b', 'c']:
                    binary = clone(encoder).fit(x, (y == label).astype(int)).transform(x)
                    expected.update({f'{col}_{label}': binary[col] for col in columns})
                self.assertCountEqual(result.columns, expected)
                pd.testing.assert_frame_equal(
                    result, pd.DataFrame(expected)[result.columns], check_dtype=False
                )
                pd.testing.assert_frame_equal(wrapper.transform(x.iloc[:3]), result.iloc[:3])

    def test_extra_columns_pass_through(self):
        """Columns unseen at fit are passed through once, not encoded per class."""
        X = pd.DataFrame({'c': ['a', 'b', 'c', 'a', 'b', 'c']})
        y = pd.Series(['x', 'y', 'z', 'x', 'y', 'z'])
        wrapper = PolynomialWrapper(encoders.TargetEncoder()).fit(X, y)
        result = wrapper.transform(X.assign(extra=1))
        self.assertListEqual(list(result.columns), ['extra', 'c_y', 'c_z'])

    def test_refit_stateless(self):
        """Test that when the encoder is fitted multiple times no old state is carried."""
        x = pd.DataFrame(
            [
                ['a', 'b', 'c'],
                ['a', 'b', 'c'],
                ['b', 'b', 'c'],
                ['b', 'b', 'b'],
                ['b', 'b', 'b'],
                ['a', 'b', 'a'],
            ],
            columns=['f1', 'f2', 'f3'],
        )
        y1 = ['bee', 'cat', 'dog', 'dog', 'dog', 'dog']
        y2 = ['bee', 'cat', 'duck', 'duck', 'duck', 'duck']
        wrapper = PolynomialWrapper(encoders.TargetEncoder())
        _ = wrapper.fit_transform(x, y1)
        expected_categories_1 = {
            'cat',
            'dog',
        }  # 'bee' is dropped since first label is always dropped
        expected_categories_2 = {'cat', 'duck'}
        self.assertEqual(
            set(wrapper.label_encoder.ordinal_encoder.category_mapping[0]['mapping'].index),
            {'bee', 'cat', 'dog'},
        )
        self.assertEqual(set(wrapper.feature_encoders.keys()), expected_categories_1)
        _ = wrapper.fit_transform(x, y2)
        self.assertEqual(
            set(wrapper.label_encoder.ordinal_encoder.category_mapping[0]['mapping'].index),
            {'bee', 'cat', 'duck'},
        )
        self.assertEqual(set(wrapper.feature_encoders.keys()), expected_categories_2)

    def test_numpy_output(self):
        """An encoder with return_df=False gives the same values as an array."""
        x = pd.DataFrame(
            {
                'color': ['a', 'a', 'b', 'b', 'c', 'c'],
                'size': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                'shape': ['p', 'q', 'p', 'q', 'p', 'q'],
            }
        )
        y = ['bee', 'cat', 'dog', 'dog', 'cat', 'bee']
        for encoder_class in (encoders.TargetEncoder, encoders.LeaveOneOutEncoder):
            with self.subTest(encoder=encoder_class.__name__):
                expected = PolynomialWrapper(encoder_class(cols=['color', 'shape']))
                wrapper = PolynomialWrapper(encoder_class(cols=['color', 'shape'], return_df=False))

                result = wrapper.fit_transform(x, y)
                self.assertIsInstance(result, np.ndarray)
                np.testing.assert_array_equal(result, expected.fit_transform(x, y).to_numpy())

                result = wrapper.transform(x)
                self.assertIsInstance(result, np.ndarray)
                np.testing.assert_array_equal(result, expected.transform(x).to_numpy())
                self.assertFalse(wrapper.feature_encoder.return_df)


class TestNestedCVWrapper(TestCase):
    """Tests for the NestedCVWrapper class."""

    def test_train_not_equal_to_valid(self):
        """Test that the train and valid results are not equal."""
        x = np.array(
            [
                ['a', 'b', 'c'],
                ['a', 'b', 'c'],
                ['a', 'b', 'c'],
                ['a', 'b', 'c'],
                ['b', 'b', 'c'],
                ['b', 'b', 'c'],
                ['b', 'b', 'b'],
                ['b', 'b', 'b'],
                ['b', 'b', 'b'],
                ['b', 'b', 'b'],
                ['a', 'b', 'a'],
                ['a', 'b', 'a'],
            ]
        )
        y = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
        wrapper = NestedCVWrapper(encoders.TargetEncoder(), cv=3)
        result_train, result_valid = wrapper.fit_transform(x, y, X_test=x)

        # We would expect result_train != result_valid since result_train has been generated using
        # nested # folds and result_valid is generated by fitting the encoder on all the x & y data
        self.assertFalse(np.allclose(result_train, result_valid))

    def test_custom_cv(self):
        """Test custom cross validation."""
        x = np.array(
            [
                ['a', 'b', 'c'],
                ['a', 'b', 'c'],
                ['a', 'b', 'c'],
                ['a', 'b', 'c'],
                ['b', 'b', 'c'],
                ['b', 'b', 'c'],
                ['b', 'b', 'b'],
                ['b', 'b', 'b'],
                ['b', 'b', 'b'],
                ['b', 'b', 'b'],
                ['a', 'b', 'a'],
                ['a', 'b', 'a'],
            ]
        )
        groups = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]
        y = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
        gkfold = GroupKFold(n_splits=3)
        wrapper = NestedCVWrapper(encoders.TargetEncoder(), cv=gkfold)
        result_train, result_valid = wrapper.fit_transform(x, y, X_test=x, groups=groups)

        # We would expect result_train != result_valid since result_train has been generated using
        # nested # folds and result_valid is generated by fitting the encoder on all the x & y data
        self.assertFalse(np.allclose(result_train, result_valid))

    def test_shuffled_kfold_returns_input_order(self):
        """Test that a shuffled KFold returns out-of-fold rows in the input's original order."""
        x_train = pd.DataFrame(
            {
                'num': np.arange(40),
                'var': ['a', 'b', 'c', 'd', 'e'] * 8,
            }
        )
        y_train = np.array([0, 1] * 20)
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        wrapper = NestedCVWrapper(encoders.MEstimateEncoder(m=1), cv=cv)
        result = wrapper.fit_transform(x_train, y_train)

        self.assertTrue(result.index.equals(x_train.index))
        np.testing.assert_array_equal(result.index.values, x_train.index.values)
        # 'num' is a passthrough column, so it must align positionally with the input rows
        np.testing.assert_array_equal(result['num'].to_numpy(), x_train['num'].to_numpy())

    def test_shuffled_stratified_kfold_returns_input_order(self):
        """Test that a shuffled StratifiedKFold returns out-of-fold rows in the input's order."""
        x_train = pd.DataFrame(
            {
                'num': np.arange(40),
                'var': ['a', 'b', 'c', 'd', 'e'] * 8,
            }
        )
        y_train = np.array([0, 1] * 20)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        wrapper = NestedCVWrapper(encoders.MEstimateEncoder(m=1), cv=cv)
        result = wrapper.fit_transform(x_train, y_train)

        self.assertTrue(result.index.equals(x_train.index))
        np.testing.assert_array_equal(result.index.values, x_train.index.values)
        np.testing.assert_array_equal(result['num'].to_numpy(), x_train['num'].to_numpy())

    def test_default_cv_returns_input_order(self):
        """Test that the wrapper's default shuffled splitter returns rows in input order."""
        x_train = pd.DataFrame(
            {
                'num': np.arange(40),
                'var': ['a', 'b', 'c', 'd', 'e'] * 8,
            }
        )
        y_train = np.array([0, 1] * 20)
        wrapper = NestedCVWrapper(encoders.MEstimateEncoder(m=1))
        result = wrapper.fit_transform(x_train, y_train)

        self.assertTrue(result.index.equals(x_train.index))
        np.testing.assert_array_equal(result.index.values, x_train.index.values)
        np.testing.assert_array_equal(result['num'].to_numpy(), x_train['num'].to_numpy())

    def test_shuffled_index_labels_preserved_in_order(self):
        """Test that rows return with non-default index labels in the input's label order."""
        labels = np.random.default_rng(7).permutation(np.arange(100, 140))
        x_train = pd.DataFrame(
            {
                'num': np.arange(40),
                'var': ['a', 'b', 'c', 'd', 'e'] * 8,
            },
            index=labels,
        )
        y_train = np.array([0, 1] * 20)
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        wrapper = NestedCVWrapper(encoders.MEstimateEncoder(m=1), cv=cv)
        result = wrapper.fit_transform(x_train, y_train)

        np.testing.assert_array_equal(result.index.values, labels)
        np.testing.assert_array_equal(result['num'].to_numpy(), x_train['num'].to_numpy())

    def test_duplicate_index_labels_returned_in_input_order(self):
        """Test that duplicate index labels return all rows in input order without error."""
        x_train = pd.DataFrame(
            {
                'num': np.arange(40),
                'var': ['a', 'b', 'c', 'd', 'e'] * 8,
            },
            index=np.arange(40) % 4,
        )
        y_train = np.array([0, 1] * 20)
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        wrapper = NestedCVWrapper(encoders.MEstimateEncoder(m=1), cv=cv)
        result = wrapper.fit_transform(x_train, y_train)

        self.assertEqual(len(result), len(x_train))
        np.testing.assert_array_equal(result.index.values, x_train.index.values)
        np.testing.assert_array_equal(result['num'].to_numpy(), x_train['num'].to_numpy())

    def test_output_configuration_is_kept(self):
        """The folds use the output set by the user, also for the steps of a pipeline."""
        X = pd.DataFrame({'city': list('aabbccabcabc'), 'num': np.arange(12) / 10})
        y = pd.Series([0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        cv = KFold(3)
        to_pandas = ColumnTransformer(
            [('all', 'passthrough', ['city', 'num'])], verbose_feature_names_out=False
        ).set_output(transform='pandas')

        class NoSetOutput(FunctionTransformer, auto_wrap_output_keys=None):
            set_output = property()  # not available, as in transformers without this API

        cases = {
            'detected columns': make_pipeline(to_pandas, encoders.TargetEncoder(), PCA(2)),
            'named columns': make_pipeline(to_pandas, encoders.TargetEncoder(cols=['city'])),
            'pandas despite return_df=False': encoders.TargetEncoder(return_df=False).set_output(
                transform='pandas'
            ),
            'step without set_output': make_pipeline(
                NoSetOutput(feature_names_out='one-to-one'), encoders.TargetEncoder()
            ),
        }
        for name, encoder in cases.items():
            with self.subTest(name):
                folds = [
                    clone(encoder).fit(X.iloc[trn], y.iloc[trn]).transform(X.iloc[oof])
                    for trn, oof in cv.split(X)
                ]
                result = NestedCVWrapper(encoder, cv=cv).fit_transform(X, y)
                self.assertIs(type(result), type(folds[0]))
                if isinstance(result, pd.DataFrame):
                    pd.testing.assert_frame_equal(result, pd.concat(folds))
                else:
                    np.testing.assert_allclose(result, np.concatenate(folds))

    def test_summary_extra_column_with_global_pandas(self):
        """A new column must not disappear from a summary or either wrapper."""
        X = pd.DataFrame({'city': list('aabbccabcabc')})
        y = [0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        extra = X.assign(revenue=range(len(X)))
        with config_context(transform_output='pandas'):
            for output in (None, 'pandas', 'default'):
                encoder = encoders.SummaryEncoder().set_output(transform=output)
                for model in (encoder, PolynomialWrapper(encoder), NestedCVWrapper(encoder, cv=3)):
                    with self.subTest(output=output, model=type(model).__name__):
                        model.fit(X, y)
                        with self.assertRaises(ValueError):
                            model.transform(extra)
                with self.subTest(output=output, model='X_test'):
                    with self.assertRaises(ValueError):
                        NestedCVWrapper(encoder, cv=3).fit_transform(X, y, X_test=extra)


class TestWrapperHardening(TestCase):
    """Hardening tests for wrapper-module mutation survivors."""

    def test_nested_cv_wrapper_configuration_attributes(self):
        """NestedCVWrapper stores its cross-validation configuration.

        Mutants in category_encoders/wrapper.py::NestedCVWrapper.__init__
        (cv=5 -> 6, shuffle -> False, __name__ -> None) are visible
        on these attributes. Integer cv is retained as a public parameter.
        """
        wrapper = NestedCVWrapper(encoders.OrdinalEncoder())
        self.assertEqual(wrapper.cv, 5)
        self.assertTrue(wrapper.shuffle)
        self.assertIsNone(wrapper.random_state)
        self.assertEqual(wrapper.__name__, 'OrdinalEncoder')

    def test_fit_transform_with_tuple_x_test_returns_all_results(self):
        """A tuple X_test flows through the out-of-fold path unchanged.

        Mutants in NestedCVWrapper.fit_transform (mutmut_31..34) replace the
        encoded test tuple with None or break the tuple concatenation.
        """
        X = pd.DataFrame({'c': ['a', 'b', 'c', 'd'] * 2})
        y = pd.Series([0, 1, 0, 1] * 2)
        wrapper = NestedCVWrapper(encoders.OrdinalEncoder(), cv=2, random_state=42)
        result = wrapper.fit_transform(X, y, X_test=(X, X))
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)

    def test_transform_before_fit_reports_the_failing_stage(self):
        """PolynomialWrapper.transform before fit fails on the None result.

        Mutant mutmut_2 (self.feature_encoders = {} -> None) fails earlier,
        inside the iteration over encoders, changing the observable error.
        """
        wrapper = PolynomialWrapper(encoders.TargetEncoder())
        X = pd.DataFrame({'c': ['a', 'b', 'c']})
        with self.assertRaisesRegex(AttributeError, 'columns'):
            wrapper.transform(X)

    def test_label_encoder_configuration(self):
        """The label one-hot encoder is configured to reject surprises.

        Mutants dropping handle_unknown/handle_missing='error' or
        drop_invariant=True in PolynomialWrapper.fit revert to defaults and
        are visible on the fitted label encoder.
        """
        X = pd.DataFrame({'c': ['a', 'b', 'c', 'a', 'b', 'c']})
        y = pd.Series(['x', 'y', 'z', 'x', 'y', 'z'])
        wrapper = PolynomialWrapper(encoders.TargetEncoder())
        wrapper.fit(X, y)
        self.assertEqual(wrapper.label_encoder.handle_unknown, 'error')
        self.assertEqual(wrapper.label_encoder.handle_missing, 'error')
        self.assertTrue(wrapper.label_encoder.drop_invariant)

    def test_feature_encoder_instances_are_isolated(self):
        """Each class gets its own deep copy of the feature encoder.

        Mutant mutmut_43 (deepcopy -> copy) shares one instance across
        classes and across fits, so an earlier wrapper's encoders are refit
        by a later fit and diverge from a clean wrapper's output.
        """
        X = pd.DataFrame({'c': ['a', 'b', 'c', 'a', 'b', 'c']})
        y = pd.Series(['x', 'y', 'z', 'x', 'y', 'z'])
        first = PolynomialWrapper(encoders.TargetEncoder())
        first.fit(X, y)
        clean = PolynomialWrapper(encoders.TargetEncoder())
        clean.fit(X, y)
        pd.testing.assert_frame_equal(first.transform(X), clean.transform(X))
