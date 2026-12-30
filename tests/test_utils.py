"""Tests for the utils module."""
from unittest import TestCase  # or `from unittest import ...` if on Python 3.4+

import category_encoders as encoders
import numpy as np
import pandas as pd
import pytest
from category_encoders.utils import (
    UNKNOWN_CATEGORY_MESSAGE,
    UNKNOWN_SENTINEL,
    BaseEncoder,
    append_sentinel_row,
    append_unknown_sentinel,
    build_min_group_map,
    convert_input_vector,
    convert_inputs,
    expand_encoded_columns,
    fit_category_target_map,
    flatten_reverse_dict,
    get_categorical_cols,
    get_generated_cols,
    get_unique_column_name,
    get_unknown_categories_mask,
    normalize_missing,
    raise_if_unknown_categories,
)
from packaging.version import Version
from sklearn import __version__ as skl_version
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError


class TestUtils(TestCase):
    """Tests for the utils module."""

    def test_convert_input_vector(self):
        """Test the convert_input_vector function."""
        index = [2, 3, 4]

        result = convert_input_vector([0, 1, 0], index)  # list
        self.assertTrue(isinstance(result, pd.Series))
        self.assertEqual(3, len(result))
        np.testing.assert_array_equal(result.index, [2, 3, 4])

        result = convert_input_vector([[0, 1, 0]], index)  # list of lists (row)
        self.assertTrue(isinstance(result, pd.Series))
        self.assertEqual(3, len(result))
        np.testing.assert_array_equal(result.index, [2, 3, 4])

        result = convert_input_vector([[0], [1], [0]], index)  # list of lists (column)
        self.assertTrue(isinstance(result, pd.Series))
        self.assertEqual(3, len(result))
        np.testing.assert_array_equal(result.index, [2, 3, 4])

        result = convert_input_vector(np.array([1, 0, 1]), index)  # np vector
        self.assertTrue(isinstance(result, pd.Series))
        self.assertEqual(3, len(result))
        np.testing.assert_array_equal(result.index, [2, 3, 4])

        result = convert_input_vector(np.array([[1, 0, 1]]), index)  # np matrix row
        self.assertTrue(isinstance(result, pd.Series))
        self.assertEqual(3, len(result))
        np.testing.assert_array_equal(result.index, [2, 3, 4])

        result = convert_input_vector(np.array([[1], [0], [1]]), index)  # np matrix column
        self.assertTrue(isinstance(result, pd.Series))
        self.assertEqual(3, len(result))
        np.testing.assert_array_equal(result.index, [2, 3, 4])

        result = convert_input_vector(pd.Series([0, 1, 0], index=[4, 5, 6]), index)  # series
        self.assertTrue(isinstance(result, pd.Series))
        self.assertEqual(3, len(result))
        np.testing.assert_array_equal(
            result.index, [4, 5, 6], 'We want to preserve the original index'
        )

        result = convert_input_vector(
            pd.DataFrame({'y': [0, 1, 0]}, index=[4, 5, 6]), index
        )  # dataFrame
        self.assertTrue(isinstance(result, pd.Series))
        self.assertEqual(3, len(result))
        np.testing.assert_array_equal(
            result.index, [4, 5, 6], 'We want to preserve the original index'
        )

        result = convert_input_vector((0, 1, 0), index)  # tuple
        self.assertTrue(isinstance(result, pd.Series))
        self.assertEqual(3, len(result))
        np.testing.assert_array_equal(result.index, [2, 3, 4])

        # should not work for scalars
        self.assertRaises(ValueError, convert_input_vector, 0, [2])
        self.assertRaises(ValueError, convert_input_vector, "a", [2])

        # multiple columns and rows should cause an error because it is unclear
        # which column/row to use as the target
        self.assertRaises(
            ValueError,
            convert_input_vector,
            (pd.DataFrame({'col1': [0, 1, 0], 'col2': [1, 0, 1]})),
            index,
        )
        self.assertRaises(
            ValueError, convert_input_vector, (np.array([[0, 1], [1, 0], [0, 1]])), index
        )
        self.assertRaises(ValueError, convert_input_vector, ([[0, 1], [1, 0], [0, 1]]), index)

        # edge scenarios (it is ok to raise an exception but please,
        # provide then a helpful exception text)
        _ = convert_input_vector(pd.Series(dtype=float), [])
        _ = convert_input_vector([], [])
        _ = convert_input_vector([[]], [])
        _ = convert_input_vector(pd.DataFrame(), [])

    def test_convert_input_vector_int_first_mixed_list_infers_float(self):
        """A single-column list starting with an int infers float like a flat list.

        The branch used to pin ``dtype=type(values[0])``, so
        ``[[1, 2.5, 3.7]]`` raised pandas' raw 'Trying to coerce float values
        to integers' ``ValueError`` instead of inferring (#652's sibling).
        """
        result = convert_input_vector([[1, 2.5, 3.7]], [2, 3, 4])
        self.assertTrue(isinstance(result, pd.Series))
        self.assertTrue(pd.api.types.is_float_dtype(result))
        self.assertEqual(result.tolist(), [1.0, 2.5, 3.7])
        np.testing.assert_array_equal(result.index, [2, 3, 4])

    def test_convert_inputs(self):
        """Test the convert_inputs function."""
        aindex = [2, 4, 5]
        bindex = [1, 3, 4]
        alist = [5, 3, 6]
        aseries = pd.Series(alist, aindex)
        barray = np.array([[7, 9], [4, 3], [0, 1]])
        bframe = pd.DataFrame(barray, bindex)

        X, y = convert_inputs(barray, alist)
        self.assertTrue(isinstance(X, pd.DataFrame))
        self.assertTrue(isinstance(y, pd.Series))
        self.assertEqual((3, 2), X.shape)
        self.assertEqual(3, len(y))
        self.assertTrue(list(X.index) == list(y.index) == [0, 1, 2])

        X, y = convert_inputs(barray, alist, index=aindex)
        self.assertTrue(isinstance(X, pd.DataFrame))
        self.assertTrue(isinstance(y, pd.Series))
        self.assertEqual((3, 2), X.shape)
        self.assertEqual(3, len(y))
        self.assertTrue(list(X.index) == list(y.index) == aindex)

        X, y = convert_inputs(barray, aseries, index=bindex)
        self.assertTrue(isinstance(X, pd.DataFrame))
        self.assertTrue(isinstance(y, pd.Series))
        self.assertEqual((3, 2), X.shape)
        self.assertEqual(3, len(y))
        self.assertTrue(list(X.index) == list(y.index) == aindex)

        X, y = convert_inputs(bframe, alist, index=[3, 1, 4])
        self.assertTrue(isinstance(X, pd.DataFrame))
        self.assertTrue(isinstance(y, pd.Series))
        self.assertEqual((3, 2), X.shape)
        self.assertEqual(3, len(y))
        self.assertTrue(list(X.index) == list(y.index) == bindex)

        self.assertRaises(ValueError, convert_inputs, bframe, aseries)

        # shape mismatch
        self.assertRaises(ValueError, convert_inputs, barray, [1, 2, 3, 4])

    def test_convert_inputs_uses_dataframe_target_index(self):
        """A one-column target frame supplies its index just like a Series."""
        values = np.array([[7], [4], [0]])
        target = pd.DataFrame({'label': [1, 0, 1]}, index=[9, 3, 7])

        X, y = convert_inputs(values, target, index=[0, 1, 2])

        pd.testing.assert_frame_equal(X, pd.DataFrame(values, index=target.index))
        pd.testing.assert_series_equal(y, target['label'])
        with self.assertRaisesRegex(ValueError, 'indexes, but they do not match'):
            convert_inputs(pd.DataFrame(values), target)

    def test_convert_inputs_length_mismatch_message(self):
        """A target of the wrong length gets the length error, whatever its type."""
        X_frame = pd.DataFrame({'col': ['a', 'b', 'c', 'a']})
        X_array = X_frame.to_numpy()
        y_values = [1, 0]
        for X in [X_frame, X_array, X_array.tolist()]:
            for y in [pd.Series(y_values), np.array(y_values), y_values, tuple(y_values)]:
                with self.subTest(X=type(X).__name__, y=type(y).__name__):
                    with self.assertRaisesRegex(
                        ValueError, 'The length of X is 4 but length of y is 2'
                    ):
                        convert_inputs(X, y)

    def test_matching_index_values_with_different_dtypes(self):
        """Index alignment depends on row labels, not their extension dtype."""
        X = pd.DataFrame({'a': [1, 2]}, index=pd.Index([10, 20], dtype='Int64'))
        y = pd.Series([0, 1], index=pd.Index([10, 20], dtype='int64'))
        actual_X, actual_y = convert_inputs(X, y)
        pd.testing.assert_frame_equal(actual_X, X)
        pd.testing.assert_series_equal(actual_y, y)

    def test_get_categorical_cols(self):
        """Test the get_categorical_cols function."""
        df = pd.DataFrame({'col': ['a', 'b']})
        self.assertEqual(get_categorical_cols(df.astype('object')), ['col'])
        self.assertEqual(get_categorical_cols(df.astype('category')), ['col'])
        self.assertEqual(get_categorical_cols(df.astype('string')), ['col'])

        numeric_only = pd.DataFrame({'col': [1, 2]})
        with self.assertWarns(UserWarning):
            self.assertEqual(get_categorical_cols(numeric_only), [])


class TestBaseEncoder(TestCase):
    """Tests for the BaseEncoder class."""

    def setUp(self):
        """Set up the tests."""
        class DummyEncoder(BaseEncoder, BaseEstimator, TransformerMixin):
            def _fit(self, X, y=None):
                return self

            def transform(self, X, y=None, override_return_df=False):
                return X

        self.encoder = DummyEncoder()

    def test_determine_fit_columns_use_all_cols(self):
        """Test that _determine_fit_columns with use_all_cols=True returns all columns."""
        df = pd.DataFrame({'str_col': ['a', 'b'], 'int_col': [1, 2], 'float_col': [1.0, 2.0]})

        class DummyEncoder(BaseEncoder, BaseEstimator, TransformerMixin):
            def _fit(self, X, y=None):
                return self

            def transform(self, X, y=None, override_return_df=False):
                return X

        enc = DummyEncoder(cols='all')
        self.assertTrue(enc.use_all_cols)
        self.assertFalse(enc.use_default_cols)

        enc.fit(df)
        self.assertEqual(sorted(enc.cols), sorted(df.columns.tolist()))

        # Refit with different columns should re-detect all
        df2 = pd.DataFrame({'a': ['x', 'y'], 'b': [10, 20]})
        enc.fit(df2)
        self.assertEqual(sorted(enc.cols), sorted(df2.columns.tolist()))

    @pytest.mark.skipif(Version(skl_version) < Version('1.2'), reason='requires sklearn > 1.2')
    def test_sklearn_pandas_out_refit(self):
        """Test that the encoder can be refit with sklearn and pandas."""
        # Thanks to Issue#437
        df = pd.DataFrame({'C1': ['a', 'a'], 'C2': ['c', 'd']})
        self.encoder.set_output(transform='pandas')
        self.encoder.fit_transform(df.iloc[:1])
        out = self.encoder.fit_transform(df.rename(columns={'C1': 'X1', 'C2': 'X2'}))
        self.assertTrue(list(out.columns) == ['X1', 'X2'])

    def test_refit_recomputes_invariant_columns(self):
        """Refitting detects which columns are invariant in the new training data."""
        first = pd.DataFrame({'color': ['red', 'red'], 'size': ['small', 'large']})
        second = pd.DataFrame({'color': ['red', 'blue'], 'size': ['small', 'small']})
        encoder = encoders.OrdinalEncoder(drop_invariant=True).fit(first)
        self.assertEqual(encoder.get_feature_names_out().tolist(), ['size'])

        result = encoder.fit_transform(second)

        self.assertEqual(encoder.get_feature_names_out().tolist(), ['color'])
        self.assertEqual(result.columns.tolist(), ['color'])
        self.assertEqual(result['color'].tolist(), [1, 2])

    def test_refit_when_invariant_dummy_disappears(self):
        """Refitting a one-hot encoder supports a new set of categories."""
        first = pd.DataFrame({'color': ['red', 'red']})
        second = pd.DataFrame({'color': ['blue', 'green']})
        encoder = encoders.OneHotEncoder(drop_invariant=True, use_cat_names=True).fit(first)
        self.assertEqual(encoder.transform(first).columns.tolist(), [])

        result = encoder.fit_transform(second)

        self.assertEqual(result.columns.tolist(), ['color_blue', 'color_green'])
        np.testing.assert_array_equal(result.to_numpy(), [[1, 0], [0, 1]])

    def test_refit_after_disabling_drop_invariant(self):
        """Refitting after setting drop_invariant=False clears stale invariant_cols."""
        first = pd.DataFrame({'color': ['red', 'red'], 'size': ['small', 'large']})
        encoder = encoders.OrdinalEncoder(drop_invariant=True).fit(first)
        self.assertEqual(encoder.invariant_cols, ['color'])

        encoder.set_params(drop_invariant=False)
        result = encoder.fit_transform(first)

        self.assertEqual(encoder.invariant_cols, [])
        self.assertEqual(encoder.get_feature_names_out().tolist(), ['color', 'size'])
        self.assertEqual(result.columns.tolist(), ['color', 'size'])

    @pytest.mark.skipif(Version(skl_version) < Version('1.2'), reason='requires sklearn > 1.2')
    def test_global_transform_output_pandas(self):
        """Encoders must fit under a global transform_output='pandas' config (Issue#488)."""
        import category_encoders as encoders
        from sklearn import config_context
        from sklearn.compose import ColumnTransformer

        X = pd.DataFrame({'color': ['red', 'blue', 'green', 'red']})
        y = [1, 0, 1, 0]
        with config_context(transform_output='pandas'):
            out = encoders.OrdinalEncoder().fit_transform(X, y)
            self.assertIsInstance(out, pd.DataFrame)

            ct = ColumnTransformer(
                [('enc', encoders.TargetEncoder(cols=['color']), ['color'])],
                remainder='passthrough',
            )
            ct.set_output(transform='pandas')
            ct_out = ct.fit_transform(X, y)
            self.assertIsInstance(ct_out, pd.DataFrame)


class TestNdarrayTransform(TestCase):
    """Arraylike input at transform: positional name re-attachment and strictness."""

    def test_transform_ndarray_before_fit_raises_not_fitted(self):
        """An unfitted encoder raises NotFittedError for arraylike input."""
        with self.assertRaises(NotFittedError):
            encoders.OrdinalEncoder().transform(np.array([['a'], ['b']]))

    def test_transform_ndarray_wrong_width_raises(self):
        """Arraylike width stays strict: a mismatched ndarray raises the dimension error."""
        df = pd.DataFrame({'str_col': ['a', 'b', 'c']})
        enc = encoders.OrdinalEncoder().fit(df)
        with self.assertRaisesRegex(ValueError, 'Unexpected input dimension'):
            enc.transform(np.array([['a', 'b'], ['b', 'c']]))

    def test_transform_ndarray_name_stable_when_fitted_on_ndarray(self):
        """An encoder fitted on an ndarray re-attaches its positional integer names."""
        X = np.array([['a', 1.0], ['b', 2.0], ['c', 3.0], ['a', 4.0]])
        enc = encoders.OrdinalEncoder()
        enc.fit(X)
        self.assertEqual(enc.feature_names_in_, [0, 1])
        out_first = enc.transform(X)
        out_second = enc.transform(X.copy())
        np.testing.assert_array_equal(out_first.to_numpy(), out_second.to_numpy())

    def test_transform_superset_dataframe_passes_extra_columns_through(self):
        """Extra DataFrame columns pass through next to the encoded ones (GH #355, GH #367)."""
        df = pd.DataFrame({'str_col': ['a', 'b', 'c', 'a'], 'num_col': [1.0, 2.0, 3.0, 4.0]})
        wide = df.copy()
        wide['extra'] = ['p', 'q', 'r', 's']
        enc = encoders.OrdinalEncoder()
        expected = enc.fit(df).transform(df)
        out = enc.transform(wide)
        self.assertIn('extra', out.columns)
        np.testing.assert_array_equal(out['str_col'].to_numpy(), expected['str_col'].to_numpy())
        np.testing.assert_array_equal(out['num_col'].to_numpy(), wide['num_col'].to_numpy())

    def test_transform_missing_encoded_column_raises_clear_error(self):
        """A frame without the encoded columns raises an error naming them."""
        df = pd.DataFrame({'str_col': ['a', 'b', 'c', 'a'], 'num_col': [1.0, 2.0, 3.0, 4.0]})
        enc = encoders.OrdinalEncoder(cols=['str_col']).fit(df)
        renamed = df.rename(columns={'str_col': 'other'})
        with self.assertRaisesRegex(ValueError, 'str_col'):
            enc.transform(renamed)

    def test_fit_ndarray_with_named_cols_error_lists_remediation(self):
        """Fitting an ndarray with named cols explains that names cannot be recovered."""
        X = np.array([['a', 1.0], ['b', 2.0], ['c', 3.0]])
        enc = encoders.OrdinalEncoder(cols=['str_col'])
        with self.assertRaisesRegex(ValueError, 'set_output'):
            enc.fit(X)


class TestUtilsMutationHardening(TestCase):
    """Targeted tests for survivors of the mutation-testing campaign in utils."""

    def test_flatten_reverse_dict_inverts_nested_mapping(self):
        """flatten_reverse_dict inverts {outer: {inner: value}} into {value: (outer, inner)}."""
        nested = {'a': {'b': 1, 'c': 2}}
        self.assertEqual({1: ('a', 'b'), 2: ('a', 'c')}, flatten_reverse_dict(nested))

    def test_get_categorical_cols_selects_string_dtyped_columns(self):
        """get_categorical_cols selects object/category/string-dtyped columns only."""
        df = pd.DataFrame(
            {
                'text': ['a', 'b'],
                'category': pd.Series(['a', 'b'], dtype='category'),
                'string': pd.Series(['a', 'b'], dtype='string'),
                'number': [1.0, 2.0],
            }
        )
        self.assertEqual(['text', 'category', 'string'], get_categorical_cols(df))

    def test_build_min_group_map_does_not_lump_when_group_sizes_sum_to_zero(self):
        """A group_sizes series summing to zero must not lump anything."""
        sizes = pd.Series([0, 0, 5], index=['a', 'b', 'c'])
        kept, lumped = build_min_group_map(sizes, 1, None, None)
        self.assertEqual({'a': 0, 'b': 0, 'c': 5}, kept.to_dict())
        self.assertEqual({}, lumped)

    def test_get_unique_column_name_appends_suffix_and_reserves(self):
        """Collisions get '#' appended until free, and the result is reserved."""
        used_names = {'a', 'a#'}
        self.assertEqual('a##', get_unique_column_name('a', used_names))
        self.assertIn('a##', used_names)

    def test_get_unique_column_name_reserved_names_are_avoided_not_mutated(self):
        """Reserved names are avoided but the helper does not add the result to them."""
        used_names: set[str] = set()
        reserved = {'a', 'a#'}
        self.assertEqual('a##', get_unique_column_name('a', used_names, reserved=reserved))
        self.assertEqual({'a##'}, used_names)
        self.assertEqual({'a', 'a#'}, reserved)

    def test_get_unique_column_name_strict_mode_raises_on_collision(self):
        """Strict mode raises instead of appending '#'."""
        with self.assertRaisesRegex(ValueError, 'already in use'):
            get_unique_column_name('a', {'a'}, strict=True)

    def test_build_min_group_map_auto_name_suffixes_away_from_retained_groups(self):
        """An auto-generated leftovers name gets '#' until it misses retained groups."""
        sizes = pd.Series([1, 1, 5, 5], index=['a_b', 'a_b#', 'a_b_a_b#', 'c'])
        kept, lumped = build_min_group_map(sizes, 3, None, None)
        self.assertEqual('a_b_a_b##', lumped['a_b'])
        self.assertEqual('a_b_a_b##', lumped['a_b#'])
        self.assertEqual({'a_b_a_b##': 2, 'a_b_a_b#': 5, 'c': 5}, kept.to_dict())

    def test_build_min_group_map_explicit_name_matching_retained_group_raises(self):
        """An explicit leftovers name colliding with a retained group raises."""
        sizes = pd.Series([1, 1, 5, 5], index=['x', 'y', 'A_B', 'c'])
        with self.assertRaisesRegex(ValueError, r"min_group_name='A_B'.*retained"):
            build_min_group_map(sizes, 3, 'A_B', None)

    def test_get_generated_cols_returns_encoded_and_to_transform_columns(self):
        """get_generated_cols unions encoded and to-transform columns."""
        X_original = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
        X_transformed = pd.DataFrame({'a': [1, 2], 'a_enc': [1, 2]})
        self.assertEqual(['a', 'a_enc'], get_generated_cols(X_original, X_transformed, ['a']))
        identical = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
        self.assertEqual([], get_generated_cols(X_original, identical, []))

    def test_composite_cols_validation_rejects_malformed_groups(self):
        """_validate_composite_cols rejects single-member, non-tuple, and unknown members."""
        X = pd.DataFrame({'a': ['x', 'y'], 'b': [1, 2]})
        y = pd.Series([0, 1])
        for bad_spec in [(('a',),), (['a', 'b'],), (('a', 'nope'),)]:
            with self.subTest(bad_spec=bad_spec):
                encoder = encoders.TargetEncoder(composite_cols=bad_spec)
                with self.assertRaises(ValueError):
                    encoder.fit(X, y)

    def test_composite_cols_accepts_two_distinct_groups(self):
        """Two distinct composite groups fit; a join collision is rejected.

        Kills the _validate_composite_cols length/membership/duplicate-name mutants
        (mutmut_8/-9/-19/-22/-28): valid two-group specs must fit, and two groups whose
        joined names collide must raise ValueError.
        """
        X = pd.DataFrame(
            {
                'p': ['x', 'y', 'z'],
                'q': ['1', '2', '3'],
                'r': ['u', 'v', 'w'],
                's': ['a', 'b', 'c'],
            }
        )
        y = pd.Series([1, 0, 1])
        encoder = encoders.TargetEncoder(composite_cols=[('p', 'q'), ('r', 's')])
        encoder.fit(X, y)
        self.assertIn('p|q', encoder.mapping)
        self.assertIn('r|s', encoder.mapping)

        X_piped = pd.DataFrame(
            {
                'p': ['x', 'y', 'z'],
                'q': ['1', '2', '3'],
                'r': ['u', 'v', 'w'],
                'p|q': ['a', 'b', 'c'],
                'q|r': ['d', 'e', 'f'],
            }
        )
        collision = encoders.TargetEncoder(composite_cols=[('p|q', 'r'), ('p', 'q|r')])
        with self.assertRaises(ValueError):
            collision.fit(X_piped, y)

    def test_transform_output_restores_fitted_dtypes_for_arraylike_input(self):
        """Arraylike transform input must restore the fitted object/category dtypes.

        Only object and category columns carry encoding semantics an ndarray loses
        (GH #406); kills _restore_fitted_dtypes mutmut_3/-4 (the dtype gate).
        """
        X = pd.DataFrame(
            {
                'str_col': ['a', 'b', 'c'],
                'cat_col': pd.Series(['x', 'y', 'z'], dtype='category'),
            }
        )
        encoder = encoders.OrdinalEncoder(cols=['str_col'])
        encoder.fit(X)
        out = encoder.transform(X.to_numpy())
        self.assertEqual('int64', str(out['str_col'].dtype))
        self.assertEqual('category', str(out['cat_col'].dtype))

    def test_get_feature_names_in_requires_and_reflects_fit(self):
        """get_feature_names_in raises NotFittedError before fit and reflects columns after."""
        encoder = encoders.OrdinalEncoder(cols=['str_col'])
        with self.assertRaises(NotFittedError):
            encoder.get_feature_names_in()
        X = pd.DataFrame({'str_col': ['a', 'b'], 'num': [1, 2]})
        encoder.fit(X)
        np.testing.assert_array_equal(
            np.array(['str_col', 'num']), encoder.get_feature_names_in()
        )


class TestUnknownCategoryHelpers(TestCase):
    """Tests for the shared unknown-category predicate and canonical error."""

    def test_unknown_mask_flags_only_unseen_non_missing_values(self):
        """Unseen labels are flagged; fitted labels and missing values are not."""
        values = pd.Series(['a', 'b', None, np.nan, 'a', 'c'], index=[5, 3, 1, 0, 2, 4])
        mask = get_unknown_categories_mask(values, pd.Index(['a', 'b']))
        np.testing.assert_array_equal(mask.to_numpy(), [False, False, False, False, False, True])

    def test_unknown_mask_preserves_exact_labels_across_dtypes(self):
        """Labels that a numeric comparison would merge stay distinct (#572, #587)."""
        values = pd.Series([1, '1', 2**53 + 2], dtype=object)
        mask = get_unknown_categories_mask(values, pd.Index([1, 2**53 + 1]))
        np.testing.assert_array_equal(mask.to_numpy(), [False, True, True])

    def test_unknown_mask_on_ordinal_codes(self):
        """The fitted ordinal codes are the known labels; the unknown sentinel is not."""
        fitted_codes = np.array([1, 2, -2])  # two category codes plus the missing code
        values = pd.Series([1.0, -1.0, -2.0, np.nan, 2.0])
        mask = get_unknown_categories_mask(values, fitted_codes)
        np.testing.assert_array_equal(mask.to_numpy(), [False, True, False, False, False])

    def test_raise_if_unknown_categories_names_the_column(self):
        """The canonical error names the first column holding an unseen label."""
        X = pd.DataFrame({'a': ['x'], 'b': ['new']})
        known = {'a': np.array(['x']), 'b': np.array(['y', 'z'])}
        with pytest.raises(ValueError, match='Unexpected categories found in column b'):
            raise_if_unknown_categories(X, ['a', 'b'], known_categories=known)

    def test_canonical_message_formatting(self):
        """The message template fills the column name and matches the ordinal wording."""
        self.assertEqual(
            UNKNOWN_CATEGORY_MESSAGE.format(column='col1'),
            'Unexpected categories found in column col1',
        )
        self.assertNotIn(str(UNKNOWN_SENTINEL), UNKNOWN_CATEGORY_MESSAGE.format(column='col1'))


class TestMissingRepresentationHelpers(TestCase):
    """Tests for normalize_missing and the shared sentinel-append helpers."""

    def test_normalize_missing_series_canonicalizes_missing_representations(self):
        """None, pd.NA and NaN all become np.nan in an object column (#609)."""
        values = pd.Series(['a', None, pd.NA, np.nan], dtype=object)
        result = normalize_missing(values)
        self.assertTrue(result.dtype == object)
        self.assertEqual(result[0], 'a')
        for entry in result[1:]:
            self.assertTrue(pd.isna(entry))

    def test_normalize_missing_series_leaves_non_object_dtypes_alone(self):
        """A float or categorical column has no alternative missing representations."""
        values = pd.Series([1.0, np.nan])
        result = normalize_missing(values)
        self.assertIs(result, values)

    def test_normalize_missing_index_rewrites_missing_keys(self):
        """The keys of a supplied mapping canonicalize to np.nan (ordinal at fit)."""
        index = pd.Index(['a', None, np.nan], dtype=object)
        result = normalize_missing(index)
        self.assertTrue(result.isna().tolist() == [False, True, True])
        self.assertEqual(result.tolist()[0], 'a')

    def test_normalize_missing_index_untouched_without_missing(self):
        """A missing-free index is returned unchanged, not rebuilt."""
        index = pd.Index(['a', 'b'])
        self.assertIs(normalize_missing(index), index)

    def test_normalize_missing_index_object_fallback_keeps_nan_equal_keys_distinct(self):
        """A default-dtype rebuild that would merge large integer keys falls back to object."""
        # a float64 rebuild collapses both labels to 2**53 precision; object dtype must win
        index = pd.Index([2**53 + 1, 2**53 + 2, np.nan], dtype=object)
        result = normalize_missing(index)
        self.assertEqual(len(result), 3)
        self.assertTrue(result.is_unique)
        self.assertEqual(result[0], 2**53 + 1)

    def test_append_sentinel_row_series_preserves_exact_integer_labels(self):
        """Enlarging an integer-indexed mapping with NaN keeps 2**53-precision labels."""
        big = 2**53 + 1
        data = pd.Series([10, 20], index=pd.Index([big, big + 1]))
        result = append_sentinel_row(data, np.nan, -2)
        self.assertEqual(result.index.dtype.kind, 'O')
        self.assertEqual(list(result.index), [big, big + 1, np.nan])
        self.assertEqual(result.loc[big], 10)
        self.assertEqual(result.iloc[-1], -2)

    def test_append_sentinel_row_series_loc_path_on_float_index(self):
        """A float index already holds NaN; plain loc enlargement applies."""
        data = pd.Series([1.0, 2.0], index=[1.5, 2.5])
        result = append_sentinel_row(data, np.nan, -2)
        self.assertEqual(result.index.dtype.kind, 'f')
        self.assertEqual(len(result), 3)
        self.assertEqual(result.loc[np.nan], -2)

    def test_append_sentinel_row_dataframe_rebuilds_index_and_fills_row(self):
        """The DataFrame variant appends the sentinel row without float promotion."""
        big = 2**53 + 1
        data = pd.DataFrame({'a': [1, 2], 'b': [3, 4]}, index=pd.Index([big, big + 1]))
        result = append_sentinel_row(data, np.nan, 0)
        self.assertEqual(result.index.dtype.kind, 'O')
        self.assertEqual(list(result.index), [big, big + 1, np.nan])
        self.assertEqual(result.iloc[-1].tolist(), [0, 0])

    def test_append_sentinel_row_dataframe_loc_path_with_integer_key(self):
        """An integer sentinel key on an integer index enlarges in place."""
        data = pd.DataFrame({'a': [1]}, index=[5])
        result = append_sentinel_row(data, -1, 0)
        self.assertEqual(result.index.dtype.kind, 'i')
        self.assertEqual(result.loc[-1, 'a'], 0)

    def test_append_unknown_sentinel_appends_the_unknown_code(self):
        """The label-array append yields the unknown sentinel as the last label."""
        values = np.array([1, 2, 3])
        result = append_unknown_sentinel(values)
        self.assertEqual(result.tolist(), [1, 2, 3, -1])

    def test_nullable_columns_use_the_fitted_missing_group(self):
        """A nullable string or boolean must find the statistics fitted for missing rows."""
        for dtype, label in (('string', 'a'), ('boolean', True)):
            X = pd.DataFrame({'col': pd.Series([label, label, None, None], dtype=dtype)})
            for encoder, expected in (
                (encoders.LeaveOneOutEncoder, [0.0, 1.0]),
                (encoders.CatBoostEncoder, [1 / 6, 5 / 6]),
            ):
                with self.subTest(dtype=dtype, encoder=encoder):
                    fitted = encoder(cols=['col']).fit(X, [0, 0, 1, 1])
                    np.testing.assert_allclose(fitted.transform(X.iloc[::2])['col'], expected)

    def test_large_integer_categories_with_a_missing_group(self):
        """A missing key must not round adjacent integer IDs to the same float."""
        for dtype in (object, 'Int64', 'UInt64'):
            X = pd.DataFrame({'id': pd.Series([2**53, 2**53 + 1, None] * 2, dtype=dtype)})
            for encoder, expected in (
                (encoders.LeaveOneOutEncoder, [1.0, 4.0, 10.0]),
                (encoders.CatBoostEncoder, [7 / 3, 13 / 3, 25 / 3]),
            ):
                with self.subTest(dtype=dtype, encoder=encoder):
                    fitted = encoder(cols=['id']).fit(X, [0, 3, 9, 2, 5, 11])
                    np.testing.assert_allclose(fitted.transform(X)['id'], expected * 2)

    def test_fit_category_target_map_indexes_categories_with_nan_last(self):
        """The shared sum/count map collects missing rows under a trailing NaN key."""
        series = pd.Series(['a', 'a', 'b', None])
        y = pd.Series([1.0, 2.0, 3.0, 4.0])
        result = fit_category_target_map(series, y)
        self.assertEqual([str(key) for key in result.index], ['a', 'b', 'nan'])
        self.assertEqual(result.loc['a', 'sum'], 3.0)
        self.assertEqual(result.loc['a', 'count'], 2)
        self.assertEqual(result.loc[result.index[-1], 'sum'], 4.0)
        self.assertEqual(result.loc[result.index[-1], 'count'], 1)

    def test_expand_encoded_columns_expands_in_place(self):
        """Encoded columns expand where they were; the rest and the input stay as they are."""
        X = pd.DataFrame(
            {'n': [0.5, 1.5], 'b': [2, 1], 'm': [True, False], 'k': ['x', 'y'], 'a': [1, 2]},
            index=[7, 7],
        )
        before = X.copy(deep=True)
        codes = pd.Index([1, 2])
        mapping = [
            {'col': 'a', 'mapping': pd.DataFrame({'a_0': [0, 1], 'a_1': [1, 0]}, index=codes)},
            {'col': 'b', 'mapping': pd.DataFrame({'b_0': [0.0, np.nan]}, index=codes)},
        ]
        expected = pd.DataFrame(
            {
                'n': [0.5, 1.5],
                'b_0': [np.nan, 0.0],
                'm': [True, False],
                'k': ['x', 'y'],
                'a_0': [0, 1],
                'a_1': [1, 0],
            },
            index=[7, 7],
        )
        pd.testing.assert_frame_equal(expand_encoded_columns(X, mapping), expected)
        pd.testing.assert_frame_equal(X, before)

    def test_expand_encoded_columns_never_returns_duplicate_names(self):
        """An encoded name that equals a column that is not encoded must raise."""
        X = pd.DataFrame({'a': ['x', 'y', 'z'], 'a_0': [1, 2, 3]})
        for encoder in (encoders.BinaryEncoder, encoders.HelmertEncoder):
            with self.subTest(encoder=encoder), self.assertRaises(ValueError):
                encoder(cols=['a']).fit(X)

    def test_encoded_column_named_like_another_encoded_output(self):
        """'a' expands to 'a_0', which is also the name of an encoded input column."""
        X = pd.DataFrame({'a': ['x', 'y', 'z'], 'a_0': ['p', 'p', 'q']})
        for encoder in (encoders.BinaryEncoder, encoders.HelmertEncoder):
            with self.subTest(encoder=encoder):
                result = encoder().fit_transform(X)
                expected = encoder().fit_transform(X.rename(columns={'a_0': 'b'}))
                self.assertTrue(result.columns.is_unique)
                np.testing.assert_array_equal(result.to_numpy(), expected.to_numpy())

