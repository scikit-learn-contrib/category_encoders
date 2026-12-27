"""Tests for the TargetEncoder class."""
from unittest import TestCase  # or `from unittest import ...` if on Python 3.4+

import category_encoders as encoders
import numpy as np
import pandas as pd
from category_encoders.datasets import load_compass, load_postcodes
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold

import tests.helpers as th


class TestTargetEncoder(TestCase):
    """Unit tests for the Target Encoder."""

    def setUp(self):
        """Set up the test case."""
        self.hierarchical_cat_example = pd.DataFrame(
            {
                'Compass': [
                    'N',
                    'N',
                    'NE',
                    'NE',
                    'NE',
                    'SE',
                    'SE',
                    'S',
                    'S',
                    'S',
                    'S',
                    'W',
                    'W',
                    'W',
                    'W',
                    'W',
                ],
                'Speed': [
                    'slow',
                    'slow',
                    'slow',
                    'slow',
                    'medium',
                    'medium',
                    'medium',
                    'fast',
                    'fast',
                    'fast',
                    'fast',
                    'fast',
                    'fast',
                    'fast',
                    'fast',
                    'fast',
                ],
                'Animal': [
                    'Cat',
                    'Cat',
                    'Cat',
                    'Cat',
                    'Cat',
                    'Dog',
                    'Dog',
                    'Dog',
                    'Dog',
                    'Dog',
                    'Dog',
                    'Tiger',
                    'Tiger',
                    'Wolf',
                    'Wolf',
                    'Cougar',
                ],
                'Plant': [
                    'Rose',
                    'Rose',
                    'Rose',
                    'Rose',
                    'Daisy',
                    'Daisy',
                    'Daisy',
                    'Daisy',
                    'Daffodil',
                    'Daffodil',
                    'Daffodil',
                    'Daffodil',
                    'Bluebell',
                    'Bluebell',
                    'Bluebell',
                    'Bluebell',
                ],
                'target': [1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1],
            },
            columns=['Compass', 'Speed', 'Animal', 'Plant', 'target'],
        )
        self.hierarchical_map = {
            'Compass': {'N': ('N', 'NE'), 'S': ('S', 'SE'), 'W': 'W'},
            'Animal': {'Feline': ('Cat', 'Tiger', 'Cougar'), 'Canine': ('Dog', 'Wolf')},
            'Plant': {
                'Flower': ('Rose', 'Daisy', 'Daffodil', 'Bluebell'),
                'Tree': ('Ash', 'Birch'),
            },
        }

    def test_float32_means_match_float64(self):
        """Accumulate both the prior and the category means in double precision."""
        train = pd.DataFrame({'group': ['a', 'a', 'a', 'b', 'b']})
        test = pd.DataFrame({'group': ['a', 'b', 'new']})
        for values in ([2**24, 1, -(2**24), 0, 0], [2**127, 2**127, 2**127, 0, 0]):
            with self.subTest(values=values):
                y = np.array(values, dtype=np.float32)
                encoder = encoders.TargetEncoder(cols=['group'], min_samples_leaf=3, smoothing=1)
                expected = encoder.fit(train, y.astype(float)).transform(test)
                actual = encoder.fit(train, y).transform(test)
                np.testing.assert_allclose(actual['group'], expected['group'])

    def test_row_list_preserves_distinct_target_means(self):
        """A row list must not cast later targets to the precision of its first value."""
        train = pd.DataFrame({'region': ['north', 'north', 'south', 'south']})
        targets = [np.float16(2048), 2048.0, 2049.0, 2049.0]
        test = pd.DataFrame({'region': ['south', 'north', 'west']})

        expected = encoders.TargetEncoder(cols=['region']).fit(train, targets).transform(test)
        actual = encoders.TargetEncoder(cols=['region']).fit(train, [targets]).transform(test)

        self.assertEqual(actual['region'].nunique(), 3)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    def test_row_list_keeps_mixed_integer_targets_numeric(self):
        """Mixing signed and unsigned integers should not turn targets into labels."""
        train = pd.DataFrame({'region': ['north', 'north', 'south', 'south']})
        targets = [np.int8(10), np.uint8(10), np.int8(20), np.uint8(20)]
        test = pd.DataFrame({'region': ['north', 'south', 'west']})
        encoder = encoders.TargetEncoder(cols=['region'], min_samples_leaf=2, smoothing=1)

        actual = encoder.fit(train, [targets]).transform(test)

        self.assertEqual(actual['region'].tolist(), [12.5, 17.5, 15.0])

    def test_target_encoder(self):
        """Test that no error occurs when calling the target encoder."""
        np_X = th.create_array(n_rows=100)
        np_X_t = th.create_array(n_rows=50, extras=True)
        np_y = np.random.randn(np_X.shape[0]) > 0.5
        np_y_t = np.random.randn(np_X_t.shape[0]) > 0.5
        X = th.create_dataset(n_rows=100)
        X_t = th.create_dataset(n_rows=50, extras=True)
        y = pd.DataFrame(np_y)
        y_t = pd.DataFrame(np_y_t)
        enc = encoders.TargetEncoder(verbose=1, smoothing=2, min_samples_leaf=2)
        enc.fit(X, y)
        th.verify_numeric(enc.transform(X_t))
        th.verify_numeric(enc.transform(X_t, y_t))

    def test_fit(self):
        """Test the fit method and correct values are fitted."""
        k = 2
        f = 10
        binary_cat_example = pd.DataFrame(
            {
                'Trend': ['UP', 'UP', 'DOWN', 'FLAT', 'DOWN', 'UP', 'DOWN', 'FLAT', 'FLAT', 'FLAT'],
                'target': [1, 1, 0, 0, 1, 0, 0, 0, 1, 1],
            }
        )
        encoder = encoders.TargetEncoder(cols=['Trend'], min_samples_leaf=k, smoothing=f)
        encoder.fit(binary_cat_example, binary_cat_example['target'])
        trend_mapping = encoder.mapping['Trend']
        ordinal_mapping = encoder.ordinal_encoder.category_mapping[0]['mapping']

        self.assertAlmostEqual(0.4125, trend_mapping[ordinal_mapping.loc['DOWN']], delta=1e-4)
        self.assertEqual(0.5, trend_mapping[ordinal_mapping.loc['FLAT']])
        self.assertAlmostEqual(0.5874, trend_mapping[ordinal_mapping.loc['UP']], delta=1e-4)


    def test_fit_transform(self):
        """Test the good case without unknowns or NaN values."""
        k = 2
        f = 10
        training_data = ['UP', 'UP', 'DOWN', 'FLAT', 'DOWN', 'UP', 'DOWN', 'FLAT', 'FLAT', 'FLAT']
        cases = {"with list input": training_data,
                 "with pd categorical input": pd.Categorical(training_data,
                                                             categories=['UP', 'FLAT', 'DOWN'])}
        target = [1, 1, 0, 0, 1, 0, 0, 0, 1, 1]

        for case, input_data in cases.items():
            with self.subTest(case):
                binary_cat_example = pd.DataFrame(
                    {
                        'Trend': input_data,
                        'target': target
                    }
                )
                encoder = encoders.TargetEncoder(cols=['Trend'], min_samples_leaf=k, smoothing=f)
                result = encoder.fit_transform(binary_cat_example, binary_cat_example['target'])
                values = result['Trend'].array
                self.assertAlmostEqual(0.5874, values[0], delta=1e-4)
                self.assertAlmostEqual(0.5874, values[1], delta=1e-4)
                self.assertAlmostEqual(0.4125, values[2], delta=1e-4)
                self.assertEqual(0.5, values[3])

    def test_fit_transform_with_nan(self):
        """Test that the encoder works with NaN values."""
        k = 2
        f = 10
        binary_cat_example = pd.DataFrame(
            {
                'Trend': pd.Series(
                    [np.nan, np.nan, 'DOWN', 'FLAT', 'DOWN', np.nan, 'DOWN', 'FLAT', 'FLAT', 'FLAT']
                ),
                'target': [1, 1, 0, 0, 1, 0, 0, 0, 1, 1],
            }
        )
        encoder = encoders.TargetEncoder(cols=['Trend'], min_samples_leaf=k, smoothing=f)
        result = encoder.fit_transform(binary_cat_example, binary_cat_example['target'])
        values = result['Trend'].array
        self.assertAlmostEqual(0.5874, values[0], delta=1e-4)
        self.assertAlmostEqual(0.5874, values[1], delta=1e-4)
        self.assertAlmostEqual(0.4125, values[2], delta=1e-4)
        self.assertEqual(0.5, values[3])

    def test_handle_missing_value(self):
        """Should set the global mean value for missing values if handle_missing=value."""
        df = pd.DataFrame(
            {'color': ['a', 'a', 'a', 'b', 'b', 'b'], 'outcome': [1.6, 0, 0, 1, 0, 1]}
        )

        train = df.drop('outcome', axis=1)
        target = df.drop('color', axis=1)
        test = pd.Series([np.nan, 'b'], name='color')
        test_target = pd.Series([0, 0])

        enc = encoders.TargetEncoder(cols=['color'], handle_missing='value')
        enc.fit(train, target['outcome'])
        obtained = enc.transform(test, test_target)

        self.assertEqual(0.6, list(obtained['color'])[0])

    def test_handle_unknown_value(self):
        """Test that encoder sets the global mean value for unknown values."""
        train = pd.Series(['a', 'a', 'a', 'b', 'b', 'b'], name='color')
        target = pd.Series([1.6, 0, 0, 1, 0, 1], name='target')
        test = pd.Series(['c', 'b'], name='color')
        test_target = pd.Series([0, 0])

        enc = encoders.TargetEncoder(cols=['color'], handle_unknown='value')
        enc.fit(train, target)
        obtained = enc.transform(test, test_target)

        self.assertEqual(0.6, list(obtained['color'])[0])

    def test_hierarchical_smoothing(self):
        """Test that encoder works with a hierarchical mapping."""
        enc = encoders.TargetEncoder(
            verbose=1,
            smoothing=2,
            min_samples_leaf=2,
            hierarchy=self.hierarchical_map,
            cols=['Compass'],
        )
        result = enc.fit_transform(
            self.hierarchical_cat_example, self.hierarchical_cat_example['target']
        )
        values = result['Compass'].array
        self.assertAlmostEqual(0.6226, values[0], delta=1e-4)
        self.assertAlmostEqual(0.9038, values[2], delta=1e-4)
        self.assertAlmostEqual(0.1766, values[5], delta=1e-4)
        self.assertAlmostEqual(0.4605, values[7], delta=1e-4)
        self.assertAlmostEqual(0.4033, values[11], delta=1e-4)

    def test_hierarchical_smoothing_multi(self):
        """Test that the encoder works with multiple columns."""
        enc = encoders.TargetEncoder(
            verbose=1,
            smoothing=2,
            min_samples_leaf=2,
            hierarchy=self.hierarchical_map,
            cols=['Compass', 'Speed', 'Animal'],
        )
        result = enc.fit_transform(
            self.hierarchical_cat_example, self.hierarchical_cat_example['target']
        )

        values = result['Compass'].array
        self.assertAlmostEqual(0.6226, values[0], delta=1e-4)
        self.assertAlmostEqual(0.9038, values[2], delta=1e-4)
        self.assertAlmostEqual(0.1766, values[5], delta=1e-4)
        self.assertAlmostEqual(0.4605, values[7], delta=1e-4)
        self.assertAlmostEqual(0.4033, values[11], delta=1e-4)

        values = result['Speed'].array
        self.assertAlmostEqual(0.6827, values[0], delta=1e-4)
        self.assertAlmostEqual(0.3962, values[4], delta=1e-4)
        self.assertAlmostEqual(0.4460, values[7], delta=1e-4)

        values = result['Animal'].array
        self.assertAlmostEqual(0.7887, values[0], delta=1e-4)
        self.assertAlmostEqual(0.3248, values[5], delta=1e-4)
        self.assertAlmostEqual(0.6190, values[11], delta=1e-4)
        self.assertAlmostEqual(0.1309, values[13], delta=1e-4)
        self.assertAlmostEqual(0.8370, values[15], delta=1e-4)

    def test_hierarchical_part_named_cols(self):
        """Test that the encoder works with a partial hierarchy."""
        enc = encoders.TargetEncoder(
            verbose=1,
            smoothing=2,
            min_samples_leaf=2,
            hierarchy=self.hierarchical_map,
            cols=['Compass'],
        )
        result = enc.fit_transform(
            self.hierarchical_cat_example, self.hierarchical_cat_example['target']
        )

        values = result['Compass'].array
        self.assertAlmostEqual(0.6226, values[0], delta=1e-4)
        self.assertAlmostEqual(0.9038, values[2], delta=1e-4)
        self.assertAlmostEqual(0.1766, values[5], delta=1e-4)
        self.assertAlmostEqual(0.4605, values[7], delta=1e-4)
        self.assertAlmostEqual(0.4033, values[11], delta=1e-4)

        values = result['Speed'].array
        self.assertEqual('slow', values[0])

    def test_hierarchy_pandas_index(self):
        """Test that the encoder works with a pandas index."""
        df = pd.DataFrame(
            {
                'hello': ['a', 'b', 'c', 'a', 'a', 'b', 'c', 'd', 'd'],
                'world': [0, 1, 0, 0, 1, 0, 0, 1, 1],
            },
            columns=pd.Index(['hello', 'world']),
        )
        cols = pd.Index(['hello'])

        self.hierarchical_map = {
            'hello': {'A': ('a', 'b'), 'B': ('c', 'd')},
        }

        enc = encoders.TargetEncoder(
            verbose=1, smoothing=2, min_samples_leaf=2, hierarchy=self.hierarchical_map, cols=cols
        )
        result = enc.fit_transform(df, df['world'])

        values = result['hello'].array
        self.assertAlmostEqual(0.3616, values[0], delta=1e-4)
        self.assertAlmostEqual(0.4541, values[1], delta=1e-4)
        self.assertAlmostEqual(0.2425, values[2], delta=1e-4)
        self.assertAlmostEqual(0.7425, values[7], delta=1e-4)

    def test_hierarchy_single_mapping(self):
        """Test that mapping a single column works."""
        enc = encoders.TargetEncoder(
            verbose=1,
            smoothing=2,
            min_samples_leaf=2,
            hierarchy=self.hierarchical_map,
            cols=['Plant'],
        )
        result = enc.fit_transform(
            self.hierarchical_cat_example, self.hierarchical_cat_example['target']
        )

        values = result['Plant'].array
        self.assertAlmostEqual(0.6828, values[0], delta=1e-4)
        self.assertAlmostEqual(0.5, values[4], delta=1e-4)
        self.assertAlmostEqual(0.5, values[8], delta=1e-4)
        self.assertAlmostEqual(0.3172, values[12], delta=1e-4)

    def test_hierarchy_no_mapping(self):
        """Test that a trivial hierarchy mapping label to itself works."""
        hierarchical_map = {
            'Plant': {
                'Rose': 'Rose',
                'Daisy': 'Daisy',
                'Daffodil': 'Daffodil',
                'Bluebell': 'Bluebell',
            }
        }

        enc = encoders.TargetEncoder(
            verbose=1, smoothing=2, min_samples_leaf=2, hierarchy=hierarchical_map, cols=['Plant']
        )
        result = enc.fit_transform(
            self.hierarchical_cat_example, self.hierarchical_cat_example['target']
        )

        values = result['Plant'].array
        self.assertAlmostEqual(0.6828, values[0], delta=1e-4)
        self.assertAlmostEqual(0.5, values[4], delta=1e-4)
        self.assertAlmostEqual(0.5, values[8], delta=1e-4)
        self.assertAlmostEqual(0.3172, values[12], delta=1e-4)

    def test_hierarchy_integer_column(self):
        """Use the original integer label for both the input and the hierarchy."""
        values = np.array(list('abcd')).reshape(-1, 1)
        groups = {'north': ('a', 'b'), 'south': ('c', 'd')}
        low = 0.25 / (1 + np.exp(1))
        for col, X in [(0, values), (42, pd.DataFrame(values, columns=[42]))]:
            with self.subTest(col=col):
                enc = encoders.TargetEncoder(
                    cols=[col], hierarchy={col: groups}, min_samples_leaf=1, smoothing=1
                )
                result = enc.fit_transform(X, [0, 0, 1, 1])
                np.testing.assert_allclose(result[col], [low, low, 1 - low, 1 - low])

    def test_hierarchy_error(self):
        """Test that an error is raised when the hierarchy dictionary is invalid."""
        groups = {'Flower': {'Rose': ('Pink', 'Yellow', 'Red')}, 'Tree': 'Ash'}
        for col in ['Plant', 0]:
            with self.subTest(col=col), self.assertRaises(ValueError):
                encoders.TargetEncoder(hierarchy={col: groups}, cols=[col])

    def test_trivial_hierarchy(self):
        """Test that a trivial hierarchy works."""
        trivial_hierarchical_map = {'Plant': {'Plant': ('Rose', 'Daisy', 'Daffodil', 'Bluebell')}}

        enc_hier = encoders.TargetEncoder(
            verbose=1,
            smoothing=2,
            min_samples_leaf=2,
            hierarchy=trivial_hierarchical_map,
            cols=['Plant'],
        )
        result_hier = enc_hier.fit_transform(
            self.hierarchical_cat_example, self.hierarchical_cat_example['target']
        )
        enc_no_hier = encoders.TargetEncoder(
            verbose=1, smoothing=2, min_samples_leaf=2, cols=['Plant']
        )
        result_no_hier = enc_no_hier.fit_transform(
            self.hierarchical_cat_example, self.hierarchical_cat_example['target']
        )
        pd.testing.assert_series_equal(result_hier['Plant'], result_no_hier['Plant'])

    def test_hierarchy_multi_level(self):
        """Test that hierarchy works with a multi-level hierarchy."""
        hierarchy_multi_level_df = pd.DataFrame(
            {
                'Animal': [
                    'Cat',
                    'Cat',
                    'Dog',
                    'Dog',
                    'Dog',
                    'Osprey',
                    'Kite',
                    'Kite',
                    'Carp',
                    'Carp',
                    'Carp',
                    'Clownfish',
                    'Clownfish',
                    'Lizard',
                    'Snake',
                    'Snake',
                ],
                'target': [1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1],
            },
            columns=['Animal', 'target'],
        )
        hierarchy_multi_level = {
            'Animal': {
                'Warm-Blooded': {
                    'Mammals': ('Cat', 'Dog'),
                    'Birds': ('Osprey', 'Kite'),
                    'Fish': ('Carp', 'Clownfish'),
                },
                'Cold-Blooded': {'Reptiles': ('Lizard'), 'Amphibians': ('Snake', 'Frog')},
            }
        }

        enc = encoders.TargetEncoder(
            verbose=1,
            smoothing=2,
            min_samples_leaf=2,
            hierarchy=hierarchy_multi_level,
            cols=['Animal'],
        )
        result = enc.fit_transform(hierarchy_multi_level_df, hierarchy_multi_level_df['target'])

        values = result['Animal'].array
        self.assertAlmostEqual(0.6261, values[0], delta=1e-4)
        self.assertAlmostEqual(0.9065, values[2], delta=1e-4)
        self.assertAlmostEqual(0.2556, values[5], delta=1e-4)
        self.assertAlmostEqual(0.3680, values[8], delta=1e-4)
        self.assertAlmostEqual(0.4626, values[11], delta=1e-4)
        self.assertAlmostEqual(0.1535, values[13], delta=1e-4)
        self.assertAlmostEqual(0.4741, values[14], delta=1e-4)

    def test_hierarchy_columnwise_compass(self):
        """Test that hierarchy works with a columnwise hierarchy."""
        X, y = load_compass()
        cols = X.columns[~X.columns.str.startswith('HIER')]
        HIER_cols = X.columns[X.columns.str.startswith('HIER')]
        enc = encoders.TargetEncoder(
            verbose=1, smoothing=2, min_samples_leaf=2, hierarchy=X[HIER_cols], cols=['compass']
        )
        result = enc.fit_transform(X[cols], y)

        values = result['compass'].array
        self.assertAlmostEqual(0.6226, values[0], delta=1e-4)
        self.assertAlmostEqual(0.9038, values[2], delta=1e-4)
        self.assertAlmostEqual(0.1766, values[5], delta=1e-4)
        self.assertAlmostEqual(0.4605, values[7], delta=1e-4)
        self.assertAlmostEqual(0.4033, values[11], delta=1e-4)

    def test_hierarchy_columnwise_postcodes(self):
        """Test that hierarchy works with a columnwise hierarchy."""
        X, y = load_postcodes('binary')
        cols = X.columns[~X.columns.str.startswith('HIER')]
        HIER_cols = X.columns[X.columns.str.startswith('HIER')]
        enc = encoders.TargetEncoder(
            verbose=1, smoothing=2, min_samples_leaf=2, hierarchy=X[HIER_cols], cols=['postcode']
        )
        result = enc.fit_transform(X[cols], y)

        values = result['postcode'].array
        self.assertAlmostEqual(0.8448, values[0], delta=1e-4)

    def test_hierarchy_columnwise_missing_level(self):
        """Test that an error is raised when a hierarchy is given but a sub-column is missing."""
        X, y = load_postcodes('binary')
        HIER_cols = ['HIER_postcode_1', 'HIER_postcode_2', 'HIER_postcode_4']
        with self.assertRaises(ValueError):
            encoders.TargetEncoder(
                verbose=1,
                smoothing=2,
                min_samples_leaf=2,
                hierarchy=X[HIER_cols],
                cols=['postcode'],
            )

    def test_hierarchy_columnwise_index_mismatch(self):
        """Test that a columnwise hierarchy without rows for all of X raises an error."""
        X = pd.DataFrame({'c': ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']})
        y = pd.Series([1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0])
        hierarchy = pd.DataFrame({'HIER_c_1': ['P', 'P', 'P', 'P', 'Q', 'Q', 'Q', 'Q']})
        params = {'cols': ['c'], 'min_samples_leaf': 2, 'smoothing': 1.0}
        expected = encoders.TargetEncoder(hierarchy=hierarchy, **params).fit_transform(X, y)

        index = pd.Index(range(10, 18))
        X_shifted, y_shifted = X.set_index(index), y.set_axis(index)
        for bad_hierarchy in (hierarchy, hierarchy.set_index(index).iloc[:4]):
            with self.subTest(index=bad_hierarchy.index):
                enc = encoders.TargetEncoder(hierarchy=bad_hierarchy, **params)
                with self.assertRaisesRegex(ValueError, 'hierarchy'):
                    enc.fit(X_shifted, y_shifted)

        # Rows are matched by index label, so extra or reordered hierarchy rows are fine.
        extra = pd.concat([hierarchy.set_index(index).iloc[::-1], hierarchy])
        result = encoders.TargetEncoder(hierarchy=extra, **params).fit_transform(
            X_shifted, y_shifted
        )
        np.testing.assert_allclose(result['c'].to_numpy(), expected['c'].to_numpy())

    def test_hierarchy_columnwise_extra_rows_alias_level(self):
        """Extra hierarchy rows must not prevent skipping a 1-to-1 alias level on X."""
        X = pd.DataFrame({'c': list('aabbccdd')})
        y = pd.Series([0, 0, 0, 1, 1, 0, 1, 1])
        hierarchy = pd.DataFrame({'HIER_c_1': list('AABBCCDDDD')})
        params = {'cols': ['c'], 'min_samples_leaf': 2, 'smoothing': 1}

        expected = encoders.TargetEncoder(hierarchy=hierarchy.loc[X.index], **params).fit_transform(
            X, y
        )
        no_hierarchy = encoders.TargetEncoder(**params).fit_transform(X, y)
        pd.testing.assert_frame_equal(expected, no_hierarchy)

        result = encoders.TargetEncoder(hierarchy=hierarchy, **params).fit_transform(X, y)
        pd.testing.assert_frame_equal(result, expected)

    def test_hierarchy_columnwise_extra_rows_postcodes_cv(self):
        """Passing the full postcodes hierarchy to a CV fold must match slicing to X.index."""
        X_pc, y_pc = load_postcodes('binary')
        hier_cols = ['HIER_postcode_1', 'HIER_postcode_2', 'HIER_postcode_3', 'HIER_postcode_4']
        pc_params = {'cols': ['postcode'], 'smoothing': 2, 'min_samples_leaf': 2}
        for fold, (train_idx, _) in enumerate(StratifiedKFold(n_splits=5).split(X_pc, y_pc)):
            with self.subTest(fold=fold):
                X_tr = X_pc.iloc[train_idx][['postcode']]
                y_tr = y_pc.iloc[train_idx]
                res_full = encoders.TargetEncoder(
                    hierarchy=X_pc[hier_cols], **pc_params
                ).fit_transform(X_tr, y_tr)
                res_sub = encoders.TargetEncoder(
                    hierarchy=X_pc.loc[X_tr.index, hier_cols], **pc_params
                ).fit_transform(X_tr, y_tr)
                pd.testing.assert_frame_equal(res_full, res_sub)

    def test_hierarchy_columnwise_extra_rows_constant_level(self):
        """A level constant on X must still be skipped when held-out hierarchy rows vary."""
        X = pd.DataFrame({'c': list('aabbccdd')})
        y = pd.Series([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
        hierarchy = pd.DataFrame(
            {
                'HIER_c_1': ['N', 'N', 'N', 'N', 'S', 'S', 'S', 'S', 'N', 'S'],
                'HIER_c_2': ['ALL'] * 8 + ['OTHER', 'OTHER'],
            }
        )
        params = {'cols': ['c'], 'min_samples_leaf': 2, 'smoothing': 1}

        expected = encoders.TargetEncoder(hierarchy=hierarchy.loc[X.index], **params).fit_transform(
            X, y
        )
        without_constant = encoders.TargetEncoder(
            hierarchy=hierarchy.loc[X.index, ['HIER_c_1']], **params
        ).fit_transform(X, y)
        pd.testing.assert_frame_equal(expected, without_constant)

        result = encoders.TargetEncoder(hierarchy=hierarchy, **params).fit_transform(X, y)
        pd.testing.assert_frame_equal(result, expected)

    def test_hierarchy_columnwise_extra_rows_multilevel_no_leakage(self):
        """Held-out hierarchy rows must not leak into multi-level parent-prior averages."""
        X = pd.DataFrame({'c': ['a', 'a', 'b', 'b', 'c', 'd', 'e', 'e', 'f', 'f', 'g', 'h']})
        y = pd.Series([0.0] * 6 + [10.0] * 6)
        hierarchy = pd.DataFrame(
            {
                'HIER_c_1': ['P1'] * 6 + ['P2'] * 6 + ['P2'] * 6,
                'HIER_c_2': ['M1'] * 4 + ['M2'] * 2 + ['M3'] * 4 + ['M4'] * 2 + ['M1'] * 6,
            }
        )
        params = {'cols': ['c'], 'min_samples_leaf': 2, 'smoothing': 1}

        expected = encoders.TargetEncoder(hierarchy=hierarchy.loc[X.index], **params).fit_transform(
            X, y
        )
        result = encoders.TargetEncoder(hierarchy=hierarchy, **params).fit_transform(X, y)
        pd.testing.assert_frame_equal(result, expected)

    def test_hierarchy_columnwise_reordered_extra_rows_and_duplicate_index(self):
        """Reordered extra hierarchy rows align by label and duplicate indices still fit."""
        X = pd.DataFrame({'c': list('aabbccdd')}, index=pd.Index(range(10, 18)))
        y = pd.Series([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], index=X.index)
        hierarchy = pd.DataFrame(
            {
                'HIER_c_1': ['N', 'N', 'N', 'N', 'S', 'S', 'S', 'S', 'N', 'S'],
                'HIER_c_2': list('AABBCCDDDD'),
            },
            index=pd.Index(range(10, 20)),
        )
        params = {'cols': ['c'], 'min_samples_leaf': 2, 'smoothing': 1}

        with self.subTest(case='reordered_extra_rows'):
            expected = encoders.TargetEncoder(
                hierarchy=hierarchy.loc[X.index], **params
            ).fit_transform(X, y)
            reordered = encoders.TargetEncoder(
                hierarchy=hierarchy.iloc[::-1], **params
            ).fit_transform(X, y)
            pd.testing.assert_frame_equal(reordered, expected)

        with self.subTest(case='identical_duplicate_index'):
            dup_index = pd.Index([0, 0, 1, 1, 2, 2, 3, 3])
            X_dup = pd.DataFrame({'c': ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']}, index=dup_index)
            y_dup = pd.Series([1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0], index=dup_index)
            hier_dup = pd.DataFrame(
                {'HIER_c_1': ['P', 'P', 'P', 'P', 'Q', 'Q', 'Q', 'Q']}, index=dup_index
            )
            res_dup = encoders.TargetEncoder(hierarchy=hier_dup, **params).fit_transform(
                X_dup, y_dup
            )
            res_unique = encoders.TargetEncoder(
                hierarchy=hier_dup.reset_index(drop=True), **params
            ).fit_transform(X_dup.reset_index(drop=True), y_dup.reset_index(drop=True))
            np.testing.assert_allclose(res_dup['c'].to_numpy(), res_unique['c'].to_numpy())

    def test_hierarchy_columnwise_boolean_and_categorical_indices(self):
        """Boolean, duplicate Categorical, and overlapping Interval indices align by label."""
        params = {'cols': ['c'], 'min_samples_leaf': 2, 'smoothing': 1}

        for dtype in (bool, 'boolean', object):
            with self.subTest(case='boolean_subset', dtype=dtype):
                X_bool = pd.DataFrame({'c': ['a']}, index=pd.Index([True], dtype=dtype))
                y_bool = pd.Series([1.0], index=X_bool.index)
                hier_bool = pd.DataFrame(
                    {'HIER_c_1': ['P1', 'P2']}, index=pd.Index([True, False], dtype=dtype)
                )
                result = encoders.TargetEncoder(hierarchy=hier_bool, **params).fit_transform(
                    X_bool, y_bool
                )
                np.testing.assert_allclose(result['c'].to_numpy(), [1.0])

            with self.subTest(case='boolean_reordered', dtype=dtype):
                X_bool = pd.DataFrame({'c': ['a', 'b']}, index=pd.Index([False, True], dtype=dtype))
                y_bool = pd.Series([0.0, 10.0], index=X_bool.index)
                hier_bool = pd.DataFrame(
                    {'HIER_c_1': ['P_true', 'P_false']},
                    index=pd.Index([True, False], dtype=dtype),
                )
                result = encoders.TargetEncoder(hierarchy=hier_bool, **params).fit_transform(
                    X_bool, y_bool
                )
                expected = encoders.TargetEncoder(
                    hierarchy=pd.DataFrame({'HIER_c_1': ['P_false', 'P_true']}, index=X_bool.index),
                    **params,
                ).fit_transform(X_bool, y_bool)
                pd.testing.assert_frame_equal(result, expected)

        with self.subTest(case='duplicate_categorical_extra_category'):
            x_idx = pd.CategoricalIndex(
                ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd'], categories=list('abcd')
            )
            h_idx = pd.CategoricalIndex(
                ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd'], categories=list('abcde')
            )
            X_cat = pd.DataFrame({'c': ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']}, index=x_idx)
            y_cat = pd.Series([1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0], index=x_idx)
            hier_cat = pd.DataFrame(
                {'HIER_c_1': ['P', 'P', 'P', 'P', 'Q', 'Q', 'Q', 'Q']}, index=h_idx
            )
            result = encoders.TargetEncoder(hierarchy=hier_cat, **params).fit_transform(
                X_cat, y_cat
            )
            expected = encoders.TargetEncoder(
                hierarchy=hier_cat.reset_index(drop=True), **params
            ).fit_transform(X_cat.reset_index(drop=True), y_cat.reset_index(drop=True))
            np.testing.assert_allclose(result['c'].to_numpy(), expected['c'].to_numpy())

        with self.subTest(case='overlapping_interval_index'):
            x_idx = pd.IntervalIndex.from_tuples([(0, 2), (1, 3), (2, 4), (3, 5)])
            h_idx = pd.IntervalIndex.from_tuples([(3, 5), (2, 4), (1, 3), (0, 2), (4, 6)])
            X_iv = pd.DataFrame({'c': ['a', 'a', 'b', 'b']}, index=x_idx)
            y_iv = pd.Series([0.0, 1.0, 10.0, 11.0], index=x_idx)
            hier_iv = pd.DataFrame({'HIER_c_1': ['Q', 'Q', 'P', 'P', 'EXTRA']}, index=h_idx)
            result = encoders.TargetEncoder(hierarchy=hier_iv, **params).fit_transform(X_iv, y_iv)
            expected = encoders.TargetEncoder(
                hierarchy=pd.DataFrame({'HIER_c_1': ['P', 'P', 'Q', 'Q']}, index=x_idx),
                **params,
            ).fit_transform(X_iv, y_iv)
            pd.testing.assert_frame_equal(result, expected)

        with self.subTest(case='cross_dtype_int_vs_categorical_bool_dup'):
            x_idx = pd.Index([0, 0, 1, 1], dtype='int64')
            h_idx = pd.CategoricalIndex([False, False, True, True])
            X_cb = pd.DataFrame({'c': ['a', 'b', 'c', 'd']}, index=x_idx)
            y_cb = pd.Series([0.0, 1.0, 10.0, 11.0], index=x_idx)
            hier_cb = pd.DataFrame({'HIER_c_1': ['P', 'P', 'Q', 'Q']}, index=h_idx)
            result = encoders.TargetEncoder(hierarchy=hier_cb, **params).fit_transform(X_cb, y_cb)
            expected = encoders.TargetEncoder(
                hierarchy=hier_cb.reset_index(drop=True), **params
            ).fit_transform(X_cb.reset_index(drop=True), y_cb.reset_index(drop=True))
            np.testing.assert_allclose(result['c'].to_numpy(), expected['c'].to_numpy())

        with self.subTest(case='categorical_datetime_vs_dup_extra_datetime'):
            dates = pd.date_range('2024-01-01', periods=8)
            x_idx = pd.CategoricalIndex(dates)
            h_idx = dates.append(pd.DatetimeIndex(['2024-01-09', '2024-01-09']))
            X_dt = pd.DataFrame({'c': ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']}, index=x_idx)
            y_dt = pd.Series([0.0, 0.0, 1.0, 1.0, 10.0, 10.0, 11.0, 11.0], index=x_idx)
            hier_dt = pd.DataFrame(
                {'HIER_c_1': ['P', 'P', 'P', 'P', 'Q', 'Q', 'Q', 'Q', 'R', 'R']}, index=h_idx
            )
            result = encoders.TargetEncoder(hierarchy=hier_dt, **params).fit_transform(X_dt, y_dt)
            expected = encoders.TargetEncoder(
                hierarchy=hier_dt.iloc[:8].reset_index(drop=True), **params
            ).fit_transform(X_dt.reset_index(drop=True), y_dt.reset_index(drop=True))
            np.testing.assert_allclose(result['c'].to_numpy(), expected['c'].to_numpy())

        with self.subTest(case='int_vs_nullable_boolean_extra_na'):
            x_idx = pd.Index([0, 1], dtype='int64')
            h_idx = pd.Index([False, True, pd.NA], dtype='boolean')
            X_nb = pd.DataFrame({'c': ['a', 'b']}, index=x_idx)
            y_nb = pd.Series([0.0, 10.0], index=x_idx)
            hier_nb = pd.DataFrame({'HIER_c_1': ['A', 'B', 'B']}, index=h_idx)
            result = encoders.TargetEncoder(hierarchy=hier_nb, **params).fit_transform(X_nb, y_nb)
            expected = encoders.TargetEncoder(**params).fit_transform(X_nb, y_nb)
            pd.testing.assert_frame_equal(result, expected)

        with self.subTest(case='multiindex_swapped_and_disjoint_names'):
            x_idx = pd.MultiIndex.from_tuples(
                [(0, 0), (0, 1), (0, 2), (1, 1)], names=['a', 'b']
            )
            X_mi = pd.DataFrame({'c': ['a', 'b', 'c', 'd']}, index=x_idx)
            y_mi = pd.Series([0.0, 1.0, 10.0, 11.0], index=x_idx)
            expected = encoders.TargetEncoder(
                hierarchy=pd.DataFrame({'HIER_c_1': ['P1', 'P1', 'P2', 'P2']}, index=x_idx),
                **params,
            ).fit_transform(X_mi, y_mi)
            for h_names in (['b', 'a'], ['x', 'y'], [None, None], [None, 'b']):
                h_idx = pd.MultiIndex.from_tuples(
                    [(0, 0), (0, 1), (0, 2), (1, 1), (1, 0), (2, 0)], names=h_names
                )
                hier_mi = pd.DataFrame(
                    {'HIER_c_1': ['P1', 'P1', 'P2', 'P2', 'BAD1', 'BAD2']}, index=h_idx
                )
                result = encoders.TargetEncoder(hierarchy=hier_mi, **params).fit_transform(
                    X_mi, y_mi
                )
                pd.testing.assert_frame_equal(result, expected)

        with self.subTest(case='bool_vs_nullable_int_and_uint64_vs_int64_na'):
            X_b = pd.DataFrame({'c': ['a', 'b']}, index=pd.Index([False, True], dtype=bool))
            y_b = pd.Series([0.0, 10.0], index=X_b.index)
            hier_i = pd.DataFrame(
                {'HIER_c_1': ['A', 'B', 'B']}, index=pd.Index([0, 1, pd.NA], dtype='Int64')
            )
            res_b = encoders.TargetEncoder(hierarchy=hier_i, **params).fit_transform(X_b, y_b)
            exp_b = encoders.TargetEncoder(**params).fit_transform(X_b, y_b)
            pd.testing.assert_frame_equal(res_b, exp_b)

            X_u = pd.DataFrame(
                {'c': ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']},
                index=pd.Index(range(8), dtype='uint64'),
            )
            y_u = pd.Series([0.0, 0.0, 1.0, 1.0, 10.0, 10.0, 11.0, 11.0], index=X_u.index)
            hier_u = pd.DataFrame(
                {'HIER_c_1': ['P'] * 4 + ['Q'] * 4 + ['R', 'R']},
                index=pd.Index(list(range(8)) + [8, pd.NA], dtype='Int64'),
            )
            res_u = encoders.TargetEncoder(hierarchy=hier_u, **params).fit_transform(X_u, y_u)
            exp_u = encoders.TargetEncoder(
                hierarchy=hier_u.iloc[:8].set_axis(X_u.index), **params
            ).fit_transform(X_u, y_u)
            pd.testing.assert_frame_equal(res_u, exp_u)

        with self.subTest(case='signed_unsigned_64_above_2_53_and_identity_join'):
            x_mi = pd.MultiIndex.from_arrays(
                [pd.Index([2**53 + i for i in range(4)], dtype='UInt64'), ['g0', 'g0', 'g1', 'g1']],
                names=['k', 'g'],
            )
            h_mi = pd.MultiIndex.from_arrays(
                [
                    pd.Index([2**53 + i for i in range(4)] + [-1, -1], dtype='int64'),
                    ['g0', 'g0', 'g1', 'g1', 'g2', 'g2'],
                ],
                names=['k', 'g'],
            )
            X_64 = pd.DataFrame({'c': ['a', 'b', 'c', 'd']}, index=x_mi)
            y_64 = pd.Series([0.0, 1.0, 10.0, 11.0], index=x_mi)
            hier_64 = pd.DataFrame({'HIER_c_1': ['P1', 'P2', 'P1', 'P2', 'X', 'X']}, index=h_mi)
            res_64 = encoders.TargetEncoder(hierarchy=hier_64, **params).fit_transform(X_64, y_64)
            exp_64 = encoders.TargetEncoder(
                hierarchy=hier_64.iloc[:4].set_axis(x_mi), **params
            ).fit_transform(X_64, y_64)
            pd.testing.assert_frame_equal(res_64, exp_64)

            X_b2 = pd.DataFrame({'c': ['a', 'b']}, index=pd.Index([False, True], dtype=bool))
            y_b2 = pd.Series([0.0, 10.0], index=X_b2.index)
            hier_b2 = pd.DataFrame(
                {'HIER_c_1': ['A', 'B', 'B', 'B']},
                index=pd.Index([0, 1, pd.NA, pd.NA], dtype='Int64'),
            )
            res_b2 = encoders.TargetEncoder(hierarchy=hier_b2, **params).fit_transform(X_b2, y_b2)
            exp_b2 = encoders.TargetEncoder(**params).fit_transform(X_b2, y_b2)
            pd.testing.assert_frame_equal(res_b2, exp_b2)

        with self.subTest(case='float_vs_int64_and_monotonic_multiindex_with_nan'):
            x_f = pd.Index([float(2**53 + 2 * i) for i in range(4)], dtype='float64')
            h_i = pd.Index(
                [2**53, 2**53 + 1, 2**53 + 2, 2**53 + 4, 2**53 + 6, -1, -1], dtype='int64'
            )
            X_f = pd.DataFrame({'c': ['a', 'b', 'c', 'd']}, index=x_f)
            y_f = pd.Series([0.0, 1.0, 10.0, 11.0], index=x_f)
            hier_f = pd.DataFrame(
                {'HIER_c_1': ['P1', 'EXTRA', 'P2', 'P1', 'P2', 'EX', 'EX']}, index=h_i
            )
            res_f = encoders.TargetEncoder(hierarchy=hier_f, **params).fit_transform(X_f, y_f)
            exp_f = encoders.TargetEncoder(
                hierarchy=hier_f.iloc[[0, 2, 3, 4]].set_axis(x_f), **params
            ).fit_transform(X_f, y_f)
            pd.testing.assert_frame_equal(res_f, exp_f)

            x_mi = pd.MultiIndex.from_arrays(
                [
                    pd.Index(range(8), dtype='int64'),
                    pd.Index(range(100, 108), dtype='uint64'),
                    pd.Index([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan], dtype='float64'),
                ]
            )
            h_mi = pd.MultiIndex.from_arrays(
                [
                    pd.Index(list(range(8)) + [8, 8], dtype='int64'),
                    pd.Index(list(range(100, 108)) + [108, 108], dtype='uint64'),
                    pd.Index([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan, 8.0, 8.0], dtype='float64'),
                ]
            )
            X_mn = pd.DataFrame({'c': ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']}, index=x_mi)
            y_mn = pd.Series([0.0, 0.0, 1.0, 1.0, 10.0, 10.0, 11.0, 11.0], index=x_mi)
            hier_mn = pd.DataFrame(
                {'HIER_c_1': ['P'] * 4 + ['Q'] * 4 + ['R', 'R']}, index=h_mi
            )
            res_mn = encoders.TargetEncoder(hierarchy=hier_mn, **params).fit_transform(X_mn, y_mn)
            exp_mn = encoders.TargetEncoder(
                hierarchy=hier_mn.iloc[:8], **params
            ).fit_transform(X_mn, y_mn)
            pd.testing.assert_frame_equal(res_mn, exp_mn)

    def test_hierarchy_mapping_no_cols(self):
        """Test that an error is raised when the hierarchy is given but no columns to encode."""
        hierarchical_map = {'Compass': {'N': ('N', 'NE'), 'S': ('S', 'SE'), 'W': 'W'}}
        with self.assertRaises(ValueError):
            encoders.TargetEncoder(
                verbose=1, smoothing=2, min_samples_leaf=2, hierarchy=hierarchical_map
            )

    def test_hierarchy_with_missing_values_does_not_depend_on_row_order(self):
        """Test that a missing value seen early does not shift the hierarchical priors."""
        hierarchical_map = {'Animal': {'Feline': ('Cat', 'Tiger'), 'Canine': ('Dog', 'Wolf')}}
        animals = ['Cat', np.nan, 'Dog', 'Tiger', 'Wolf', 'Cat']
        X = pd.DataFrame({'Animal': animals + ['Dog', np.nan, 'Tiger', 'Wolf', 'Cat', 'Dog']})
        y = pd.Series([1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0])
        X_test = pd.DataFrame({'Animal': ['Cat', 'Tiger', 'Dog', 'Wolf']})

        def fitted_values(rows):
            enc = encoders.TargetEncoder(
                smoothing=1, min_samples_leaf=2, hierarchy=hierarchical_map, cols=['Animal']
            )
            enc.fit(X.iloc[rows].reset_index(drop=True), y.iloc[rows].reset_index(drop=True))
            return enc.transform(X_test)['Animal'].to_numpy()

        missing_first = fitted_values([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        missing_last = fitted_values([0, 2, 3, 4, 5, 6, 8, 9, 10, 11, 1, 7])
        np.testing.assert_allclose(missing_first, missing_last)
        np.testing.assert_allclose(missing_first, [0.9936, 0.9881, 0.0576, 0.3571], atol=1e-4)

    def test_hierarchy_leaf_alias_with_reversed_codes(self):
        """A one-to-one city alias must not add a second round of smoothing."""
        X = pd.DataFrame({'city': list('aabbccdd')})
        y = pd.Series([0, 0, 0, 1, 1, 0, 1, 1])
        alias = pd.Categorical(list('AABBCCDD'), categories=list('DCBA'), ordered=True)

        def encode(hierarchy):
            return encoders.TargetEncoder(
                cols=['city'], min_samples_leaf=2, smoothing=1, hierarchy=hierarchy
            ).fit_transform(X, y)

        result = encode(pd.DataFrame({'HIER_city_1': alias}))
        np.testing.assert_allclose(result['city'], [0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.75, 0.75])

        regions = pd.DataFrame({'HIER_city_1': list('NNNNSSSS')})
        pd.testing.assert_frame_equal(encode(regions.assign(HIER_city_2=alias)), encode(regions))

    def test_hierarchy_dataframe_missing_values_under_several_parents(self):
        """Test a columnwise hierarchy where missing values belong to different parents."""
        X = pd.DataFrame({'A': ['a', np.nan, 'b', 'c', np.nan, 'a', 'b', 'c']})
        hierarchy = pd.DataFrame({'HIER_A_1': ['P', 'P', 'P', 'Q', 'Q', 'P', 'P', 'Q']})
        y = pd.Series([1, 0, 1, 0, 1, 1, 0, 0])
        enc = encoders.TargetEncoder(
            smoothing=1, min_samples_leaf=2, hierarchy=hierarchy, cols=['A']
        ).fit(X, y)
        values = enc.transform(pd.DataFrame({'A': ['a', 'b', 'c']}))['A'].to_numpy()
        np.testing.assert_allclose(values, [0.7976, 0.5476, 0.1891], atol=1e-4)

    def test_hierarchy_mapping_cols_missing(self):
        """Test that an error is raised when the dataframe is missing the hierarchy column."""
        X = ['N', 'N', 'NE', 'NE', 'NE', 'SE', 'SE', 'S', 'S', 'S', 'S', 'W', 'W', 'W', 'W', 'W']
        hierarchical_map = {'Compass': {'N': ('N', 'NE'), 'S': ('S', 'SE'), 'W': 'W'}}
        y = [1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1]
        enc = encoders.TargetEncoder(
            verbose=1, smoothing=2, min_samples_leaf=2, hierarchy=hierarchical_map, cols=['Compass']
        )
        with self.assertRaises(ValueError):
            enc.fit_transform(X, y)

    def test_hierarchy_with_scikit_learn_column_transformer(self) -> None:
        """Test that the encoder works with a scikit-learn ColumnTransformer."""
        features: list[str] = ["cat_feature", "int_feature"]
        target: str = "target"

        df: pd.DataFrame = pd.DataFrame({
            "cat_feature": ["aa", "ab", "ac", "ba", "bb", "bc"],
            "int_feature": [10, 11, 9, 8, 12, 10],
            "target": [1, 2, 1, 2, 1, 2]
        })
        hierarchical_map: dict = {
            "cat_feature": {
                "a": ("aa", "ab", "ac"),
                "b": ("ba", "bb", "bc"),
            },
        }

        # Get the encoder values from a simple TargetEncoder
        target_encoder = encoders.TargetEncoder(cols=["cat_feature"], min_samples_leaf=2, smoothing=2, hierarchy=hierarchical_map)
        encoder_values = target_encoder.fit_transform(df[features], df[target])["cat_feature"].values

        # Get the encoder values from a ColumnTransformer
        preprocessor = ColumnTransformer(
            transformers=[
                ("categorical", encoders.TargetEncoder(cols=["cat_feature"], min_samples_leaf=2, smoothing=2, hierarchy=hierarchical_map), ["cat_feature"]),
            ],
            remainder='passthrough',
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
        columntransformer_encoder_values = preprocessor.fit_transform(df[features], df[target])["cat_feature"].values

        # Compare the results
        np.testing.assert_array_almost_equal(encoder_values, columntransformer_encoder_values, decimal=4)


class TestTargetEncoderParameterValidation(TestCase):
    """Invalid smoothing / min_samples_leaf values are rejected at fit time.

    The blend weight is expit((n - min_samples_leaf) / smoothing), so a
    negative smoothing inverts the shrinkage (large categories are pulled
    toward the prior more than small ones) and a NaN in either parameter
    silently turns every encoded value into NaN.
    """

    def setUp(self):
        """Set up the test case."""
        self.train = pd.DataFrame({'city': ['chicago', 'denver', 'chicago', 'denver']})
        self.target = [1, 0, 1, 0]

    def test_smoothing_must_be_finite_and_positive(self):
        """Non-positive or non-finite smoothing is rejected."""
        for smoothing in (0, -5, float('nan'), float('inf')):
            with self.subTest(smoothing=smoothing):
                with self.assertRaisesRegex(ValueError, 'smoothing'):
                    encoders.TargetEncoder(smoothing=smoothing).fit(self.train, self.target)

    def test_min_samples_leaf_must_be_finite_and_non_negative(self):
        """Negative or non-finite min_samples_leaf is rejected."""
        for min_samples_leaf in (-1, float('nan'), float('inf')):
            with self.subTest(min_samples_leaf=min_samples_leaf):
                with self.assertRaisesRegex(ValueError, 'min_samples_leaf'):
                    encoders.TargetEncoder(min_samples_leaf=min_samples_leaf).fit(
                        self.train, self.target
                    )

    def test_valid_parameters_still_fit(self):
        """Boundary-valid parameters still fit and produce no NaNs."""
        result = encoders.TargetEncoder(min_samples_leaf=0, smoothing=1).fit_transform(
            self.train, self.target
        )
        self.assertFalse(result['city'].isna().any())
