"""Tests for composite_cols: joint encoding of column groups on supervised encoders."""

from unittest import TestCase

import category_encoders as encoders
import numpy as np
import pandas as pd
import pytest


def make_dataset(with_missing: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Small deterministic dataset with low-cardinality categorical columns."""
    rng = np.random.RandomState(7)
    n_rows = 240
    X = pd.DataFrame(
        {
            'product': rng.choice(['phone', 'laptop', 'tablet'], n_rows),
            'color': rng.choice(['red', 'green', 'blue', 'black'], n_rows),
            'region': rng.choice(['north', 'south'], n_rows),
        }
    )
    if with_missing:
        X.loc[0, 'color'] = np.nan
        X.loc[1, 'product'] = np.nan
    y = pd.Series(rng.binomial(1, 0.5, n_rows), name='target')
    return X, y


def concat_manually(X: pd.DataFrame, members: tuple[str, ...]) -> pd.DataFrame:
    """Build the manually-concatenated frame the composite output must match."""
    X = X.copy()
    name = '|'.join(members)
    X[name] = X[members[0]].astype(str)
    for member in members[1:]:
        X[name] = X[name] + '|' + X[member].astype(str)
    X.loc[X[list(members)].isna().any(axis=1), name] = np.nan
    return X


class TestCompositeCols(TestCase):
    """Unit tests for the composite_cols parameter."""

    def test_joint_equals_manual_concat(self):
        """The composite column must equal a manually joined column, encoded alike."""
        for encoder_cls in (
            encoders.TargetEncoder,
            encoders.WOEEncoder,
            encoders.MEstimateEncoder,
        ):
            with self.subTest(encoder=encoder_cls.__name__):
                X, y = make_dataset()
                composite = encoder_cls(composite_cols=[('product', 'color')])
                result = composite.fit(X, y).transform(X, y)

                X_manual = concat_manually(X, ('product', 'color'))
                manual = encoder_cls(cols=['product|color'])
                expected = manual.fit(X_manual[['product|color']], y).transform(
                    X_manual[['product|color']], y
                )

                np.testing.assert_allclose(
                    result['product|color'].to_numpy(), expected['product|color'].to_numpy()
                )
                self.assertEqual(list(result.columns), ['region', 'product|color'])

    def test_joint_equals_manual_concat_with_missing(self):
        """Missing members become a missing composite value on both sides alike."""
        X, y = make_dataset(with_missing=True)
        composite = encoders.TargetEncoder(composite_cols=[('product', 'color')])
        result = composite.fit(X, y).transform(X, y)

        X_manual = concat_manually(X, ('product', 'color'))
        manual = encoders.TargetEncoder(cols=['product|color'])
        expected = manual.fit(X_manual[['product|color']], y).transform(
            X_manual[['product|color']], y
        )

        np.testing.assert_allclose(
            result['product|color'].to_numpy(), expected['product|color'].to_numpy()
        )

    def test_keep_components_retains_encoded_members(self):
        """keep_components keeps the members encoded individually next to the joint."""
        X, y = make_dataset()
        composite = encoders.TargetEncoder(
            composite_cols=[('product', 'color')], keep_components=True
        )
        result = composite.fit(X, y).transform(X, y)
        self.assertEqual(sorted(result.columns), ['color', 'product', 'product|color', 'region'])

        individual = encoders.TargetEncoder(cols=['product'])
        expected = individual.fit(X[['product']], y).transform(X[['product']], y)
        np.testing.assert_allclose(result['product'].to_numpy(), expected['product'].to_numpy())

    def test_feature_names(self):
        """Composite names come from feature_names_out_ automatically."""
        X, y = make_dataset()
        composite = encoders.TargetEncoder(composite_cols=[('product', 'color')])
        composite.fit(X, y)
        np.testing.assert_array_equal(
            composite.get_feature_names_out(), ['region', 'product|color']
        )

        kept = encoders.TargetEncoder(composite_cols=[('product', 'color')], keep_components=True)
        kept.fit(X, y)
        np.testing.assert_array_equal(
            kept.get_feature_names_out(), ['product', 'color', 'region', 'product|color']
        )

    def test_unknown_combination_gets_prior(self):
        """An unseen member combination falls back to the prior like any unknown value."""
        X, y = make_dataset()
        composite = encoders.TargetEncoder(composite_cols=[('product', 'color')])
        composite.fit(X, y)

        X_new = X.head(10).copy()
        X_new['product'] = 'telegraph'  # unseen member value -> unseen combination
        result = composite.transform(X_new)

        np.testing.assert_allclose(result['product|color'].to_numpy(), composite._mean, rtol=1e-12)

    def test_integer_member_matches_after_float_upcast(self):
        """An integer member read back as float (e.g. after a NaN) keeps its combinations."""
        X = pd.DataFrame({'store': [1, 1, 2, 2, 1, 2, 1, 2], 'color': list('rbrbrbrb')})
        y = pd.Series([1, 0, 1, 1, 0, 0, 1, 1])
        composite = encoders.TargetEncoder(
            cols=[], composite_cols=[('store', 'color')], min_samples_leaf=1, smoothing=1
        )
        fitted = composite.fit(X, y).transform(X)['store|color']

        # a missing store in one row turns the whole column into float64
        X_new = pd.DataFrame({'store': [1.0, 2.0, np.nan], 'color': ['b', 'r', 'r']})
        result = composite.transform(X_new)['store|color']

        np.testing.assert_allclose(result.to_numpy(), [fitted[1], fitted[2], composite._mean])

    def test_separator_collision_raises(self):
        """A '|' in the data that collapses two combinations must be rejected."""
        X, y = make_dataset()
        X.loc[0] = ['a|b', 'c', 'north']
        X.loc[1] = ['a', 'b|c', 'south']  # both rows join to 'a|b|c'
        composite = encoders.TargetEncoder(composite_cols=[('product', 'color')])
        with self.assertRaises(ValueError):
            composite.fit(X, y)

    def test_separator_collision_with_fitted_value_raises_at_transform(self):
        """An unseen combination joining to a fitted value must not reuse its encoding."""
        X = pd.DataFrame({'product': ['a|b', 'a|b', 'x', 'x'], 'color': ['c', 'c', 'y', 'y']})
        y = pd.Series([1, 1, 0, 0])
        composite = encoders.TargetEncoder(
            cols=[], composite_cols=[('product', 'color')], min_samples_leaf=1, smoothing=0.01
        )
        composite.fit(X, y)

        # ('a', 'b|c') was never fitted, but joins to the fitted 'a|b|c'
        X_new = pd.DataFrame({'product': ['a'], 'color': ['b|c']})
        with self.assertRaises(ValueError):
            composite.transform(X_new)

        # the fitted combination itself still transforms normally
        result = composite.transform(X.head(1))
        self.assertAlmostEqual(result['product|color'].iloc[0], 1.0)

    def test_refit_resets_composite_state(self):
        """Refitting rebuilds the composite state instead of appending to it."""
        X, y = make_dataset()
        composite = encoders.TargetEncoder(composite_cols=[('product', 'color')])
        composite.fit(X, y)

        X2, y2 = make_dataset()
        composite.fit(X2, y2)

        self.assertEqual(list(composite.composite_members_), ['product|color'])
        self.assertEqual(list(composite.get_feature_names_out()), ['region', 'product|color'])

    def test_composite_with_explicit_cols(self):
        """Composites work independently of the cols selection."""
        X, y = make_dataset()
        composite = encoders.TargetEncoder(cols=['region'], composite_cols=[('product', 'color')])
        result = composite.fit(X, y).transform(X, y)
        self.assertEqual(list(result.columns), ['region', 'product|color'])

    def test_fit_leaves_the_callers_cols_list_alone(self):
        """The composite and kept member names must not leak into the list passed as cols."""
        X, y = make_dataset()
        cols = ['region']
        encoders.TargetEncoder(
            cols=cols, composite_cols=[('product', 'color')], keep_components=True
        ).fit(X, y)
        self.assertEqual(cols, ['region'])
        # the same list can still be handed to another encoder
        encoders.OneHotEncoder(cols=cols).fit(X)

    def test_refit_without_composites_drops_composite_cols(self):
        """Columns appended for composite_cols do not survive into a refit without them."""
        X, y = make_dataset()
        composite = encoders.TargetEncoder(
            cols=['region'], composite_cols=[('product', 'color')], keep_components=True
        )
        composite.fit(X, y)
        composite.set_params(composite_cols=None, keep_components=False)
        result = composite.fit(X, y).transform(X)
        self.assertEqual(composite.cols, ['region'])
        self.assertEqual(list(result.columns), ['product', 'color', 'region'])

    def test_default_composite_cols_is_parity(self):
        """Without composites the encoder behaves exactly as before."""
        X, y = make_dataset()
        base = encoders.TargetEncoder().fit(X, y).transform(X, y)
        off = encoders.TargetEncoder(composite_cols=None).fit(X, y).transform(X, y)
        pd.testing.assert_frame_equal(base, off)

    def test_unsupervised_encoder_rejects_composites(self):
        """composite_cols is a supervised-encoder feature; unsupervised use is rejected."""
        X, y = make_dataset()
        ordinal = encoders.OrdinalEncoder()
        ordinal.composite_cols = [('product', 'color')]  # not exposed on unsupervised inits
        with self.assertRaises(ValueError):
            ordinal.fit(X, y)


@pytest.mark.parametrize(
    'encoder_cls',
    [
        encoders.TargetEncoder,
        encoders.MEstimateEncoder,
        encoders.WOEEncoder,
        encoders.JamesSteinEncoder,
        encoders.LeaveOneOutEncoder,
        encoders.CatBoostEncoder,
        encoders.QuantileEncoder,
    ],
)
@pytest.mark.parametrize('handle_unknown,drop_invariant', [('error', False), ('value', True)])
def test_composites_with_rare_members(encoder_cls, handle_unknown, drop_invariant):
    """The fit-time transform must build composites before grouping rare members."""
    # Each pair occurs twice, so none of the pairs are grouped. Each member
    # has two rare levels that are grouped, leaving only the pair predictive.
    X = pd.DataFrame(
        {
            'product': ['phone'] * 4 + ['laptop'] * 2 + ['tablet'] * 2,
            'color': ['red'] * 2 + ['blue'] * 2 + ['black'] * 4,
        }
    )
    y = pd.Series([0, 0, 1, 1, 0, 0, 1, 1])
    members = ('product', 'color')
    params = {
        'min_group_size': 3,
        'handle_unknown': handle_unknown,
        'drop_invariant': drop_invariant,
    }
    manual = concat_manually(X, members)
    expected = encoder_cls(**params).fit(manual, y).transform(manual)
    encoder = encoder_cls(composite_cols=[members], keep_components=True, **params)
    result = encoder.fit(X, y).transform(X)

    assert 'product|color' in result
    assert result['product|color'].nunique() == 2
    pd.testing.assert_frame_equal(result, expected)
    np.testing.assert_array_equal(encoder.get_feature_names_out(), expected.columns)
