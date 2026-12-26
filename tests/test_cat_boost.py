"""Tests for cat boost encoder."""

from unittest import TestCase  # or `from unittest import ...` if on Python 3.4+

import category_encoders as encoders
import numpy as np
import pandas as pd
import pytest


class TestCatBoostEncoder(TestCase):
    """Tests for the CatBoostEncoder."""

    def test_cat_boost(self):
        """Test the CatBoostEncoder."""
        X = pd.DataFrame({'col1': ['A', 'B', 'B', 'C', 'A']})
        y = pd.Series([1, 0, 1, 0, 1])
        enc = encoders.CatBoostEncoder()
        obtained = enc.fit_transform(X, y)
        self.assertEqual(
            list(obtained['col1']),
            [0.6, 0.6, 0.6 / 2, 0.6, 1.6 / 2],
            'The nominator is incremented by the prior. The denominator by 1.',
        )

        # For testing set, use statistics calculated on all the training data.
        # See: CatBoost: unbiased boosting with categorical features, page 4.
        X_t = pd.DataFrame({'col1': ['B', 'B', 'A']})
        obtained = enc.transform(X_t)
        self.assertEqual(list(obtained['col1']), [1.6 / 3, 1.6 / 3, 2.6 / 3])

    def test_cat_boost_missing(self):
        """Test the CatBoostEncoder with missing values.

        Should impute according to cat boost for missing values.
        """
        X = pd.DataFrame({'col1': ['A', 'B', 'B', 'C', 'A', np.nan, np.nan, np.nan]})
        y = pd.Series([1, 0, 1, 0, 1, 0, 1, 0])
        enc = encoders.CatBoostEncoder(handle_missing='value')
        obtained = enc.fit_transform(X, y)
        self.assertEqual(
            list(obtained['col1']),
            [0.5, 0.5, 0.5 / 2, 0.5, 1.5 / 2, 0.5, 0.5 / 2, 1.5 / 3],
            'We treat None as another category.',
        )

        X_t = pd.DataFrame({'col1': ['B', 'B', 'A', np.nan]})
        obtained = enc.transform(X_t)
        self.assertEqual(list(obtained['col1']), [1.5 / 3, 1.5 / 3, 2.5 / 3, 1.5 / 4])

    def test_cat_boost_reference(self):
        """Test a specific case mentioned on catboost website.

        The reference is from:
          https://catboost.ai/docs/concepts/algorithm-main-stages_cat-to-numberic.html
        paragraph:
            Transforming categorical features to numerical features in classification
        as obtained on 17 Aug 2019.
        """
        X = pd.DataFrame({'col1': ['rock', 'indie', 'rock', 'rock', 'pop', 'indie', 'rock']})
        y = pd.Series([0, 0, 1, 1, 1, 0, 0])
        enc = encoders.CatBoostEncoder()
        obtained = enc.fit_transform(X, y)
        # Since we do not support prior passing, we replace the prior in the reference = 0.05
        # with the sample prior = 3/7.
        prior = 3.0 / 7
        self.assertEqual(
            list(obtained['col1']),
            [prior, prior, prior / 2, (1 + prior) / 3, prior, prior / 2, (2 + prior) / 4],
        )

    def test_cat_boost_reference_2(self):
        """Test another reference case stated in a video.

        The reference is from:
          https://www.youtube.com/watch?v=hqYQ8Yj9vB0
        time:
            35:03
        as obtained on 21 Aug 2019.
        Note: they have an error at line [smooth 6 4.3 4.1]. It should be [smooth 6 4 4.1 3.9]
        """
        X = pd.DataFrame(
            {'col1': ['fuzzy', 'soft', 'smooth', 'fuzzy', 'smooth', 'soft', 'smooth', 'smooth']}
        )
        y = pd.Series([4, 1, 4, 3, 6, 0, 7, 5])
        enc = encoders.CatBoostEncoder()
        obtained = enc.fit_transform(X, y)
        prior = 30.0 / 8
        self.assertEqual(
            list(obtained['col1']),
            [
                prior,
                prior,
                prior,
                (4 + prior) / 2,
                (4 + prior) / 2,
                (1 + prior) / 2,
                (10 + prior) / 3,
                (17 + prior) / 4,
            ],
        )


@pytest.mark.parametrize(
    'categories',
    [[1, '1'], [None, 'None'], [np.nan, 'nan'], [pd.NA, '<NA>'], [True, 'True'], ['A', 'B']],
)
@pytest.mark.parametrize('index', [None, [7, 3, 8, 1]])
def test_cat_boost_preserves_category_identity(categories, index):
    """Running target statistics must not combine distinct category values."""
    X = pd.DataFrame({'col': categories * 2}, index=index)
    y = pd.Series([1, 0, 1, 0], index=X.index)
    encoder = encoders.CatBoostEncoder(cols=['col'])

    result = encoder.fit_transform(X, y)

    # Each category starts from the prior; its next value uses only its own target.
    np.testing.assert_allclose(result['col'], [0.5, 0.5, 0.75, 0.25])
    pd.testing.assert_index_equal(result.index, X.index)


def test_cat_boost_groups_missing_representations():
    """None, NaN and pd.NA belong to one missing category, apart from strings."""
    X = pd.DataFrame({'col': [None, 'nan', np.nan, 'nan', pd.NA, 'nan']})
    y = pd.Series([1, 0, 1, 0, 1, 0])

    result = encoders.CatBoostEncoder(cols=['col']).fit_transform(X, y)

    np.testing.assert_allclose(result['col'], [0.5, 0.5, 0.75, 0.25, 2.5 / 3, 0.5 / 3])


@pytest.mark.parametrize('handle_missing', ['value', 'return_nan'])
def test_cat_boost_nullable_integer_with_missing(handle_missing):
    """A nullable integer column with pd.NA is encoded like the same column with NaN."""
    values = [1, 2, 3, 1, 2, None, 3, 2]
    X_nullable = pd.DataFrame({'col': pd.array(values, dtype='Int64')})
    X_float = pd.DataFrame({'col': pd.array(values, dtype='float64')})
    y = pd.Series([0, 1, 0, 1, 1, 0, 1, 0])

    expected = encoders.CatBoostEncoder(cols=['col'], handle_missing=handle_missing).fit_transform(
        X_float, y
    )
    result = encoders.CatBoostEncoder(cols=['col'], handle_missing=handle_missing).fit_transform(
        X_nullable, y
    )

    np.testing.assert_allclose(result['col'].to_numpy(dtype=float), expected['col'].to_numpy())


def test_cat_boost_nullable_integer_missing_at_transform():
    """A pd.NA that only appears in the data to transform gets the prior, not an error."""
    X_train = pd.DataFrame({'col': pd.array([1, 2, 3, 1, 2, 3], dtype='Int64')})
    X_test = pd.DataFrame({'col': pd.array([1, None, 4], dtype='Int64')})
    y = pd.Series([0, 1, 0, 1, 1, 0])
    encoder = encoders.CatBoostEncoder(cols=['col'], handle_missing='value', handle_unknown='value')
    encoder.fit(X_train, y)

    result = encoder.transform(X_test)

    prior = y.mean()
    encoded = result['col'].to_numpy(dtype=float)
    np.testing.assert_allclose(encoded[1:], [prior, prior])


@pytest.mark.parametrize('handle_missing', ['value', 'return_nan'])
def test_cat_boost_none_uses_the_fitted_missing_category(handle_missing):
    """None in an object column is the missing category that was learned from NaN."""
    encoder = encoders.CatBoostEncoder(cols=['col'], handle_missing=handle_missing)
    encoder.fit(pd.DataFrame({'col': [1, 1, None, None]}), [1.0, 3.0, 5.0, 7.0])

    result = encoder.transform(pd.DataFrame({'col': ['new', 1, None]}))

    # level means smoothed with a=1 towards the prior 4: (4 + 4) / 3 and (12 + 4) / 3
    missing = 16 / 3 if handle_missing == 'value' else np.nan
    np.testing.assert_allclose(result['col'].to_numpy(dtype=float), [4.0, 8 / 3, missing])


@pytest.mark.parametrize(
    ('handle_unknown', 'expected'), [('value', 3.0), ('return_nan', np.nan), ('error', None)]
)
@pytest.mark.parametrize(
    ('known', 'other', 'unseen'),
    [(1, 2, 'unseen'), (2**53 + 2, 2**53 + 1, float(2**53))],
    ids=['string', 'float-near-large-integer'],
)
def test_cat_boost_unknown_after_fitting_integers(handle_unknown, expected, known, other, unseen):
    """Unseen labels follow the unknown policy even when their dtype differs."""
    X_train = pd.DataFrame({'col': [known, known, other, other]})
    X_test = pd.DataFrame({'col': [known, unseen, None]})
    encoder = encoders.CatBoostEncoder(cols=['col'], handle_unknown=handle_unknown)
    encoder.fit(X_train, [0.0, 2.0, 4.0, 6.0])

    if handle_unknown == 'error':
        with pytest.raises(ValueError, match='Unexpected categories found in column'):
            encoder.transform(X_test)
    else:
        np.testing.assert_allclose(encoder.transform(X_test)['col'], [5 / 3, expected, 3.0])


@pytest.mark.parametrize('a', [0, -1, -0.5, np.nan, np.inf])
def test_cat_boost_invalid_a(a):
    X = pd.DataFrame({'col': ['a', 'a', 'b', 'b']})
    y = pd.Series([1.0, 1.0, 0.0, 0.0])
    encoder = encoders.CatBoostEncoder(cols=['col'], a=a)
    with pytest.raises(ValueError, match='a must be a finite number strictly bigger than 0'):
        encoder.fit(X, y)


@pytest.mark.parametrize(
    ('dtype', 'target'),
    [
        ('int64', 2**62),
        ('Int64', -(2**62)),
        ('uint64', 2**63),
        ('UInt64', 2**63),
        ('float32', 2**126),
    ],
)
def test_cat_boost_constant_target_survives_aggregation(dtype, target):
    """A constant target must also be the fitted encoding of every level."""
    X = pd.DataFrame({'col': ['a', 'a', 'b', 'a']})
    y = pd.Series([target] * len(X), dtype=dtype)
    encoder = encoders.CatBoostEncoder(cols=['col'])

    training = encoder.fit_transform(X, y)
    result = encoder.transform(X)

    assert pd.api.types.is_numeric_dtype(result['col'])
    np.testing.assert_array_equal(training['col'], float(target))
    np.testing.assert_array_equal(result['col'], float(target))


@pytest.mark.parametrize('magnitude', [2**54, 2**62])
def test_cat_boost_sums_large_integer_targets_before_rounding(magnitude):
    """Casting each target to float would discard the difference of one."""
    X = pd.DataFrame({'col': ['a', 'a', 'b', 'b']})
    y = pd.Series([magnitude + 1, -magnitude, 0, 0], dtype='int64')
    encoder = encoders.CatBoostEncoder(cols=['col']).fit(X, y)

    result = encoder.transform(X)

    # The prior is 1/4 and the two level sums are 1 and 0.
    np.testing.assert_allclose(result['col'], [5 / 12, 5 / 12, 1 / 12, 1 / 12])


@pytest.mark.parametrize('dtype', ['int64', 'Int64'])
@pytest.mark.parametrize('magnitude', [2**54, 2**62])
def test_cat_boost_preserves_integer_running_sums(dtype, magnitude):
    """A small residual must survive cancellation, even if the prefix exceeds int64."""
    X = pd.DataFrame({'col': ['a', None, 'a', 'a', 'a', 'a']}, index=[8, 3, 8, 3, 8, 3])
    targets = [magnitude + 1, -1, magnitude, -magnitude, -magnitude, 0]
    y = pd.Series(targets, dtype=dtype, index=X.index)

    result = encoders.CatBoostEncoder(cols=['col']).fit_transform(X, y)

    # The prior is zero. The four preceding targets for 'a' sum to one.
    expected = [0, 0, (magnitude + 1) / 2, (2 * magnitude + 1) / 3, (magnitude + 1) / 4, 1 / 5]
    assert result.index.equals(X.index)
    np.testing.assert_allclose(result['col'], expected)


def test_cat_boost_preserves_prefix_before_large_target():
    """A large current target must not erase earlier targets in the same group."""
    X = pd.DataFrame({'col': ['a', 'b', 'a', 'b']})
    y = pd.Series([1.0, -1.0, 1e17, -1e17])

    result = encoders.CatBoostEncoder(cols=['col']).fit_transform(X, y)

    # The prior is zero. Only the first observation of each group should contribute.
    np.testing.assert_array_equal(result['col'], [0.0, 0.0, 0.5, -0.5])


@pytest.mark.parametrize('handle_unknown', ['value', 'return_nan', 'error'])
def test_cat_boost_categorical_returns_numeric_and_handles_unseen_missing(handle_unknown):
    """Categorical inputs produce float outputs and never crash on unseen missing values."""
    X_train = pd.DataFrame({'col': pd.Categorical(['a', 'a', 'b', 'b'])})
    y_train = pd.Series([0.0, 0.0, 1.0, 1.0])
    X_test_nan = pd.DataFrame({'col': pd.Categorical(['a', np.nan])})

    enc = encoders.CatBoostEncoder(
        cols=['col'], handle_unknown=handle_unknown, handle_missing='value'
    ).fit(X_train, y_train)

    clean = enc.transform(X_train)
    assert pd.api.types.is_numeric_dtype(clean['col'])
    np.testing.assert_allclose(clean['col'], [1 / 6, 1 / 6, 5 / 6, 5 / 6])

    with_nan = enc.transform(X_test_nan)
    assert pd.api.types.is_numeric_dtype(with_nan['col'])
    np.testing.assert_allclose(with_nan['col'], [1 / 6, 0.5])
