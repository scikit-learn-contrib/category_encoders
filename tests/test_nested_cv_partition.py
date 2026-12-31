"""Validate the test-fold partition required for out-of-fold encoding."""

from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from category_encoders import LeaveOneOutEncoder
from category_encoders.wrapper import NestedCVWrapper, PolynomialWrapper
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    PredefinedSplit,
    RepeatedKFold,
    ShuffleSplit,
    TimeSeriesSplit,
)


class FixedCV:
    """Yield fixed test positions, training on their complement."""

    def __init__(self, test_folds):
        """Store the requested test folds."""
        self.test_folds = test_folds

    def split(self, X, y=None, groups=None):
        """Yield each test fold once."""
        for test in self.test_folds:
            test = np.asarray(test)
            yield np.setdiff1d(np.arange(len(X)), test), test


@pytest.fixture
def data():
    """Return categorical features, a passthrough column, and binary targets."""
    X = pd.DataFrame({'cat': list('aabb') * 3, 'row': np.arange(12)})
    y = pd.Series([0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0])
    return X, y


@pytest.mark.parametrize(
    'cv',
    [
        TimeSeriesSplit(n_splits=3),
        RepeatedKFold(n_splits=3, n_repeats=2, random_state=0),
        ShuffleSplit(n_splits=3, test_size=0.25, random_state=0),
        PredefinedSplit([-1] * 3 + [0] * 3 + [1] * 3 + [2] * 3),
        FixedCV([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 10]]),
        FixedCV([[0, 1, 2, 3], [4, 5, 6, 7], [7, 8, 9, 10]]),
        FixedCV([]),
    ],
    ids=[
        'time-series',
        'repeated',
        'shuffle',
        'predefined-missing',
        'within-fold',
        'overlap',
        'empty',
    ],
)
def test_non_partition_cv_is_rejected(data, cv):
    """Reject missing or repeated test rows instead of returning corrupt encodings."""
    X, y = data
    wrapper = NestedCVWrapper(LeaveOneOutEncoder(), cv=cv)

    with pytest.raises(ValueError, match='test folds must include each row exactly once'):
        wrapper.fit_transform(X, y)


@pytest.mark.parametrize('train', [[0, 1, 11], [0, 1, -1], np.arange(12) == 11])
def test_train_test_overlap_is_rejected_before_fitting(data, train):
    """Even a complete test partition can leak targets into a training fold."""
    X, y = data
    cv = Mock()
    cv.split.return_value = [(np.arange(6, 12), np.arange(6)), (train, np.arange(6, 12))]
    wrapper = NestedCVWrapper(LeaveOneOutEncoder(), cv=cv)

    with patch.object(
        LeaveOneOutEncoder, 'fit', autospec=True, side_effect=LeaveOneOutEncoder.fit
    ) as fit:
        with pytest.raises(ValueError, match='train and test rows must be disjoint'):
            wrapper.fit_transform(X, y)
        fit.assert_not_called()


def test_invalid_cv_is_rejected_before_fitting(data):
    """Validate coverage before fitting any fold encoder or the full-data encoder."""
    X, y = data
    wrapper = NestedCVWrapper(LeaveOneOutEncoder(), cv=TimeSeriesSplit(n_splits=3))

    with patch.object(LeaveOneOutEncoder, 'fit') as fit:
        with pytest.raises(ValueError, match='test folds must include each row exactly once'):
            wrapper.fit_transform(X, y)
        fit.assert_not_called()


@pytest.mark.parametrize(
    'cv',
    [
        KFold(n_splits=3, shuffle=True, random_state=0),
        GroupKFold(n_splits=3),
        PredefinedSplit([0, 1, 2] * 4),
        FixedCV([[11, 9, 7, 5], [3, 1, 10, 8], [6, 4, 2, 0]]),
    ],
    ids=['kfold', 'grouped', 'predefined', 'unsorted'],
)
@pytest.mark.parametrize('duplicate_index', [False, True])
def test_partition_encodings_match_fold_means(data, cv, duplicate_index):
    """Keep fold-local means, input order, and held-out inference for valid partitions."""
    X, y = data
    X.index = y.index = np.arange(len(X)) % 3 if duplicate_index else np.arange(50, 62)
    groups = np.repeat(np.arange(3), 4) if isinstance(cv, GroupKFold) else None
    original = X.copy(deep=True)
    original_y = y.copy(deep=True)
    expected = X.copy()
    expected['cat'] = np.nan

    for train, test in cv.split(X, y, groups):
        train_labels = y.iloc[train].to_numpy()
        train_categories = X.iloc[train]['cat'].to_numpy()
        means = pd.Series(train_labels).groupby(train_categories).mean()
        expected.iloc[test, 0] = X.iloc[test]['cat'].map(means).to_numpy()

    wrapper = NestedCVWrapper(LeaveOneOutEncoder(cols=['cat']), cv=cv)
    result, first_test, second_test = wrapper.fit_transform(X, y, X_test=(X, X), groups=groups)

    pd.testing.assert_frame_equal(result, expected)
    full_data = LeaveOneOutEncoder(cols=['cat']).fit(X, y).transform(X)
    pd.testing.assert_frame_equal(first_test, full_data)
    pd.testing.assert_frame_equal(second_test, full_data)
    pd.testing.assert_frame_equal(wrapper.transform(X), full_data)
    pd.testing.assert_frame_equal(X, original)
    pd.testing.assert_series_equal(y, original_y)


@pytest.mark.parametrize('array_input', [False, True])
def test_array_output_preserves_fold_means_and_row_order(data, array_input):
    """NumPy output uses held-out means for training and full-data means for inference."""
    X, y = data
    X.index = y.index = np.arange(len(X)) % 3
    cv = FixedCV([[11, 9, 7, 5], [3, 1, 10, 8], [6, 4, 2, 0]])
    expected = np.empty(len(X))
    for train, test in cv.split(X, y):
        means = y.iloc[train].groupby(X.iloc[train]['cat']).mean()
        expected[test] = X.iloc[test]['cat'].map(means)

    features = X.to_numpy() if array_input else X
    encoder = LeaveOneOutEncoder(cols=[0 if array_input else 'cat'], return_df=False)
    wrapper = NestedCVWrapper(encoder, cv=cv)
    train_out, test_out = wrapper.fit_transform(features, y, X_test=features)

    assert isinstance(train_out, np.ndarray)
    assert isinstance(test_out, np.ndarray)
    np.testing.assert_allclose(train_out[:, 0].astype(float), expected)
    np.testing.assert_array_equal(train_out[:, 1], X['row'])
    np.testing.assert_array_equal(test_out, encoder.fit(features, y).transform(features))


@pytest.mark.parametrize('return_df', [True, False])
def test_polynomial_wrapper_keeps_reference_class_across_folds(return_df):
    """The first training label changes between folds, but the encoded class must not."""
    X = pd.DataFrame({'cat': ['a'] * 6})
    y = [1, 0, 0, 0, 1, 1]
    encoder = PolynomialWrapper(LeaveOneOutEncoder(return_df=return_df))
    wrapper = NestedCVWrapper(encoder, cv=KFold(2))

    train, test = wrapper.fit_transform(X, y, X_test=X.iloc[:1])

    if return_df:
        assert list(train.columns) == list(test.columns) == ['cat_0']
    np.testing.assert_allclose(train, [[1 / 3]] * 3 + [[2 / 3]] * 3)
    np.testing.assert_allclose(test, [[0.5]])


def test_polynomial_wrapper_keeps_numpy_class_columns_aligned():
    """Both folds drop a, but the remaining classes appear in opposite orders."""
    X = pd.DataFrame({'cat': ['x'] * 10})
    y = list('abbbcaccab')
    encoder = PolynomialWrapper(LeaveOneOutEncoder(return_df=False))
    wrapper = NestedCVWrapper(encoder, cv=KFold(2))

    train, test = wrapper.fit_transform(X, y, X_test=X.iloc[:1])

    # Columns must represent b and c in that order, even without DataFrame labels.
    np.testing.assert_allclose(train, [[0.2, 0.4]] * 5 + [[0.6, 0.2]] * 5)
    np.testing.assert_allclose(test, [[0.4, 0.3]])


def test_polynomial_wrapper_respects_ordered_classes():
    """An explicit class order takes precedence over the order of appearance."""
    X = pd.DataFrame({'cat': ['a'] * 8})
    y = pd.Categorical(list('abcccbba'), categories=list('cabd'), ordered=True)
    wrapper = NestedCVWrapper(PolynomialWrapper(LeaveOneOutEncoder()), cv=KFold(2))

    train = wrapper.fit_transform(X, y)

    assert list(train.columns) == ['cat_a', 'cat_b']
    np.testing.assert_allclose(train, [[0.25, 0.5]] * 4 + [[0.25, 0.25]] * 4)


def test_polynomial_wrapper_rejects_missing_class_in_fold():
    """Folds with different pairs of classes cannot share one output column."""
    X = pd.DataFrame({'cat': ['a'] * 6})
    wrapper = NestedCVWrapper(PolynomialWrapper(LeaveOneOutEncoder()), cv=KFold(2))

    with pytest.raises(ValueError, match='every class'):
        wrapper.fit_transform(X, [0, 1, 1, 0, 2, 2])


@pytest.mark.parametrize('return_df', [True, False])
def test_rejects_different_features_of_equal_width(return_df):
    """Two folds can each keep one column without keeping the same column."""
    X = pd.DataFrame({'a': list('aaaabbcc'), 'b': list('bbccaaaa')})
    encoder = LeaveOneOutEncoder(drop_invariant=True, return_df=return_df)
    wrapper = NestedCVWrapper(encoder, cv=KFold(n_splits=2))

    with pytest.raises(ValueError, match='same features'):
        wrapper.fit_transform(X, [0, 0, 1, 1] * 2)


def test_rejects_feature_kept_only_by_full_fit():
    """A category can be constant in each training fold but vary in the full data."""
    X = pd.DataFrame({'cat': list('aaaabbbb'), 'row': range(8)})
    wrapper = NestedCVWrapper(LeaveOneOutEncoder(drop_invariant=True), cv=KFold(n_splits=2))

    with pytest.raises(ValueError, match='same features'):
        wrapper.fit_transform(X, [0, 0, 0, 1, 0, 1, 1, 1])
