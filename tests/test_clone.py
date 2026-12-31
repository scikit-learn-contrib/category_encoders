"""Tests for the clone contract: fittedness checks and error messages (Issue #232)."""

from unittest import TestCase

import category_encoders as ce
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_predict
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted


def make_data():
    """Small deterministic dataset: one categorical feature, one binary target."""
    return pd.DataFrame(
        {'A': ['Hello', 'World!', 'ML', 'is', 'interesting'] * 10, 'B': [1, 0, 0, 1, 1] * 10}
    )


class ToyClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper that predicts with a pre-fitted encoder; reproduces Issue #232."""

    def __init__(self, encoder=None):
        self.encoder = encoder
        self.reg = SVC(C=1000)

    def fit(self, X, y):
        """Refit the wrapped classifier on the features encoded by the pre-fitted encoder."""
        X = self.encoder.transform(X)
        self.reg.fit(X, y)
        return self

    def predict(self, X):
        """Predict with the features encoded by the pre-fitted encoder."""
        X = self.encoder.transform(X)
        return self.reg.predict(X)


class PreFittedClassifier(ToyClassifier):
    """ToyClassifier that preserves the pre-fitted encoder across clones (sklearn >= 1.6)."""

    def __sklearn_clone__(self):
        """Preserve this instance, including the pre-fitted encoder."""
        return self


class TestCloneContract(TestCase):
    """A cloned or never-fitted encoder must raise an informative NotFittedError."""

    def test_unfitted_encoder_transform_raises_notfitted(self):
        """A never-fitted encoder raises NotFittedError, not a lower-level error."""
        X = make_data()[['A']]
        for encoder_name in ('BinaryEncoder', 'OneHotEncoder', 'OrdinalEncoder'):
            with self.subTest(encoder_name=encoder_name):
                with pytest.raises(NotFittedError, match='not fitted'):
                    getattr(ce, encoder_name)().transform(X)

    def test_fittedness_checked_before_handle_missing_scan(self):
        """Fittedness is checked before the handle_missing='error' null scan (Issue #232)."""
        X = make_data()[['A']]
        with pytest.raises(NotFittedError, match='not fitted'):
            ce.BinaryEncoder(handle_missing='error').transform(X)

    def test_clone_of_fitted_encoder_is_unfitted(self):
        """A clone of a fitted encoder is unfitted: transform raises, check_is_fitted agrees."""
        X = make_data()[['A']]
        cloned = clone(ce.BinaryEncoder().fit(X))
        with pytest.raises(NotFittedError, match='clone'):
            cloned.transform(X)
        with pytest.raises(NotFittedError):
            check_is_fitted(cloned)

    def test_clone_of_fitted_ordinal_encoder_refits(self):
        """A clone of a fitted OrdinalEncoder learns the categories of its own fit data."""
        encoder = ce.OrdinalEncoder(cols=['A']).fit(pd.DataFrame({'A': ['a', 'b']}))
        X = pd.DataFrame({'A': ['x', 'y']})
        assert clone(encoder).fit_transform(X)['A'].tolist() == [1, 2]
        # the fitted encoder itself still exposes what it learned
        assert encoder.mapping[0]['mapping'].loc[['a', 'b']].tolist() == [1, 2]
        assert encoder.get_params()['mapping'] is encoder.mapping

    def test_clone_keeps_supplied_ordinal_mapping(self):
        """A mapping supplied by the user survives cloning, before and after fit."""
        X = pd.DataFrame({'A': ['a', 'b']})
        mapping = [{'col': 'A', 'mapping': {'a': 10, 'b': 20}}]
        for name, encoder in (
            ('constructor', ce.OrdinalEncoder(mapping=mapping)),
            ('fitted', ce.OrdinalEncoder(mapping=mapping).fit(X)),
            ('set_params', ce.OrdinalEncoder().set_params(mapping=mapping)),
        ):
            with self.subTest(name=name):
                assert clone(encoder).fit_transform(X)['A'].tolist() == [10, 20]

    def test_cross_val_predict_with_prefitted_encoder_raises_informative_error(self):
        """Issue #232: cross-validating a wrapper around a pre-fitted encoder explains the clone."""
        data = make_data()
        encoder = ce.BinaryEncoder().fit(data[['A']])
        with pytest.raises(NotFittedError) as excinfo:
            cross_val_predict(ToyClassifier(encoder=encoder), data[['A']], data['B'], cv=2)
        message = str(excinfo.value)
        assert 'not fitted' in message
        assert 'clone' in message
        assert 'Must train encoder before it can be used to transform data' not in message

    def test_prefitted_holder_pattern_allows_cross_val_predict(self):
        """The __sklearn_clone__ holder pattern works with cross_val_predict."""
        data = make_data()
        encoder = ce.BinaryEncoder().fit(data[['A']])
        predictions = cross_val_predict(
            PreFittedClassifier(encoder=encoder), data[['A']], data['B'], cv=2
        )
        assert len(predictions) == len(data)


@pytest.mark.parametrize('encoder_cls', [ce.OneHotEncoder, ce.OrdinalEncoder, ce.SummaryEncoder])
@pytest.mark.parametrize('cols', [None, 'all', ['a']])
def test_clone_reselects_columns(encoder_cls, cols):
    """A clone should select columns just like a fresh encoder on its own data."""
    original = pd.DataFrame({'a': ['x', 'y', 'x'], 'b': [1, 2, 3]})
    new = pd.DataFrame({'a': [1, 2, 3], 'b': ['x', 'y', 'x'], 'c': [3, 2, 1]})
    y = [0, 1, 0]
    fitted = encoder_cls(cols=cols).fit(original, y)
    selected = fitted.cols.copy()

    actual = clone(fitted).fit_transform(new, y)
    expected = encoder_cls(cols=cols).fit_transform(new, y)

    pd.testing.assert_frame_equal(actual, expected)
    assert fitted.cols == selected


def test_clone_excludes_columns_added_by_composite_fit():
    """Disabling composites on a clone should leave only the explicitly selected columns."""
    X = pd.DataFrame({'a': ['x', 'y'], 'b': ['u', 'v'], 'c': ['p', 'q']})
    y = [0, 1]
    fitted = ce.TargetEncoder(cols=['a'], composite_cols=[('b', 'c')], keep_components=True)
    fitted.fit(X, y)

    actual = clone(fitted).set_params(composite_cols=None).fit_transform(X, y)
    expected = ce.TargetEncoder(cols=['a']).fit_transform(X, y)
    pd.testing.assert_frame_equal(actual, expected)
