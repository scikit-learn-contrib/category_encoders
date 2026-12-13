"""Shared fixtures and helpers for the category_encoders test suite.

This is the first conftest.py in the tree. It hosts the small dataset builders
and per-encoder target helpers shared by the cross-encoder conformance suite
(tests/test_conformance.py); the longer-standing procedural helpers live in
tests/helpers.py.
"""

import category_encoders
import pandas as pd


def encoder_class(name):
    """Resolve an encoder class by its ``__all__`` name (lazy-imports GLMMEncoder)."""
    return getattr(category_encoders, name)


def is_supervised(name):
    """True when the encoder's fit requires a target ``y``."""
    tags = encoder_class(name)().__sklearn_tags__()
    return bool(tags.target_tags.required)


def make_target(name, values, index=None):
    """Build a target series with the dtype the named encoder expects.

    CountTargetEncoder accepts classification targets only, so its targets are
    integer-coded; every other supervised encoder takes float targets.
    """
    dtype = int if name == 'CountTargetEncoder' else float
    target = pd.Series(values, dtype=dtype)
    if index is not None:
        target.index = index
    return target


def build_dataset(index=None):
    """A small mixed frame with one categorical and one numeric column."""
    X = pd.DataFrame({
        'cat': ['a', 'b', 'a', 'b', 'c', 'a'],
        'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })
    if index is not None:
        X.index = index
    return X


def build_dataset_with_categorical_dtype(index=None):
    """``build_dataset`` with the categorical column held as a pandas Categorical."""
    X = build_dataset(index=index)
    X['cat'] = X['cat'].astype('category')
    return X


def build_transform_frame(index=None):
    """A three-row frame for transform-time scenarios (unseen values, indexes)."""
    X = pd.DataFrame({'cat': ['a', 'b', 'a'], 'num': [1.0, 2.0, 3.0]})
    if index is not None:
        X.index = index
    return X


def build_transform_frame_with_categorical_dtype(index=None):
    """``build_transform_frame`` with the categorical column held as a Categorical."""
    X = build_transform_frame(index=index)
    X['cat'] = X['cat'].astype('category')
    return X
