"""Module for wrappers that add extra functionality to encoders."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.multiclass import type_of_target

import category_encoders as encoders
from category_encoders import utils


class PolynomialWrapper(BaseEstimator, TransformerMixin):
    """Extend supervised encoders to n-class labels, where n >= 2.

    The label can be numerical (e.g.: 0, 1, 2, 3,...,n), string or categorical (pandas.Categorical).
    The label is first encoded into n-1 binary columns. Subsequently, the inner supervised encoder
    is executed for each binarized label.

    The names of the encoded features are suffixed with underscore and the corresponding class name
    (edge scenarios like 'dog'+'cat_frog' vs. 'dog_cat'+'frog' are not currently handled).

    The implementation is experimental and the API may change in the future.
    The order of the returned features may change in the future.


    Parameters
    ----------
    feature_encoder: Object
        an instance of a supervised encoder.


    Example
    -------
    >>> from category_encoders import *
    >>> import pandas as pd
    >>> from sklearn.datasets import fetch_openml
    >>> from category_encoders.wrapper import PolynomialWrapper
    >>> display_cols = [
    ...     'Id',
    ...     'MSSubClass',
    ...     'MSZoning',
    ...     'LotFrontage',
    ...     'YearBuilt',
    ...     'Heating',
    ...     'CentralAir',
    ... ]
    >>> bunch = fetch_openml(name='house_prices', as_frame=True)
    >>> # need more than one column
    >>> y = bunch.target.map(lambda x: int(min([x, 300000]) / 50000))
    >>> X = pd.DataFrame(bunch.data, columns=bunch.feature_names)[display_cols]
    >>> enc = TargetEncoder(cols=['CentralAir', 'Heating'])
    >>> wrapper = PolynomialWrapper(enc)
    >>> encoded = wrapper.fit_transform(X, y)
    >>> print(encoded.info())
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 1460 entries, 0 to 1459
    Data columns (total 17 columns):
     #   Column        Non-Null Count  Dtype
    ---  ------        --------------  -----
     0   Id            1460 non-null   float64
     1   MSSubClass    1460 non-null   float64
     2   MSZoning      1460 non-null   object
     3   LotFrontage   1201 non-null   float64
     4   YearBuilt     1460 non-null   float64
     5   CentralAir_3  1460 non-null   float64
     6   Heating_3     1460 non-null   float64
     7   CentralAir_2  1460 non-null   float64
     8   Heating_2     1460 non-null   float64
     9   CentralAir_5  1460 non-null   float64
     10  Heating_5     1460 non-null   float64
     11  CentralAir_6  1460 non-null   float64
     12  Heating_6     1460 non-null   float64
     13  CentralAir_1  1460 non-null   float64
     14  Heating_1     1460 non-null   float64
     15  CentralAir_0  1460 non-null   float64
     16  Heating_0     1460 non-null   float64
    dtypes: float64(16), object(1)
    memory usage: 194.0+ KB
    None
    """

    def __init__(self, feature_encoder: utils.BaseEncoder):
        """Init the polynomial wrapper."""
        self.feature_encoder: utils.BaseEncoder = feature_encoder
        self.feature_encoders: dict[str, utils.BaseEncoder] = {}
        self.label_encoder: encoders.OneHotEncoder | None = None

    def fit(self, X, y, **kwargs):
        """Fit a multi-label encoder."""
        # unite the input into pandas types
        X, y = utils.convert_inputs(X, y)
        y = pd.DataFrame(y.rename('target'))

        # apply one-hot-encoder on the label
        self.label_encoder = encoders.OneHotEncoder(
            handle_missing='error',
            handle_unknown='error',
            cols=['target'],
            drop_invariant=True,
            use_cat_names=True,
        )
        labels = self.label_encoder.fit_transform(y)
        labels.columns = [column[7:] for column in labels.columns]
        labels = labels.iloc[:, 1:]  # drop one label

        # train the feature encoders, it is important to reset feature encoders first
        self.feature_encoders = {}
        for class_name, label in labels.items():
            feature_encoder = copy.deepcopy(self.feature_encoder)
            # transform selects and renames columns, so it needs data frames
            feature_encoder.return_df = True
            self.feature_encoders[class_name] = feature_encoder.fit(X, label)
        return self

    def transform(self, X, y=None):
        """Encode new data."""
        # unite the input into pandas types
        X, y = utils.convert_inputs(X, y)

        # initialization
        encoded = None
        passthrough = []
        all_new_features = pd.DataFrame()

        # transform the features
        if y is not None:
            y = self.label_encoder.transform(pd.DataFrame({'target': y}))
        for class_name, feature_encoder in self.feature_encoders.items():
            if y is not None:
                y_transform = y[f'target_{class_name}']
            else:
                y_transform = None
            encoded = feature_encoder.transform(X, y_transform)

            # An encoder can rename, add or drop columns (SummaryEncoder, composite_cols,
            # drop_invariant), so take all but the input columns that it passed through.
            passthrough = [col for col in X.columns if col not in feature_encoder.cols]
            kept = [col for col in feature_encoder.cols if col in encoded.columns]
            new_features = encoded[
                kept + [col for col in encoded.columns if col not in kept + passthrough]
            ]

            # decorate the encoded features with the label class suffix
            new_features.columns = [
                str(column) + '_' + class_name for column in new_features.columns
            ]

            all_new_features = pd.concat((all_new_features, new_features), axis=1)

        # add features that were not encoded
        result = pd.concat(
            (
                encoded[[col for col in encoded.columns if col in passthrough]],
                all_new_features,
            ),
            axis=1,
        )

        return result if getattr(self.feature_encoder, 'return_df', True) else result.to_numpy()

    def fit_transform(self, X, y=None, **fit_params):
        """Fit encoder and encode the training data."""
        self.fit(X, y, **fit_params)
        return self.transform(X, y)


class NestedCVWrapper(BaseEstimator, TransformerMixin):
    """Cross validate supervised encoders to avoid overfitting.

    For a validation or a test set, supervised encoders can be used as follows:

        X_train_encoded = encoder.fit_transform(X_train, y_train)
        X_valid_encoded = encoder.transform(X_valid)

    However, the downstream model will be overfitting to the encoded training data due to
    target leakage. Using out-of-fold encodings is an effective way to prevent target leakage.
    This is equivalent to:

        X_train_encoded = np.zeros(X.shape)
        for trn, val in kfold.split(X, y):
            encoder.fit(X[trn], y[trn])
            X_train_encoded[val] = encoder.transform(X[val])

    This can be used in place of the "inner folds" as discussed here:
        https://sebastianraschka.com/faq/docs/evaluate-a-model.html

    See README.md for a list of supervised encoders.

    Discussion: Although leave-one-out encoder internally performs leave-one-out cross-validation,
    it is actually the most overfitting supervised model in our library.
    To illustrate the issue, let's imagine we have a totally unpredictive nominal feature
    and a perfectly balanced binary label. A supervised encoder should encode the feature into a
    constant vector as the feature is unpredictive of the label.
    But when we use leave-one-out cross-validation, the label ratio cease to be perfectly balanced
    and the wrong class label always becomes the majority in the training fold.
    Leave-one-out encoder returns a seemingly predictive feature.
    And the downstream model starts to overfit to the encoded feature.
    Unfortunately, even 10-fold cross-validation is not immune to this effect:
        http://www.kdd.org/exploration_files/v12-02-4-UR-Perlich.pdf
    To decrease the effect, it is recommended to use a low count of the folds.
    And that is the reason why this wrapper uses 5 folds by default.

    Based on the empirical results, only LeaveOneOutEncoder benefits greatly from this wrapper.
    The remaining encoders can be used without this wrapper.


    Parameters
    ----------
    feature_encoder: Object
        an instance of a supervised encoder.

    cv: int or sklearn cv Object
        if an int is given, it is the number of folds of a StratifiedKFold for
        binary and multiclass targets, or of a KFold otherwise (for example
        a continuous target).
        Train and test rows must be disjoint within each split. Test folds
        must include every input row exactly once. Splitters with missing or
        repeated test rows, such as TimeSeriesSplit or RepeatedKFold, are not supported.
        With PolynomialWrapper, every training fold must contain every class.

    shuffle: boolean, optional
        whether to shuffle each classes samples before splitting into batches.
        Ignored if a CV method is provided.

    random_state: int, RandomState instance or None, optional, default=None
        if int, random_state is the seed used by the random number generator.
        Ignored if a CV method is provided.


    Example
    -------
    >>> import pandas as pd
    >>> from category_encoders import *
    >>> from category_encoders.wrapper import NestedCVWrapper
    >>> from sklearn.datasets import fetch_openml
    >>> from sklearn.model_selection import GroupKFold, train_test_split
    >>> bunch = fetch_openml(name='house_prices', as_frame=True)
    >>> display_cols = [
    ...     'Id',
    ...     'MSSubClass',
    ...     'MSZoning',
    ...     'LotFrontage',
    ...     'YearBuilt',
    ...     'Heating',
    ...     'CentralAir',
    ... ]
    >>> y = bunch.target > 200000
    >>> X = pd.DataFrame(bunch.data, columns=bunch.feature_names)[display_cols]
    >>> X_train, X_test, y_train, _ = train_test_split(X, y, random_state=42)
    >>> X_train, X_valid, y_train, y_valid = train_test_split(X_train, y_train, random_state=42)
    >>> # Define the nested CV encoder for a supervised encoder
    >>> enc_nested = NestedCVWrapper(TargetEncoder(cols=['CentralAir', 'Heating']), random_state=42)
    >>> # Encode the X data for train, valid & test
    >>> X_train_enc, X_valid_enc, X_test_enc = enc_nested.fit_transform(
    ...     X_train, y_train, X_test=(X_valid, X_test)
    ... )
    >>> print(X_train_enc.info())
    <class 'pandas.core.frame.DataFrame'>
    Int64Index: 821 entries, 1390 to 896
    Data columns (total 7 columns):
     #   Column       Non-Null Count  Dtype
    ---  ------       --------------  -----
     0   Id           821 non-null    float64
     1   MSSubClass   821 non-null    float64
     2   MSZoning     821 non-null    object
     3   LotFrontage  672 non-null    float64
     4   YearBuilt    821 non-null    float64
     5   Heating      821 non-null    float64
     6   CentralAir   821 non-null    float64
    dtypes: float64(6), object(1)
    memory usage: 51.3+ KB
    None
    """

    def __init__(self, feature_encoder, cv=5, shuffle=True, random_state=None):
        """Init wrapper."""
        self.feature_encoder = feature_encoder
        self.__name__ = feature_encoder.__class__.__name__
        self.shuffle = shuffle
        self.random_state = random_state

        self.cv = cv

    def fit(self, X, y, **kwargs):
        """Fit on the base feature_encoder without nested cross validation."""
        self.feature_encoder.fit(X, y, **kwargs)
        return self

    def transform(self, X):
        """Transform on the base feature_encoder without nested cross validation."""
        return self.feature_encoder.transform(X)

    def fit_transform(self, X, y=None, X_test=None, groups=None, **fit_params):
        """Unbiased encodings from a supervised encoder and inference on test set.

        :param X: array-like, shape = [n_samples, n_features]
                  Training vectors for the supervised encoder,
                  where n_samples is the number of samples
                  and n_features is the number of features.
        :param y: array-like, shape = [n_samples]
                  Target values for the supervised encoder.
        :param X_test: array-like, shape = [m_samples, n_features]
                       or a tuple of array-likes (X_test, X_valid...)
                       Vectors to be used for inference by an encoder
                       (e.g. test or validation sets) trained on the
                       full X & y sets. No nested folds are used here
        :param groups: Groups to be passed to the cv method, e.g. for GroupKFold
        :param fit_params:
        :return: array, shape = [n_samples, n_numeric + N]
                 Transformed values with encoding applied. Rows are returned
                 in the input's original order. Every fold must produce the same
                 features in the same order as the full fit.
                 Returns multiple arrays if X_test is not None
        """
        X, y = utils.convert_inputs(X, y)

        if isinstance(self.cv, int):
            # StratifiedKFold only splits class labels, so a continuous target gets KFold
            splitter = StratifiedKFold if type_of_target(y) in ('binary', 'multiclass') else KFold
            cv = splitter(n_splits=self.cv, shuffle=self.shuffle, random_state=self.random_state)
        else:
            cv = self.cv

        splits = list(cv.split(X, y, groups))
        test_indices = (
            np.concatenate([test for _, test in splits]) if splits else np.array([], dtype=int)
        )
        if (
            test_indices.shape != (len(X),)
            or not np.issubdtype(test_indices.dtype, np.integer)
            or not np.array_equal(np.sort(test_indices), np.arange(len(X)))
        ):
            raise ValueError(
                'NestedCVWrapper requires a partition: '
                'test folds must include each row exactly once.'
            )

        # A complete test partition can still leak targets within a split.
        held_out = np.zeros(len(X), dtype=bool)
        for train, test in splits:
            held_out[test] = True
            if held_out[train].any():
                raise ValueError(
                    'NestedCVWrapper: train and test rows must be disjoint within each split.'
                )
            held_out[test] = False

        # PolynomialWrapper drops the first class. Keep its identity and the order
        # of the remaining classes fixed even when a fold starts with a different label.
        if isinstance(self.feature_encoder, PolynomialWrapper):
            n_classes = y.nunique()
            if any(y.iloc[train].nunique() != n_classes for train, _ in splits):
                raise ValueError('PolynomialWrapper requires every class in every training fold.')
            if not (utils.is_category(y.dtype) and y.cat.ordered):
                classes = list(y.dropna().unique())
                y = y.astype(pd.CategoricalDtype(categories=classes, ordered=True))

        # Get out-of-fold encoding for the training data
        folds = []
        fold_columns = []
        # order[i] = concat position holding X's row i. cv.split() yields positional indices,
        # so with a shuffling splitter the concatenated folds arrive out of input order
        order = np.empty(len(X), dtype=int)
        row_cursor = 0

        for trn_idx, oof_idx in splits:
            feature_encoder = copy.deepcopy(self.feature_encoder)
            feature_encoder.fit(X.iloc[trn_idx], y.iloc[trn_idx])
            fold_out = feature_encoder.transform(X.iloc[oof_idx])
            order[np.asarray(oof_idx)] = np.arange(row_cursor, row_cursor + len(oof_idx))
            row_cursor += len(fold_out)
            folds.append(fold_out)
            if hasattr(feature_encoder, 'get_feature_names_out'):
                fold_columns.append(pd.Index(feature_encoder.get_feature_names_out()))

        # Train the encoder on all the training data for testing data
        self.feature_encoder = copy.deepcopy(self.feature_encoder)
        self.feature_encoder.fit(X, y)

        # With drop_invariant, equally wide folds can keep different features.
        # pandas would silently fill the missing columns with NaN on concatenation.
        if fold_columns:
            columns = pd.Index(self.feature_encoder.get_feature_names_out())
            if any(not cols.equals(columns) for cols in fold_columns):
                raise ValueError(
                    'NestedCVWrapper requires the same features in every fold and the full fit. '
                    'If using drop_invariant=True, try setting it to False.'
                )

        # Restore input order by position, even when index labels repeat.
        if folds and isinstance(folds[0], np.ndarray):
            out_of_fold = np.concatenate(folds, axis=0)[order]
        else:
            out_of_fold = pd.concat(folds).iloc[order] if folds else pd.DataFrame()

        if X_test is None:
            return out_of_fold
        else:
            if isinstance(X_test, tuple):
                encoded_data = (out_of_fold,)
                for dataset in X_test:
                    encoded_data = encoded_data + (self.feature_encoder.transform(dataset),)
                return encoded_data
            else:
                return out_of_fold, self.feature_encoder.transform(X_test)
