"""Unit tests for the James-Stein encoder."""
from unittest import TestCase  # or `from unittest import ...` if on Python 3.4+
from unittest.mock import patch

import category_encoders as encoders
import numpy as np
import pandas as pd
import scipy


class TestJamesSteinEncoder(TestCase):
    """Unit tests for the James-Stein encoder."""

    def test_small_samples_independent(self):
        """Test the James-Stein encoder with small samples."""
        X = np.array(['a', 'b', 'b'])
        y = np.array([1, 0, 1])
        out = encoders.JamesSteinEncoder(return_df=False, model='independent').fit_transform(X, y)
        self.assertEqual(
            [1, 0.5, 0.5],
            list(out),
            'When the count of unique values in the column is <4 (here it is 2), '
            'James-Stein estimator returns (unbiased) sample means',
        )

    def test_large_samples(self):
        """Test the James-Stein encoder with large samples."""
        X = np.array(['a', 'b', 'b', 'c', 'd'])
        y = np.array([1, 0, 1, 0, 0])
        out = encoders.JamesSteinEncoder(return_df=False, model='independent').fit_transform(X, y)
        self.assertNotEqual(
            [1, 0.5, 0.5, 0, 0], list(out),
            'Shrinkage should kick in with 4 or more unique values'
        )
        self.assertTrue(np.max(out) <= 1, 'This should still be a probability')
        self.assertTrue(np.min(out) >= 0, 'This should still be a probability')

    def test_zero_variance(self):
        """Test the James-Stein encoder with zero variance."""
        X = np.array(['a', 'b', 'c', 'd', 'd'])
        y = np.array([0, 1, 1, 1, 1])
        out = encoders.JamesSteinEncoder(return_df=False, model='independent').fit_transform(X, y)
        self.assertEqual([0, 1, 1, 1, 1], list(out), 'Should not result into division by zero')

    def test_constant_target_independent(self):
        """A constant target encodes known and unseen categories to that constant."""
        X = pd.DataFrame({'x': ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']})
        for target in (0.0, 3.5):
            with self.subTest(target=target):
                encoder = encoders.JamesSteinEncoder(cols=['x'], model='independent')
                encoded = encoder.fit_transform(X, np.full(len(X), target))
                np.testing.assert_array_equal(encoded['x'], target)
                query = pd.DataFrame({'x': ['a', 'unseen', None]})
                np.testing.assert_array_equal(encoder.transform(query)['x'], target)

    def test_continuous_target(self):
        """Test the James-Stein encoder with continuous target."""
        X = np.array(['a', 'b', 'b', 'c'])
        y = np.array([-10, 0, 0, 10])
        out = encoders.JamesSteinEncoder(return_df=False, model='independent').fit_transform(X, y)
        self.assertEqual(
            [-10, 0, 0, 10],
            list(out),
            'The model assumes normal distribution -> we support real numbers',
        )

    # Pooled
    def test_continuous_target_pooled(self):
        """Test the James-Stein encoder with continuous target and pooled model."""
        X = np.array(['a', 'b', 'b', 'c'])
        y = np.array([-10, 0, 0, 10])
        out = encoders.JamesSteinEncoder(return_df=False, model='pooled').fit_transform(X, y)
        self.assertEqual(
            [-10, 0, 0, 10],
            list(out),
            'The model assumes normal distribution -> we support real numbers',
        )

    def test_large_samples_pooled(self):
        """Test the James-Stein encoder with large samples and pooled model."""
        X = np.array(['a', 'b', 'b', 'c', 'd'])
        y = np.array([1, 0, 1, 0, 0])
        out = encoders.JamesSteinEncoder(return_df=False, model='pooled').fit_transform(X, y)
        self.assertNotEqual(
            [1, 0.5, 0.5, 0, 0], list(out), 'Shrinkage should kick in with 4 or more unique values'
        )
        self.assertTrue(np.max(out) <= 1, 'This should still be a probability')
        self.assertTrue(np.min(out) >= 0, 'This should still be a probability')

    def test_ids_small_pooled(self):
        """Test the James-Stein encoder with small samples and pooled model."""
        X = np.array(['a', 'b', 'c'])
        y = np.array([1, 0, 1])
        out = encoders.JamesSteinEncoder(model='pooled').fit_transform(X, y)
        self.assertTrue(
            all(np.var(out, axis=0) == 0),
            'This is not a standard behaviour of James-Stein estimator. '
            'But it helps a lot if we treat id-like attributes as non-predictive.',
        )

    def test_ids_large_pooled(self):
        """Test the James-Stein encoder with large samples and pooled model."""
        X = np.array(['a', 'b', 'c', 'd', 'e'])
        y = np.array([1, 0, 1, 0, 1])
        out = encoders.JamesSteinEncoder(model='pooled').fit_transform(X, y)
        self.assertTrue(
            all(np.var(out, axis=0) == 0),
            'This is not a standard behaviour of James-Stein estimator. '
            'But it helps a lot if we treat id-like attributes as non-predictive.',
        )

    # Beta
    def test_continuous_target_beta(self):
        """Test the James-Stein encoder with continuous target and beta model."""
        X = np.array(['a', 'b', 'b', 'c'])
        y = np.array([-10, 0, 0, 10])
        out = encoders.JamesSteinEncoder(return_df=False, model='beta').fit_transform(X, y)
        self.assertEqual(
            [-2, 0, 0, 2],
            list(out),
            'The model assumes normal distribution -> we support real numbers',
        )

    def test_large_samples_beta(self):
        """Test the James-Stein encoder with large samples and beta model."""
        X = np.array(['a', 'b', 'b', 'c', 'd'])
        y = np.array([1, 0, 1, 0, 0])
        out = encoders.JamesSteinEncoder(return_df=False, model='beta').fit_transform(X, y)
        self.assertNotEqual(
            [1, 0.5, 0.5, 0, 0], list(out), 'Shrinkage should kick in with 4 or more unique values'
        )
        self.assertTrue(np.max(out) <= 1, 'This should still be a probability')
        self.assertTrue(np.min(out) >= 0, 'This should still be a probability')

    def test_ids_small_beta(self):
        """Test the James-Stein encoder with small samples and beta model."""
        X = np.array(['a', 'b', 'c'])
        y = np.array([1, 0, 1])
        out = encoders.JamesSteinEncoder(model='beta').fit_transform(X, y)
        self.assertTrue(
            all(np.var(out, axis=0) == 0),
            'This is not a standard behaviour of James-Stein estimator. '
            'But it helps a lot if we treat id-like attributes as non-predictive.',
        )

    def test_ids_large_beta(self):
        """Test the James-Stein encoder with large samples and beta model."""
        X = np.array(['a', 'b', 'c', 'd', 'e'])
        y = np.array([1, 0, 1, 0, 1])
        out = encoders.JamesSteinEncoder(model='beta').fit_transform(X, y)
        self.assertTrue(
            all(np.var(out, axis=0) == 0),
            'This is not a standard behaviour of James-Stein estimator. '
            'But it helps a lot if we treat id-like attributes as non-predictive.',
        )

    # Binary
    def test_small_samples_binary(self):
        """Test the James-Stein encoder with small samples and binary model."""
        X = np.array(['a', 'b', 'b'])
        y = np.array([1, 0, 1])
        out = encoders.JamesSteinEncoder(return_df=False, model='binary').fit_transform(X, y)
        self.assertTrue(
            np.sum(
                np.abs(
                    [
                        np.log((1.5 * 1.5) / (0.5 * 1.5)),
                        np.log((0.5 * 1.5) / (1.5 * 1.5)),
                        np.log((0.5 * 1.5) / (1.5 * 1.5)),
                    ]
                    - np.transpose(out)
                )
            )
            < 0.001,
            'When the count of unique values in the column is <4 (here it is 2), '
            'James-Stein estimator returns (unbiased) sample means',
        )

    def test_large_samples_binary(self):
        """Test the James-Stein encoder with large samples and binary model."""
        X = np.array(['a', 'b', 'b', 'c', 'd'])
        y = np.array([1, 0, 1, 0, 0])
        out = encoders.JamesSteinEncoder(return_df=False, model='binary').fit_transform(X, y)
        self.assertNotEqual(
            [1, 0.5, 0.5, 0, 0], list(out), 'Shrinkage should kick in with 4 or more unique values'
        )

    def test_identifiers_small_binary(self):
        """Test the James-Stein encoder with small samples and binary model on an id column."""
        X = np.array(['a', 'b', 'c'])
        y = np.array([1, 0, 1])
        out = encoders.JamesSteinEncoder(model='binary').fit_transform(X, y)
        self.assertTrue(
            all(np.var(out, axis=0) == 0),
            'This is not a standard behaviour of James-Stein estimator. '
            'But it helps a lot if we treat id-like attributes as non-predictive.',
        )

    def test_identifiers_large_binary(self):
        """Test the James-Stein encoder with large samples and binary model on an id column."""
        X = np.array(['a', 'b', 'c', 'd', 'e'])
        y = np.array([1, 0, 1, 0, 1])
        out = encoders.JamesSteinEncoder(model='binary').fit_transform(X, y)
        self.assertTrue(
            all(np.var(out, axis=0) == 0),
            'This is not a standard behaviour of James-Stein estimator. '
            'But it helps a lot if we treat id-like attributes as non-predictive.',
        )


class TestJamesSteinHardening(TestCase):
    """Hardening tests for JamesSteinEncoder mutation survivors."""

    def test_independent_model_golden_values(self):
        """Default-model (independent) estimates match captured golden values.

        Locks _train_independent: the smoothing = i_var / (global_var + i_var)
        * (unique_cnt - 3) / (unique_cnt - 1) shrinkage formula, where i_var is
        the squared standard error var/count of each category mean and
        global_var is the between-group variance of the category means;
        mutants of the operators and counts in that block shift the estimates
        away from these values.
        """
        X = pd.DataFrame({'cat': ['a', 'b', 'c', 'd', 'e'] * 4})
        y = pd.Series(
            [1.5, 2.0, 1.0, 3.0, 2.5, 1.0, 0.5, 2.0, 3.5, 3.0,
             2.0, 1.0, 0.5, 1.0, 2.5, 3.0, 3.5, 2.0, 1.5, 2.5]
        )
        out = encoders.JamesSteinEncoder(model='independent').fit_transform(X, y)
        expected = [1.89712389, 1.82377049, 1.48892405, 2.16659233, 2.60429936]
        np.testing.assert_allclose(out['cat'], np.tile(expected, 4), atol=1e-6)

    def test_independent_model_shrinks_by_sample_size(self):
        """Shrinkage must depend on the observation count via SE^2 = var/count.

        Two categories share the same within-group variance, but one has many
        more observations. The well-estimated large category must stay at its
        own mean while the small category is pulled toward the prior; the
        estimates must equal a direct implementation of the documented
        independent model (chris-said.io / Morris 1983).
        """
        rng = np.random.RandomState(42)
        rows, ys = [], []
        for _ in range(10000):
            rows.append('big')
            ys.append(3.0 + rng.normal(0.0, 1.0))
        for _ in range(5):
            rows.append('small')
            ys.append(3.0 + rng.normal(0.0, 1.0))
        for cat, mu in [('f1', 0.0), ('f2', 0.0), ('f3', 0.0)]:
            for _ in range(500):
                rows.append(cat)
                ys.append(mu + rng.normal(0.0, 1.0))
        X = pd.DataFrame({'cat': rows})
        y = pd.Series(ys, dtype=float)
        prior = y.mean()

        out = encoders.JamesSteinEncoder(cols=['cat'], model='independent').fit_transform(X, y)

        big_mask = X['cat'] == 'big'
        small_mask = X['cat'] == 'small'
        big_pull = abs(out.loc[big_mask, 'cat'].iloc[0] - y[big_mask].mean())
        small_pull = abs(out.loc[small_mask, 'cat'].iloc[0] - y[small_mask].mean())
        # The large category is estimated with SE^2 ~ 1e-4: essentially no shrinkage.
        np.testing.assert_allclose(out.loc[big_mask, 'cat'].iloc[0], y[big_mask].mean(), atol=1e-2)
        # The small category must be pulled toward the prior at least as much.
        self.assertGreaterEqual(small_pull, big_pull)

        # Match a direct implementation of the documented independent model:
        # B_i = (s_i^2 / n_i) / (Var(means) + s_i^2 / n_i) * (k - 3) / (k - 1).
        stats = y.groupby(X['cat']).agg(['mean', 'var', 'count'])
        se2 = stats['var'] / stats['count']
        between = stats['mean'].var()
        k = X['cat'].nunique()
        B = (se2 / (between + se2)) * (k - 3) / (k - 1)
        reference = (1 - B) * stats['mean'] + B * prior
        np.testing.assert_allclose(
            out['cat'], X['cat'].map(reference).to_numpy(), atol=1e-10
        )

    def test_pooled_model_golden_values(self):
        """Pooled-variance model estimates match captured golden values.

        Locks _train_pooled: variance = target_var / count.mean(),
        SSE = ((mean - prior) ** 2).sum(), and the B shrinkage arithmetic.
        Mutants of those operators shift the estimates (e.g. variance / -> *
        clips every B to 1 and collapses all estimates onto the prior).
        """
        X = pd.DataFrame({'cat': ['a', 'b', 'c', 'd', 'e'] * 4})
        y = pd.Series(
            [1.5, 2.0, 1.0, 3.0, 2.5, 1.0, 0.5, 2.0, 3.5, 3.0,
             2.0, 1.0, 0.5, 1.0, 2.5, 3.0, 3.5, 2.0, 1.5, 2.5]
        )
        out = encoders.JamesSteinEncoder(model='pooled').fit_transform(X, y)
        expected = [1.92437343, 1.86109023, 1.6712406, 2.11422306, 2.30407268]
        np.testing.assert_allclose(out['cat'], np.tile(expected, 4), atol=1e-6)

    def test_binary_model_golden_values(self):
        """Binary-target (log-odds-ratio) estimates match captured values.

        Locks _train_log_odds_ratio and its get_best_sigma optimizer: sigma
        search and variance-term mutants shift the estimates away from these
        values.
        """
        X = pd.DataFrame({'cat': ['a', 'b', 'c', 'd', 'e'] * 4})
        y = pd.Series([0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1])
        out = encoders.JamesSteinEncoder(model='binary').fit_transform(X, y)
        expected = [-1.00064993, 0.28554869, -0.3573236, -0.3573236, 1.12007235]
        np.testing.assert_allclose(out['cat'], np.tile(expected, 4), atol=1e-6)

    def test_binary_model_rejects_labels_other_than_zero_and_one(self):
        """Reject two numeric classes that are not the required zero/one labels."""
        X = pd.DataFrame({'cat': ['a', 'a', 'b', 'b']})
        for labels in ([-1, 1], [0, 2]):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, 'values'):
                encoders.JamesSteinEncoder(model='binary').fit(X, labels * 2)

    def test_beta_model_golden_values(self):
        """Beta-model estimates match captured golden values.

        Locks _train_beta: smoothing = count / (count + global_count) and
        estimate = smoothing * mean + (1 - smoothing) * prior; mutants of
        those operators shift the estimates.
        """
        X = pd.DataFrame({'cat': ['a', 'b', 'c', 'd', 'e'] * 4})
        y = pd.Series(
            [1.5, 2.0, 1.0, 3.0, 2.5, 1.0, 0.5, 2.0, 3.5, 3.0,
             2.0, 1.0, 0.5, 1.0, 2.5, 3.0, 3.5, 2.0, 1.5, 2.5]
        )
        out = encoders.JamesSteinEncoder(model='beta').fit_transform(X, y)
        expected = [1.95833333, 1.9375, 1.875, 2.02083333, 2.08333333]
        np.testing.assert_allclose(out['cat'], np.tile(expected, 4), atol=1e-6)

    def test_binary_model_fits_do_not_share_state(self):
        """A binary fit is not affected by another binary fit running meanwhile.

        Simulates a second fit (e.g. in another thread) finishing between the
        sigma optimization and its use. The estimated mean log-odds ratio used
        to be stored in a module-level global, so the second fit overwrote it.
        """
        X = pd.DataFrame({'cat': ['a', 'b', 'c', 'd', 'e'] * 4})
        y = pd.Series([0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1])
        X_other = pd.DataFrame({'cat': ['a', 'b', 'c', 'd'] * 5})
        y_other = pd.Series([1, 1, 1, 0] * 5)
        expected = encoders.JamesSteinEncoder(model='binary').fit_transform(X, y)

        minimize = scipy.optimize.minimize

        def minimize_then_fit_other(*args, **kwargs):
            result = minimize(*args, **kwargs)
            with patch.object(scipy.optimize, 'minimize', minimize):
                encoders.JamesSteinEncoder(model='binary').fit(X_other, y_other)
            return result

        with patch.object(scipy.optimize, 'minimize', minimize_then_fit_other):
            out = encoders.JamesSteinEncoder(model='binary').fit_transform(X, y)
        pd.testing.assert_frame_equal(out, expected)
