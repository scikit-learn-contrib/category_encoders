"""Unit tests for the James-Stein encoder."""
from unittest import TestCase  # or `from unittest import ...` if on Python 3.4+
from unittest.mock import patch

import category_encoders as encoders
import numpy as np
import pandas as pd
import scipy


class TestJamesSteinEncoder(TestCase):
    """Unit tests for the James-Stein encoder."""

    def test_pooled_zero_shrinkage_preserves_small_means(self):
        """Three groups give a zero shrinkage factor, regardless of scale."""
        x = pd.DataFrame({'kind': list('aabbcc')})
        y = pd.Series([1.0, 1.0, 2.0, 2.0, 2.0**60, 2.0**60])
        enc = encoders.JamesSteinEncoder(cols=['kind'], model='pooled')
        observed = enc.fit(x, y).transform(x)['kind']
        np.testing.assert_array_equal(observed, y)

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
        the squared standard error of a category mean, from the pooled variance
        within the categories. The counts are equal here, so global_var is the
        variance of the category means minus i_var; mutants of
        the operators and counts in that block shift the estimates away from
        these values.
        """
        X = pd.DataFrame({'cat': ['a', 'b', 'c', 'd', 'e'] * 4})
        y = pd.Series(
            [1.5, 2.0, 1.0, 3.0, 2.5, 1.0, 0.5, 2.0, 3.5, 3.0,
             2.0, 1.0, 0.5, 1.0, 2.5, 3.0, 3.5, 2.0, 1.5, 2.5]
        )
        out = encoders.JamesSteinEncoder(model='independent').fit_transform(X, y)
        expected = [1.92420635, 1.86071429, 1.67023810, 2.11468254, 2.30515873]
        np.testing.assert_allclose(out['cat'], np.tile(expected, 4), atol=1e-6)

    def test_independent_model_matches_james_stein_for_equal_counts(self):
        """Equal counts and variances reduce the independent model to James-Stein.

        The shrinkage factor is then B = (k - 3) * V / SSE. The variance of the
        observed category means includes their sampling noise V, so it has to be
        removed before it is used as the variance of the true means. Otherwise
        the shrinkage is too weak.
        """
        means = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
        deviations = np.array([-1.0, -0.5, 0.5, 1.0])
        X = pd.DataFrame({'cat': np.repeat(list('abcdef'), len(deviations))})
        y = pd.Series(np.concatenate([m + deviations for m in means]))
        out = encoders.JamesSteinEncoder(model='independent').fit_transform(X, y)['cat']

        k = len(means)
        V = np.var(deviations, ddof=1) / len(deviations)
        prior = means.mean()
        B = (k - 3) * V / ((means - prior) ** 2).sum()
        expected = prior + (1 - B) * (means - prior)
        np.testing.assert_allclose(out.values[:: len(deviations)], expected, atol=1e-10)

    def test_independent_model_shrinks_small_categories_more(self):
        """Categories with fewer observations are shrunk harder than larger ones.

        Both categories share the same within-group variance, so only the
        observation count differs. The independent model uses squared standard
        errors (var / count), so the small category must move further towards
        the prior than the large one.
        """
        rng = np.random.RandomState(0)
        big = 3.0 + rng.normal(0, 1.0, size=2000)
        small = 3.0 + rng.normal(0, 1.0, size=5)
        fillers = [mu + rng.normal(0, 1.0, size=50) for mu in (0.0, 1.0, 2.0)]
        X = pd.DataFrame({'cat': ['big'] * 2000 + ['small'] * 5
                          + ['f1'] * 50 + ['f2'] * 50 + ['f3'] * 50})
        y = pd.Series(np.concatenate([big, small] + fillers))
        encoder = encoders.JamesSteinEncoder(cols=['cat'], model='independent')
        out = encoder.fit_transform(X, y)['cat']
        means = y.groupby(X['cat']).mean()
        prior = y.mean()

        def shrinkage(label):
            estimate = out[X['cat'] == label].iloc[0]
            return (means[label] - estimate) / (means[label] - prior)

        self.assertLess(shrinkage('big'), shrinkage('small'))

    def test_independent_model_shrinks_uncertain_categories(self):
        """Categories without a variance estimate of their own are shrunk the hardest.

        The variance of a single observation is undefined and that of two equal
        observations is 0, but their means are the least certain ones.
        """
        X = pd.Series(['one'] + ['two'] * 2 + ['a'] * 50 + ['b'] * 50 + ['c'] * 50)
        y = pd.Series([1] * 3 + [1, 0] * 25 + [1, 0, 0, 0, 0] * 10 + [1, 1, 1, 1, 0] * 10)
        out = encoders.JamesSteinEncoder(model='independent').fit_transform(X.to_frame('x'), y)
        out = out['x'].groupby(X).first()
        means = y.groupby(X).mean()
        shrinkage = (means - out) / (means - y.mean())

        self.assertGreater(shrinkage['one'], 0.2)
        self.assertGreater(shrinkage['one'], shrinkage['two'])
        self.assertGreater(shrinkage['two'], 10 * shrinkage[['b', 'c']].max())

    def test_independent_model_keeps_signal_next_to_rare_categories(self):
        """The noise of many rare categories does not hide the frequent ones.

        The means of rare categories say little about the variance of the true means.
        With equal weights for all categories, that variance is lost in their noise,
        and the frequent categories are encoded as the prior.
        """
        rng = np.random.RandomState(0)
        ones = {'a': 60, 'b': 80, 'c': 100, 'd': 120, 'e': 140}
        X = pd.Series(np.repeat(list(ones) + [f'rare_{i}' for i in range(300)],
                                [200] * len(ones) + [2] * 300))
        y = pd.Series(np.concatenate([[1] * n + [0] * (200 - n) for n in ones.values()]
                                     + [rng.randint(0, 2, 600)]))
        out = encoders.JamesSteinEncoder(model='independent').fit_transform(X.to_frame('x'), y)
        out = out['x'].groupby(X).first()

        np.testing.assert_allclose(out[list(ones)], [0.3, 0.4, 0.5, 0.6, 0.7], atol=0.05)

    def test_independent_model_follows_scale_of_target(self):
        """Scaling and shifting the target scales and shifts the encoding."""
        rng = np.random.RandomState(0)
        X = pd.DataFrame({'x': rng.randint(0, 40, 200).astype(str)})
        y = pd.Series(rng.normal(size=200) + X['x'].astype(int) / 20)
        out = encoders.JamesSteinEncoder().fit_transform(X, y)['x']
        self.assertGreater((out - y.groupby(X['x']).transform('mean')).abs().max(), 0.1)
        for scale, shift in ((1e-9, 0), (1e9, 0), (1, 100)):
            with self.subTest(scale=scale, shift=shift):
                scaled = encoders.JamesSteinEncoder().fit_transform(X, y * scale + shift)['x']
                np.testing.assert_allclose((scaled - shift) / scale, out, rtol=1e-6, atol=1e-9)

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

        brentq = scipy.optimize.brentq

        def solve_then_fit_other(*args, **kwargs):
            result = brentq(*args, **kwargs)
            with patch.object(scipy.optimize, 'brentq', brentq):
                encoders.JamesSteinEncoder(model='binary').fit(X_other, y_other)
            return result

        with patch.object(scipy.optimize, 'brentq', solve_then_fit_other):
            out = encoders.JamesSteinEncoder(model='binary').fit_transform(X, y)
        pd.testing.assert_frame_equal(out, expected)

    def test_binary_model_finds_spread_between_categories(self):
        """The between-category spread is found for any number of categories.

        The search for sigma could stop at its starting point near zero. The
        encoding then kept about 2 % of the spread of the log-odds ratios.
        """
        n = 20
        for k in (10, 50, 100, 200):
            with self.subTest(categories=k):
                positives = np.linspace(2, 18, k).round().astype(int)
                X = pd.DataFrame({'cat': np.repeat(np.arange(k), n)})
                y = pd.Series((np.tile(np.arange(n), k) < np.repeat(positives, n)).astype(int))
                encoder = encoders.JamesSteinEncoder(cols=['cat'], model='binary')
                encoded = encoder.fit_transform(X, y)['cat'].to_numpy()[::n]

                rest = y.sum() - positives
                rest_count = n * (k - 1)
                log_odds_ratio = np.log(
                    (positives + 0.5)
                    * (rest_count - rest + 0.5)
                    / ((n - positives + 0.5) * (rest + 0.5))
                )
                kept = encoded.std() / log_odds_ratio.std()
                self.assertGreater(kept, 0.7)
                self.assertLess(kept, 0.85)

    def test_binary_model_shrinks_noise(self):
        """Differences no larger than the sampling noise are almost removed."""
        X = pd.DataFrame({'cat': np.repeat(np.arange(50), 20)})
        positives = np.tile([9, 10, 11, 10, 10], 10)
        y = pd.Series((np.tile(np.arange(20), 50) < np.repeat(positives, 20)).astype(int))
        out = encoders.JamesSteinEncoder(cols=['cat'], model='binary').fit_transform(X, y)
        self.assertLess(out['cat'].abs().max(), 0.02)
