"""Tests for the HashingEncoder."""
import hashlib
from unittest import TestCase
from unittest.mock import patch

import category_encoders as encoders
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal
from pandas.testing import assert_frame_equal, assert_index_equal
import pytest


@pytest.mark.parametrize('hash_method', ['md5', 'sha256', 'sm3', 'ripemd160'])
@pytest.mark.parametrize('return_df', [True, False])
@pytest.mark.parametrize('max_process', [1, 2])
def test_available_hash_methods(hash_method, return_df, max_process):
    """Available fixed-length algorithms produce the expected hash buckets."""
    if hash_method not in hashlib.algorithms_available:
        pytest.skip(f'{hash_method} is unavailable in this Python build')
    df = pd.DataFrame(
        {'city': ['paris', 'tokyo', 'paris', None], 'amount': [1, 2, 3, 4]},
        index=pd.Index([13, 27, 45, 72], name='record'),
        dtype=object,
    )
    before = df.copy(deep=True)
    expected = np.zeros((len(df), 8), dtype=int)
    for row, value in enumerate(df['city']):
        if value is not None:
            bucket = int(hashlib.new(hash_method, value.encode('utf-8')).hexdigest(), 16) % 8
            expected[row, bucket] += 1
    expected = pd.DataFrame(expected, index=df.index, columns=[f'col_{i}' for i in range(8)])
    expected['amount'] = df['amount']
    encoder = encoders.HashingEncoder(
        cols=['city'], n_components=8, hash_method=hash_method,
        max_process=max_process, return_df=return_df,
    )
    result = encoder.fit_transform(df)
    if return_df:
        assert_frame_equal(result, expected)
    else:
        np.testing.assert_array_equal(result, expected.to_numpy())
    assert_frame_equal(df, before)


@pytest.mark.parametrize('max_process', [1, 2])
@pytest.mark.parametrize('dtype', ['Int64', 'UInt64', pd.CategoricalDtype([1, 2, 3])])
def test_integer_labels_do_not_depend_on_missing_values_in_the_batch(dtype, max_process):
    """A missing value must not change how the other integers are hashed."""
    X = pd.DataFrame({'zip': pd.Series([1, 2, 3, None], dtype='Int64').astype(dtype)})
    encoder = encoders.HashingEncoder(cols=['zip'], n_components=32, max_process=max_process)
    encoder.fit(X)

    result = encoder.transform(X)

    plain = encoder.transform(pd.DataFrame({'zip': [1, 2, 3]}))
    assert_frame_equal(result.iloc[:3], plain)
    assert_frame_equal(encoder.transform(X.iloc[:3]), plain)
    assert not result.iloc[3].any()


def test_large_integer_labels_with_missing_values_are_hashed_exactly():
    """Neighbouring integers above 2**53 are the same number once they are floats."""
    X = pd.DataFrame({'id': pd.array([2**60, 2**60 + 1, None], dtype='Int64')})
    encoder = encoders.HashingEncoder(cols=['id'], n_components=32, max_process=1).fit(X)

    expected = encoder.transform(pd.DataFrame({'id': [2**60, 2**60 + 1]}))
    assert_frame_equal(encoder.transform(X).iloc[:2], expected)


@pytest.mark.parametrize('max_process', [1, 2])
@pytest.mark.parametrize(
    'integer_dtype, other_values',
    [
        ('int64', np.array([0.25, 0.25], dtype='float64')),
        ('uint64', np.array([-1, -1], dtype='int64')),
        ('int64', np.array([0.1, 0.1], dtype='float32')),
    ],
)
def test_mixed_numeric_columns_hash_integer_labels_exactly(
    integer_dtype, other_values, max_process
):
    """Combining columns must not round distinct integer labels to the same value."""
    X = pd.DataFrame(
        {
            'id': np.array([2**60, 2**60 + 1], dtype=integer_dtype),
            'other': other_values,
        },
        index=[9, 5],
    )
    options = {'n_components': 128, 'max_process': max_process}
    encoder = encoders.HashingEncoder(cols=['id', 'other'], **options)
    result = encoder.fit_transform(X)

    # Hash the original scalars independently, without pandas converting the
    # two columns into a single common NumPy dtype.
    expected = np.zeros((len(X), 128), dtype=int)
    for row, (label, other) in enumerate(zip(X['id'].array, X['other'].array, strict=True)):
        for value in (label, other):
            bucket = int(hashlib.md5(str(value).encode('utf-8')).hexdigest(), 16) % 128
            expected[row, bucket] += 1

    assert not np.array_equal(expected[0], expected[1])
    assert_array_equal(result.to_numpy(), expected)
    assert_index_equal(result.index, X.index)
    assert_frame_equal(encoder.transform(X.iloc[::-1]), result.iloc[::-1])


class TestHashingEncoder(TestCase):
    """Tests for the HashingEncoder."""

    def test_must_not_reset_index(self):
        """Test that the HashingEncoder does not reset the index."""
        columns = ['column1', 'column2', 'column3', 'column4']
        df = pd.DataFrame([[i, i, i, i] for i in range(10)], columns=columns)
        df = df.iloc[2:8, :]
        target_columns = ['column1', 'column2', 'column3']

        single_process_encoder = encoders.HashingEncoder(max_process=1, cols=target_columns)
        single_process_encoder.fit(df, None)
        df_encoded_single_process = single_process_encoder.transform(df)
        assert_index_equal(df.index, df_encoded_single_process.index)
        self.assertEqual(df.shape[0],
                         pd.concat([df, df_encoded_single_process], axis=1).shape[0])

        multi_process_encoder = encoders.HashingEncoder(cols=target_columns)
        multi_process_encoder.fit(df, None)
        df_encoded_multi_process = multi_process_encoder.transform(df)
        assert_index_equal(df.index, df_encoded_multi_process.index)
        self.assertEqual(df.shape[0] , pd.concat([df, df_encoded_multi_process], axis=1).shape[0])

        assert_frame_equal(df_encoded_single_process, df_encoded_multi_process)

    def test_transform_works_with_single_row_df(self):
        """Test that the HashingEncoder works with a single row DataFrame."""
        columns = ['column1', 'column2', 'column3', 'column4']
        df = pd.DataFrame([[i, i, i, i] for i in range(10)], columns=columns)
        df = df.iloc[2:8, :]
        target_columns = ['column1', 'column2', 'column3']

        multi_process_encoder = encoders.HashingEncoder(cols=target_columns)
        multi_process_encoder.fit(df, None)
        df_encoded_multi_process = multi_process_encoder.transform(df.sample(1))

        self.assertEqual(
            multi_process_encoder.n_components + len(list(set(columns) - set(target_columns))),
            df_encoded_multi_process.shape[1]
        )

    def test_simple_example(self):
        """Test the HashingEncoder with a simple example."""
        df = pd.DataFrame(
            {
                'strings': ['aaaa', 'bbbb', 'cccc'],
                'more_strings': ['aaaa', 'dddd', 'eeee'],
            }
        )
        encoder = encoders.HashingEncoder(n_components=4, max_process=2)
        encoder.fit(df)
        expected_df = pd.DataFrame(
            {'col_0': [0, 1, 1], 'col_1': [2, 0, 1], 'col_2': [0, 1, 0], 'col_3': [0, 0, 0]}
        )
        pd.testing.assert_frame_equal(encoder.transform(df), expected_df)


class TestHashingHardening(TestCase):
    """Hardening tests for HashingEncoder mutation survivors."""

    @staticmethod
    def _bucket(value, n_components=8, method='md5'):
        """Independent hashlib reference for the bucket a value lands in."""
        digest = hashlib.new(method, str(value).encode('utf-8'))
        return int(digest.hexdigest(), 16) % n_components

    def test_duplicate_values_within_a_row_accumulate(self):
        """Two identical values in one row increment the same bucket twice.

        Mutant category_encoders/hashing.py::hash_chunk mutmut_34
        (counts += 1 -> = 1) collapses duplicates to a single hit.
        """
        df = pd.DataFrame({'a': ['x', 'x'], 'b': ['x', None]})
        encoder = encoders.HashingEncoder(n_components=8)
        encoder.fit(df)
        out = encoder.transform(df)
        bucket = self._bucket('x')
        self.assertEqual(out.iloc[0, bucket], 2)
        self.assertEqual(out.iloc[0].sum(), 2)

    def test_none_values_are_skipped(self):
        """None entries are not hashed; only real values hit buckets.

        Mutant category_encoders/hashing.py::hash_chunk mutmut_16
        (if val is not None -> if val is None) hashes None instead of the
        present values, leaving the value's bucket cold.
        """
        df = pd.DataFrame({'a': ['x', 'x'], 'b': [None, None]})
        encoder = encoders.HashingEncoder(n_components=8)
        encoder.fit(df)
        out = encoder.transform(df)
        bucket = self._bucket('x')
        self.assertEqual(out.iloc[0, bucket], 1)
        self.assertEqual(out.iloc[1, bucket], 1)
        self.assertEqual(out.iloc[0].sum(), 1)

    def test_hash_method_is_respected(self):
        """The configured hash_method must drive the hashing.

        Mutant category_encoders/hashing.py::_transform mutmut_17 drops the
        hashing_method keyword, silently falling back to the md5 default.
        """
        df = pd.DataFrame({'a': ['x', 'y', 'z'], 'b': ['p', 'q', 'r']})
        md5_out = (
            encoders.HashingEncoder(n_components=8, hash_method='md5')
            .fit(df)
            .transform(df)
        )
        sha_out = (
            encoders.HashingEncoder(n_components=8, hash_method='sha256')
            .fit(df)
            .transform(df)
        )
        self.assertFalse(np.array_equal(md5_out.to_numpy(), sha_out.to_numpy()))

    def test_default_construction_attributes(self):
        """Documented constructor defaults survive mutation.

        Mutants dropping super().__init__ keywords (handle_unknown /
        handle_missing) or flipping defaults (n_components, hash_method,
        verbose) are visible on these attributes.
        """
        encoder = encoders.HashingEncoder()
        self.assertEqual(encoder.n_components, 8)
        self.assertEqual(encoder.hash_method, 'md5')
        self.assertEqual(encoder.verbose, 0)
        self.assertEqual(encoder.handle_unknown, 'does not apply')
        self.assertEqual(encoder.handle_missing, 'does not apply')

    def test_max_process_keeps_explicit_limits(self):
        """Both endpoints of the valid worker range bypass automatic selection."""
        self.assertEqual(1, encoders.HashingEncoder(max_process=1).max_process)
        self.assertEqual(127, encoders.HashingEncoder(max_process=127).max_process)

    def test_parallel_path_matches_single_process_result(self):
        """The ProcessPoolExecutor path hashes identically to the single-process path."""
        df = pd.DataFrame({'c': ['a', 'b', 'c'] * 6, 'd': ['x', 'y'] * 9})
        single = encoders.HashingEncoder(max_process=1, n_components=4).fit_transform(df)
        parallel = encoders.HashingEncoder(max_process=2, n_components=4).fit_transform(df)
        assert_frame_equal(single, parallel)

    def test_max_process_windows_and_clamp_ladder(self):
        """Windows picks 1 worker with spawn; the CPU-derived count clamps to [1, 128].

        Covers the platform branches of the __init__ ladder that a Linux host
        cannot reach naturally.
        """
        with (
            patch('category_encoders.hashing.platform.system', return_value='Windows'),
            patch('category_encoders.hashing.multiprocessing.cpu_count', return_value=8),
        ):
            windows_encoder = encoders.HashingEncoder()
        self.assertEqual(1, windows_encoder.max_process)
        self.assertEqual('spawn', windows_encoder.process_creation_method)

        with (
            patch('category_encoders.hashing.platform.system', return_value='Linux'),
            patch('category_encoders.hashing.multiprocessing.cpu_count', return_value=0),
        ):
            self.assertEqual(1, encoders.HashingEncoder().max_process)

        with (
            patch('category_encoders.hashing.platform.system', return_value='Linux'),
            patch('category_encoders.hashing.multiprocessing.cpu_count', return_value=300),
        ):
            self.assertEqual(128, encoders.HashingEncoder().max_process)

    def test_transform_before_fit_raises(self):
        """Unfitted transform raises the documented NotFittedError contract."""
        df = pd.DataFrame({'c': ['a', 'b']})
        with self.assertRaisesRegex(ValueError, 'not fitted yet'):
            encoders.HashingEncoder().transform(df)

    def test_transform_with_no_cols_is_identity(self):
        """cols=[] short-circuits transform to the (converted) input frame."""
        df = pd.DataFrame({'c': ['a', 'b']})
        encoder = encoders.HashingEncoder(cols=[])
        encoder.fit(df)
        assert_frame_equal(df, encoder.transform(df))

    def test_hashing_trick_rejects_unknown_method(self):
        """hashing_trick rejects a hashing method hashlib does not offer."""
        df = pd.DataFrame({'c': ['a', 'b']})
        with self.assertRaisesRegex(ValueError, 'not available'):
            encoders.HashingEncoder().hashing_trick(df, hashing_method='not-a-hash')

    def test_hashing_trick_without_copy_hashes_in_place(self):
        """make_copy=False hashes the frame in place and returns the same object."""
        df = pd.DataFrame({'c': ['a', 'b']})
        result = encoders.HashingEncoder().hashing_trick(df.copy(), make_copy=False)
        # With cols=None every column is hashed away and replaced by hashed columns.
        self.assertEqual([], [col for col in result.columns if col == 'c'])

    def test_hashing_trick_hashes_all_columns_by_default(self):
        """hashing_trick with cols=None hashes every column.

        Mutant category_encoders/hashing.py::hashing_trick mutmut_15
        (cols = X.columns -> cols = None) selects no columns.
        """
        df = pd.DataFrame({'a': ['x', 'y'], 'b': ['p', 'q']})
        trick = encoders.HashingEncoder().hashing_trick(df, N=3)
        self.assertEqual(trick.shape, (2, 3))
        self.assertEqual(trick.iloc[0].sum(), 2)


def test_default_constructor_attributes():
    enc = encoders.HashingEncoder()
    assert enc.max_sample == 0
    assert enc.n_components == 8
    assert enc.hash_method == 'md5'


def test_pooling_params_are_stored():
    enc = encoders.HashingEncoder(
        min_group_size=5, min_group_name='rare', combine_min_nan_groups=True
    )
    assert enc.min_group_size == 5
    assert enc.min_group_name == 'rare'
    assert enc.combine_min_nan_groups is True


@pytest.mark.parametrize(
    ('system', 'cpu_count', 'expected'), [('Windows', 8, 1), ('Linux', 8, 4), ('Linux', 7, 4)]
)
def test_auto_max_process(system, cpu_count, expected):
    """The default and an out-of-range worker count use the same platform rules."""
    with (
        patch('category_encoders.hashing.platform.system', return_value=system),
        patch('category_encoders.hashing.multiprocessing.cpu_count', return_value=cpu_count),
    ):
        assert encoders.HashingEncoder().max_process == expected
        assert encoders.HashingEncoder(max_process=128).max_process == expected


def test_transform_before_fit_exact_message():
    enc = encoders.HashingEncoder(cols=['a'])
    X = pd.DataFrame({'a': ['x', 'y']})
    with pytest.raises(
        ValueError,
        match=r'^Must train encoder before it can be used to transform data\.$',
    ):
        enc._transform(X)


def test_output_dtype_is_integer():
    X = pd.DataFrame({'a': ['x', 'y', 'z']})
    out = encoders.HashingEncoder(cols=['a']).fit_transform(X)
    assert all(np.issubdtype(dt, np.integer) for dt in out.dtypes)


def test_hash_method_changes_encoding():
    X = pd.DataFrame({'a': ['hello', 'world', 'foo', 'bar']})
    md5_out = encoders.HashingEncoder(hash_method='md5').fit_transform(X)
    sha_out = encoders.HashingEncoder(hash_method='sha256').fit_transform(X)
    assert not md5_out.equals(sha_out)


def test_parallel_matches_serial_output():
    X = pd.DataFrame({'a': ['x', 'y', 'z', 'x'] * 10})
    parallel = encoders.HashingEncoder(max_process=2).fit_transform(X)
    serial = encoders.HashingEncoder(max_process=1).fit_transform(X)
    assert_frame_equal(parallel, serial)


@pytest.mark.parametrize('n_components', [True, 0, -1, 2.5, '8', None])
def test_hashing_invalid_n_components(n_components):
    X = pd.DataFrame({'a': ['x', 'y', 'z']})
    encoder = encoders.HashingEncoder(cols=['a'], n_components=n_components)
    with pytest.raises(ValueError, match='n_components must be a positive integer'):
        encoder.fit(X)


@pytest.mark.parametrize('max_process', [1, 2])
def test_hashing_trick_honors_explicit_method(max_process):
    """A per-call method selects the buckets without changing the fitted encoder."""
    df = pd.DataFrame({'city': ['paris', 'tokyo', 'paris']}, index=[13, 27, 45])
    encoder = encoders.HashingEncoder(hash_method='md5', n_components=16, max_process=max_process)
    encoder.fit(df)
    before = encoder.transform(df)

    actual = encoder.hashing_trick(df, hashing_method='sha256', N=16)
    expected = encoders.HashingEncoder(
        hash_method='sha256', n_components=16, max_process=1
    ).fit_transform(df)
    assert_frame_equal(actual, expected)
    assert_frame_equal(encoder.transform(df), before)


@pytest.mark.parametrize('max_process', [1, 2])
def test_hashing_trick_defaults_to_configured_method(max_process):
    """Omitting hashing_method must use the encoder's configured algorithm."""
    df = pd.DataFrame({'city': ['paris', 'tokyo']}, index=[13, 27])
    encoder = encoders.HashingEncoder(hash_method='sha256', max_process=max_process)

    actual = encoder.hashing_trick(df, N=16)
    expected = pd.DataFrame(0, index=df.index, columns=[f'col_{i}' for i in range(16)])
    for row, city in df['city'].items():
        bucket = int(hashlib.sha256(city.encode()).hexdigest(), 16) % 16
        expected.at[row, f'col_{bucket}'] = 1
    assert_frame_equal(actual, expected)


@pytest.mark.parametrize('max_process', [1, 2])
def test_hashed_columns_do_not_duplicate_passthrough_labels(max_process):
    """A passthrough column named like a hash bucket keeps its values and a unique label."""
    df = pd.DataFrame(
        {'city': ['paris', 'tokyo', 'paris'], 'col_0': [10, 20, 30]}, index=[13, 27, 45]
    )
    encoder = encoders.HashingEncoder(cols=['city'], n_components=2, max_process=max_process)
    result = encoder.fit_transform(df)

    assert result.columns.is_unique
    assert_array_equal(result['col_0'].to_numpy(), df['col_0'].to_numpy())
    assert list(result.columns) == ['col_0#', 'col_1', 'col_0']
    assert_array_equal(encoder.get_feature_names_out(), result.columns)
    assert_frame_equal(encoder.transform(df), result)


@pytest.mark.parametrize('max_process', [1, 2])
def test_missing_markers_map_to_all_zero_row(max_process):
    """None, np.nan, pd.NA and pd.NaT all map to the same all-zero row (issue #653)."""
    df = pd.DataFrame({'cat': ['a', None, np.nan, pd.NA, pd.NaT, 'b']}, dtype=object)

    encoder = encoders.HashingEncoder(n_components=8, max_process=max_process)
    out = encoder.fit_transform(df).to_numpy()

    for i, marker in enumerate([None, np.nan, pd.NA, pd.NaT], start=1):
        assert not out[i].any(), f'{marker!r} should map to an all-zero row'

    # All missing markers produce the identical row
    missing_rows = out[1:5]
    assert (missing_rows == missing_rows[0]).all()

    # Real categories are still hashed
    assert out[0].any()
    assert out[5].any()


@pytest.mark.parametrize('max_process', [1, 2])
def test_missing_markers_fit_transform_path(max_process):
    """Missing markers map to the all-zero row on unseen data at transform time (issue #653)."""
    train = pd.DataFrame({'cat': ['a', 'b', None, np.nan, pd.NA, pd.NaT]}, dtype=object)
    test = pd.DataFrame({'cat': ['c', None, np.nan, pd.NA, pd.NaT]}, dtype=object)

    encoder = encoders.HashingEncoder(n_components=8, max_process=max_process)
    encoder.fit(train)
    out = encoder.transform(test).to_numpy()

    # Missing markers in unseen data still map to the all-zero row
    for i in range(1, 5):
        assert not out[i].any(), f'missing marker at row {i} should be all-zero'
    assert (out[1:5] == out[1]).all()

    # A seen category still hashes
    assert out[0].any()


@pytest.mark.parametrize('max_process', [1, 2])
def test_nan_string_is_not_missing(max_process):
    """The literal string 'nan' is hashed and stays distinct from real missing values."""
    df = pd.DataFrame({'cat': ['nan', None, np.nan, pd.NA, pd.NaT]}, dtype=object)

    encoder = encoders.HashingEncoder(n_components=8, max_process=max_process)
    out = encoder.fit_transform(df).to_numpy()

    assert out[0].any(), "the literal string 'nan' should be hashed"
    for i in range(1, 5):
        assert not out[i].any(), f'missing marker at row {i} should be all-zero'
        assert not (out[0] == out[i]).all(), "'nan' must not equal a missing marker"


@pytest.mark.parametrize('max_process', [1, 2])
def test_list_like_cells_are_hashed(max_process):
    """List-like cells are hashed from their string form, as before #657.

    ``pd.isna`` returns an array for a list or a numpy array, so it cannot be
    used directly as the missing-value condition for such cells.
    """
    values = [[1, 2], [], np.array([3, 4]), ('a', 'b')]
    df = pd.DataFrame({'cat': pd.Series(values + [None], dtype=object)})

    encoder = encoders.HashingEncoder(n_components=8, max_process=max_process)
    out = encoder.fit_transform(df).to_numpy()

    expected = np.zeros((len(df), 8), dtype=int)
    for row, value in enumerate(values):
        bucket = int(hashlib.md5(str(value).encode('utf-8')).hexdigest(), 16) % 8
        expected[row, bucket] = 1
    assert_array_equal(out, expected)
