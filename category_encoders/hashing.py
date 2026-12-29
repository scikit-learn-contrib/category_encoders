"""The hashing module contains all methods and classes related to the hashing trick."""

import hashlib
import math
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

import category_encoders.utils as util

__author__ = 'willmcginnis', 'LiuShulun'


class HashingEncoder( util.UnsupervisedTransformerMixin,util.BaseEncoder):
    """A multivariate hashing implementation with configurable dimensionality/precision.

    The advantage of this encoder is that it does not maintain a dictionary of observed categories.
    Consequently, the encoder does not grow in size and accepts new values during data scoring
    by design.

    It's important to read about how max_process & max_sample work
    before setting them manually, inappropriate setting slows down encoding.

    Default value of 'max_process' is 1 on Windows because multiprocessing might cause issues,
    see in :
    https://github.com/scikit-learn-contrib/categorical-encoding/issues/215
    https://docs.python.org/2/library/multiprocessing.html?highlight=process#windows

    Parameters
    ----------
    verbose: int
        integer indicating verbosity of the output. 0 for none.
    cols: list
        a list of columns to encode, if None, all string columns will be encoded.
    drop_invariant: bool
        boolean for whether or not to drop columns with 0 variance.
    return_df: bool
        boolean for whether to return a pandas DataFrame from transform
        (otherwise it will be a numpy array).
    hash_method: str
        which hashing method to use. Any method from hashlib works.
    max_process: int
        how many processes to use in transform(). Limited in range(1, 64).
        By default, it uses half of the logical CPUs.
        For example, 4C4T makes max_process=2, 4C8T makes max_process=4.
        Set it larger if you have a strong CPU.
        It is not recommended to set it larger than is the count of the
        logical CPUs as it will actually slow down the encoding.
    max_sample: int
        how many samples to encode by each process at a time.
        This setting is useful on low memory machines.
        By default, max_sample=(all samples num)/(max_process).
        For example, 4C8T CPU with 100,000 samples makes max_sample=25,000,
        6C12T CPU with 100,000 samples makes max_sample=16,666.
        It is not recommended to set it larger than the default value.
    n_components: int
        the number of output features (hash buckets) per encoded column.
        Defaults to 8. This is the *dimension*, not a bit count —
        ``n_components=32`` produces 32 buckets, not 2**32. The collision
        rate is roughly ``1 / n_components``; prefer larger values for
        high-cardinality features. See `Feature hashing on Wikipedia
        <https://en.wikipedia.org/wiki/Feature_hashing>`_.
    process_creation_method: string
        either "fork", "spawn" or "forkserver" (availability depends on your
        platform). See https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods
        for more details and tradeoffs. Defaults to "fork" on linux/macos as it
        is the fastest option and to "spawn" on windows as it is the only one
        available

    min_group_size: int or float, optional
        minimum group size needed for a category to be encoded as its own
        group; smaller categories are lumped into a single "leftovers" group
        before fitting. An int is an absolute group size, a float is a
        fraction of the number of rows. Default None, which disables lumping.
    min_group_name: str, optional
        name of the leftovers group created by `min_group_size`. Default
        None, in which case the names of the lumped categories are joined
        alphabetically with a `_` delimiter. The generated name is suffixed
        with `#` as needed to keep it distinct from retained categories. An
        explicit name that matches a retained category raises `ValueError`.
    combine_min_nan_groups: bool or 'force', optional
        whether the missing-values group is folded into the leftovers group
        created by `min_group_size`. True folds it in when it is itself below
        the threshold (the default), 'force' always folds it in, and False
        never does. 'force' requires `handle_missing` != 'return_nan'.

    Example
    -------
    >>> from category_encoders.hashing import HashingEncoder
    >>> import pandas as pd
    >>> from sklearn.datasets import fetch_openml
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
    >>> X = pd.DataFrame(bunch.data, columns=bunch.feature_names)[display_cols]
    >>> y = bunch.target
    >>> he = HashingEncoder(cols=['CentralAir', 'Heating']).fit(X, y)
    >>> numeric_dataset = he.transform(X)
    >>> print(numeric_dataset.info())
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 1460 entries, 0 to 1459
    Data columns (total 13 columns):
     #   Column       Non-Null Count  Dtype
    ---  ------       --------------  -----
     0   col_0        1460 non-null   int64
     1   col_1        1460 non-null   int64
     2   col_2        1460 non-null   int64
     3   col_3        1460 non-null   int64
     4   col_4        1460 non-null   int64
     5   col_5        1460 non-null   int64
     6   col_6        1460 non-null   int64
     7   col_7        1460 non-null   int64
     8   Id           1460 non-null   float64
     9   MSSubClass   1460 non-null   float64
     10  MSZoning     1460 non-null   object
     11  LotFrontage  1201 non-null   float64
     12  YearBuilt    1460 non-null   float64
    dtypes: float64(4), int64(8), object(1)
    memory usage: 148.4+ KB
    None

    References
    ----------
    .. [1] Feature Hashing for Large Scale Multitask Learning, from
    https://alex.smola.org/papers/2009/Weinbergeretal09.pdf
    .. [2] Don't be tricked by the Hashing Trick, from
    https://booking.ai/dont-be-tricked-by-the-hashing-trick-192a6aae3087

    """

    prefit_ordinal = False
    encoding_relation = util.EncodingRelation.ONE_TO_M
    _VALID_HANDLE_MISSING = None
    _VALID_HANDLE_UNKNOWN = None

    def __init__(
        self,
        max_process=0,
        max_sample=0,
        verbose=0,
        n_components=8,
        cols=None,
        drop_invariant=False,
        return_df=True,
        hash_method='md5',
        process_creation_method='fork',
        min_group_size: int | float | None = None,
        min_group_name: str | None = None,
        combine_min_nan_groups: bool | str | None = None,
    ):
        super().__init__(
            verbose=verbose,
            cols=cols,
            drop_invariant=drop_invariant,
            return_df=return_df,
            handle_unknown='does not apply',
            handle_missing='does not apply',
            min_group_size=min_group_size,
            min_group_name=min_group_name,
            combine_min_nan_groups=combine_min_nan_groups,
        )

        if max_process not in range(1, 128):
            if platform.system() == 'Windows':
                self.max_process = 1
            else:
                self.max_process = int(math.ceil(multiprocessing.cpu_count() / 2))
                if self.max_process < 1:
                    self.max_process = 1
                elif self.max_process > 128:
                    self.max_process = 128
        else:
            self.max_process = max_process
        self.max_sample = int(max_sample)
        if platform.system() == 'Windows':
            self.process_creation_method = 'spawn'
        else:
            self.process_creation_method = process_creation_method
        self.data_lines = 0
        self.X = None

        self.n_components = n_components
        self.hash_method = hash_method

    def _fit(self, X, y=None, **kwargs):
        util.validate_positive_int(self.n_components, 'n_components')

    def _transform(self, X, override_return_df=False):
        """Perform the transformation to new categorical data.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]

        Returns
        -------
        p : array, shape = [n_samples, n_numeric + N]
            Transformed values with encoding applied.

        """
        if self._dim is None:
            raise ValueError('Must train encoder before it can be used to transform data.')

        # first check the type
        X = util.convert_input(X)

        # the shared validation in _check_transform_inputs (including the DataFrame
        # superset rule, GH #367) has already run in transform()

        if not list(self.cols):
            return X

        X = self.hashing_trick(
            X,
            hashing_method=self.hash_method,
            N=self.n_components,
            cols=self.cols,
        )

        return X

    @staticmethod
    def _to_numpy(df: pd.DataFrame) -> np.ndarray:
        """Convert the dataframe to an array without turning integers into floats.

        Integer columns that can hold missing values become floats as soon as one is
        missing. The label 1 would then be hashed as '1.0', and a row would get a
        different encoding depending on the other rows it is transformed with.
        Mixed numeric columns can also promote integers to an inexact dtype,
        rounding distinct large integer labels to the same value.
        """
        dtypes = [getattr(dtype, 'categories', dtype) for dtype in df.dtypes]
        integer_columns = [pd.api.types.is_integer_dtype(dtype) for dtype in dtypes]
        if df.isna().any(axis=None) and all(integer_columns):
            return df.astype(object).to_numpy()

        values = df.to_numpy()
        if values.dtype.kind in 'fc' and any(integer_columns):
            # Take the scalars from the original columns, not the promoted array.
            # Keep their scalar types too, since hashing uses str(value).
            values = np.empty(df.shape, dtype=object)
            for i in range(df.shape[1]):
                values[:, i] = list(df.iloc[:, i].array)
        return values

    @staticmethod
    def hash_chunk(hash_method: str, np_df: np.ndarray, N: int) -> np.ndarray:
        """Perform hashing on the given numpy array.

        Parameters
        ----------
        hash_method: str
            Hashlib method to use.
        np_df: np.ndarray
            Data to hash.
        N: int
            Number of bits to encode the data.

        Returns
        -------
        np.ndarray
            Hashed data.
        """
        # Calling getattr outside the loop saves some time in the loop
        hasher_constructor = getattr(hashlib, hash_method, partial(hashlib.new, hash_method))
        # Same when the call to getattr is implicit
        int_from_bytes = int.from_bytes
        result = np.zeros((np_df.shape[0], N), dtype='int')
        for i, row in enumerate(np_df):
            for val in row:
                # All missing markers (None, np.nan, pd.NA, pd.NaT) map to the
                # all-zero row instead of being hashed as ordinary values
                # (issue #653). A literal 'nan' string is not missing and is
                # still hashed normally. pd.isna returns an array for list-like
                # cells, so only scalars are checked.
                if not (pd.api.types.is_scalar(val) and pd.isna(val)):
                    hasher = hasher_constructor()
                    # Computes an integer index from the hasher digest. The endianness is
                    # "big" as the code used to read:
                    # column_index = int(hasher.hexdigest(), 16) % N
                    # which is implicitly considering the hexdigest to be big-endian,
                    # even if the system is little-endian.
                    # Building the index that way is about 30% faster than using the
                    # hexdigest.
                    hasher.update(bytes(str(val), 'utf-8'))
                    column_index = int_from_bytes(hasher.digest(), byteorder='big') % N
                    result[i, column_index] += 1
        return result

    def hashing_trick_with_np_parallel(
        self, df: pd.DataFrame, N: int, hashing_method: str | None = None
    ) -> pd.DataFrame:
        """Perform the hashing trick in parallel.

        Parameters
        ----------
        df: pd.DataFrame
           data to hash.
        N: int
           how many bits to use to represent the feature.
        hashing_method: str, optional
           Hash algorithm to use, defaulting to the encoder's hash_method.

        Returns
        -------
        pd.DataFrame
           hashed data.
        """
        if hashing_method is None:
            hashing_method = self.hash_method
        np_df = self._to_numpy(df)
        ctx = multiprocessing.get_context(self.process_creation_method)

        with ProcessPoolExecutor(max_workers=self.max_process, mp_context=ctx) as executor:
            result = np.concatenate(
                list(
                    executor.map(
                        self.hash_chunk,
                        [hashing_method] * self.max_process,
                        np.array_split(np_df, self.max_process),
                        [N] * self.max_process,
                    )
                )
            )

        return pd.DataFrame(result, index=df.index)

    def hashing_trick_with_np_no_parallel(
        self, df: pd.DataFrame, N: int, hashing_method: str | None = None
    ) -> pd.DataFrame:
        """Perform the hashing trick in a single thread (non-parallel).

        Parameters
        ----------
        df: pd.DataFrame
           data to hash.
        N: int
           how many bits to use to represent the feature.
        hashing_method: str, optional
           Hash algorithm to use, defaulting to the encoder's hash_method.

        Returns
        -------
        pd.DataFrame
           hashed data.
        """
        if hashing_method is None:
            hashing_method = self.hash_method
        np_df = self._to_numpy(df)

        result = HashingEncoder.hash_chunk(hashing_method, np_df, N)

        return pd.DataFrame(result, index=df.index)

    def hashing_trick(self, X_in, hashing_method=None, N=2, cols=None, make_copy=False):
        """A basic hashing implementation with configurable dimensionality/precision.

        Performs the hashing trick on a pandas dataframe, `X`, using the hashing method from
        hashlib identified by `hashing_method`.
        The number of output dimensions (`N`), and columns to hash (`cols`) are also configurable.

        Parameters
        ----------
        X_in: pandas dataframe
            description text
        hashing_method: string, optional
            Hash algorithm to use for this call only. Defaults to the encoder's hash_method.
        N: int, optional
            description text
        cols: list, optional
            description text
        make_copy: bool, optional
            description text

        Returns
        -------
        out : dataframe
            A hashing encoded dataframe.

        References
        ----------
        Cite the relevant literature, e.g. [1]_.  You may also cite these
        references in the notes section above.
        .. [1] Kilian Weinberger; Anirban Dasgupta; John Langford; Alex Smola;
        Josh Attenberg (2009). Feature Hashing for Large Scale Multitask Learning. Proc. ICML.

        """
        if hashing_method is None:
            hashing_method = self.hash_method
        if hashing_method not in hashlib.algorithms_available:
            raise ValueError(
                f"Hashing Method: {hashing_method} not available. "
                f"Please use one of: {', '.join([str(x) for x in hashlib.algorithms_available])}"
            )

        if make_copy:
            X = X_in.copy(deep=True)
        else:
            X = X_in

        if cols is None:
            cols = X.columns

        X_cat = X.loc[:, cols]
        X_num = X.loc[:, [x for x in X.columns if x not in cols]]

        # append '#' where a hashed column would share its label with a passthrough column
        used_names = set()
        reserved = set(X_num.columns)
        new_cols = [util.get_unique_column_name(f'col_{d}', used_names, reserved) for d in range(N)]

        if self.max_process == 1:
            X_cat = self.hashing_trick_with_np_no_parallel(X_cat, N, hashing_method)
        else:
            X_cat = self.hashing_trick_with_np_parallel(X_cat, N, hashing_method)

        X_cat.columns = new_cols

        X = pd.concat([X_cat, X_num], axis=1)

        return X
