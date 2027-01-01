Unreleased
==========

* Fix: ``HashingEncoder`` hashes a float that holds a whole number as its integer
  form, so ``1.0`` and ``1`` get the same hash. pandas stores an integer column as
  floats when a value is missing, for example after ``read_csv``, so the same ID
  was hashed as ``'1.0'`` in such a batch and as ``'1'`` in a batch without missing
  values. A model trained on one saw other features when scoring the other.
  Encodings of float columns with whole numbers change; models trained on them
  should be refitted.

* Fix: ``GLMMEncoder`` no longer raises ``ValueError: Cannot predict random effects
  from singular covariance structure`` for a regression target when the categories of
  a column do not differ more than expected by chance. The column now encodes to 0.

* Fix: ``CatBoostEncoder`` and ``LeaveOneOutEncoder`` no longer raise ``TypeError``
  on pandas 3 when none of the categories in a nullable integer or boolean column
  were seen in ``fit``, for example when predicting a single row with a new ID. The
  encoded columns are now always ``float64``, as in the other target encoders.
* Fix: missing datetime, timedelta and period values are no longer encoded as an
  unknown category when every value in the transformed batch is missing, for
  example when a single row is scored. ``CountEncoder``, ``OrdinalEncoder`` and
  the encoders that use it returned a different encoding than for the same row in
  a larger batch, and ``handle_unknown='error'`` raised.
* Fix: the ``independent`` model of ``JamesSteinEncoder`` (the default) now shrinks
  categories with a single observation, or with a few equal ones. Their variance
  was taken as 0, so they were encoded as their own target. The variance within
  the categories is now pooled, and the variance between the categories gives less
  weight to rare ones. Before, many rare categories could hide the differences
  between the frequent ones. The fitted output values change for every user of the
  default model.

* Test: restore ``test_drop_invariant_per_class`` regression coverage for
  ``PolynomialWrapper``, ensuring columns that are invariant for only some of
  the binary targets are dropped per class while unencoded columns and exact
  encoded values are preserved. Coverage originally contributed by
  @githubber-me in #605.

* Fix: ``examples/encoding_examples.py`` now fits categorical encoders and scaling
  within each cross-validation fold, preventing supervised encoders from using
  validation-fold targets during evaluation.

* Fix: ``OneHotEncoder`` no longer returns zero columns for a column that was
  all missing at fit time. The column previously encoded to nothing, so
  ``transform`` output had the wrong width and ``inverse_transform`` raised.
  All-missing columns now round-trip, restoring ``MISSING_SENTINEL`` on decode.

* Fix: ``TargetEncoder`` with a dataframe ``hierarchy`` now raises a
  ``ValueError`` when the hierarchy has no rows for some index labels of ``X``.
  The rows are matched by index, so a mismatch silently encoded every row as
  NaN or dropped the hierarchy levels.

* Fix: ``PolynomialWrapper`` returns a NumPy array when the wrapped encoder has
  ``return_df=False``. It raised an ``IndexError`` before.

* Fix: cloning a fitted ``OrdinalEncoder`` no longer carries over the learned
  mapping. The clone took it for a supplied mapping and never refit, so
  cross-validating a pipeline that had been fitted before encoded categories
  missing from that earlier fit as unknown.

* Fix: ``TargetEncoder`` now computes the global and per-group means of
  low-precision floating-point targets in double precision. Intermediate
  sums could lose small values or overflow even when the means were finite.
* Fix: ``RankHotEncoder`` with ``handle_missing="return_nan"`` or ``"ignore"``
  now drops a column that was entirely missing at fit time instead of returning
  its internal ordinal codes, and ``inverse_transform`` restores it instead of
  raising.
* Fix: ``HashingEncoder`` hashes list-like cells (lists, numpy arrays) again
  instead of raising ``ValueError``. The missing-value check added for #653
  called ``pd.isna`` on every cell, which returns an array for list-like
  values; it now only applies to scalars.
* Fix: ``NestedCVWrapper`` now checks DataFrame columns against the full fit
  as it does for NumPy output. With ``drop_invariant=True``, different folds
  could silently introduce NaNs or leave training and prediction with
  different features.
* Fix: ``CountEncoder`` preserves large integer labels in batches with missing
  values, including when ``min_group_size`` is enabled. Rounding could assign
  the wrong count or raise ``InvalidIndexError`` with ``handle_missing='return_nan'``.
* Fix: ``PolynomialWrapper`` now works with ``SummaryEncoder`` and with encoders
  that use ``composite_cols``. It selected the encoded columns by their input
  names, which these encoders don't keep, and raised a ``KeyError``.
* Fix: ``PolynomialWrapper`` passes columns that were not present at fit time
  through unchanged again. They were encoded like features, once per class.
* Fix: ``JamesSteinEncoder(model='binary')`` now always finds the spread of the
  log-odds ratios between categories. The search could stop at its starting
  point, mostly with many categories. Every category was then encoded close to
  the mean, as if the feature had no effect.
* Fix: ``WOEEncoder`` and ``JamesSteinEncoder(model='binary')`` no longer raise
  ``TypeError`` on pandas 3 when the target has a pyarrow integer or floating
  dtype, for example after ``pd.read_csv(..., dtype_backend='pyarrow')``.
* CI: pull requests that change files under ``category_encoders/`` or
  ``tests/`` must now include a ``CHANGELOG.md`` entry (or carry the
  ``no-changelog`` label for test-only changes). The check runs as a step in
  the existing lint job; a changelog checkbox was added to the pull-request
  template and guidance to ``CONTRIBUTING.md``.

* Fix: ``LeaveOneOutEncoder`` no longer casts the target to ``float`` before
  summing, in fit and in transform. The eager cast silently rounded int64
  targets above 2**53 before any grouped sum was computed, collapsing
  categories whose sums differ beyond float64 precision. The target is now
  widened only when a grouped sum could overflow int64, through the shared
  ``prepare_target_for_sum`` helper; outputs for existing dtypes are unchanged.

* Fix: ``JamesSteinEncoder``'s log-odds path now widens the target through
  ``prepare_target_for_sum`` before computing global and per-category sums,
  matching the other sum-based encoders' overflow protection.

* Fix: passing a single-column list of lists as the target (e.g.
  ``[[1, 2.5, 3.7]]``) no longer raises pandas' raw ``ValueError: Trying to
  coerce float values to integers``. That branch now infers the dtype like
  the flat-list form, keeping the first element's type only when inference
  lands on object (e.g. mixed signed/unsigned numpy integer scalars).

* Fix: ``HashingEncoder`` now rejects a boolean ``n_components`` (e.g. ``True``)
  at fit time with a ``ValueError``. Previously the bool passed validation and
  failed later with a cryptic ``TypeError`` from ``numpy.zeros`` inside the
  multiprocessing path. ``BaseNEncoder.base`` and ``HashingEncoder.n_components``
  now validate through a shared ``validate_positive_int`` helper, keeping the
  existing ``'base'`` error message unchanged.

* Test: the cross-encoder conformance suite now pins numeric and
  missing-representation edge cases across every encoder: integer labels
  beyond 2**53 stay distinct through fit+transform and from missing
  sentinels, float16/float32 targets are not narrowed, list-of-lists and
  reordered/extra-column transform inputs restore the fitted column order
  and feature names, a single-category column keeps its unknown indicator,
  and all pandas missing markers (``None``, ``np.nan``, ``pd.NA``,
  ``pd.NaT``) encode identically while a literal ``'nan'`` string stays a
  distinct category (``HashingEncoder`` included, per its all-zero-row
  semantics).

* Fix: ``MEstimateEncoder`` now widens low-precision floating targets and
  integer targets at risk of overflow before summing. Overflow could produce
  infinite encodings or reverse the sign of a category estimate.

* Fix: ``NestedCVWrapper`` now rejects splits that use a held-out row for
  training in the same fold. Such splits could leak the row's target into
  its out-of-fold encoding even when every row was held out exactly once.

* Fix: ``BaseEncoder`` ``min_group_size`` lumping now handles nullable numeric
  dtypes (``Int64``, ``UInt64``, ``Float64``) containing ``pd.NA``. Previously
  ``.fillna(np.nan)`` left ``pd.NA`` unmapped during lumping, so missing rows
  were excluded from ``combine_min_nan_groups=True`` / ``'force'`` lumping,
  corrupting target statistics, adding spurious ``c_nan`` columns, and
  float-mangling retained integer labels.

* Fix: ``SumEncoder``, ``HelmertEncoder``, ``BackwardDifferenceEncoder`` and
  ``PolynomialEncoder`` with ``handle_unknown="indicator"`` now keep the unknown
  indicator column when the fitted column has a single category. Before, the
  column encoded to zero columns, so known and unknown values looked the same.

* Fix: ``inverse_transform`` across ``OrdinalEncoder``, ``OneHotEncoder``,
  ``BaseNEncoder``, ``BinaryEncoder``, ``GrayEncoder``, and ``RankHotEncoder``
  no longer raises on non-nullable integer columns or coerces ``NaN`` to
  ``True`` on non-nullable ``bool`` columns when unmapped rows decode to ``NaN``.

* Fix: ``LeaveOneOutEncoder`` and ``CatBoostEncoder`` now use the fitted
  missing group for nullable string and boolean columns. Missing rows
  could previously return NaN with ``handle_missing="value"``.

* Fix: fitting with ``composite_cols`` no longer appends the composite (and,
  with ``keep_components``, member) column names to the list passed as
  ``cols``. Reusing that list for another encoder used to fail with
  ``X does not contain the columns listed in cols: ['a|b']``, and so did a
  refit after ``set_params(composite_cols=None)``.

* Fix: ``transform`` on a DataFrame that holds the fitted columns in another
  order now returns them in the fitted order. Before, the output followed the
  input order, so it no longer matched ``get_feature_names_out``, and with
  ``return_df=False`` the columns of the numpy result silently changed places.

* Fix: after fitting on a DataFrame, ``transform`` now applies the fitted column
  names to a list of lists, just as it does for a two-dimensional NumPy array.

* Fix: with ``randomized=True`` and an integer seed, ``GLMMEncoder``,
  ``JamesSteinEncoder``, ``MEstimateEncoder`` and ``WOEEncoder`` now draw
  fresh noise for each column. Previously every column received the same
  multipliers. Training remains reproducible and inference is unchanged.

* Fix: ``RankHotEncoder`` preserves missing values in the encoded columns
  when ``handle_missing="return_nan"``, including when a missing value was
  absent during fitting (#583).

* Performance: ``QuantileEncoder`` and ``SummaryEncoder`` skip per-category
  quantile calculations for fully unique columns, which use the prior.

* Performance: ``BaseNEncoder``, ``BinaryEncoder``, ``GrayEncoder`` and the
  contrast encoders assemble the ``transform`` output with a single concat
  instead of copying the growing frame once per encoded column. Encoding a
  column together with one named like its output (``a`` and ``a_0``) no longer
  raises, but if ``a_0`` comes before ``a`` in ``cols``, ``inverse_transform``
  raises ``ValueError``.

* Fix: ``SummaryEncoder.drop_cols`` lists each dropped column once. It used
  to repeat a column for every quantile and kept growing on each refit. A bad
  ``handle_missing`` or ``handle_unknown`` value is now reported for
  ``SummaryEncoder`` instead of ``QuantileEncoder``.

* Fix: ``MultiHotEncoder`` matches integer items when the column arrives as
  float (for example after a missing value upcast it). ``1.0`` used to become
  the item ``'1.0'`` instead of ``'1'``, so every row was treated as unknown.

* Fix: ``OrdinalEncoder`` keeps large integer labels distinct when fitting
  with missing values. A label seen during fitting could be encoded as
  unknown after rounding to float64.

* Fix: ``LeaveOneOutEncoder`` and ``CatBoostEncoder`` keep large integer
  categories distinct when the column also contains missing values. Rounding
  adjacent IDs to the same float could cause ``InvalidIndexError`` during fit.

* Fix: ``CatBoostEncoder`` uses the preceding category sum directly during
  training so a large current target cannot erase earlier observations.

* Fix: when ``y`` has a different length from ``X``, ``fit`` now raises
  ``ValueError: The length of X is ... but length of y is ...``. Before, that
  check was never reached and pandas raised ``Lengths must match to compare``
  or ``Length of values does not match length of index`` instead.

* Fix: ``TargetEncoder`` no longer applies a second round of target smoothing when a
  hierarchy level is a one-to-one relabeling of the encoded column whose category
  ordering differs (e.g. an ordered categorical alias). Encoded values for such
  hierarchies previously depended on the alias's category ordering.

* Fix: ``BaseNEncoder``, ``BinaryEncoder`` and ``GrayEncoder`` accept
  ``handle_unknown='indicator'`` together with ``handle_missing='return_nan'``.
  ``fit`` raised ``AttributeError: 'numpy.ndarray' object has no attribute
  'loc'`` for this combination; unknown labels now get their own code and
  missing values encode as nan.

* Fix: ``BaseEncoder._fit_min_group_lumping`` no longer folds missing values
  into the ``min_group_size`` leftovers group under default
  ``combine_min_nan_groups=True`` when ``handle_missing`` is ``'return_nan'``,
  ``'ignore'``, or ``'indicator'``, preserving missing-value policy across
  encoders (use ``combine_min_nan_groups='force'`` to override).

* Fix: ``CountTargetEncoder`` appends ``#`` to multiclass output names as
  needed to avoid clashes with existing inputs and other generated columns.

* Fix: ``CatBoostEncoder`` avoids overflow when fitting category sums for large
  integer targets or computing target statistics in low-precision floating point.

* Fix: ``BaseEncoder.fit`` resets ``self.invariant_cols`` before computing
  invariant columns on refit, so stale columns from a previous fit are no longer
  dropped or retained when ``drop_invariant`` changes.

* Fix: ``GrayEncoder`` now encodes ``handle_unknown='indicator'`` and
  ``handle_missing='indicator'`` sentinel slots as Gray codewords instead of
  leaving raw binary rows in the mapping, preventing codeword collisions with
  observed categories and preserving ``NaN`` decoding in ``inverse_transform``.

* Fix: ``SummaryEncoder`` preserves both quantile features and passthrough
  columns when their names overlap, appending ``#`` to generated names as needed.

* Fix: ``BackwardDifferenceEncoder``, ``HelmertEncoder``, ``PolynomialEncoder``
  and ``SumEncoder`` no longer emit a missing-value sentinel column when fitted on
  clean data with ``handle_missing='error'`` or ``handle_missing='return_nan'``
  (#593).

* Fix: ``inverse_transform`` now names the actual and expected width when the
  encoded input has the wrong number of columns. ``OneHotEncoder``,
  ``OrdinalEncoder``, ``BaseNEncoder`` and ``RankHotEncoder`` raise
  ``Unexpected input dimension N, expected M`` from the shared inverse-transform
  prologue, for DataFrame, ndarray and list input alike, instead of failing later
  with a column-count or lookup error. Encoders that drop invariant columns keep
  their dedicated message.

* Fix: ``GLMMEncoder`` no longer raises ``ValueError`` when the target is constant
  (for example in a cross-validation fold); like a singular fit, it encodes every
  category as 0 (#619).

* Fix: ``HashingEncoder.hashing_trick`` uses an explicitly supplied
  ``hashing_method`` in both serial and parallel execution, without changing
  the encoder's configured method.

* Fix: ``HashingEncoder`` no longer emits duplicate column labels when a
  passthrough column is named like a hash bucket (e.g. ``col_0``); generated
  names get a ``#`` suffix as needed and passthrough columns keep their labels.

* Fix: ``CatBoostEncoder.transform`` now casts ``CategoricalDtype`` inputs to
  numeric output under all ``handle_unknown`` strategies. Previously, casting
  only ran when ``handle_unknown='value'``, so ``'return_nan'`` and ``'error'``
  leaked ``CategoricalDtype`` columns on clean data and raised ``TypeError``
  when filling unseen missing values.

* Fix: ``TargetEncoder`` preserves integer column labels when looking up
  dictionary hierarchies. Fitting on NumPy arrays or DataFrames with integer
  column names previously raised ``KeyError``.

* Fix: ``BaseNEncoder`` now validates ``base`` as a positive integer,
  raising a clear ``ValueError`` for invalid values instead of failing
  later with a cryptic error.
* Fix: ``HashingEncoder`` hashes the labels of integer columns the same way whether or
  not the batch has missing values. A missing value in a nullable integer or integer
  categorical column turned the others into floats, so ``1`` was hashed as ``1.0`` and a
  row could get a different encoding on its own than in a batch. Integers above 2**53
  could also be rounded to the same label. Encodings of such columns change in batches
  with missing values; models trained on them should be refitted.

* Fix: ``BinaryEncoder``, ``GrayEncoder`` and ``BaseNEncoder`` no longer count
  the reserved missing-value code as a category when ``handle_missing`` is
  ``'return_nan'`` or ``'error'``. It could add an output column that was always
  zero, for example three columns instead of two for three categories.

v.2.13.0
=
* Fix: ``TargetEncoder`` rejects non-positive ``smoothing`` values during
  fitting (``smoothing=0`` degenerates the sigmoid blend weight to a hard
  threshold), and ``TargetEncoder`` and ``CountTargetEncoder`` reject
  negative, non-finite and non-numeric ``min_samples_leaf`` values instead
  of silently producing distorted or all-NaN encodings (#597).

* Fix: ``CatBoostEncoder`` rejects non-finite, non-positive and non-numeric
  ``a`` values during fitting instead of producing NaN or out-of-range
  encodings (#599).

* Fix: ``HashingEncoder`` rejects non-integer and non-positive
  ``n_components`` values during fitting instead of failing later in
  ``transform`` with unhelpful errors (#600).

* Change: the unknown-category error raised at transform time is unified
  across encoders and now names the offending column:
  ``Unexpected categories found in column <column name>``. The previous
  messages (``Columns to be encoded cannot contain new values`` and
  ``Unexpected categories found in dataframe``) did not say which column
  held the new values. ``CountEncoder`` keeps its own message (#9).

* Fix: ``NestedCVWrapper.fit_transform`` now supports encoders with
  ``return_df=False``, preserving input row order for NumPy output (#602).

* Fix: ``GLMMEncoder`` with the default ``binomial_target=None`` accepts any
  two-valued numeric target, such as ``{1, 2}`` or ``{-1, 1}``. The heuristic chose
  the binomial model but passed the labels through unchanged, so ``fit`` raised
  ``ValueError: endog values must be 0 and 1``. The larger label is now coded as 1,
  as string targets already were (#611).

* Fix: ``LeaveOneOutEncoder`` and ``CatBoostEncoder`` encode ``None`` and ``pd.NA``
  in an object column with the statistics of the missing category learned at fit
  time when the fitted labels are numeric. ``transform`` returned NaN for these
  rows, and ``LeaveOneOutEncoder.fit_transform`` gave them the global mean (#609).

* Fix: ``GrayEncoder`` codes the levels of an ordered pandas ``Categorical`` in
  their declared order, so neighbouring levels differ by one bit. It used to
  sort the levels by label, which discarded the declared order (#596).

* Fix: ``NestedCVWrapper`` with an integer ``cv`` uses ``KFold`` for a
  continuous target and ``StratifiedKFold`` only for binary and multiclass
  targets. Regression targets failed with the default ``cv=5`` (#595).

* Fix: ``composite_cols`` builds the joint key of an integer member the same way
  whether the column is ``int64`` or ``float64``. A member fitted as integers and
  transformed as floats (for example because one row is missing) produced keys
  such as ``1.0|red`` instead of ``1|red``, so the rows of that frame were encoded
  as unknown combinations (#607).

* Fix: ``MultiHotEncoder`` now reserves passthrough column names during fitting
  and appends ``#`` suffixes in both naming modes to avoid generating duplicate
  column labels or failing with ``drop_invariant=True`` (#586).


* Fix: `CatBoostEncoder` now applies `handle_unknown` when unseen labels
  have a different type from fitted categories, instead of trying to cast them
  to the fitted dtype first. Missing values retain their separate policy (#587).

* Fix: ``MEstimateEncoder``, ``QuantileEncoder`` and ``SummaryEncoder`` reject
  negative, non-finite and non-numeric ``m`` values during fitting instead of
  producing invalid smoothed encodings or failing during arithmetic (#589).

* Fix: ``SummaryEncoder.transform`` accepts arraylike input after a DataFrame
  fit and re-attaches the fitted column names and dtypes, like the other
  encoders (GH #406). It previously raised ``ValueError`` because the encoded
  columns could not be found (#578).

* Fix: ``RankHotEncoder.inverse_transform`` accepts arraylike input, such as the
  ndarray returned with ``return_df=False``, taking the fitted output names like
  the ordinal, one-hot and BaseN encoders. It raised ``TypeError: copy() got an
  unexpected keyword argument 'deep'`` (#590).

* Fix: ``RankHotEncoder.inverse_transform`` honors ``return_df=False`` and returns a
  NumPy array, like the other ``inverse_transform`` implementations. It returned a
  data frame regardless of the setting (#5).

* Fix: ``OrdinalEncoder`` and the supervised encoders that build on it accept
  integer category labels beyond float64 precision (such as ``2**60 + 1`` and
  ``2**60 + 2``). Adding the missing-value sentinel to the fitted mapping
  promoted the label index to float64, collapsing distinct labels into one key
  and raising ``InvalidIndexError: Reindexing only valid with uniquely valued
  Index objects`` in ``fit``/``transform``. ``CatBoostEncoder`` lost the same
  labels when appending the missing key to its fitted statistics (#581).

* Fix: ``CatBoostEncoder`` accepts nullable integer columns (``Int64``) that
  contain ``pd.NA``. It raised ``TypeError: float() argument must be a string or
  a real number, not 'NAType'`` in ``fit``; the other encoders already handled
  these columns (#579).

* Fix: ``LeaveOneOutEncoder`` preserves boolean, large integer and datetime category
  labels when constructing its fitted statistics, avoiding lossy float conversion
  and incompatible dtype promotion while adding the missing-value key (#577).

* Fix: ``HashingEncoder`` supports available OpenSSL algorithms without a named
  hashlib constructor, such as ``sm3`` and ``ripemd160``.

* Fix: ``LeaveOneOutEncoder`` preserves missing integer categories when converting
  categorical columns for encoding, instead of raising a dtype conversion error (#576).

* Fix: ``LeaveOneOutEncoder`` now applies ``handle_unknown`` when new labels
  have a different type from fitted categories, instead of trying to cast them
  to the fitted dtype first. Missing values retain their separate policy (#572).

* Fix: transforming arraylike input that carries unseen pandas ``Categorical``
  values now retains those labels so the fitted ``handle_unknown`` policy
  applies, matching DataFrame input. Previously unseen categories were dropped
  from the incoming dtype and could bypass the configured unknown handling (#571).

* Fix: ``RankHotEncoder.transform`` on a DataFrame with no rows returns an empty
  frame with the fitted encoded columns instead of failing (#574).

* Fix: supplied ``OrdinalEncoder`` mappings with ``None``/``NaN`` keys now encode
  missing values identically on pandas < 3 and pandas >= 3. Keys such as ``None``
  are canonicalised to ``NaN`` before lookup, so ``{None: 0}`` no longer encodes
  missing values as unknown (-1) on older pandas and 0 on newer pandas (#567).

* Fix: ``OrdinalEncoder`` and ``GrayEncoder`` no longer trigger ``Pandas4Warning``
  on pandas 3.1 by relying on a deprecated private pandas setting (#554).

* Fix: hierarchical target priors no longer depend on row order or category
  ordering: child categories are keyed by their fitted ordinal code and a child
  seen under several parents receives the mean parent prior. Previously missing
  or ordered categories could shift the hierarchical priors (#556).

* Fix: setting ``cols`` through ``set_params`` (including grid searches over
  ``cols`` in a scikit-learn pipeline) now refreshes the encoder's automatic
  column-selection mode, matching a fresh constructor call (#557).

* Fix: rare-category ``min_group_size`` lumping keeps the generated leftovers
  name distinct from retained categories: the default name is suffixed with
  ``#`` as needed, and an explicit ``min_group_name`` matching a retained
  category raises ``ValueError`` (#565).

* Fix: ``BaseNEncoder``, ``BinaryEncoder`` and ``GrayEncoder`` inverse transforms
  use the fitted encoded-column lists instead of prefix pattern matching,
  preserving original columns that share a numeric prefix with an encoded
  feature (#538).

* Fix: ``RankHotEncoder.inverse_transform`` restores the original column when
  the encoded columns are not in DataFrame order (#550).

* Fix: ``CatBoostEncoder`` running statistics use factorized group codes so
  distinct category values (for example ``1`` and ``'1'``) keep their identity
  instead of being merged by a string cast (#534).

* Fix: independent ``JamesSteinEncoder`` now encodes constant targets correctly.
  Previously a constant target produced degenerate encodings (issue #530) (#531).

* Fix: binary-target encoders validate that the target labels are exactly 0/1
  (accepting booleans and 0.0/1.0 floats) and raise a clear error otherwise;
  previously non-conforming labels silently produced invalid encodings
  (``JamesSteinEncoder`` and ``WOEEncoder``) (#533).

* Fix: ``JamesSteinEncoder`` computes the binary-model prior mean locally during
  optimization instead of via a module-level global, so concurrent fits no
  longer share and overwrite each other's ``mu`` (#547).

* Fix: ``PolynomialWrapper`` target transformation converts arraylike targets
  with the feature input's index before label encoding, preserving input
  indexes across index schemes (#545).

* Fix: ``NestedCVWrapper`` rejects cross-validation splitters whose test folds
  omit or repeat input rows, before fitting any encoders. Previously these
  splitters could silently duplicate rows, discard repeated encodings, or fail
  with an out-of-bounds error when restoring row order (#560).

* Fix: ``NestedCVWrapper`` constructs integer-``cv`` splitters during fitting,
  so parameter searches honor updated ``cv``, ``shuffle`` and ``random_state``
  values. Caller-supplied splitter objects remain unchanged (#543).

* Fix: ``OneHotEncoder``, ``RankHotEncoder`` and ``MultiHotEncoder`` now keep
  generated feature names unique with ``use_cat_names=True`` when category
  names already contain ``#`` suffixes or encoded column prefixes overlap.
  Missing/unknown indicator names share the same collision handling, without
  changing encoded values or the default numeric-name mode (#539).

* Fix: ``CountTargetEncoder`` calculates smoothed evidence in log space so
  large pure-category groups keep finite output instead of producing
  infinities (#544).

* Fix: ``get_feature_names_in`` preserves mixed-type and tuple column labels
  as a one-dimensional array that can select the original input columns (#549).

* Fix: ``SummaryEncoder`` gains ``set_output`` (via ``TransformerMixin``), so it
  can be used in a ``Pipeline`` or ``ColumnTransformer`` configured with
  ``set_output(transform="pandas")`` (#562).

* Fix: ``get_categorical_cols`` emits a ``UserWarning`` instead of printing to
  stdout when no categorical columns are found, so the notice can be filtered
  and captured like the package's other warnings (#561).

* Fix: ``GLMMEncoder`` seeds ``statsmodels``' variational fit explicitly, so
  binary-target encodings are reproducible with ``statsmodels >= 0.15``
  (which uses fresh OS entropy by default instead of the global NumPy seed)
  while older statsmodels keep the global-seed path (#568).

* Docs: corrected the documented default of ``handle_unknown`` to 'value' in
  ``BaseEncoder`` and ``CountEncoder`` docstrings (#563).

* Chore: CI now runs the test suite against the latest released dependencies
  (installed without the lock file) in addition to the locked set (#569).

* Fix: ``PolynomialWrapper.fit`` and ``NestedCVWrapper.fit`` return the fitted
  wrapper, allowing standard scikit-learn-style chained fitting and inference (#564).

* Fix: the ``independent`` model of ``JamesSteinEncoder`` now uses the squared
  standard error of each category mean (variance divided by the observation
  count) and the between-group variance of the category means, as described in
  its docstring. Previously the shrinkage did not depend on the observation
  count, so large categories could be shrunk harder than small ones (#584).
* Fix: the ``independent`` model of ``JamesSteinEncoder`` now subtracts the mean
  squared standard error from the variance of the observed category means before
  using it as the variance of the true means (Morris, 1983, Equation 1.20). The
  observed means include their sampling noise, so the shrinkage was too weak:
  when all categories share one mean, the encoder kept about half of the noise.
  With equal counts the model now matches the James-Stein estimator. The fitted
  output values of ``JamesSteinEncoder`` change for every user as a result (#603).
* Docs: corrected the source installation and lean-install examples (#540).

* Fix: ``CountEncoder`` with ``handle_missing='return_nan'`` no longer treats
  missing values as unknown labels. With ``handle_unknown='error'`` it raised
  during ``fit`` on any data containing a missing value; with
  ``handle_unknown='value'`` unseen labels were returned as NaN instead of 0 (#594).

* Fix: ``CountEncoder`` no longer raises ``InvalidIndexError`` on integer columns
  holding labels above 2**53. Fitting cast the labels to float64, which merged
  neighbouring values such as ``2**62`` and ``2**62 + 1`` into one duplicate key (#616).

* Fix: ``transform`` no longer silently encodes a composite member combination
  that was not seen at fit time with the value of a fitted combination, when
  the ``'|'`` separator occurs in the data (``('a', 'b|c')`` at transform time
  joining to the fitted ``('a|b', 'c')``). Such collisions now raise a
  ``ValueError``.

v.2.11.2
========

* Fix: ``composite_cols`` no longer raises the "separator occurs in the data"
  ``ValueError`` for column groups containing missing values on pandas >= 3,
  where ``astype(str)`` keeps missing values as NaN. The separator-collision
  check now runs on complete rows only; behavior on pandas 2 is unchanged (#528).
* Fix: ``CountEncoder`` now clears its learned rare-category groups at the start
  of each fit, so refitting (including refitting a pipeline) with
  ``min_group_size`` no longer applies a stale grouping from the previous fit (#529).
* Chore: bumped ``certifi`` and ``urllib3`` in ``poetry.lock`` (#551, #535).

v.2.11.1
========

* Fix: ``BaseNEncoder``, ``BinaryEncoder`` and ``GrayEncoder`` inverse transforms
  use fitted encoded columns, preserving original columns that share a numeric
  prefix with an encoded feature.

* Fix: ``NestedCVWrapper.fit_transform`` now returns out-of-fold rows in the
  input's original order (issue#526). Previously the per-fold encodings were
  concatenated in cross-validation iteration order, so with a shuffling
  splitter (including the wrapper's default ``StratifiedKFold``) positional
  consumers (NumPy arrays, ``.iloc``, scikit-learn estimators) received rows
  misaligned with ``y`` even though the index labels were correct.

v.2.11.0
========

* Docs: Fixed issue#400 - ``OneHotEncoder``'s ``handle_missing='value'`` docstring wrongly
  claimed missing values are zero-filled; corrected it to describe the actual (and, per
  ``test_missing_values``, intended library-wide) behavior of treating a missing value seen
  during fit as its own category, same as ``MultiHotEncoder``'s existing ``value``/``ignore``
  split. No behavior change: the existing ``ignore`` option already zero-fills missing values.
* Docs: Added a documentation page on how category_encoders differs from
  scikit-learn conventions (issue#480).
* Feat: Added ``handle_missing='ignore'`` to ``RankHotEncoder``, matching the option already
  available on ``OneHotEncoder`` and ``MultiHotEncoder`` (issue#400's RankHotEncoder gap).
  Zero-fills a missing value at both fit and transform time, without adding an extra
  thermometer column for it; the default ``value`` behavior (own category, unchanged) still
  matches ``test_missing_values``' library-wide invariant.
* Feat: Added issue#420 - ``CountTargetEncoder``, a supervised count-based
  encoder that stores per-class category counts and encodes categories as
  smoothing-adjusted log-odds against the global target prior (binary targets
  emit one WOE-style column, multiclass targets one column per class).
  Classification-only for now; a binning-based regression variant is planned
  as a follow-up.
* Feat: Added ``MultiHotEncoder``, an unsupervised encoder for delimiter-separated
  multi-value cells (e.g. ``'mathematics|physics'``): every distinct item seen at
  fit gets one binary column, with configurable ``delimiter`` and the usual
  ``handle_unknown``/``handle_missing`` support (issue#161).
* Feat: Added ``composite_cols`` on supervised encoders (Target, MEstimate, WOE,
  JamesStein, CatBoost, GLMM, LeaveOneOut, Quantile): joint ("composite") target
  encoding of column groups passed as tuples, learning statistics over
  combinations rather than per column (issue#429). A new ``keep_components``
  flag controls whether component columns are kept alongside the output.
* Feat: Generalized ``min_group_size``/``min_group_name`` rare-category lumping
  from ``CountEncoder`` to every encoder derived from ``BaseEncoder``; small
  groups are merged before the encoder's own statistics are computed (issue#279).
* Feat: ``handle_unknown``/``handle_missing`` now accept callables and integers
  across the supervised and ordinal encoders: a callable receives the
  unknown/missing value and returns the encoding to use, an integer assigns a
  dedicated code (issues #283, #344). The ad-hoc ``-1``/``-2`` codes are now
  shared sentinel constants and mapping finalization is centralized in one helper.
* Perf: ``OneHotEncoder.transform``'s dummy expansion now assembles the output
  with a single allocation instead of a per-column accumulator: measured peak
  memory on a 100k×10×20 frame dropped 626 → 337 MB (−46%) (issue#362). Repro
  script: ``benchmarks/repro-362.py``.
* Perf: Removed redundant input copies from the shared ordinal preprocessing
  passes used by WOE and OneHotEncoder (issues #364; PRs #503, #518).
* Fix: encoders fitted on a DataFrame now accept arraylike input at ``transform``
  (e.g. the numpy array emitted by the previous step of a scikit-learn pipeline):
  the fitted column names are re-attached positionally and object/category dtypes
  are restored, so the output matches transforming the equivalent DataFrame
  (GH #406). ``OrdinalEncoder.inverse_transform`` re-attaches the fitted output
  names for arraylike input, matching the BaseN/OneHot precedent.
* Fix: fitting on a non-DataFrame input with named ``cols`` now explains in the
  error that the names cannot be recovered positionally and how to proceed.
* Fix: ``transform`` now accepts DataFrames carrying extra pass-through columns
  beyond the encoded ones (GH #355 scenario, GH #367). Arraylike inputs keep the
  strict dimension check, and missing encoded columns raise a clear error naming
  them instead of a ``KeyError``.
* Fix: Fixed issue#653 - ``HashingEncoder`` now maps all missing markers
  (``None``, ``np.nan``, ``pd.NA``, ``pd.NaT``) to the same all-zero row,
  detected via ``pd.isna`` before hashing. Previously only ``None`` was
  skipped while the other markers were hashed as ordinary values, and a
  literal ``'nan'`` string was indistinguishable from ``np.nan``. The
  literal string ``'nan'`` continues to hash normally.

* Fix: ``GrayEncoder.inverse_transform`` now recovers the original categories.
  Previously it inherited the positional base-N decoder from ``BaseNEncoder``,
  which cannot invert a Gray code (consecutive code words differ by a single
  bit and are not positional), so it returned the wrong categories.
* Fix: Categorical missing values in ``CatBoostEncoder`` and ``RankHotEncoder``
  are now handled consistently instead of producing degenerate encodings.
* Fix: ``QuantileEncoder`` collapses singleton (unique-value) levels to the prior
  instead of emitting degenerate quantile statistics (issue#327).
* Fix: Encoders used inside scikit-learn CV without ``fit`` now raise an
  informative ``NotFittedError`` naming the encoder instead of an opaque
  ``AttributeError`` (issue#232 follow-up).
* Change: Removed direct dependency on ``patsy``. The four contrast-coding
  encoders (Polynomial, Helmert, BackwardDifference, Sum) now build their
  contrast matrices in-tree.
* Change: ``statsmodels`` is now an optional extra. ``GLMMEncoder`` is
  loaded lazily and raises a clear ``ImportError`` if statsmodels is not
  installed. Install with ``pip install category_encoders[glmm]`` to use
  it. Removes both ``statsmodels`` and ``patsy`` from the default install.

v.2.10.0
========

* Release: JOSS review release. Consolidated citation metadata with the JOSS
  paper via new ``.zenodo.json`` and ``CITATION.cff`` files, and pointed the
  README DOI badge at the Zenodo concept DOI (always resolves to the latest
  version).
* Feat: Added issue#291 - ``index_start`` parameter on OrdinalEncoder for
  zero-indexed labels.
* Feat: Added issue#456 - ``cols="all"`` encodes every column regardless of
  dtype (useful inside sklearn ``ColumnTransformer``).
* Fix: Fixed issue#168 - encoders now raise ValueError on unrecognised
  handle_missing/handle_unknown string values instead of silently treating
  them as the default.
* Fix: Fixed issue#190 - inverse_transform with drop_invariant=True now
  raises a clear ValueError instead of an opaque IndexError /
  "X is not in list" error.
* Fix: Fixed issue#333 - clarified that the Gaussian regularization
  noise (``sigma`` parameter on TargetEncoder/LOO/CatBoost/WOE/GLMM/
  JamesStein/MEstimate) is *multiplicative* (``X * N(1, sigma)``), not
  additive.
* Fix: Fixed issue#402 - clarified HashingEncoder ``n_components``
  docstring (it is the number of output hash buckets, not bits).
* Fix: Fixed issue#442 - encoders now honor return_df=False even when
  the resolved column list is empty (e.g. on a numeric-only DataFrame).
* Fix: Fixed issue#457 - CountEncoder with ``normalize=True`` and
  ``drop_invariant=True`` no longer drops all output columns.
* Fix: Fixed issue#486 - GLMMEncoder regression path used positional
  ``Series[0]`` access that raised ``KeyError`` on recent pandas; use
  ``.iloc[0]`` instead. Also fixed the bundled ``examples`` script
  (removed the ``LogisticRegression(multi_class=...)`` argument removed in
  scikit-learn 1.9).
* Fix: Fixed issue#488 - encoders no longer raise ``NotFittedError`` during
  ``fit``/``fit_transform`` when scikit-learn's ``transform_output='pandas'``
  is configured globally or via a ``ColumnTransformer``.
* Docs: Spelling fixes throughout the codebase (#464).

v.2.9.0
=======

* Breaking: Dropped support for python 3.10
* Change: Updated some dependencies to latest versions.
* Fix:  Fixed issue#460 - TargetEncoder cannot be cloned.

v.2.8.1
=======

* Fix: Support and test string targets and `pd.Categorical` targets.
* Fix: Docs typo.
 
v.2.8.0
=======

* Fix: Support new concept of sklearn tags, now requiring sklearn >= 1.6.0
* Fix: Docs deployment

v.2.7.0
=======

* Refactor: Use poetry as packaging tool
* Refactor: Add more typing
* Refactor: Add format checks
* Change `feature_names_in_` and `feature_names_out_` to `np.ndarray` instead of lists.
* Fixed: Support python 3.11, 3.12, 3.13.
* Breaking: Drop support for python 3.7, 3.8 and 3.9
* Breaking: No longer add intercept in contrast coding schemes.

v2.6.4
======
* fixed: Future Warning in Pandas
* fixed: np.NaNs in numpy 2.x
* improved: performance of the hashing encoder (about twice as fast)
  * deprecate the `max_sample`` parameter, it has no use anymore
  * add `process_creation_method` parameter
  * use concurrent.futures.ProcessPoolExecutor instead of hand-managed queues
  * optimisations to hashlib calls, remove python 2 checks, fork instead of spawn

v2.6.3
======
* fixed: issue 424 - pandas NaNs
* fixed: pandas deprecations and ruff linter suggestions
* fixed: issue 421 - detect pandas categorical type as categorical column

v2.6.2
======
* fixed: issue 414 - broken link
* fixed: issue 412 - timestamp types in ordinal encoder
* fixed: `importlib` instead of `pkg_resources`

v2.6.1
======
* added: ignore option for one-hot-encoding
* fixed: external dependency in unit test
* fixed: gaps in ordinal encoding if nan values are present
* fixed: sklearn compliance: add `feature_names_in_` attribute
* fixed: sklearn compliance: `get_feature_names_out` function has the correct signature
* fixed: add RankHotEncoder in documentation
* fixed: return correct mapping in one hot encoder `category_mapping` property (issue #256)
* refactor: quadratic runtime in ordinal encoder (issue #407)

v2.6.0
======
* added gray encoder
* added thermometer / rank-hot encoder
* introduce compatibility with sklearn 1.2
  * compatibility with `feature_names_out_`
  * remove boston housing dataset
  * drop support for dataframes with non-homogenous data types in column names (i.e. having both string and integer column names)
* improve performance of hashing encoder
* improve catboost documentation
* fix inverse transform in baseN with special character column names (issue 392)
* fix inverse transform of ordinal encoder with custom mapping (issue 202)
* fix re-fittable polynomial wrapper (issue 313)
* fix numerical stability for target encoding (issue 377)
* change default parameters of target encoding (issue 327)
* drop support for sklearn 0.x
 
v2.5.1.post0
============
* fix pypi sdist

v2.5.1
======
* Added base class for contrast coding schemes in order to make them more maintainable
* Added hierarchical column feature in target encoder
* Fixed maximum recursion depth bug in hashing encoder

v2.5.0
======

* Introduce base class for encoders
* Introduce tagging system on encoders and use it to parametrize tests
* Drop support for python 3.5 and python 3.6
* Require pandas >=1.0
* Introduce f-strings
* Make BinaryEncoder a BaseNEncoder for base=2
* FutureWarning for TargetEncoder's default parameters
* Made all encoders re-fittable on different datasets (c.f. issue 122)
* Introduced tox.ini file for easier version testing
 
v2.4.1
======

* Fixed a bug with categorical data type in LeaveOneOut encoder
* Do not install examples as a package on its own
 
v2.4.0
======

* improved documentation
* fix bug in CatBoost encoder
* fix future warnings with pandas
* added tests for python 3.9 and 3.10 in pipeline
* fix treating np.NaN and python None equal
* only build docs on release
* unified conversion of inputs pandas objects that are used internally including some bugfixes.
* added quantile encoder and summary encoder
 
v2.3.0
======

 * many bugfixes
 * added count encoder
 
v2.2.2
======
* Added generalized linear mixed model encoder
* Added cross-validation wrapper
* Added multi-class wrapper
* Support for pandas >= 1.0.1
* Moved CI to github actions

v2.1.0
======

* Added experimental support for multithreading in hashing encoder
* Support for pandas >=0.24
* Removed support for missing values represented by None due to changes in Pandas 0.24. Use numpy.NaN
* Changed the default setting of Helmert encoder for handle_missing and handle_unknown
* Fixed wrong calculation in m-estimate encoder
* Fixed missing value handling in CatBoost encoder

v2.0.0
======

 * Added James-Stein, CatBoost and m-estimate encoders
 * Added get_feature_names method
 * Refactored treatment of missing and new values 
 * Speed up the encoders with vectorization
 * Improved compatibility with Pandas Series and Numpy Arrays

v1.3.0
======

 * Added Weight of Evidence encoder

v1.2.8
======

 * Critical bugfix in hashing encoder

v1.2.7
======

 * Bugfixes related to missing value imputation
 * Category names optionally added to encoded column names for some encoders
 * Documentation updates
 * Stats models pinned to avoid errors
 * Performance enhancements

v1.2.6
======

 * Release for zenodo DOI
 * Inverse transform implemented for some encoders

v1.2.5
======

 * Onehot transform returns same columns always
 * Missing value and unknown handling now configurable in all relevant encoders
 
v1.2.4
======

 * Added more sophisticated missing value or unknown category handling to ordinal
 * Passing through missing value config from onehot into ordinal
 * Onehot will return an extra column when unknown categories are passed in if impute is used.
 * Added BaseNEncoder to allow for more flexible alternatives to ordinal, onehot and binary.
 
v1.2.3
======

 * Full support for numpy arrays as input, not just dataframes.
 
v1.2.2
======

 * All encoders handle missing values and are tested for their handling
 * Created a onehot encoder that follows the same conventions as the rest of the library instead of using sklearns.
 * Did some basic benchmarking for data compression and memory usage, made some performance improvements
 * Changed all docstrings to numpy style and added more documentation
 * Moved all logic methods into staticmethods of the transformer classes themselves.
 * Added more detailed checks for type and shape of input data in fit and transform
 * Support input as list of lists, alongside numpy arrays and pandas dataframes.
 
v1.2.1
======

 * Better handling for missing values in hashing encoder
 
v1.2.0
======

 * Testing enhancements
 * Hash type in hashing encoder now defaults to md5 using hashlib, but can be set to any valid hashlib hash

v1.1.2
======

 * Added optional parameter to return a numpy array rather than a dataframe from all transformers.
 
v1.1.1
======

 * Immediately return if cols is empty.
 

v1.1.0
======

 * Optionally pass drop_invariant to any encoder to consistently drop columns with 0 variance from the output (based on training set data in fit())
 * If None is passed as the cols param, every string column will be encoded (pandas type = object).
 
v1.0.5
======

 * Changed setup.py to not explicitly force reinstalls of other packages
 
v1.0.4
======

 * Bugfixes
 
v1.0.0
======

 * First real usable release, includes sklearn compatible encoders.
 
v0.0.1
======

 * Basic library of encoders, no automated testing.
