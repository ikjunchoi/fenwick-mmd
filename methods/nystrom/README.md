# Nyström MMD

Nyström features use landmarks sampled from the pooled observations. The API
supports uniform sampling and recursive leverage-score sampling (`akrls`, also
called `rlss`). The paper experiments use AKRLS.

AKRLS uses a ridge floor of `1e-12 * max(trace(W SKS W), 1)` and a
positive-definite linear solve, where `W` contains the sampling weights.
Feature construction uses SciPy SVD with absolute singular-value floor `1e-12`
and retains all landmark columns. Kernel matrices use NumPy/SciPy/scikit-learn
and LAPACK. Invalid numerical states raise errors.

For each label row, serial Cython loops accumulate the two group feature means
and return their squared distance, a biased MMD V-statistic. Exact ties at the
critical value use randomized rejection.

`core.pyx` contains kernel, sampling, feature, and permutation calculations.
`mmd.py` provides input validation and the preprocessor/test API.
Build from `new_codes_v2`:

```sh
python methods/nystrom/setup.py build_ext --inplace
```

`setup_cython.py` also builds this backend.

- A supplied label matrix `H` determines the pooled-label permutations. Without
  `H`, `mmdtest` generates labels from its seed and places the observed labeling first.
- Gaussian `lambdas` are standard deviations; per-coordinate values define a product kernel.
- Product-Laplace `sigma` values are inverse bandwidths.
- `singular_value_floor` is an absolute SVD floor.
- The runner derives landmark seeds separately for each trial. `pvalue` is the
  fraction of statistics at least as large as observed; the randomized threshold
  decision is returned separately.
- Feature BLAS threading is controlled separately from trial workers.

Tests cover feature formulas, wide kernels, finite permutation statistics,
threshold ties, and input validation. See `SAMPLING_SOURCE.txt` and
`THIRD_PARTY_NOTICES` for algorithm sources and attribution.
