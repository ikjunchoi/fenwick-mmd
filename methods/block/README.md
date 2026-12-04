# Block MMD with pooled-label permutations

Each supplied `H` row reassigns pooled observations to two groups;
the blocks and their kernel statistics are then recomputed for that row.
The runner can use the same label matrix as the other MMD methods.

For equal group sizes `n` and block size `b`, the statistic averages
`floor(n / b)` complete-block estimates:

```text
sum_{i != j} k(X_i, X_j) / [b(b-1)]
+ sum_{i != j} k(Y_i, Y_j) / [b(b-1)]
- 2 sum_{i,j} k(X_i, Y_j) / b²
```

All cross-group pairs enter each block, including matching indices. Remaining
observations that cannot fill a block are dropped after each permutation.
With `b=n`, the statistic equals full unbiased MMD; with `b=2`, it equals this
repository's linear estimator.

The public permutation methods default to `shuffle=True`: group membership is
determined by `H`, and independently shuffled group order determines blocks.
Observed row zero keeps its original group order. Randomness uses
`SeedSequence([shuffle_seed, row_index])`, as in the other local backends.
`shuffle=False` explicitly requests deterministic ascending group order; that
does not sample full pooled permutations for an order-sensitive statistic.

Gaussian uses `exp(-0.5 * sum(((x-y)/lambdas)²))`. Product Laplace uses
`exp(-sum(sigma * abs(x-y)))`. Parameters can be scalar or per-coordinate.
Native evaluation takes O(R n b d) work and does not store a pooled Gram matrix.

From `new_codes_v2`, in the Python environment used by the experiments:

```bash
python -m pip install numpy Cython setuptools
python methods/block/setup.py build_ext --inplace
python -m unittest discover -s tests -p 'test_block.py' -v
```

`setup_cython.py` also builds this backend. The standalone command builds
only the block module. Evaluation uses serial Cython loops across permutation rows.

Select the method through the experiment runner:

```python
from utils.experiment_runner import default_method_specs

specs = default_method_specs(
    include=["block"],
    mmd_block_size=lambda n: max(2, int(n ** 0.5)),
)
```

This backend computes pooled-label permutation statistics directly. The
Goodpoints Rademacher/wild-bootstrap block test has a different paired
statistic and is not the implementation used here.
