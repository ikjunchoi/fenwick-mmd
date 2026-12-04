# fake_fenwick

`fake_fenwick` evaluates the finite kernel expansion used by Fenwick through
a dense Gram matrix. Appendix G.2 uses it to study approximation accuracy
across dimensions and expansion budgets.

- Laplace:
  `exp(-sum_q sigma[q] * abs(x[q] - y[q]))`
- Gaussian: the same finite coordinatewise Gaussian--Laplace expansion using
  the same `gaussian_eps`, `M`, `Delta`, `drop_tol`, and `max_components`
  semantics as Fenwick.

For `drop_tol <= 0`, the complete Gaussian tensor is reassociated exactly as a
product of one-dimensional sums, so no `L**d` tensor is materialized.  For
`drop_tol > 0`, the globally retained tensor components are evaluated
directly to preserve Fenwick's pruned kernel.

The dense matrix is symmetric and zero-diagonal.  Permutation statistics use
one BLAS multiplication.

This method is quadratic in time and memory.  With `N=n+m`, the kernel matrix
alone uses `8*N*N` bytes (about 648 MB when `n=m=4500`). Its runtime does not
represent the Fenwick algorithm's complexity.

The implementation stays in `float64` throughout.  Its MMD values agree with
Fenwick up to floating-point summation order; bitwise equality is not expected
because a dense BLAS reduction and a Fenwick traversal associate additions
differently.

Build from `new_codes_v2`:

```bash
python methods/fake_fenwick/setup.py build_ext --inplace
```

Appendix G.2 uses this backend to evaluate the finite Gaussian expansion
against Full MMD. To select it through the experiment runner:

```python
INCLUDE_METHODS = ["full", "fake_fenwick"]
```

Or call the Fenwick-compatible API directly:

```python
from methods.fake_fenwick.mmd import (
    prepare_offline_fenwick,
    offline_fenwick_mmd2_permutations,
)

prepared = prepare_offline_fenwick(
    Z,
    kernel="gaussian",
    lambdas=lambdas,
    M=1,
    Delta=None,
)
stats, KAA, KBB, KAB, _ = offline_fenwick_mmd2_permutations(
    prepared, H, n, m
)
```

