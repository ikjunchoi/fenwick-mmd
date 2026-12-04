# Compress Then Test

CTT implementation based on Goodpoints.
It runs recursive Compress with symmetrized target kernel thinning, forms
kernel sums between compressed bins, and calibrates the statistic by bin
permutations. Gaussian and product-Laplace kernels are supported throughout
compression and testing.

From `new_codes_v2`, using the Python environment that runs the notebooks:

```bash
python -m pip install numpy Cython setuptools
python methods/ctt/setup.py build_ext --inplace
python -m unittest discover -s tests -p 'test_ctt.py' -v
```

This build is independent of other method folders.
Native extensions must be rebuilt when changing Python version or platform.

The experiment runner exposes the paper's `ctt_cython_g3` configuration:

```python
from utils.experiment_runner import default_method_specs

specs = default_method_specs(include=["ctt_cython_g3"])
```

Direct use:

```python
from methods.ctt.ctt import ctt

result = ctt(X, Y, g=3, B=100, kernel="gauss", lam=1.0,
             null_seed=0, statistic_seed=1)
```

Gaussian uses `exp(-||x-y||² / lam²)`. The runner converts its Gaussian
bandwidth to this convention. Laplace uses
`exp(-sum(sigma * abs(x-y)))`, where `lam=sigma` can be scalar or per-axis.

The procedure uses bin-size truncation, power-of-four standard thinning,
normalized bin weights, and randomized rejection on ties.
The observed statistic is `result.statistic_values`; the statistics array is
partitioned to obtain the critical value. CTT generates bin permutations
from its own seed rather than reusing the runner's observation-level labels.

See `SOURCE.txt` and `LICENSE` for source attribution and implementation details.

`ctt.py` calls `compress.compress_kt`. Native recursion uses `compressc` and
`ktc`; `gaussianc` and `laplacec` provide compression kernels and bin sums,
and `cttc` evaluates the signed permutation statistic.
