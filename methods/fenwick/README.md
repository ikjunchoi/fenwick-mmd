# Fenwick

The backend uses compressed Fenwick topology, orthant inequalities, SINGLETON
nodes, and query-before-update ordering. Pooled row sums traverse forward paths
in reverse with swapped factors and a cleared workspace.

- Gaussian computes the complete finite `(2*M+1)**d` expansion through
  exact conjugate pairs: `z + conjugate(z) = 2*Re(z)`. The zero-frequency
  component is counted once. No kernel contribution is dropped.
- Each node visit processes all retained components in contiguous channels.
  Complex arithmetic uses separate float64 real and imaginary arrays; all
  imaginary intermediate contributions remain in the calculation.
- Coordinate exponentials are reused across components and orthant patterns.
  Unsafe product magnitudes or phases use the full-exponent formula.
- Laplace keeps one float64 channel and its compact scalar sweep.
- Label permutations run serially. Node and component updates check for
  nonfinite values. There is no dense kernel fallback.

`topology.pyx` owns immutable geometry and numeric sweeps. `core.pyx` owns factors,
pooled sums and permutation statistics. `mmd.py` owns parameter validation and
kernel construction. Native factors have shape `[pattern, point, component]`:
`update_factors`/`query_factors` contain real parts and `update_imag`/`query_imag`
contain imaginary parts. Laplace's imaginary arrays have an empty last axis.
Arbitrary complex native kernels retain every supplied component and their
complex sums; only explicitly paired Gaussian kernels project conjugate sums.

Build from `new_codes_v2` with the notebook kernel's Python, then restart it:

```bash
python methods/fenwick/setup.py build_ext --inplace
python -m unittest discover -s tests -p 'test_fenwick.py' -v
```

