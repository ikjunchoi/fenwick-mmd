"""Fenwick MMD with shared component sweeps and an exact paired Gaussian tensor."""

from dataclasses import dataclass
import operator

import numpy as np

from . import core
from utils.common import make_label_matrix, permutation_reject


@dataclass(frozen=True)
class FenwickPrepared:
    """Pooled inputs, online tree topology, factors, and label-independent sums."""

    Z: np.ndarray
    weights: np.ndarray
    sigmas: np.ndarray
    kernel: str
    N: int
    d: int
    native: object
    row_sum: np.ndarray
    Kall: float
    M: object = None
    Delta: object = None


def _points(Z):
    if np.iscomplexobj(Z):
        raise ValueError("data coordinates must be real")
    Z = np.array(Z, dtype=np.float64, order="C", copy=True)
    if Z.ndim != 2 or Z.shape[1] < 1 or not np.all(np.isfinite(Z)):
        raise ValueError("Z must be a finite array with shape (N, d), d >= 1")
    return Z


def _positive_vector(value, d, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    value = np.asarray(value, dtype=np.float64).ravel()
    if value.size == 1:
        value = np.full(d, value[0])
    if value.shape != (d,) or not np.all(np.isfinite(value)) or np.any(value <= 0):
        raise ValueError(f"{name} must be positive and finite, scalar or length d")
    return value


def _integer(value, name, minimum):
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


def _gaussian_components(lambdas, d, eps, Delta, M, max_components):
    eps = float(eps)
    if not np.isfinite(eps) or not 0 < eps < 1:
        raise ValueError("gaussian_eps must lie strictly between zero and one")
    if Delta is None:
        # Appendix C: rescale its normalized Gaussian bound to exp(-r^2/2).
        T_squared = max(1.0, 2.0 / np.pi**2 * (np.log(4.0) - np.log(eps)))
        Delta = 1.0 / np.sqrt(T_squared)
    Delta = float(Delta)
    if not np.isfinite(Delta) or Delta <= 0:
        raise ValueError("Delta must be positive and finite")
    if M is None:
        half_width = 3.0 * np.pi / (4.0 * Delta**2)
        if not np.isfinite(half_width):
            raise ValueError("Delta is too small to construct the Gaussian expansion")
        M = int(np.ceil(half_width))
    M = _integer(M, "M", 0)
    count = (2 * M + 1) ** d
    if max_components is not None:
        limit = _integer(max_components, "max_components", 1)
        if count > limit:
            raise ValueError(f"full Gaussian tensor has {count} components, exceeding {limit}")
    if count * d > np.iinfo(np.intp).max // np.dtype(np.complex128).itemsize:
        raise OverflowError("the full Gaussian tensor is too large for array indexing")

    # Equation 13: conjugate component i has lexicographic index count-1-i.
    z = np.pi / (4.0 * Delta) + 1j * np.arange(-M, M + 1) * Delta
    base_weights = Delta / np.sqrt(np.pi) * np.exp(z * z)
    multi = np.indices((2 * M + 1,) * d, dtype=np.intp).reshape(d, -1).T
    weights = np.prod(base_weights[multi], axis=1)
    sigmas = np.sqrt(2.0) * z[multi] / lambdas
    if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(sigmas)):
        raise FloatingPointError("Gaussian expansion parameters overflowed")
    # Apply 2*Re(z) after each component sum, avoiding premature weight overflow.
    retained = (count + 1) // 2
    weights, sigmas = weights[:retained].copy(), sigmas[:retained]
    return (np.ascontiguousarray(weights), np.ascontiguousarray(sigmas), M, Delta)


def prepare_offline_fenwick(
    Z, sigma=1.0, kernel="laplace",
    lambdas=None, gaussian_eps=1e-9, Delta=None, M=None, drop_tol=0.0,
    max_components=None,
):
    """Prepare fixed pooled geometry and kernel factors once for all labels.

    Sweeps use float64 real/imaginary channels sequentially.
    Nonzero drop_tol is unsupported.
    """
    if drop_tol != 0.0:
        raise ValueError("fenwick retains every Gaussian contribution; drop_tol must be zero")
    Z = _points(Z)
    N, d = Z.shape
    kernel = str(kernel).lower()
    if kernel == "laplace":
        weights = np.ones(1, dtype=np.complex128)
        sigmas = _positive_vector(sigma, d, "sigma")[None, :].astype(np.complex128)
        M, Delta = None, None
    elif kernel == "gaussian":
        lambdas = _positive_vector(sigma if lambdas is None else lambdas, d, "lambdas")
        weights, sigmas, M, Delta = _gaussian_components(
            lambdas, d, gaussian_eps, Delta, M, max_components
        )
    else:
        raise ValueError("kernel must be 'laplace' or 'gaussian'")
    native = core.prepare_fenwick_core(
        Z, weights, sigmas, real=(kernel == "laplace"), paired=(kernel == "gaussian"),
    )
    return FenwickPrepared(
        Z=Z, weights=weights, sigmas=sigmas, kernel=kernel, N=N, d=d,
        native=native, row_sum=np.ascontiguousarray(core.real_sums(native.row_sum)),
        Kall=float(core.real_sums(native.Kall)), M=M, Delta=Delta,
    )


def lower_triangle_sum(Z, **kernel_kwargs):
    """Compute the paper's unordered lower-triangular kernel sum."""
    prepared = prepare_offline_fenwick(Z, **kernel_kwargs)
    return prepared.Kall


def offline_fenwick_mmd2_permutations(prepared, H, n, m):
    """Run one online AA sum per label; recover BB and AB from pooled sums."""
    if not isinstance(prepared, FenwickPrepared):
        raise TypeError("prepared must come from fenwick.prepare_offline_fenwick")
    n, m = _integer(n, "n", 2), _integer(m, "m", 2)
    if n + m != prepared.N:
        raise ValueError("n + m must equal the pooled sample size")
    H = np.asarray(H)
    if H.ndim != 2 or H.shape[0] < 1 or H.shape[1] != prepared.N:
        raise ValueError("H must have shape (R, N), R >= 1")
    if not np.all((H == 0) | (H == 1)):
        raise ValueError("H must contain only boolean or zero-one labels")
    return prepared.native.permutations(np.ascontiguousarray(H, dtype=np.uint8), n, m)


class FenwickMMDPreprocessor:
    def __init__(self, Z, **kwargs):
        self.prepared = prepare_offline_fenwick(Z, **kwargs)
        self.N, self.d = self.prepared.N, self.prepared.d

    def mmd_permutations(self, H, n, m):
        return offline_fenwick_mmd2_permutations(self.prepared, H, n, m)


def prepare_fenwick_preprocessor(Z, **kwargs):
    return FenwickMMDPreprocessor(Z, **kwargs)


def fenwickMMDtest(
    X, Y, seed=0, sigma=1.0, alpha=0.05, B=1999,
    H=None, return_values=False, **kwargs,
):
    X, Y = _points(X), _points(Y)
    if X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must have the same number of coordinates")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    n, m = X.shape[0], Y.shape[0]
    if H is None:
        H = make_label_matrix(n, m, _integer(B, "B", 0), rng=seed, dtype=bool)
    prepared = prepare_offline_fenwick(np.vstack((X, Y)), sigma=sigma, **kwargs)
    stats = offline_fenwick_mmd2_permutations(prepared, H, n, m)[0]
    reject, threshold, pvalue = permutation_reject(stats, alpha=alpha)
    if return_values:
        return reject, stats[0], pvalue, threshold, stats
    return reject


__all__ = [
    "FenwickPrepared", "FenwickMMDPreprocessor", "lower_triangle_sum", "prepare_offline_fenwick",
    "offline_fenwick_mmd2_permutations", "prepare_fenwick_preprocessor",
    "fenwickMMDtest",
]
