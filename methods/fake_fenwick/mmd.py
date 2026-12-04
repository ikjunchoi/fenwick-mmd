"""Dense Full-MMD calculation with exactly the kernel configured by Fenwick."""

from dataclasses import dataclass

import numpy as np

from utils.common import make_label_matrix, permutation_reject
from utils.gaussian_laplace_v2 import (
    coordinate_bandwidths,
    gaussian_laplace_components,
    precompute_laplace_gaussian_params,
)

from . import core


def _normalize_laplace_sigma(sigma, d):
    sigma = np.asarray(sigma, dtype=np.float64)
    if sigma.ndim == 0:
        sigma = np.full(int(d), float(sigma), dtype=np.float64)
    else:
        sigma = sigma.ravel()
    if sigma.shape != (int(d),):
        raise ValueError(
            f"sigma must be scalar or shape ({int(d)},), got {sigma.shape}"
        )
    if np.any(sigma <= 0.0):
        raise ValueError("sigma entries must be positive")
    return np.ascontiguousarray(sigma, dtype=np.float64)


def _tensor_conjugate_representatives(multi, base_count):
    """Use the same retained-component conjugate pairing as Fenwick."""
    multi = np.asarray(multi, dtype=np.int64)
    lookup = {tuple(row): i for i, row in enumerate(multi)}
    used = np.zeros(multi.shape[0], dtype=bool)
    reps = []
    factors = []
    for index, row in enumerate(multi):
        if used[index]:
            continue
        used[index] = True
        partner = lookup.get(
            tuple((int(base_count) - 1) - row)
        )
        reps.append(index)
        if partner is None or partner == index:
            factors.append(1.0)
        else:
            used[partner] = True
            factors.append(2.0)
    return (
        np.asarray(reps, dtype=np.int64),
        np.asarray(factors, dtype=np.float64),
    )


def _reduction_backend_code(value):
    value = str(value).strip().lower()
    if value == "auto":
        # DGEMM is the stable default across the SciPy OpenBLAS builds used
        # by the experiments.  DSYMM remains available for local tuning.
        value = "dgemm"
    if value == "dgemm":
        return value, 0
    if value == "dsymm":
        return value, 1
    raise ValueError(
        "reduction_backend must be 'auto', 'dgemm', or 'dsymm'"
    )


def _labels_u8(H, N, n, m):
    labels = np.asarray(H)
    if labels.ndim != 2 or labels.shape[1] != int(N):
        raise ValueError(f"H must have shape (R, {int(N)})")
    if labels.shape[0] < 1:
        raise ValueError("H must contain at least one label row")
    if int(n) < 2 or int(m) < 2 or int(n) + int(m) != int(N):
        raise ValueError("n and m must be at least two and sum to N")
    if labels.dtype == np.bool_ and labels.flags.c_contiguous:
        labels = labels.view(np.uint8)
    else:
        try:
            valid = np.logical_or(labels == 0, labels == 1)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "H must contain only boolean/zero-one labels"
            ) from exc
        if not bool(np.all(valid)):
            raise ValueError(
                "H must contain only boolean/zero-one labels"
            )
        labels = np.ascontiguousarray(labels, dtype=np.uint8)
    if np.any(labels.sum(axis=1) != int(n)):
        raise ValueError("every row of H must select exactly n points")
    return labels


@dataclass(frozen=True)
class FakeFenwickPrepared:
    """Dense zero-diagonal Gram matrix for the Fenwick-configured kernel."""

    K: np.ndarray
    Kall: float
    N: int
    d: int
    kernel: str
    gaussian_mode: str
    reduction_backend: str
    reduction_backend_code: int

    def memory_bytes(self):
        return {"kernel_matrix_bytes": int(self.K.nbytes)}


def prepare_fake_fenwick(
    Z,
    sigma=1.0,
    kernel="laplace",
    lambdas=None,
    gaussian_eps=1e-9,
    Delta=None,
    M=None,
    drop_tol=0.0,
    max_components=None,
    gaussian_precision="float64",
    reduction_backend="auto",
):
    """Build the dense Gram matrix for the same finite Fenwick kernel."""
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    if Z.ndim != 2:
        raise ValueError("Z must have shape (N, d)")
    N, d = map(int, Z.shape)
    if N < 1 or d < 1:
        raise ValueError("Z must contain points and at least one coordinate")
    if str(gaussian_precision).strip().lower() != "float64":
        raise ValueError(
            "fake_fenwick supports only gaussian_precision='float64'"
        )
    backend_name, backend_code = _reduction_backend_code(
        reduction_backend
    )
    kernel = str(kernel).strip().lower()

    if kernel == "laplace":
        sigma_vector = _normalize_laplace_sigma(sigma, d)
        K, Kall = core.laplace_kernel_matrix_core(Z, sigma_vector)
        gaussian_mode = "none"
    elif kernel == "gaussian":
        lambda_value = sigma if lambdas is None else lambdas
        lambda_vector = np.ascontiguousarray(
            coordinate_bandwidths(
                lambda_value, d, name="lambdas"
            ),
            dtype=np.float64,
        )
        base_weights, base_sigmas = (
            precompute_laplace_gaussian_params(
                eps=gaussian_eps,
                Delta=Delta,
                M=M,
            )
        )
        base_weights = np.ascontiguousarray(
            base_weights, dtype=np.complex128
        )
        base_sigmas = np.ascontiguousarray(
            base_sigmas, dtype=np.complex128
        )
        raw_components = int(len(base_weights)) ** int(d)
        if (
            max_components is not None
            and raw_components > int(max_components)
        ):
            raise ValueError(
                f"The Gaussian tensor has {raw_components:,} "
                f"components, exceeding max_components="
                f"{int(max_components):,}."
            )

        if float(drop_tol) <= 0.0:
            # The complete tensor is algebraically identical to this product
            # of one-dimensional sums.  This avoids ever creating L**d
            # components and is the main fast preview path.
            Z_scaled = np.ascontiguousarray(
                Z / lambda_vector[None, :], dtype=np.float64
            )
            K, Kall = (
                core.gaussian_factorized_kernel_matrix_core(
                    Z_scaled, base_weights, base_sigmas
                )
            )
            gaussian_mode = "complete_tensor_factorized"
        else:
            weights, sigmas, multi, params = (
                gaussian_laplace_components(
                    lambda_vector,
                    d=d,
                    eps=gaussian_eps,
                    Delta=Delta,
                    M=M,
                    drop_tol=drop_tol,
                    max_components=max_components,
                )
            )
            reps, pair_factors = (
                _tensor_conjugate_representatives(
                    multi, params.shape[1]
                )
            )
            K, Kall = (
                core.gaussian_retained_kernel_matrix_core(
                    Z,
                    np.ascontiguousarray(
                        weights[reps], dtype=np.complex128
                    ),
                    np.ascontiguousarray(
                        sigmas[reps], dtype=np.complex128
                    ),
                    np.ascontiguousarray(
                        pair_factors, dtype=np.float64
                    ),
                )
            )
            gaussian_mode = "globally_pruned_retained_tensor"
    else:
        raise ValueError("kernel must be 'laplace' or 'gaussian'")

    K = np.ascontiguousarray(K, dtype=np.float64)
    if not np.isfinite(Kall):
        raise FloatingPointError(
            "fake_fenwick kernel evaluation produced non-finite values"
        )
    return FakeFenwickPrepared(
        K=K,
        Kall=float(Kall),
        N=N,
        d=d,
        kernel=kernel,
        gaussian_mode=gaussian_mode,
        reduction_backend=backend_name,
        reduction_backend_code=int(backend_code),
    )


def offline_fake_fenwick_mmd2_permutations(
    prepared, H, n, m
):
    if not isinstance(prepared, FakeFenwickPrepared):
        raise TypeError(
            "prepared must be a FakeFenwickPrepared instance"
        )
    labels = _labels_u8(H, prepared.N, n, m)
    stats, KAA, KBB, KAB = core.dense_permutation_stats_core(
        prepared.K,
        float(prepared.Kall),
        labels,
        int(n),
        int(m),
        int(prepared.reduction_backend_code),
    )
    return stats, KAA, KBB, KAB, None


# Fenwick-compatible entry points.
prepare_offline_fenwick = prepare_fake_fenwick
offline_fenwick_mmd2_permutations = (
    offline_fake_fenwick_mmd2_permutations
)


class FakeFenwickMMDPreprocessor:
    def __init__(self, Z, **kwargs):
        self.prepared = prepare_fake_fenwick(Z, **kwargs)
        self.K = self.prepared.K
        self.Kall = self.prepared.Kall
        self.N = self.prepared.N
        self.d = self.prepared.d
        self.kernel = self.prepared.kernel

    def mmd_permutations(self, H, n, m):
        stats, KAA, KBB, KAB, _ = (
            offline_fake_fenwick_mmd2_permutations(
                self.prepared,
                H,
                n,
                m,
            )
        )
        return stats, {
            "Kall": float(self.Kall),
            "KAA": KAA,
            "KBB": KBB,
            "KAB": KAB,
            "preprocessor": self,
            "backend": "dense_fake_fenwick",
            "reduction_backend": (
                self.prepared.reduction_backend
            ),
        }

    def memory_bytes(self):
        return self.prepared.memory_bytes()


def fakeFenwickMMDtest(
    X,
    Y,
    seed=0,
    sigma=1.0,
    alpha=0.05,
    B=1999,
    H=None,
    return_values=False,
    **kwargs,
):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, m = X.shape[0], Y.shape[0]
    if H is None:
        H = make_label_matrix(
            n, m, B, rng=seed, dtype=bool
        )
    prepared = prepare_fake_fenwick(
        np.vstack((X, Y)), sigma=sigma, **kwargs
    )
    stats = offline_fake_fenwick_mmd2_permutations(
        prepared, H, n, m
    )[0]
    reject, threshold, pvalue = permutation_reject(
        stats, alpha=alpha
    )
    if return_values:
        return (
            int(reject),
            float(stats[0]),
            pvalue,
            threshold,
            stats,
        )
    return int(reject)


fenwickMMDtest = fakeFenwickMMDtest


__all__ = [
    "FakeFenwickPrepared",
    "FakeFenwickMMDPreprocessor",
    "fakeFenwickMMDtest",
    "fenwickMMDtest",
    "offline_fake_fenwick_mmd2_permutations",
    "offline_fenwick_mmd2_permutations",
    "prepare_fake_fenwick",
    "prepare_offline_fenwick",
]
