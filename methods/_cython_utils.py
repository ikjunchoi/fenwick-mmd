"""Validation helpers for the Cython MMD backends."""

import numpy as np

from utils.kernels import bandwidth_vector


def kernel_parameters(kernel, d, sigma=None, lambdas=None):
    kernel = str(kernel).lower()
    if kernel == "laplace":
        value = np.ones(int(d), dtype=np.float64) if sigma is None else sigma
        bandwidth = bandwidth_vector(value, d, name="sigma")
        kernel_code = 0
    elif kernel == "gaussian":
        value = np.ones(int(d), dtype=np.float64) if lambdas is None else lambdas
        bandwidth = bandwidth_vector(value, d, name="lambdas")
        kernel_code = 1
    else:
        raise ValueError("kernel must be 'laplace' or 'gaussian'.")
    return kernel, kernel_code, np.ascontiguousarray(bandwidth, dtype=np.float64)


def permutation_indices(H, n, m, core, shuffle=False, shuffle_seed=0):
    H = np.ascontiguousarray(H, dtype=bool)
    if H.ndim != 2:
        raise ValueError("H must be a 2D label matrix.")
    if H.shape[0] == 0:
        raise ValueError("H must contain at least one label row.")
    if H.shape[1] != int(n) + int(m):
        raise ValueError("H width must equal n + m.")
    if np.any(H.sum(axis=1) != int(n)):
        raise ValueError("Every row of H must assign exactly n samples to group A.")
    A_idx, B_idx = core.grouped_permutation_indices(
        H,
        int(n),
        int(m),
        shuffle=bool(shuffle),
        shuffle_seed=int(shuffle_seed),
    )
    return (
        H,
        np.ascontiguousarray(A_idx, dtype=np.int64),
        np.ascontiguousarray(B_idx, dtype=np.int64),
    )


__all__ = ["kernel_parameters", "permutation_indices"]
