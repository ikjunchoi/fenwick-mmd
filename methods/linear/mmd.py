"""Serial Cython linear-time MMD permutation test."""

import numpy as np

from methods.linear import core as _core
from methods._cython_utils import kernel_parameters, permutation_indices
from utils.common import make_label_matrix, permutation_reject


class LinearMMDPreprocessor:
    def __init__(self, Z, kernel="laplace", sigma=None, lambdas=None):
        self.Z = np.ascontiguousarray(Z, dtype=np.float64)
        if self.Z.ndim != 2:
            raise ValueError("Z must be a 2D array.")
        self.kernel, self.kernel_code, self.bandwidth = kernel_parameters(
            kernel, self.Z.shape[1], sigma=sigma, lambdas=lambdas
        )

    def mmd_permutations(self, H, n, m, shuffle=False, shuffle_seed=0, **kwargs):
        if int(n) != int(m):
            raise ValueError("Linear MMD implementation assumes n == m.")
        if int(n) < 2:
            raise ValueError("Need at least two samples per group.")
        _, A_idx, B_idx = permutation_indices(
            H, n, m, _core, shuffle=shuffle, shuffle_seed=shuffle_seed
        )
        stats = _core.linear_permutation_stats(
            self.Z, A_idx, B_idx, self.bandwidth, self.kernel_code
        )
        return stats, {
            "preprocessor": self,
            "shuffle": bool(shuffle),
            "shuffle_seed": int(shuffle_seed),
            "backend": "cy",
        }


def linear_mmd(X, Y, kernel="laplace", sigma=None, lambdas=None):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = min(len(X), len(Y))
    n -= n % 2
    if n < 2:
        raise ValueError("Need at least two samples per group.")
    X = X[:n]
    Y = Y[:n]
    H = np.zeros((1, 2 * n), dtype=bool)
    H[0, :n] = True
    pre = LinearMMDPreprocessor(
        np.vstack([X, Y]), kernel=kernel, sigma=sigma, lambdas=lambdas
    )
    return float(pre.mmd_permutations(H, n, n)[0][0])


def permutation_stats(
    X, Y, H, kernel="laplace", sigma=None, lambdas=None, shuffle=False, shuffle_seed=0
):
    pre = LinearMMDPreprocessor(
        np.vstack([X, Y]), kernel=kernel, sigma=sigma, lambdas=lambdas
    )
    return pre.mmd_permutations(
        H, len(X), len(Y), shuffle=shuffle, shuffle_seed=shuffle_seed
    )[0]


def mmdtest(
    X,
    Y,
    H=None,
    B=199,
    alpha=0.05,
    seed=0,
    kernel="laplace",
    sigma=None,
    lambdas=None,
    shuffle=True,
    shuffle_seed=0,
    return_values=False,
):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    H = (
        make_label_matrix(len(X), len(Y), B, rng=seed)
        if H is None
        else np.asarray(H, dtype=bool)
    )
    stats = permutation_stats(
        X,
        Y,
        H,
        kernel=kernel,
        sigma=sigma,
        lambdas=lambdas,
        shuffle=shuffle,
        shuffle_seed=shuffle_seed,
    )
    reject, threshold, pvalue = permutation_reject(stats, alpha=alpha)
    if return_values:
        return int(reject), float(stats[0]), pvalue, threshold, stats
    return int(reject)


__all__ = ["LinearMMDPreprocessor", "linear_mmd", "mmdtest", "permutation_stats"]
