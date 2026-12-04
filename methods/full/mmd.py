"""Full MMD: cache the kernel, then directly sum AA, BB and AB per label row."""

import numpy as np

from methods.full import core as _core
from methods._cython_utils import kernel_parameters
from utils.common import make_label_matrix, permutation_reject


def _auto_kernel_block_size(num_points, dim, kernel):
    itemsize = np.dtype(np.float64).itemsize
    if kernel == "gaussian":
        target_bytes = 512 * 1024 * 1024
        denom = max(int(num_points) * itemsize, 1)
    else:
        target_bytes = 128 * 1024 * 1024
        denom = max(int(num_points) * int(dim) * itemsize, 1)
    return max(1, min(int(num_points), int(target_bytes // denom)))


class FullMMDPreprocessor:
    def __init__(
        self, Z, kernel="laplace", sigma=None, lambdas=None, kernel_block_size=None
    ):
        self.Z = np.ascontiguousarray(Z, dtype=np.float64)
        if self.Z.ndim != 2:
            raise ValueError("Z must be a 2D array.")
        if kernel_block_size is not None and int(kernel_block_size) < 1:
            raise ValueError("kernel_block_size must be at least 1.")
        self.kernel, self.kernel_code, self.bandwidth = kernel_parameters(
            kernel, self.Z.shape[1], sigma=sigma, lambdas=lambdas
        )
        if kernel_block_size is None:
            kernel_block_size = _auto_kernel_block_size(
                self.Z.shape[0], self.Z.shape[1], self.kernel
            )
        self.kernel_block_size = min(self.Z.shape[0], int(kernel_block_size))
        self.K = _core.kernel_matrix(
            self.Z, self.bandwidth, self.kernel_code, self.kernel_block_size
        )
        self.K = np.ascontiguousarray(self.K, dtype=np.float64)

    def within_sums(self, H):
        H = self._validate_labels(H)
        n = int(H[0].sum())
        m = int(H.shape[1] - n)
        _, KAA, KBB, _ = _core.full_permutation_stats(self.K, H, n, m)
        return KAA, KBB

    def _validate_labels(self, H, n=None, m=None):
        H = np.ascontiguousarray(H, dtype=np.uint8)
        if H.ndim != 2 or H.shape[1] != self.Z.shape[0]:
            raise ValueError(
                "H must be a 2D label matrix with one column per row of Z."
            )
        if H.shape[0] == 0:
            raise ValueError("H must contain at least one label row.")
        if n is None:
            n = int(H[0].sum())
        if m is None:
            m = self.Z.shape[0] - int(n)
        if int(n) + int(m) != self.Z.shape[0]:
            raise ValueError("n + m must equal the number of rows in Z.")
        if np.any(H.sum(axis=1) != int(n)):
            raise ValueError("Every row of H must assign exactly n samples to group A.")
        if int(n) < 2 or int(m) < 2:
            raise ValueError("Full MMD needs at least two samples per group.")
        return H

    def mmd_permutations(self, H, n, m):
        H = self._validate_labels(H, n=n, m=m)
        stats, KAA, KBB, KAB = _core.full_permutation_stats(
            self.K, H, int(n), int(m)
        )
        return stats, {
            "KAA": KAA,
            "KBB": KBB,
            "KAB": KAB,
            "preprocessor": self,
            "backend": "cy",
        }

    def memory_bytes(self):
        return {
            "kernel_matrix_bytes": int(self.K.nbytes),
        }


def permutation_stats(
    X,
    Y,
    H,
    kernel="laplace",
    sigma=None,
    lambdas=None,
    kernel_block_size=None,
):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    pre = FullMMDPreprocessor(
        np.vstack([X, Y]),
        kernel=kernel,
        sigma=sigma,
        lambdas=lambdas,
        kernel_block_size=kernel_block_size,
    )
    return pre.mmd_permutations(H, len(X), len(Y))[0]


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
    kernel_block_size=None,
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
        kernel_block_size=kernel_block_size,
    )
    reject, threshold, pvalue = permutation_reject(stats, alpha=alpha)
    if return_values:
        return int(reject), float(stats[0]), pvalue, threshold, stats
    return int(reject)


__all__ = ["FullMMDPreprocessor", "mmdtest", "permutation_stats"]
