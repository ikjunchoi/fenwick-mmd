"""Block MMD evaluated under the runner's pooled-label permutations."""

import operator

import numpy as np

from . import core as _core
from methods._cython_utils import kernel_parameters, permutation_indices
from utils.common import make_label_matrix, permutation_reject


def _integer(name, value, minimum):
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


class BlockMMDPreprocessor:
    """Retain observations and recompute blocks after each label permutation.

    For group size n and block size b, average the ordinary unbiased MMD over
    floor(n/b) complete blocks.  Each block excludes within-group diagonals
    and includes all b*b cross-group pairs. Unused remainders are dropped.
    """

    def __init__(self, Z, kernel="laplace", sigma=None, lambdas=None):
        self.Z = np.ascontiguousarray(Z, dtype=np.float64)
        if self.Z.ndim != 2 or self.Z.shape[1] == 0:
            raise ValueError("Z must be a 2D array with at least one feature.")
        if not np.all(np.isfinite(self.Z)):
            raise ValueError("Z must contain only finite values.")
        self.kernel, self.kernel_code, self.bandwidth = kernel_parameters(
            kernel, self.Z.shape[1], sigma=sigma, lambdas=lambdas
        )
        if not np.all(np.isfinite(self.bandwidth)):
            raise ValueError("Kernel parameters must be positive and finite.")

    def mmd_permutations(
        self, H, n, m, mmd_block_size=10, shuffle=True, shuffle_seed=0, **kwargs
    ):
        """Compute one statistic per supplied H row; row zero is observed.

        H assigns pooled observations to the two groups.  By default, each
        permuted group's ordering is also randomized before constructing
        blocks, producing full pooled permutations for this order-sensitive
        statistic.  Row zero retains the original group order.  Set
        shuffle=False only when explicitly requesting fixed group ordering.
        """
        n = _integer("n", n, 2)
        m = _integer("m", m, 2)
        if n != m:
            raise ValueError("Block MMD implementation assumes n == m.")
        if n + m != len(self.Z):
            raise ValueError("n + m must equal the number of rows in Z.")
        block_size = _integer("mmd_block_size", mmd_block_size, 2)
        if block_size > n:
            raise ValueError("mmd_block_size cannot exceed the group size.")
        shuffle_seed = _integer("shuffle_seed", shuffle_seed, 0)
        labels = np.asarray(H)
        if labels.ndim != 2 or labels.shape[0] == 0:
            raise ValueError("H must be a nonempty 2D label matrix.")
        if labels.shape[1] != len(self.Z):
            raise ValueError("H must have one column per row of Z.")
        if not np.all((labels == 0) | (labels == 1)):
            raise ValueError("H must contain only binary labels.")
        _, A_idx, B_idx = permutation_indices(
            labels, n, m, _core, shuffle=shuffle, shuffle_seed=shuffle_seed
        )
        stats = _core.block_permutation_stats(
            self.Z, A_idx, B_idx, self.bandwidth, self.kernel_code, block_size
        )
        return stats, {
            "preprocessor": self,
            "mmd_block_size": block_size,
            "num_blocks": n // block_size,
            "n_used_per_group": (n // block_size) * block_size,
            "shuffle": bool(shuffle),
            "shuffle_seed": shuffle_seed,
            "backend": "cy",
        }


def _samples(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must be 2D arrays with the same feature dimension.")
    return X, Y


def block_mmd(X, Y, mmd_block_size=10, kernel="laplace", sigma=None, lambdas=None):
    """Compute the observed block statistic in the given sample order."""
    X, Y = _samples(X, Y)
    preprocessor = BlockMMDPreprocessor(
        np.vstack([X, Y]), kernel=kernel, sigma=sigma, lambdas=lambdas
    )
    H = make_label_matrix(len(X), len(Y), 0)
    return float(preprocessor.mmd_permutations(
        H, len(X), len(Y), mmd_block_size=mmd_block_size, shuffle=False
    )[0][0])


def permutation_stats(
    X, Y, H, mmd_block_size=10, kernel="laplace", sigma=None, lambdas=None,
    shuffle=True, shuffle_seed=0,
):
    X, Y = _samples(X, Y)
    preprocessor = BlockMMDPreprocessor(
        np.vstack([X, Y]), kernel=kernel, sigma=sigma, lambdas=lambdas
    )
    return preprocessor.mmd_permutations(
        H, len(X), len(Y), mmd_block_size=mmd_block_size,
        shuffle=shuffle, shuffle_seed=shuffle_seed,
    )[0]


def mmdtest(
    X, Y, H=None, B=199, alpha=0.05, seed=0, mmd_block_size=10,
    kernel="laplace", sigma=None, lambdas=None, shuffle=True, shuffle_seed=0,
    return_values=False,
):
    """Calibrate block MMD using pooled-label permutations, with observed row 0."""
    X, Y = _samples(X, Y)
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be between zero and one.")
    if H is None:
        H = make_label_matrix(len(X), len(Y), _integer("B", B, 0), rng=seed)
    stats = permutation_stats(
        X, Y, H, mmd_block_size=mmd_block_size, kernel=kernel,
        sigma=sigma, lambdas=lambdas, shuffle=shuffle, shuffle_seed=shuffle_seed,
    )
    reject, threshold, pvalue = permutation_reject(stats, alpha=alpha)
    if return_values:
        return int(reject), float(stats[0]), pvalue, threshold, stats
    return int(reject)


__all__ = ["BlockMMDPreprocessor", "block_mmd", "mmdtest", "permutation_stats"]
