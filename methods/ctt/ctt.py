"""Compress Then Test, adapted from the supplied Goodpoints implementation.

The algorithm compresses each sample with symmetrized target kernel thinning,
then calibrates its kernel statistic by permuting the compression bins.
See SOURCE.txt and LICENSE for provenance and local adaptations.
"""

import operator
import time

import numpy as np

from . import compress, gaussianc, laplacec
from .cttc import signed_matrix_sum


def _integer(name, value, minimum):
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def ctt(
    X1, X2, g, B=39, s=16, lam=1.0, kernel="gauss",
    null_seed=None, statistic_seed=None, alpha=0.05, delta=0.5,
):
    """Run CTT with the target kernel also used for compression.

    ``kernel='gauss'`` (or ``'gaussian'``) uses
    ``exp(-||x-y||**2 / lam**2)`` with a scalar bandwidth.  ``'laplace'`` uses
    ``exp(-sum(sigma * abs(x-y)))`` with scalar or per-axis ``sigma=lam``.

    As in Goodpoints, equally sized input bins are formed by truncating any
    remainder.  Compress standard-thins each bin to a power of four before
    recursive kernel thinning.  Statistics retain Goodpoints' normalization
    by the original input bin size, including its common compression scale.
    Unequal bin counts use weights +1/num_bins1 and -1/num_bins2.

    The result exposes the observed statistic separately as
    ``statistic_values``; ``estimator_values`` contains the partitioned B+1
    statistics.  ``rejects`` is a rejection probability, including randomized
    tie handling, following Goodpoints.
    """
    started = time.perf_counter()
    X1 = np.ascontiguousarray(X1, dtype=np.float64)
    X2 = np.ascontiguousarray(X2, dtype=np.float64)
    if X1.ndim != 2 or X2.ndim != 2:
        raise ValueError("X1 and X2 must be two-dimensional arrays.")
    if X1.shape[1] == 0 or X1.shape[1] != X2.shape[1]:
        raise ValueError("X1 and X2 must have the same positive feature dimension.")
    if len(X1) == 0 or len(X2) == 0:
        raise ValueError("Both samples must be nonempty.")
    if not np.all(np.isfinite(X1)) or not np.all(np.isfinite(X2)):
        raise ValueError("Samples must contain only finite values.")
    g = _integer("g", g, 0)
    B = _integer("B", B, 0)
    s = _integer("s", s, 1)
    alpha = float(alpha)
    delta = float(delta)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one.")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be between zero and one.")

    kernel = str(kernel).lower()
    parameters = np.asarray(lam, dtype=np.float64).ravel()
    if parameters.size == 0 or not np.all(np.isfinite(parameters)) or np.any(parameters <= 0):
        raise ValueError("Kernel bandwidth parameters must be positive and finite.")
    if kernel in {"gauss", "gaussian"}:
        if parameters.size != 1:
            raise ValueError("Gaussian CTT requires a scalar bandwidth.")
        with np.errstate(over="ignore", under="ignore"):
            lam_squared = parameters[0] ** 2
        if not np.isfinite(lam_squared) or lam_squared <= 0.0:
            raise ValueError("Squared Gaussian bandwidth must be positive and finite.")
        k_params = np.asarray([lam_squared], dtype=np.float64)
        kernel_type = b"gaussian"
        bin_kernel = gaussianc.sum_gaussian_kernel_by_bin
        bin_parameters = float(lam_squared)
    elif kernel == "laplace":
        if parameters.size not in {1, X1.shape[1]}:
            raise ValueError("Laplace sigma must be scalar or have one entry per dimension.")
        k_params = np.ascontiguousarray(parameters, dtype=np.float64)
        kernel_type = b"laplace"
        bin_kernel = laplacec.sum_laplace_kernel_by_bin
        bin_parameters = k_params
    else:
        raise ValueError("kernel must be 'gauss', 'gaussian', or 'laplace'.")

    # Equal input bin sizes are required by the native bin-sum kernels.
    n1, n2 = len(X1), len(X2)
    target_bins = min(2 * s, n1 + n2)
    bin_size = min((n1 + n2) // target_bins, n1, n2)
    num_bins1, num_bins2 = n1 // bin_size, n2 // bin_size
    num_bins_total = num_bins1 + num_bins2
    X1 = X1[:num_bins1 * bin_size]
    X2 = X2[:num_bins2 * bin_size]

    stat_rng = np.random.default_rng(statistic_seed)
    seed_sequences = stat_rng.bit_generator._seed_seq.spawn(2)
    seeds = [int(seq.generate_state(1)[0]) for seq in seed_sequences]
    indices1 = compress.compress_kt(
        X1, kernel_type, k_params=k_params, g=g, num_bins=num_bins1,
        delta=delta, seed=seeds[0],
    )
    indices2 = compress.compress_kt(
        X2, kernel_type, k_params=k_params, g=g, num_bins=num_bins2,
        delta=delta, seed=seeds[1],
    )

    # Only the compressed samples enter the kernel sums; the small matrix is
    # indexed by compression bins, rather than all original observations.
    avg_matrix = np.empty((num_bins_total, num_bins_total), dtype=np.float64)
    bin_kernel(X1[indices1], X2[indices2], bin_parameters, avg_matrix)
    avg_matrix /= bin_size ** 2

    test_rng = np.random.default_rng(null_seed)
    estimator_values = np.empty(B + 1, dtype=np.float64)
    for b in range(B + 1):
        order = np.arange(num_bins_total) if b == B else test_rng.permutation(num_bins_total)
        if num_bins1 == num_bins2:
            signs = np.asarray((order < num_bins1) * 2 - 1, dtype=np.int_)
            estimator_values[b] = signed_matrix_sum(avg_matrix, signs) / (num_bins1 * num_bins2)
        else:
            weights = np.where(order < num_bins1, 1.0 / num_bins1, -1.0 / num_bins2)
            estimator_values[b] = weights @ avg_matrix @ weights
    return CttResult("ctt", estimator_values, time.perf_counter() - started, alpha)


class CttResult:
    """Goodpoints-compatible CTT statistics and randomized rejection result."""

    def __init__(self, name, estimator_values, total_time, alpha=0.05):
        self.name = name
        self.alpha = alpha
        self.statistic_values = estimator_values[-1]
        count = estimator_values.shape[0]
        threshold_index = int(np.ceil((1.0 - alpha) * count)) - 1
        self.estimator_values = np.partition(estimator_values, threshold_index)
        self.threshold_values = self.estimator_values[threshold_index]
        if self.statistic_values > self.threshold_values:
            self.rejects = 1.0
        elif self.statistic_values == self.threshold_values:
            num_greater = np.count_nonzero(self.estimator_values > self.threshold_values)
            num_equal = np.count_nonzero(self.estimator_values == self.threshold_values)
            self.rejects = (count * alpha - num_greater) / num_equal
        else:
            self.rejects = 0.0
        self.total_times = total_time


__all__ = ["ctt", "CttResult"]
