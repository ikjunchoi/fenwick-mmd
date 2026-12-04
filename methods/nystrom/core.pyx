# cython: language_level=3
"""Nyström features with serial Cython permutation evaluation."""

import numpy as np
import scipy.linalg as spl
cimport cython
from sklearn.metrics.pairwise import rbf_kernel, manhattan_distances


def _gaussian_inputs(X, Y, bandwidth):
    # Scalar bandwidths scale gamma; per-coordinate bandwidths scale the inputs.
    if np.all(bandwidth == bandwidth[0]):
        return X, Y, 1 / (2 * bandwidth[0]**2)
    return X / bandwidth, Y / bandwidth, 0.5


def cross_kernel_matrix(X, Y, bandwidth, kernel_code):
    if kernel_code == 1:
        X, Y, gamma = _gaussian_inputs(X, Y, bandwidth)
        return rbf_kernel(X, Y, gamma=gamma)
    # Product-Laplace kernel with inverse bandwidth sigma.
    if np.all(bandwidth == bandwidth[0]):
        return np.exp(-manhattan_distances(X, Y) * bandwidth[0])
    return np.exp(-manhattan_distances(X * bandwidth, Y * bandwidth))


def _sampling_kernel(X, Y, bandwidth, kernel_code):
    if Y is None:
        return np.ones((X.shape[0], 1))
    if kernel_code == 0:
        return cross_kernel_matrix(X, Y, bandwidth, kernel_code)
    # Sampling uses the squared-distance expansion without clipping.
    X, Y, gamma = _gaussian_inputs(X, Y, bandwidth)
    nsq_rows = np.sum(X**2, axis=1, keepdims=True)
    nsq_cols = np.sum(Y**2, axis=1, keepdims=True)
    Ksub = nsq_rows - np.matmul(X, Y.T * 2)
    Ksub = nsq_cols.T + Ksub
    return np.exp(-gamma * Ksub)


def recursive_akrls_indices(X, n_components, bandwidth, kernel_code,
                            random_state=None):
    """Recursive ridge leverage-score sampling with a positive ridge floor."""
    rng = np.random.RandomState(random_state)
    n_oversample = np.log(n_components)
    k = np.ceil(n_components / (4 * n_oversample)).astype(int)
    n_levels = np.ceil(np.log(X.shape[0] / n_components) / np.log(2)).astype(int)
    perm = rng.permutation(X.shape[0])
    size_list = [X.shape[0]]
    for level in range(1, n_levels + 1):
        size_list += [np.ceil(size_list[level - 1] / 2).astype(int)]
    sample = np.arange(size_list[-1])
    indices = perm[sample]
    weights = np.ones((indices.shape[0],))
    k_diag = _sampling_kernel(X, None, bandwidth, kernel_code)
    lambda_history = []

    for level in reversed(range(n_levels)):
        current_indices = perm[:size_list[level]]
        KS = _sampling_kernel(X[current_indices, :], X[indices, :],
                              bandwidth, kernel_code)
        SKS = KS[sample, :]
        weighted_trace = float(np.sum(np.diag(SKS) * weights**2))
        if k >= SKS.shape[0]:
            lmbda = 10e-6
        else:
            eigvals = spl.eigvalsh(
                SKS * weights[:, None] * weights[None, :],
                subset_by_index=[SKS.shape[0] - k, SKS.shape[0] - 1],
            )
            lmbda = (weighted_trace - np.sum(eigvals)) / k
        # Broad kernels can make the ridge estimate vanish through cancellation.
        lmbda = max(float(lmbda), 1e-12 * max(weighted_trace, 1.0))
        lambda_history.append(float(lmbda))
        R = spl.solve(SKS + np.diag(lmbda * weights**(-2)),
                      KS.T, assume_a="pos").T
        if level != 0:
            leverage_score = np.minimum(
                1.0, n_oversample * (1 / lmbda) * np.maximum(
                    +0.0, k_diag[current_indices, 0] - np.sum(R * KS, axis=1)))
            sample = np.where(rng.uniform(size=size_list[level]) < leverage_score)[0]
            if sample.size == 0:
                leverage_score[:] = n_components / size_list[level]
                sample = rng.choice(size_list[level], size=n_components, replace=False)
            weights = np.sqrt(1. / leverage_score[sample])
        else:
            leverage_score = np.minimum(
                1.0, (1 / lmbda) * np.maximum(
                    +0.0, k_diag[current_indices, 0] - np.sum(R * KS, axis=1)))
            p = leverage_score / leverage_score.sum()
            sample = rng.choice(X.shape[0], size=n_components, replace=False, p=p)
        indices = perm[sample]
    return indices, {"num_levels": int(n_levels),
                     "lambda_history": tuple(lambda_history)}


def nystrom_features(X, indices, bandwidth, kernel_code,
                     singular_value_floor=1e-12):
    Knm = cross_kernel_matrix(X, X[indices], bandwidth, kernel_code)
    Km = Knm[indices, :]
    U, S, Vt = spl.svd(Km)
    S = np.maximum(S, singular_value_floor)
    mapping = np.dot(U / np.sqrt(S), Vt)
    return Knm @ mapping.T


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
def permutation_stats(const double[:, ::1] features, H, Py_ssize_t n, Py_ssize_t m):
    """Accumulate both group means separately for each label row."""
    cdef const unsigned char[:, ::1] labels = np.ascontiguousarray(H, dtype=np.uint8)
    cdef Py_ssize_t R = labels.shape[0], N = features.shape[0], F = features.shape[1]
    cdef Py_ssize_t r, i, j
    cdef double[:, ::1] means = np.empty((2, F), dtype=np.float64)
    cdef double[::1] result = np.empty(R, dtype=np.float64)
    cdef double inv_n, inv_m
    cdef double value, difference
    if R < 1 or F < 1 or labels.shape[1] != N or n < 1 or m < 1 or n + m != N:
        raise ValueError("Inconsistent feature, label, or group dimensions.")
    inv_n = 1.0 / n
    inv_m = 1.0 / m
    with nogil:
        for r in range(R):
            for j in range(F):
                means[0, j] = 0.0
                means[1, j] = 0.0
            for i in range(N):
                if labels[r, i]:
                    for j in range(F):
                        means[0, j] += inv_n * features[i, j]
                else:
                    for j in range(F):
                        means[1, j] += inv_m * features[i, j]
            value = 0.0
            for j in range(F):
                difference = means[0, j] - means[1, j]
                value += difference * difference
            result[r] = value
    return np.asarray(result)


def label_matrix(n, m, B, rng):
    """Match independent_permutation, including the overwritten first draw."""
    original = np.concatenate((np.ones(n), np.zeros(m)))
    labels = np.tile(original, (B + 1, 1))
    for row in range(labels.shape[0]):
        labels[row] = rng.permutation(labels[row])
    labels[0] = original
    return labels


def permutation_decision(stats, alpha=0.05, rng=None):
    """Randomize exact ties at the critical value."""
    ordered = np.sort(stats)
    threshold = ordered[int(np.ceil(len(stats) * (1 - alpha))) - 1]
    observed = stats[0]
    if observed == threshold:
        if rng is None:
            rng = np.random.default_rng()
        greater = np.sum(ordered > observed)
        equal = np.sum(ordered == observed)
        probability = (alpha * len(stats) - greater) / equal
        reject = rng.choice([1, 0], p=[probability, 1 - probability])
    else:
        reject = int(observed > threshold)
    return int(reject), float(threshold)


# recursiveNystrom is adapted from axelv/recursive-nystrom, as in the reference.
# Copyright (c) 2017 Christopher Musco, Cameron Musco
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
