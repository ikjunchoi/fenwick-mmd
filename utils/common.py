"""Shared helpers for the Fenwick-MMD experiments."""

from itertools import product

import numpy as np


def mmd_from_sums(KAA, KBB, Kall, n, m):
    """Unbiased MMD from lower-triangular within sums and total lower sum."""
    KAB = Kall - KAA - KBB
    return (2.0 * KAA / (n * (n - 1))) + (2.0 * KBB / (m * (m - 1))) - (2.0 * KAB / (n * m))


def make_label_matrix(n, m, B, rng=None, include_observed=True, dtype=bool):
    """Permutation label rows. True means assigned to group X/A."""
    rng = np.random.default_rng(rng)
    N = int(n) + int(m)
    rows = []
    if include_observed:
        observed = np.zeros(N, dtype=bool)
        observed[: int(n)] = True
        rows.append(observed)
    for _ in range(int(B)):
        labels = np.zeros(N, dtype=bool)
        labels[rng.choice(N, size=int(n), replace=False)] = True
        rows.append(labels)
    return np.asarray(rows, dtype=dtype)


def permutation_pvalue(stats):
    stats = np.asarray(stats)
    return (1.0 + np.sum(stats[1:] >= stats[0])) / len(stats)


def permutation_reject(stats, alpha=0.05):
    stats = np.asarray(stats)
    q_index = int(np.ceil(len(stats) * (1.0 - float(alpha)))) - 1
    threshold = np.sort(stats)[q_index]
    return bool(stats[0] > threshold), float(threshold), float(permutation_pvalue(stats))


def sign_patterns(k):
    if int(k) == 0:
        return [()]
    return list(product([-1, 1], repeat=int(k)))


__all__ = ['make_label_matrix', 'mmd_from_sums', 'permutation_pvalue', 'permutation_reject', 'sign_patterns']
