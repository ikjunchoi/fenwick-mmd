# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True

"""Block MMD evaluated afresh for pooled-label permutation groups.

Each complete block uses the ordinary unbiased two-sample statistic, including
every cross-sample pair.  No full pooled Gram matrix or sign-flip bootstrap is
used. The incomplete remainder is dropped.
"""

import numpy as np
cimport numpy as cnp

from libc.math cimport exp, fabs


cnp.import_array()


def grouped_permutation_indices(
    const unsigned char[:, ::1] H,
    Py_ssize_t n,
    Py_ssize_t m,
    bint shuffle=False,
    long long shuffle_seed=0,
):
    """Convert pooled labels into group indices, preserving observed row zero."""
    cdef Py_ssize_t R = H.shape[0]
    cdef Py_ssize_t N = H.shape[1]
    cdef Py_ssize_t r, column, a_position, b_position
    cdef cnp.ndarray[cnp.int64_t, ndim=2] A_array
    cdef cnp.ndarray[cnp.int64_t, ndim=2] B_array
    cdef cnp.int64_t[:, ::1] A
    cdef cnp.int64_t[:, ::1] B
    cdef object rng

    if R == 0:
        raise ValueError("H must contain at least one label row.")
    if n < 0 or m < 0 or n + m != N:
        raise ValueError("H width must equal n + m.")

    A_array = np.empty((R, n), dtype=np.int64)
    B_array = np.empty((R, m), dtype=np.int64)
    A = A_array
    B = B_array
    for r in range(R):
        a_position = 0
        b_position = 0
        for column in range(N):
            if H[r, column] != 0:
                if a_position >= n:
                    raise ValueError("Every row of H must assign exactly n samples to group A.")
                A[r, a_position] = column
                a_position += 1
            else:
                if b_position >= m:
                    raise ValueError("Every row of H must assign exactly m samples to group B.")
                B[r, b_position] = column
                b_position += 1
        if a_position != n or b_position != m:
            raise ValueError("Every row of H must assign exactly n samples to group A.")

    if shuffle:
        for r in range(1, R):
            rng = np.random.default_rng(
                np.random.SeedSequence([int(shuffle_seed), int(r)])
            )
            rng.shuffle(A_array[r])
            rng.shuffle(B_array[r])
    return A_array, B_array


cdef inline double _kernel_value(
    const double[:, ::1] Z,
    Py_ssize_t left,
    Py_ssize_t right,
    const double[::1] bandwidth,
    int kernel_code,
) noexcept nogil:
    cdef Py_ssize_t q
    cdef double delta
    cdef double distance = 0.0
    if kernel_code == 0:
        for q in range(Z.shape[1]):
            distance += bandwidth[q] * fabs(Z[left, q] - Z[right, q])
        return exp(-distance)
    for q in range(Z.shape[1]):
        delta = (Z[left, q] - Z[right, q]) / bandwidth[q]
        distance += delta * delta
    return exp(-0.5 * distance)


cdef inline double _block_one(
    const double[:, ::1] Z,
    const cnp.int64_t[:, ::1] A_idx,
    const cnp.int64_t[:, ::1] B_idx,
    Py_ssize_t r,
    Py_ssize_t block_size,
    Py_ssize_t num_blocks,
    const double[::1] bandwidth,
    int kernel_code,
) noexcept nogil:
    cdef Py_ssize_t block, start, stop, i, j
    cdef Py_ssize_t ai, aj, bi, bj
    cdef double within, cross
    cdef double within_scale = 2.0 / (block_size * (block_size - 1.0))
    cdef double cross_scale = 2.0 / (block_size * <double>block_size)
    cdef double total = 0.0

    for block in range(num_blocks):
        start = block * block_size
        stop = start + block_size
        within = 0.0
        cross = 0.0
        for i in range(start, stop):
            ai = A_idx[r, i]
            bi = B_idx[r, i]
            for j in range(start, i):
                aj = A_idx[r, j]
                bj = B_idx[r, j]
                within += _kernel_value(Z, ai, aj, bandwidth, kernel_code)
                within += _kernel_value(Z, bi, bj, bandwidth, kernel_code)
            for j in range(start, stop):
                bj = B_idx[r, j]
                cross += _kernel_value(Z, ai, bj, bandwidth, kernel_code)
        total += within_scale * within - cross_scale * cross
    return total / num_blocks


def block_permutation_stats(
    const double[:, ::1] Z,
    const cnp.int64_t[:, ::1] A_idx,
    const cnp.int64_t[:, ::1] B_idx,
    const double[::1] bandwidth,
    int kernel_code,
    Py_ssize_t mmd_block_size,
):
    """Average complete-block MMD for each supplied label-permutation row."""
    cdef Py_ssize_t R = A_idx.shape[0]
    cdef Py_ssize_t n = A_idx.shape[1]
    cdef Py_ssize_t N = Z.shape[0]
    cdef Py_ssize_t r
    cdef Py_ssize_t num_blocks
    cdef cnp.ndarray[cnp.float64_t, ndim=1] stats_array
    cdef double[::1] stats

    if R == 0:
        raise ValueError("Need at least one permutation row.")
    if B_idx.shape[0] != R or B_idx.shape[1] != n:
        raise ValueError("A_idx and B_idx must have matching shapes.")
    if n < 2 or N != 2 * n:
        raise ValueError("Block MMD requires equal group sizes of at least two.")
    if mmd_block_size < 2 or mmd_block_size > n:
        raise ValueError("mmd_block_size must be between 2 and the group size.")
    if Z.shape[1] == 0 or bandwidth.shape[0] != Z.shape[1]:
        raise ValueError("bandwidth must have one entry per feature dimension.")
    if kernel_code != 0 and kernel_code != 1:
        raise ValueError("kernel_code must be 0 (Laplace) or 1 (Gaussian).")
    if not np.all(np.isfinite(np.asarray(Z))):
        raise ValueError("Z must contain only finite values.")
    if not np.all(np.isfinite(np.asarray(bandwidth))) or np.any(np.asarray(bandwidth) <= 0.0):
        raise ValueError("Kernel parameters must be positive and finite.")
    if (
        np.any(np.asarray(A_idx) < 0) or np.any(np.asarray(A_idx) >= N)
        or np.any(np.asarray(B_idx) < 0) or np.any(np.asarray(B_idx) >= N)
    ):
        raise ValueError("Group indices must refer to rows of Z.")

    num_blocks = n // mmd_block_size
    stats_array = np.empty(R, dtype=np.float64)
    stats = stats_array
    with nogil:
        for r in range(R):
            stats[r] = _block_one(
                Z, A_idx, B_idx, r, mmd_block_size, num_blocks, bandwidth, kernel_code
            )
    return stats_array
