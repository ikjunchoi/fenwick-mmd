# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True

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


cdef inline double _linear_one(
    const double[:, ::1] Z,
    const cnp.int64_t[:, ::1] A_idx,
    const cnp.int64_t[:, ::1] B_idx,
    Py_ssize_t r,
    Py_ssize_t n_used,
    const double[::1] bandwidth,
    int kernel_code,
) noexcept nogil:
    cdef Py_ssize_t p
    cdef Py_ssize_t a0, a1, b0, b1
    cdef double within, cross
    cdef double value = 0.0
    for p in range(0, n_used, 2):
        a0 = A_idx[r, p]
        a1 = A_idx[r, p + 1]
        b0 = B_idx[r, p]
        b1 = B_idx[r, p + 1]
        within = (
            _kernel_value(Z, a0, a1, bandwidth, kernel_code)
            + _kernel_value(Z, b0, b1, bandwidth, kernel_code)
        )
        cross = (
            _kernel_value(Z, a0, b0, bandwidth, kernel_code)
            + _kernel_value(Z, a0, b1, bandwidth, kernel_code)
            + _kernel_value(Z, a1, b0, bandwidth, kernel_code)
            + _kernel_value(Z, a1, b1, bandwidth, kernel_code)
        )
        value += within - 0.5 * cross
    return value / (n_used // 2)


def linear_permutation_stats(
    const double[:, ::1] Z,
    const cnp.int64_t[:, ::1] A_idx,
    const cnp.int64_t[:, ::1] B_idx,
    const double[::1] bandwidth,
    int kernel_code,
):
    cdef Py_ssize_t R = A_idx.shape[0]
    cdef Py_ssize_t n_used = A_idx.shape[1] - (A_idx.shape[1] % 2)
    cdef Py_ssize_t r
    cdef cnp.ndarray[cnp.float64_t, ndim=1] stats_array = np.empty(R, dtype=np.float64)
    cdef double[::1] stats = stats_array
    with nogil:
        for r in range(R):
            stats[r] = _linear_one(Z, A_idx, B_idx, r, n_used, bandwidth, kernel_code)
    return stats_array
