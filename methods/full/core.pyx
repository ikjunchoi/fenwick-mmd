# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True

import numpy as np
cimport numpy as cnp

from libc.math cimport exp, fabs


cnp.import_array()


cdef inline double _scale_full_row(
    const double[:, ::1] Z,
    double[:, ::1] scaled,
    Py_ssize_t i,
    const double[::1] bandwidth,
) noexcept nogil:
    cdef Py_ssize_t q
    cdef double value, norm = 0.0
    for q in range(Z.shape[1]):
        value = Z[i, q] / bandwidth[q]
        scaled[i, q] = value
        norm += value * value
    return norm


cdef inline void _full_gaussian_row(
    const double[:, ::1] scaled,
    const double[::1] row_norm,
    double[:, ::1] K,
    Py_ssize_t i,
) noexcept nogil:
    cdef Py_ssize_t j, q
    cdef double dot, distance
    for j in range(scaled.shape[0]):
        dot = 0.0
        for q in range(scaled.shape[1]):
            dot += scaled[i, q] * scaled[j, q]
        distance = row_norm[i] + row_norm[j] - 2.0 * dot
        if distance < 0.0:
            distance = 0.0
        K[i, j] = exp(-0.5 * distance)


cdef inline void _full_laplace_row(
    const double[:, ::1] Z,
    const double[::1] bandwidth,
    double[:, ::1] K,
    Py_ssize_t i,
) noexcept nogil:
    cdef Py_ssize_t j, q
    cdef double distance
    for j in range(Z.shape[0]):
        distance = 0.0
        for q in range(Z.shape[1]):
            distance += bandwidth[q] * fabs(Z[i, q] - Z[j, q])
        K[i, j] = exp(-distance)


def kernel_matrix(
    const double[:, ::1] Z,
    const double[::1] bandwidth,
    int kernel_code,
    Py_ssize_t block_size=0,
):
    cdef Py_ssize_t N = Z.shape[0]
    cdef Py_ssize_t D = Z.shape[1]
    cdef Py_ssize_t num_blocks, block, start, stop, i
    cdef cnp.ndarray[cnp.float64_t, ndim=2] K_array = np.empty((N, N), dtype=np.float64)
    cdef double[:, ::1] K = K_array
    cdef cnp.ndarray[cnp.float64_t, ndim=2] scaled_array
    cdef cnp.ndarray[cnp.float64_t, ndim=1] norm_array
    cdef double[:, ::1] scaled
    cdef double[::1] row_norm

    if block_size <= 0 or block_size > N:
        block_size = N
    num_blocks = (N + block_size - 1) // block_size

    if kernel_code == 1:
        scaled_array = np.empty((N, D), dtype=np.float64)
        norm_array = np.empty(N, dtype=np.float64)
        scaled = scaled_array
        row_norm = norm_array
        with nogil:
            for i in range(N):
                row_norm[i] = _scale_full_row(Z, scaled, i, bandwidth)

        for block in range(num_blocks):
            start = block * block_size
            stop = start + block_size
            if stop > N:
                stop = N
            with nogil:
                for i in range(start, stop):
                    _full_gaussian_row(scaled, row_norm, K, i)
    else:
        for block in range(num_blocks):
            start = block * block_size
            stop = start + block_size
            if stop > N:
                stop = N
            with nogil:
                for i in range(start, stop):
                    _full_laplace_row(Z, bandwidth, K, i)

    with nogil:
        for i in range(N):
            K[i, i] = 0.0
    return K_array


def full_permutation_stats(
    const double[:, ::1] K,
    const unsigned char[:, ::1] H,
    Py_ssize_t n_a,
    Py_ssize_t n_b,
):
    """Evaluate label rows sequentially, directly summing AA, BB and AB."""
    cdef Py_ssize_t N = K.shape[0]
    cdef Py_ssize_t R = H.shape[0]
    cdef Py_ssize_t r, i, j, count_a, count_b, ai, bi
    cdef double aa, bb, ab
    cdef double aa_weight, bb_weight, ab_weight

    if n_a < 2 or n_b < 2 or n_a + n_b != N:
        raise ValueError("Full MMD needs two groups of at least two samples.")
    if K.shape[1] != N or H.shape[1] != N or R == 0:
        raise ValueError("Inconsistent kernel matrix or label shape.")

    cdef cnp.intp_t[::1] A = np.empty(n_a, dtype=np.intp)
    cdef cnp.intp_t[::1] B = np.empty(n_b, dtype=np.intp)
    cdef double[::1] stats = np.empty(R, dtype=np.float64)
    cdef double[::1] KAA = np.empty(R, dtype=np.float64)
    cdef double[::1] KBB = np.empty(R, dtype=np.float64)
    cdef double[::1] KAB = np.empty(R, dtype=np.float64)
    aa_weight = 2.0 / (<double>n_a * (n_a - 1))
    bb_weight = 2.0 / (<double>n_b * (n_b - 1))
    ab_weight = 2.0 / (<double>n_a * n_b)

    with nogil:
        for r in range(R):
            count_a = 0
            count_b = 0
            for i in range(N):
                if H[r, i] != 0:
                    if count_a >= n_a:
                        raise ValueError("Every label row must assign exactly n_a samples to A.")
                    A[count_a] = i
                    count_a += 1
                else:
                    if count_b >= n_b:
                        raise ValueError("Every label row must assign exactly n_b samples to B.")
                    B[count_b] = i
                    count_b += 1
            if count_a != n_a or count_b != n_b:
                raise ValueError("Every label row must assign exactly n_a samples to A.")

            aa = 0.0
            for i in range(n_a):
                ai = A[i]
                for j in range(i):
                    aa += K[ai, A[j]]

            bb = 0.0
            for i in range(n_b):
                bi = B[i]
                for j in range(i):
                    bb += K[bi, B[j]]

            ab = 0.0
            for i in range(n_a):
                ai = A[i]
                for j in range(n_b):
                    ab += K[ai, B[j]]

            KAA[r] = aa
            KBB[r] = bb
            KAB[r] = ab
            stats[r] = aa_weight * aa + bb_weight * bb - ab_weight * ab
    return np.asarray(stats), np.asarray(KAA), np.asarray(KBB), np.asarray(KAB)
