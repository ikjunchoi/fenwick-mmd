# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True

import numpy as np
cimport numpy as cnp

from libc.math cimport cos, sin, sqrt
from scipy.linalg.cython_blas cimport dgemm


cnp.import_array()


cdef inline void _trigonometric_feature_row(
    const double[:, ::1] projections,
    double[:, ::1] features,
    Py_ssize_t i,
    Py_ssize_t R,
    double scale,
) noexcept nogil:
    cdef Py_ssize_t j
    for j in range(R):
        features[i, j] = scale * cos(projections[i, j])
        features[i, R + j] = scale * sin(projections[i, j])


def feature_matrix(
    double[:, ::1] Z,
    double[:, ::1] omegas,
):
    cdef Py_ssize_t N = Z.shape[0]
    cdef Py_ssize_t D = Z.shape[1]
    cdef Py_ssize_t R = omegas.shape[0]
    cdef Py_ssize_t F = 2 * R
    cdef Py_ssize_t i
    cdef int blas_r, blas_n, blas_d
    cdef int lda, ldb, ldc
    cdef double alpha = 1.0
    cdef double beta = 0.0
    cdef char trans_omega = 'T'
    cdef char trans_z = 'N'
    cdef double scale = 1.0 / sqrt(<double>R)
    cdef cnp.ndarray[cnp.float64_t, ndim=2] projections_array = np.empty(
        (N, R), dtype=np.float64
    )
    cdef cnp.ndarray[cnp.float64_t, ndim=2] features_array = np.empty(
        (N, F), dtype=np.float64
    )
    cdef double[:, ::1] projections = projections_array
    cdef double[:, ::1] features = features_array

    if N > 2147483647 or D > 2147483647 or R > 2147483647:
        raise OverflowError("BLAS dimensions exceed the 32-bit interface limit.")

    blas_r = <int>R
    blas_n = <int>N
    blas_d = <int>D
    lda = blas_d
    ldb = blas_d
    ldc = blas_r
    with nogil:
        dgemm(
            &trans_omega,
            &trans_z,
            &blas_r,
            &blas_n,
            &blas_d,
            &alpha,
            &omegas[0, 0],
            &lda,
            &Z[0, 0],
            &ldb,
            &beta,
            &projections[0, 0],
            &ldc,
        )

    with nogil:
        for i in range(N):
            _trigonometric_feature_row(projections, features, i, R, scale)

    return features_array


def permutation_stats(const double[:, ::1] features, const unsigned char[:, ::1] H,
                      Py_ssize_t n, Py_ssize_t m, int statistic_code):
    """Evaluate each label row directly from the cached features."""
    cdef Py_ssize_t R = H.shape[0], N = features.shape[0], F = features.shape[1]
    cdef Py_ssize_t r, i, j
    cdef double[:, ::1] sums = np.empty((2, F), dtype=np.float64)
    cdef double[::1] result = np.empty(R, dtype=np.float64)
    cdef double value, mean_x, mean_y, difference, norm_x, norm_y
    if R < 1 or F < 1 or H.shape[1] != N or n < 1 or m < 1 or n + m != N:
        raise ValueError("Inconsistent feature, label, or group dimensions.")
    if statistic_code not in (0, 1) or (statistic_code == 0 and (n < 2 or m < 2)):
        raise ValueError("Invalid statistic type or U-statistic group size.")
    with nogil:
        for r in range(R):
            for j in range(F):
                sums[0, j] = 0.0
                sums[1, j] = 0.0
            for i in range(N):
                if H[r, i]:
                    for j in range(F):
                        sums[0, j] += features[i, j]
                else:
                    for j in range(F):
                        sums[1, j] += features[i, j]
            value = norm_x = norm_y = 0.0
            for j in range(F):
                mean_x = sums[0, j] / n
                mean_y = sums[1, j] / m
                difference = mean_x - mean_y
                value += difference * difference
                norm_x += mean_x * mean_x
                norm_y += mean_y * mean_y
            if statistic_code == 0:
                value -= (1.0 - norm_x) / (n - 1.0)
                value -= (1.0 - norm_y) / (m - 1.0)
            result[r] = value
    return np.asarray(result)

