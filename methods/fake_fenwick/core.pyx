# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True

"""Fast dense kernels and one-BLAS-call permutation reductions.

The matrix builders evaluate the same finite kernels configured by Fenwick.
They only replace the Fenwick traversal with a symmetric dense Gram matrix.
"""

import numpy as np
cimport numpy as cnp

from libc.math cimport cos, exp, fabs, sin
from scipy.linalg.cython_blas cimport dgemm, dsymm


cnp.import_array()



cdef inline void _zero_diagonal(
    double[:, ::1] K,
    Py_ssize_t N,
) noexcept nogil:
    cdef Py_ssize_t i
    for i in range(N):
        K[i, i] = 0.0


cdef inline double _laplace_kernel_row(
    const double[:, ::1] Z,
    const double[::1] sigma,
    double[:, ::1] K,
    Py_ssize_t i,
    Py_ssize_t N,
    Py_ssize_t d,
) noexcept nogil:
    cdef Py_ssize_t j, q
    cdef double distance, value
    cdef double row_total = 0.0
    for j in range(i + 1, N):
        distance = 0.0
        for q in range(d):
            distance += sigma[q] * fabs(Z[i, q] - Z[j, q])
        value = exp(-distance)
        K[i, j] = value
        K[j, i] = value
        row_total += value
    return row_total


def laplace_kernel_matrix_core(
    const double[:, ::1] Z,
    const double[::1] sigma,
):
    """Build a zero-diagonal symmetric product-Laplace Gram matrix."""
    cdef Py_ssize_t N = Z.shape[0]
    cdef Py_ssize_t d = Z.shape[1]
    cdef Py_ssize_t i
    cdef double Kall = 0.0
    cdef cnp.ndarray[cnp.float64_t, ndim=2] K_a = np.empty(
        (N, N), dtype=np.float64
    )
    cdef double[:, ::1] K = K_a

    if sigma.shape[0] != d:
        raise ValueError("sigma must have one entry per coordinate")

    with nogil:
        for i in range(N - 1):
            Kall += _laplace_kernel_row(Z, sigma, K, i, N, d)
    with nogil:
        _zero_diagonal(K, N)
    return K_a, Kall


cdef inline bint _conjugate_base_parameters(
    const cnp.complex128_t[::1] weights,
    const cnp.complex128_t[::1] sigmas,
) noexcept nogil:
    cdef Py_ssize_t L = weights.shape[0]
    cdef Py_ssize_t mid = L // 2
    cdef Py_ssize_t left, right
    if L < 1 or (L & 1) == 0 or sigmas.shape[0] != L:
        return False
    if weights[mid].imag != 0.0 or sigmas[mid].imag != 0.0:
        return False
    for left in range(mid):
        right = L - 1 - left
        if (
            weights[left].real != weights[right].real
            or weights[left].imag != -weights[right].imag
            or sigmas[left].real != sigmas[right].real
            or sigmas[left].imag != -sigmas[right].imag
            or sigmas[left].real != sigmas[mid].real
        ):
            return False
    return True


cdef inline double _gaussian_m0_row(
    const double[:, ::1] Z,
    const cnp.complex128_t[::1] sigmas,
    double zero_weight_product,
    double[:, ::1] K,
    Py_ssize_t i,
    Py_ssize_t N,
    Py_ssize_t d,
) noexcept nogil:
    cdef Py_ssize_t j, q
    cdef double total_radius, value
    cdef double row_total = 0.0
    for j in range(i + 1, N):
        total_radius = 0.0
        for q in range(d):
            total_radius += fabs(Z[i, q] - Z[j, q])
        value = zero_weight_product * exp(
            -sigmas[0].real * total_radius
        )
        K[i, j] = value
        K[j, i] = value
        row_total += value
    return row_total


cdef inline double _gaussian_m1_row(
    const double[:, ::1] Z,
    const cnp.complex128_t[::1] weights,
    const cnp.complex128_t[::1] sigmas,
    double[:, ::1] K,
    Py_ssize_t i,
    Py_ssize_t N,
    Py_ssize_t d,
) noexcept nogil:
    cdef Py_ssize_t j, q
    cdef double radius, total_radius, angle, coordinate
    cdef double product, value
    cdef double row_total = 0.0
    for j in range(i + 1, N):
        total_radius = 0.0
        product = 1.0
        for q in range(d):
            radius = fabs(Z[i, q] - Z[j, q])
            total_radius += radius
            angle = sigmas[2].imag * radius
            coordinate = (
                weights[1].real
                + 2.0
                * (
                    weights[2].real * cos(angle)
                    + weights[2].imag * sin(angle)
                )
            )
            product *= coordinate
        value = exp(-sigmas[1].real * total_radius) * product
        K[i, j] = value
        K[j, i] = value
        row_total += value
    return row_total


cdef inline double _gaussian_conjugate_row(
    const double[:, ::1] Z,
    const cnp.complex128_t[::1] weights,
    const cnp.complex128_t[::1] sigmas,
    double[:, ::1] K,
    Py_ssize_t i,
    Py_ssize_t N,
    Py_ssize_t d,
    Py_ssize_t L,
) noexcept nogil:
    cdef Py_ssize_t j, q, component
    cdef Py_ssize_t mid = L // 2
    cdef double radius, total_radius, angle, coordinate
    cdef double product, value
    cdef double row_total = 0.0
    for j in range(i + 1, N):
        total_radius = 0.0
        product = 1.0
        for q in range(d):
            radius = fabs(Z[i, q] - Z[j, q])
            total_radius += radius
            coordinate = weights[mid].real
            for component in range(mid + 1, L):
                angle = sigmas[component].imag * radius
                coordinate += 2.0 * (
                    weights[component].real * cos(angle)
                    + weights[component].imag * sin(angle)
                )
            product *= coordinate
        value = exp(-sigmas[mid].real * total_radius) * product
        K[i, j] = value
        K[j, i] = value
        row_total += value
    return row_total


cdef inline double _gaussian_generic_row(
    const double[:, ::1] Z,
    const cnp.complex128_t[::1] weights,
    const cnp.complex128_t[::1] sigmas,
    double[:, ::1] K,
    Py_ssize_t i,
    Py_ssize_t N,
    Py_ssize_t d,
    Py_ssize_t L,
) noexcept nogil:
    cdef Py_ssize_t j, q, component
    cdef double radius, angle, scale, er, ei, term_r, term_i
    cdef double coordinate_r, coordinate_i
    cdef double product_r, product_i, next_r, next_i
    cdef double value
    cdef double row_total = 0.0
    for j in range(i + 1, N):
        product_r = 1.0
        product_i = 0.0
        for q in range(d):
            radius = fabs(Z[i, q] - Z[j, q])
            coordinate_r = 0.0
            coordinate_i = 0.0
            for component in range(L):
                scale = exp(-sigmas[component].real * radius)
                angle = sigmas[component].imag * radius
                er = scale * cos(angle)
                ei = -scale * sin(angle)
                term_r = (
                    weights[component].real * er
                    - weights[component].imag * ei
                )
                term_i = (
                    weights[component].real * ei
                    + weights[component].imag * er
                )
                coordinate_r += term_r
                coordinate_i += term_i
            next_r = (
                product_r * coordinate_r
                - product_i * coordinate_i
            )
            next_i = (
                product_r * coordinate_i
                + product_i * coordinate_r
            )
            product_r = next_r
            product_i = next_i
        value = product_r
        K[i, j] = value
        K[j, i] = value
        row_total += value
    return row_total


def gaussian_factorized_kernel_matrix_core(
    const double[:, ::1] Z_scaled,
    const cnp.complex128_t[::1] weights,
    const cnp.complex128_t[::1] sigmas,
):
    """Build the complete, unpruned tensor-product approximation.

    ``Z_scaled[:, q]`` is ``Z[:, q] / lambda[q]``.  Conjugate symmetry
    contracts the complete tensor as a product of one-dimensional sums.
    """
    cdef Py_ssize_t N = Z_scaled.shape[0]
    cdef Py_ssize_t d = Z_scaled.shape[1]
    cdef Py_ssize_t L = weights.shape[0]
    cdef Py_ssize_t i, q
    cdef double zero_weight_product
    cdef double Kall = 0.0
    cdef bint conjugate
    cdef cnp.ndarray[cnp.float64_t, ndim=2] K_a = np.empty(
        (N, N), dtype=np.float64
    )
    cdef double[:, ::1] K = K_a

    if L < 1 or sigmas.shape[0] != L:
        raise ValueError("weights and sigmas must be nonempty and aligned")
    conjugate = _conjugate_base_parameters(weights, sigmas)

    if conjugate and L == 1:
        zero_weight_product = 1.0
        for q in range(d):
            zero_weight_product *= weights[0].real
        with nogil:
            for i in range(N - 1):
                Kall += _gaussian_m0_row(
                    Z_scaled,
                    sigmas,
                    zero_weight_product,
                    K,
                    i,
                    N,
                    d,
                )
        with nogil:
            _zero_diagonal(K, N)
        return K_a, Kall

    if conjugate and L == 3:
        with nogil:
            for i in range(N - 1):
                Kall += _gaussian_m1_row(
                    Z_scaled, weights, sigmas, K, i, N, d
                )
        with nogil:
            _zero_diagonal(K, N)
        return K_a, Kall

    if conjugate:
        with nogil:
            for i in range(N - 1):
                Kall += _gaussian_conjugate_row(
                    Z_scaled, weights, sigmas, K, i, N, d, L
                )
        with nogil:
            _zero_diagonal(K, N)
        return K_a, Kall

    # Generic complex inputs without conjugate symmetry.
    with nogil:
        for i in range(N - 1):
            Kall += _gaussian_generic_row(
                Z_scaled, weights, sigmas, K, i, N, d, L
            )
    with nogil:
        _zero_diagonal(K, N)
    return K_a, Kall


cdef inline double _gaussian_retained_row(
    const double[:, ::1] Z,
    const cnp.complex128_t[::1] weights,
    const cnp.complex128_t[:, ::1] sigmas,
    const double[::1] pair_factors,
    double[:, ::1] K,
    Py_ssize_t i,
    Py_ssize_t N,
    Py_ssize_t d,
    Py_ssize_t C,
) noexcept nogil:
    cdef Py_ssize_t j, q, component
    cdef double distance, decay, angle, scale, value
    cdef double total
    cdef double row_total = 0.0
    for j in range(i + 1, N):
        total = 0.0
        for component in range(C):
            decay = 0.0
            angle = 0.0
            for q in range(d):
                distance = fabs(Z[i, q] - Z[j, q])
                decay += sigmas[component, q].real * distance
                angle += sigmas[component, q].imag * distance
            scale = exp(-decay)
            total += pair_factors[component] * scale * (
                weights[component].real * cos(angle)
                + weights[component].imag * sin(angle)
            )
        value = total
        K[i, j] = value
        K[j, i] = value
        row_total += value
    return row_total


def gaussian_retained_kernel_matrix_core(
    const double[:, ::1] Z,
    const cnp.complex128_t[::1] weights,
    const cnp.complex128_t[:, ::1] sigmas,
    const double[::1] pair_factors,
):
    """Build the exact globally-pruned retained-tensor approximation."""
    cdef Py_ssize_t N = Z.shape[0]
    cdef Py_ssize_t d = Z.shape[1]
    cdef Py_ssize_t C = weights.shape[0]
    cdef Py_ssize_t i
    cdef double Kall = 0.0
    cdef cnp.ndarray[cnp.float64_t, ndim=2] K_a = np.empty(
        (N, N), dtype=np.float64
    )
    cdef double[:, ::1] K = K_a

    if (
        C < 1
        or sigmas.shape[0] != C
        or sigmas.shape[1] != d
        or pair_factors.shape[0] != C
    ):
        raise ValueError("retained Gaussian component arrays are inconsistent")

    with nogil:
        for i in range(N - 1):
            Kall += _gaussian_retained_row(
                Z, weights, sigmas, pair_factors, K, i, N, d, C
            )
    with nogil:
        _zero_diagonal(K, N)
    return K_a, Kall


cdef inline void _summarize_dense_label_row(
    const double[:, ::1] labels,
    const double[:, ::1] product,
    Py_ssize_t row,
    Py_ssize_t N,
    double Kall,
    double inv_aa,
    double inv_bb,
    double inv_ab,
    double[::1] stats,
    double[::1] KAA,
    double[::1] KBB,
    double[::1] KAB,
) noexcept nogil:
    cdef Py_ssize_t i
    cdef double q = 0.0
    cdef double selected = 0.0
    cdef double aa, ab, bb, value
    for i in range(N):
        value = product[row, i]
        selected += value
        q += labels[row, i] * value
    aa = 0.5 * q
    ab = selected - q
    bb = Kall + aa - selected
    KAA[row] = aa
    KBB[row] = bb
    KAB[row] = ab
    stats[row] = inv_aa * aa + inv_bb * bb - inv_ab * ab


def dense_permutation_stats_core(
    double[:, ::1] K,
    double Kall,
    const unsigned char[:, ::1] H,
    Py_ssize_t n,
    Py_ssize_t m,
    int backend_code=0,
):
    """Compute all permutation statistics with one DGEMM or one DSYMM."""
    cdef Py_ssize_t N = K.shape[0]
    cdef Py_ssize_t R = H.shape[0]
    cdef Py_ssize_t i, row
    cdef int blas_n, blas_r
    cdef int lda, ldb, ldc
    cdef double alpha = 1.0
    cdef double beta = 0.0
    cdef char trans_n = 'N'
    cdef char side = 'L'
    cdef char uplo = 'U'
    cdef double inv_aa = 2.0 / (n * (n - 1))
    cdef double inv_bb = 2.0 / (m * (m - 1))
    cdef double inv_ab = 2.0 / (n * m)

    if K.shape[1] != N or H.shape[1] != N or R < 1:
        raise ValueError("K and H dimensions are inconsistent")
    if n < 2 or m < 2 or n + m != N:
        raise ValueError("n and m must be at least two and sum to K.shape[0]")
    if N > 2147483647 or R > 2147483647:
        raise OverflowError("BLAS dimensions exceed the 32-bit interface")
    if backend_code != 0 and backend_code != 1:
        raise ValueError("backend_code must be 0 (dgemm) or 1 (dsymm)")

    cdef cnp.ndarray[cnp.float64_t, ndim=2] labels_a = np.empty(
        (R, N), dtype=np.float64
    )
    cdef cnp.ndarray[cnp.float64_t, ndim=2] product_a = np.empty(
        (R, N), dtype=np.float64
    )
    cdef cnp.ndarray[cnp.float64_t, ndim=1] stats_a = np.empty(
        R, dtype=np.float64
    )
    cdef cnp.ndarray[cnp.float64_t, ndim=1] KAA_a = np.empty(
        R, dtype=np.float64
    )
    cdef cnp.ndarray[cnp.float64_t, ndim=1] KBB_a = np.empty(
        R, dtype=np.float64
    )
    cdef cnp.ndarray[cnp.float64_t, ndim=1] KAB_a = np.empty(
        R, dtype=np.float64
    )
    cdef double[:, ::1] labels = labels_a
    cdef double[:, ::1] product = product_a
    cdef double[::1] stats = stats_a
    cdef double[::1] KAA = KAA_a
    cdef double[::1] KBB = KBB_a
    cdef double[::1] KAB = KAB_a

    with nogil:
        for row in range(R):
            for i in range(N):
                labels[row, i] = 1.0 if H[row, i] != 0 else 0.0

    blas_n = <int>N
    blas_r = <int>R
    lda = blas_n
    ldb = blas_n
    ldc = blas_n
    with nogil:
        if backend_code == 1:
            # Row-major K is also the same column-major matrix because K is
            # symmetric.  Row-major [R,N] labels/product are column-major
            # [N,R] views for BLAS.
            dsymm(
                &side,
                &uplo,
                &blas_n,
                &blas_r,
                &alpha,
                &K[0, 0],
                &lda,
                &labels[0, 0],
                &ldb,
                &beta,
                &product[0, 0],
                &ldc,
            )
        else:
            dgemm(
                &trans_n,
                &trans_n,
                &blas_n,
                &blas_r,
                &blas_n,
                &alpha,
                &K[0, 0],
                &lda,
                &labels[0, 0],
                &ldb,
                &beta,
                &product[0, 0],
                &ldc,
            )

    with nogil:
        for row in range(R):
            _summarize_dense_label_row(
                labels,
                product,
                row,
                N,
                Kall,
                inv_aa,
                inv_bb,
                inv_ab,
                stats,
                KAA,
                KBB,
                KAB,
            )
    return stats_a, KAA_a, KBB_a, KAB_a
