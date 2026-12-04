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


def incomplete_pair_indices(
    Py_ssize_t n,
    num_pairs=None,
    design_size=None,
    num_superdiagonals=None,
    design="random",
    bint replace=False,
    random_state=None,
):
    cdef Py_ssize_t R, r, index, position, count, total_pairs
    cdef Py_ssize_t left, right
    cdef cnp.ndarray[cnp.int64_t, ndim=1] pair_i_array
    cdef cnp.ndarray[cnp.int64_t, ndim=1] pair_j_array
    cdef cnp.int64_t[::1] pair_i
    cdef cnp.int64_t[::1] pair_j
    cdef object rng, chosen

    if n < 2:
        raise ValueError("Need at least two samples.")
    if design_size is None:
        design_size = num_pairs
    if design_size is not None:
        design_size = int(design_size)
        if design_size <= 0:
            raise ValueError("design_size must be positive.")
    if num_superdiagonals is not None:
        design = "superdiagonal"

    if design == "superdiagonal":
        if num_superdiagonals is None:
            if design_size is None:
                num_superdiagonals = 1
            else:
                num_superdiagonals = 1
                while (
                    num_superdiagonals < n
                    and num_superdiagonals * n
                    - num_superdiagonals * (num_superdiagonals + 1) // 2
                    < design_size
                ):
                    num_superdiagonals += 1
        R = min(int(num_superdiagonals), n - 1)
        count = R * n - R * (R + 1) // 2
        if design_size is not None and count > design_size:
            count = design_size
        pair_i_array = np.empty(count, dtype=np.int64)
        pair_j_array = np.empty(count, dtype=np.int64)
        pair_i = pair_i_array
        pair_j = pair_j_array
        position = 0
        with nogil:
            for r in range(1, R + 1):
                for index in range(n - r):
                    if position >= count:
                        break
                    pair_i[position] = index
                    pair_j[position] = index + r
                    position += 1
        return pair_i_array, pair_j_array

    if design != "random":
        raise ValueError("design must be 'random' or 'superdiagonal'.")
    if design_size is None:
        raise ValueError("design_size or num_pairs is required for random incomplete design.")
    total_pairs = n * (n - 1) // 2
    if not replace and design_size > total_pairs:
        raise ValueError("design_size cannot exceed n(n-1)/2 when replace=False.")

    pair_i_array = np.empty(total_pairs, dtype=np.int64)
    pair_j_array = np.empty(total_pairs, dtype=np.int64)
    pair_i = pair_i_array
    pair_j = pair_j_array
    position = 0
    with nogil:
        for left in range(n - 1):
            for right in range(left + 1, n):
                pair_i[position] = left
                pair_j[position] = right
                position += 1
    rng = np.random.default_rng(random_state)
    if replace:
        chosen = rng.integers(0, total_pairs, size=design_size)
    else:
        chosen = rng.choice(total_pairs, size=design_size, replace=False)
    return pair_i_array[chosen], pair_j_array[chosen]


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


cdef inline double _incomplete_one(
    const double[:, ::1] Z,
    const cnp.int64_t[:, ::1] A_idx,
    const cnp.int64_t[:, ::1] B_idx,
    const cnp.int64_t[::1] pair_i,
    const cnp.int64_t[::1] pair_j,
    Py_ssize_t r,
    const double[::1] bandwidth,
    int kernel_code,
) noexcept nogil:
    cdef Py_ssize_t p, i, j
    cdef Py_ssize_t ai, aj, bi, bj
    cdef double value = 0.0
    for p in range(pair_i.shape[0]):
        i = pair_i[p]
        j = pair_j[p]
        ai = A_idx[r, i]
        aj = A_idx[r, j]
        bi = B_idx[r, i]
        bj = B_idx[r, j]
        value += _kernel_value(Z, ai, aj, bandwidth, kernel_code)
        value += _kernel_value(Z, bi, bj, bandwidth, kernel_code)
        value -= _kernel_value(Z, ai, bj, bandwidth, kernel_code)
        value -= _kernel_value(Z, aj, bi, bandwidth, kernel_code)
    return value / pair_i.shape[0]


def incomplete_permutation_stats(
    const double[:, ::1] Z,
    const cnp.int64_t[:, ::1] A_idx,
    const cnp.int64_t[:, ::1] B_idx,
    const cnp.int64_t[::1] pair_i,
    const cnp.int64_t[::1] pair_j,
    const double[::1] bandwidth,
    int kernel_code,
):
    cdef Py_ssize_t R = A_idx.shape[0]
    cdef Py_ssize_t r
    cdef cnp.ndarray[cnp.float64_t, ndim=1] stats_array = np.empty(R, dtype=np.float64)
    cdef double[::1] stats = stats_array
    with nogil:
        for r in range(R):
            stats[r] = _incomplete_one(
                Z, A_idx, B_idx, pair_i, pair_j, r, bandwidth, kernel_code
            )
    return stats_array
