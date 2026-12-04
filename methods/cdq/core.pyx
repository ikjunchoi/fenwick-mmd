# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True

import numpy as np
cimport numpy as cnp
from libc.stdlib cimport free, malloc, realloc
from libc.string cimport memcpy


cnp.import_array()


ctypedef struct IntVec:
    int* data
    Py_ssize_t size
    Py_ssize_t cap


ctypedef struct I64Vec:
    cnp.int64_t* data
    Py_ssize_t size
    Py_ssize_t cap


ctypedef struct DoubleVec:
    double* data
    Py_ssize_t size
    Py_ssize_t cap


ctypedef struct ComplexVec:
    cnp.complex128_t* data
    Py_ssize_t size
    Py_ssize_t cap


ctypedef struct ScheduleReal:
    IntVec src
    IntVec tgt
    IntVec counts
    I64Vec src_ptr
    I64Vec tgt_ptr
    DoubleVec d_all
    double k_all


ctypedef struct ScheduleComplex:
    IntVec src
    IntVec tgt
    IntVec counts
    I64Vec src_ptr
    I64Vec tgt_ptr
    ComplexVec d_all
    cnp.complex128_t k_all


cdef void _intvec_init(IntVec* v) noexcept:
    v.data = NULL
    v.size = 0
    v.cap = 0


cdef void _i64vec_init(I64Vec* v) noexcept:
    v.data = NULL
    v.size = 0
    v.cap = 0


cdef void _doublevec_init(DoubleVec* v) noexcept:
    v.data = NULL
    v.size = 0
    v.cap = 0


cdef void _complexvec_init(ComplexVec* v) noexcept:
    v.data = NULL
    v.size = 0
    v.cap = 0


cdef void _intvec_free(IntVec* v) noexcept:
    if v.data != NULL:
        free(v.data)
    v.data = NULL
    v.size = 0
    v.cap = 0


cdef void _i64vec_free(I64Vec* v) noexcept:
    if v.data != NULL:
        free(v.data)
    v.data = NULL
    v.size = 0
    v.cap = 0


cdef void _doublevec_free(DoubleVec* v) noexcept:
    if v.data != NULL:
        free(v.data)
    v.data = NULL
    v.size = 0
    v.cap = 0


cdef void _complexvec_free(ComplexVec* v) noexcept:
    if v.data != NULL:
        free(v.data)
    v.data = NULL
    v.size = 0
    v.cap = 0


cdef void _intvec_reserve(IntVec* v, Py_ssize_t want) except *:
    cdef Py_ssize_t newcap
    cdef void* ptr
    if want <= v.cap:
        return
    newcap = 64 if v.cap == 0 else v.cap
    while newcap < want:
        newcap *= 2
    ptr = realloc(v.data, newcap * sizeof(int))
    if ptr == NULL:
        raise MemoryError()
    v.data = <int*>ptr
    v.cap = newcap


cdef void _i64vec_reserve(I64Vec* v, Py_ssize_t want) except *:
    cdef Py_ssize_t newcap
    cdef void* ptr
    if want <= v.cap:
        return
    newcap = 64 if v.cap == 0 else v.cap
    while newcap < want:
        newcap *= 2
    ptr = realloc(v.data, newcap * sizeof(cnp.int64_t))
    if ptr == NULL:
        raise MemoryError()
    v.data = <cnp.int64_t*>ptr
    v.cap = newcap


cdef void _doublevec_reserve(DoubleVec* v, Py_ssize_t want) except *:
    cdef Py_ssize_t newcap
    cdef void* ptr
    if want <= v.cap:
        return
    newcap = 64 if v.cap == 0 else v.cap
    while newcap < want:
        newcap *= 2
    ptr = realloc(v.data, newcap * sizeof(double))
    if ptr == NULL:
        raise MemoryError()
    v.data = <double*>ptr
    v.cap = newcap


cdef void _complexvec_reserve(ComplexVec* v, Py_ssize_t want) except *:
    cdef Py_ssize_t newcap
    cdef void* ptr
    if want <= v.cap:
        return
    newcap = 64 if v.cap == 0 else v.cap
    while newcap < want:
        newcap *= 2
    ptr = realloc(v.data, newcap * sizeof(cnp.complex128_t))
    if ptr == NULL:
        raise MemoryError()
    v.data = <cnp.complex128_t*>ptr
    v.cap = newcap


cdef inline void _intvec_append(IntVec* v, int value) except *:
    _intvec_reserve(v, v.size + 1)
    v.data[v.size] = value
    v.size += 1


cdef inline void _i64vec_append(I64Vec* v, cnp.int64_t value) except *:
    _i64vec_reserve(v, v.size + 1)
    v.data[v.size] = value
    v.size += 1


cdef inline void _doublevec_append(DoubleVec* v, double value) except *:
    _doublevec_reserve(v, v.size + 1)
    v.data[v.size] = value
    v.size += 1


cdef inline void _complexvec_append(ComplexVec* v, cnp.complex128_t value) except *:
    _complexvec_reserve(v, v.size + 1)
    v.data[v.size] = value
    v.size += 1


cdef void _intvec_extend(IntVec* v, int* values, Py_ssize_t n) except *:
    if n <= 0:
        return
    _intvec_reserve(v, v.size + n)
    memcpy(v.data + v.size, values, n * sizeof(int))
    v.size += n


cdef inline void _swap_int(int* arr, Py_ssize_t i, Py_ssize_t j) noexcept:
    cdef int tmp = arr[i]
    arr[i] = arr[j]
    arr[j] = tmp


cdef void _sort_indices_by_rank(int* arr, Py_ssize_t left, Py_ssize_t right, int[:, ::1] ranks, int coord) noexcept:
    cdef Py_ssize_t i = left
    cdef Py_ssize_t j = right
    cdef int pivot = ranks[arr[(left + right) // 2], coord]
    while i <= j:
        while ranks[arr[i], coord] < pivot:
            i += 1
        while ranks[arr[j], coord] > pivot:
            j -= 1
        if i <= j:
            _swap_int(arr, i, j)
            i += 1
            j -= 1
    if left < j:
        _sort_indices_by_rank(arr, left, j, ranks, coord)
    if i < right:
        _sort_indices_by_rank(arr, i, right, ranks, coord)


cdef int _quickselect_int(int* vals, Py_ssize_t n, Py_ssize_t k) noexcept:
    cdef Py_ssize_t left = 0
    cdef Py_ssize_t right = n - 1
    cdef Py_ssize_t i, j
    cdef int pivot
    while True:
        if left == right:
            return vals[left]
        pivot = vals[(left + right) // 2]
        i = left
        j = right
        while i <= j:
            while vals[i] < pivot:
                i += 1
            while vals[j] > pivot:
                j -= 1
            if i <= j:
                _swap_int(vals, i, j)
                i += 1
                j -= 1
        if k <= j:
            right = j
        elif k >= i:
            left = i
        else:
            return vals[k]


cdef void _schedule_real_init(ScheduleReal* s) except *:
    _intvec_init(&s.src)
    _intvec_init(&s.tgt)
    _intvec_init(&s.counts)
    _i64vec_init(&s.src_ptr)
    _i64vec_init(&s.tgt_ptr)
    _doublevec_init(&s.d_all)
    s.k_all = 0.0
    _i64vec_append(&s.src_ptr, 0)
    _i64vec_append(&s.tgt_ptr, 0)


cdef void _schedule_complex_init(ScheduleComplex* s) except *:
    _intvec_init(&s.src)
    _intvec_init(&s.tgt)
    _intvec_init(&s.counts)
    _i64vec_init(&s.src_ptr)
    _i64vec_init(&s.tgt_ptr)
    _complexvec_init(&s.d_all)
    s.k_all = 0.0
    _i64vec_append(&s.src_ptr, 0)
    _i64vec_append(&s.tgt_ptr, 0)


cdef void _schedule_real_free(ScheduleReal* s) noexcept:
    _intvec_free(&s.src)
    _intvec_free(&s.tgt)
    _intvec_free(&s.counts)
    _i64vec_free(&s.src_ptr)
    _i64vec_free(&s.tgt_ptr)
    _doublevec_free(&s.d_all)


cdef void _schedule_complex_free(ScheduleComplex* s) noexcept:
    _intvec_free(&s.src)
    _intvec_free(&s.tgt)
    _intvec_free(&s.counts)
    _i64vec_free(&s.src_ptr)
    _i64vec_free(&s.tgt_ptr)
    _complexvec_free(&s.d_all)


cdef void _append_leaf_real(
    int[:, ::1] ranks,
    double[::1] alpha,
    double[::1] beta,
    int* A,
    Py_ssize_t nA,
    int* B,
    Py_ssize_t nB,
    ScheduleReal* out,
) except *:
    cdef int* As = <int*>malloc(nA * sizeof(int))
    cdef int* Bs = <int*>malloc(nB * sizeof(int))
    cdef Py_ssize_t i
    cdef int cpos = 0
    cdef double running = 0.0
    cdef int bid
    if (nA and As == NULL) or (nB and Bs == NULL):
        if As != NULL:
            free(As)
        if Bs != NULL:
            free(Bs)
        raise MemoryError()
    try:
        if nA:
            memcpy(As, A, nA * sizeof(int))
            _sort_indices_by_rank(As, 0, nA - 1, ranks, 0)
            _intvec_extend(&out.src, As, nA)
        if nB:
            memcpy(Bs, B, nB * sizeof(int))
            _sort_indices_by_rank(Bs, 0, nB - 1, ranks, 0)
            _intvec_extend(&out.tgt, Bs, nB)
        for i in range(nB):
            bid = Bs[i]
            while cpos < nA and ranks[As[cpos], 0] <= ranks[bid, 0]:
                running += alpha[As[cpos]]
                cpos += 1
            _intvec_append(&out.counts, cpos)
            _doublevec_append(&out.d_all, running)
            out.k_all += beta[bid] * running
        _i64vec_append(&out.src_ptr, <cnp.int64_t>out.src.size)
        _i64vec_append(&out.tgt_ptr, <cnp.int64_t>out.tgt.size)
    finally:
        if As != NULL:
            free(As)
        if Bs != NULL:
            free(Bs)


cdef void _append_leaf_complex(
    int[:, ::1] ranks,
    cnp.complex128_t[::1] alpha,
    cnp.complex128_t[::1] beta,
    int* A,
    Py_ssize_t nA,
    int* B,
    Py_ssize_t nB,
    ScheduleComplex* out,
) except *:
    cdef int* As = <int*>malloc(nA * sizeof(int))
    cdef int* Bs = <int*>malloc(nB * sizeof(int))
    cdef Py_ssize_t i
    cdef int cpos = 0
    cdef cnp.complex128_t running = 0.0
    cdef int bid
    if (nA and As == NULL) or (nB and Bs == NULL):
        if As != NULL:
            free(As)
        if Bs != NULL:
            free(Bs)
        raise MemoryError()
    try:
        if nA:
            memcpy(As, A, nA * sizeof(int))
            _sort_indices_by_rank(As, 0, nA - 1, ranks, 0)
            _intvec_extend(&out.src, As, nA)
        if nB:
            memcpy(Bs, B, nB * sizeof(int))
            _sort_indices_by_rank(Bs, 0, nB - 1, ranks, 0)
            _intvec_extend(&out.tgt, Bs, nB)
        for i in range(nB):
            bid = Bs[i]
            while cpos < nA and ranks[As[cpos], 0] <= ranks[bid, 0]:
                running += alpha[As[cpos]]
                cpos += 1
            _intvec_append(&out.counts, cpos)
            _complexvec_append(&out.d_all, running)
            out.k_all += beta[bid] * running
        _i64vec_append(&out.src_ptr, <cnp.int64_t>out.src.size)
        _i64vec_append(&out.tgt_ptr, <cnp.int64_t>out.tgt.size)
    finally:
        if As != NULL:
            free(As)
        if Bs != NULL:
            free(Bs)


cdef int _median_rank(int[:, ::1] ranks, int* A, Py_ssize_t nA, int* B, Py_ssize_t nB, int coord) except *:
    cdef Py_ssize_t n = nA + nB
    cdef Py_ssize_t i
    cdef int* vals = <int*>malloc(n * sizeof(int))
    cdef int med
    if vals == NULL:
        raise MemoryError()
    try:
        for i in range(nA):
            vals[i] = ranks[A[i], coord]
        for i in range(nB):
            vals[nA + i] = ranks[B[i], coord]
        med = _quickselect_int(vals, n, max(0, n // 2 - 1))
    finally:
        free(vals)
    return med


cdef void _build_cross_real(
    int[:, ::1] ranks,
    double[::1] alpha,
    double[::1] beta,
    int* A,
    Py_ssize_t nA,
    int* B,
    Py_ssize_t nB,
    int p,
    ScheduleReal* out,
) except *:
    cdef int coord, med
    cdef int* A_low
    cdef int* A_high
    cdef int* B_low
    cdef int* B_high
    cdef Py_ssize_t i, nAL = 0, nAH = 0, nBL = 0, nBH = 0
    if nA == 0 or nB == 0:
        return
    if p == 1:
        _append_leaf_real(ranks, alpha, beta, A, nA, B, nB, out)
        return
    coord = p - 1
    med = _median_rank(ranks, A, nA, B, nB, coord)
    A_low = <int*>malloc(nA * sizeof(int))
    A_high = <int*>malloc(nA * sizeof(int))
    B_low = <int*>malloc(nB * sizeof(int))
    B_high = <int*>malloc(nB * sizeof(int))
    if (nA and (A_low == NULL or A_high == NULL)) or (nB and (B_low == NULL or B_high == NULL)):
        if A_low != NULL: free(A_low)
        if A_high != NULL: free(A_high)
        if B_low != NULL: free(B_low)
        if B_high != NULL: free(B_high)
        raise MemoryError()
    try:
        for i in range(nA):
            if ranks[A[i], coord] <= med:
                A_low[nAL] = A[i]
                nAL += 1
            else:
                A_high[nAH] = A[i]
                nAH += 1
        for i in range(nB):
            if ranks[B[i], coord] <= med:
                B_low[nBL] = B[i]
                nBL += 1
            else:
                B_high[nBH] = B[i]
                nBH += 1
        _build_cross_real(ranks, alpha, beta, A_low, nAL, B_low, nBL, p, out)
        _build_cross_real(ranks, alpha, beta, A_high, nAH, B_high, nBH, p, out)
        _build_cross_real(ranks, alpha, beta, A_low, nAL, B_high, nBH, p - 1, out)
    finally:
        if A_low != NULL: free(A_low)
        if A_high != NULL: free(A_high)
        if B_low != NULL: free(B_low)
        if B_high != NULL: free(B_high)


cdef void _build_cross_complex(
    int[:, ::1] ranks,
    cnp.complex128_t[::1] alpha,
    cnp.complex128_t[::1] beta,
    int* A,
    Py_ssize_t nA,
    int* B,
    Py_ssize_t nB,
    int p,
    ScheduleComplex* out,
) except *:
    cdef int coord, med
    cdef int* A_low
    cdef int* A_high
    cdef int* B_low
    cdef int* B_high
    cdef Py_ssize_t i, nAL = 0, nAH = 0, nBL = 0, nBH = 0
    if nA == 0 or nB == 0:
        return
    if p == 1:
        _append_leaf_complex(ranks, alpha, beta, A, nA, B, nB, out)
        return
    coord = p - 1
    med = _median_rank(ranks, A, nA, B, nB, coord)
    A_low = <int*>malloc(nA * sizeof(int))
    A_high = <int*>malloc(nA * sizeof(int))
    B_low = <int*>malloc(nB * sizeof(int))
    B_high = <int*>malloc(nB * sizeof(int))
    if (nA and (A_low == NULL or A_high == NULL)) or (nB and (B_low == NULL or B_high == NULL)):
        if A_low != NULL: free(A_low)
        if A_high != NULL: free(A_high)
        if B_low != NULL: free(B_low)
        if B_high != NULL: free(B_high)
        raise MemoryError()
    try:
        for i in range(nA):
            if ranks[A[i], coord] <= med:
                A_low[nAL] = A[i]
                nAL += 1
            else:
                A_high[nAH] = A[i]
                nAH += 1
        for i in range(nB):
            if ranks[B[i], coord] <= med:
                B_low[nBL] = B[i]
                nBL += 1
            else:
                B_high[nBH] = B[i]
                nBH += 1
        _build_cross_complex(ranks, alpha, beta, A_low, nAL, B_low, nBL, p, out)
        _build_cross_complex(ranks, alpha, beta, A_high, nAH, B_high, nBH, p, out)
        _build_cross_complex(ranks, alpha, beta, A_low, nAL, B_high, nBH, p - 1, out)
    finally:
        if A_low != NULL: free(A_low)
        if A_high != NULL: free(A_high)
        if B_low != NULL: free(B_low)
        if B_high != NULL: free(B_high)


cdef void _build_time_real(
    int[:, ::1] ranks,
    double[::1] alpha,
    double[::1] beta,
    int* idx,
    Py_ssize_t n,
    int p,
    ScheduleReal* out,
) except *:
    cdef Py_ssize_t mid
    if n <= 1:
        return
    mid = n // 2
    _build_time_real(ranks, alpha, beta, idx, mid, p, out)
    _build_time_real(ranks, alpha, beta, idx + mid, n - mid, p, out)
    _build_cross_real(ranks, alpha, beta, idx, mid, idx + mid, n - mid, p, out)


cdef void _build_time_complex(
    int[:, ::1] ranks,
    cnp.complex128_t[::1] alpha,
    cnp.complex128_t[::1] beta,
    int* idx,
    Py_ssize_t n,
    int p,
    ScheduleComplex* out,
) except *:
    cdef Py_ssize_t mid
    if n <= 1:
        return
    mid = n // 2
    _build_time_complex(ranks, alpha, beta, idx, mid, p, out)
    _build_time_complex(ranks, alpha, beta, idx + mid, n - mid, p, out)
    _build_cross_complex(ranks, alpha, beta, idx, mid, idx + mid, n - mid, p, out)


cdef cnp.ndarray _intvec_to_array(IntVec* v):
    cdef cnp.ndarray[cnp.int32_t, ndim=1] out = np.empty(v.size, dtype=np.int32)
    if v.size:
        memcpy(<void*>out.data, <void*>v.data, v.size * sizeof(int))
    return out


cdef cnp.ndarray _i64vec_to_array(I64Vec* v):
    cdef cnp.ndarray[cnp.int64_t, ndim=1] out = np.empty(v.size, dtype=np.int64)
    if v.size:
        memcpy(<void*>out.data, <void*>v.data, v.size * sizeof(cnp.int64_t))
    return out


cdef cnp.ndarray _doublevec_to_array(DoubleVec* v):
    cdef cnp.ndarray[cnp.double_t, ndim=1] out = np.empty(v.size, dtype=np.float64)
    if v.size:
        memcpy(<void*>out.data, <void*>v.data, v.size * sizeof(double))
    return out


cdef cnp.ndarray _complexvec_to_array(ComplexVec* v):
    cdef cnp.ndarray[cnp.complex128_t, ndim=1] out = np.empty(v.size, dtype=np.complex128)
    if v.size:
        memcpy(<void*>out.data, <void*>v.data, v.size * sizeof(cnp.complex128_t))
    return out


def build_cdq_schedule_real_core(
    cnp.ndarray[cnp.int32_t, ndim=2] ranks,
    cnp.ndarray[cnp.double_t, ndim=1] alpha,
    cnp.ndarray[cnp.double_t, ndim=1] beta,
):
    cdef Py_ssize_t N = ranks.shape[0]
    cdef int p = <int>ranks.shape[1]
    cdef int* idx = <int*>malloc(N * sizeof(int))
    cdef Py_ssize_t i
    cdef ScheduleReal out
    if p < 1:
        raise ValueError("ranks must have at least one column.")
    if idx == NULL:
        raise MemoryError()
    _schedule_real_init(&out)
    try:
        for i in range(N):
            idx[i] = <int>i
        _build_time_real(ranks, alpha, beta, idx, N, p, &out)
        return (
            _intvec_to_array(&out.src),
            _intvec_to_array(&out.tgt),
            _intvec_to_array(&out.counts),
            _doublevec_to_array(&out.d_all),
            _i64vec_to_array(&out.src_ptr),
            _i64vec_to_array(&out.tgt_ptr),
            out.k_all,
        )
    finally:
        free(idx)
        _schedule_real_free(&out)


def build_cdq_schedule_complex_core(
    cnp.ndarray[cnp.int32_t, ndim=2] ranks,
    cnp.ndarray[cnp.complex128_t, ndim=1] alpha,
    cnp.ndarray[cnp.complex128_t, ndim=1] beta,
):
    cdef Py_ssize_t N = ranks.shape[0]
    cdef int p = <int>ranks.shape[1]
    cdef int* idx = <int*>malloc(N * sizeof(int))
    cdef Py_ssize_t i
    cdef ScheduleComplex out
    if p < 1:
        raise ValueError("ranks must have at least one column.")
    if idx == NULL:
        raise MemoryError()
    _schedule_complex_init(&out)
    try:
        for i in range(N):
            idx[i] = <int>i
        _build_time_complex(ranks, alpha, beta, idx, N, p, &out)
        return (
            _intvec_to_array(&out.src),
            _intvec_to_array(&out.tgt),
            _intvec_to_array(&out.counts),
            _complexvec_to_array(&out.d_all),
            _i64vec_to_array(&out.src_ptr),
            _i64vec_to_array(&out.tgt_ptr),
            out.k_all,
        )
    finally:
        free(idx)
        _schedule_complex_free(&out)


def d1_within_sums_real_core(
    cnp.ndarray[cnp.uint8_t, ndim=2] H,
    cnp.ndarray[cnp.double_t, ndim=2] alpha,
    cnp.ndarray[cnp.double_t, ndim=2] beta,
    cnp.ndarray[cnp.double_t, ndim=1] KAA,
    cnp.ndarray[cnp.double_t, ndim=1] KBB,
):
    cdef Py_ssize_t R = H.shape[0]
    cdef Py_ssize_t P = alpha.shape[0]
    cdef Py_ssize_t N = H.shape[1]
    cdef Py_ssize_t task, total_tasks = P * R
    cdef Py_ssize_t p, r, j
    cdef double sx, sall
    with nogil:
        for r in range(R):
            KAA[r] = 0.0
            KBB[r] = 0.0
        for task in range(total_tasks):
            p = task // R
            r = task - p * R
            sx = 0.0
            sall = 0.0
            for j in range(N):
                if H[r, j] != 0:
                    KAA[r] += beta[p, j] * sx
                    sx += alpha[p, j]
                else:
                    KBB[r] += beta[p, j] * (sall - sx)
                sall += alpha[p, j]



def d1_within_sums_complex_core(
    cnp.ndarray[cnp.uint8_t, ndim=2] H,
    cnp.ndarray[cnp.complex128_t, ndim=2] alpha,
    cnp.ndarray[cnp.complex128_t, ndim=2] beta,
    cnp.ndarray[cnp.complex128_t, ndim=1] KAA,
    cnp.ndarray[cnp.complex128_t, ndim=1] KBB,
):
    cdef Py_ssize_t R = H.shape[0]
    cdef Py_ssize_t P = alpha.shape[0]
    cdef Py_ssize_t N = H.shape[1]
    cdef Py_ssize_t task, total_tasks = P * R
    cdef Py_ssize_t p, r, j
    cdef cnp.complex128_t sx, sall
    with nogil:
        for r in range(R):
            KAA[r] = 0.0
            KBB[r] = 0.0
        for task in range(total_tasks):
            p = task // R
            r = task - p * R
            sx = 0.0
            sall = 0.0
            for j in range(N):
                if H[r, j] != 0:
                    KAA[r] += beta[p, j] * sx
                    sx += alpha[p, j]
                else:
                    KBB[r] += beta[p, j] * (sall - sx)
                sall += alpha[p, j]



def flat_weights_real_core(
    cnp.ndarray[cnp.double_t, ndim=2] alpha,
    cnp.ndarray[cnp.double_t, ndim=2] beta,
    cnp.ndarray[cnp.int32_t, ndim=1] src,
    cnp.ndarray[cnp.int32_t, ndim=1] src_segment,
    cnp.ndarray[cnp.int32_t, ndim=1] tgt,
    cnp.ndarray[cnp.int32_t, ndim=1] gather,
    cnp.ndarray[cnp.uint8_t, ndim=1] tgt_mask,
    cnp.ndarray[cnp.uint8_t, ndim=1] count_mask,
    cnp.ndarray[cnp.int64_t, ndim=1] src_pattern_ptr,
    cnp.ndarray[cnp.int64_t, ndim=1] tgt_pattern_ptr,
):
    cdef Py_ssize_t P = alpha.shape[0]
    cdef Py_ssize_t p, pos, s0, s1, t0, t1, max_src = 1
    cdef int idx
    cdef double running, dx, k_all = 0.0
    cdef cnp.ndarray[cnp.double_t, ndim=1] d_all = np.zeros(tgt.shape[0], dtype=np.float64)
    cdef cnp.ndarray[cnp.double_t, ndim=1] prefix

    for p in range(P):
        if src_pattern_ptr[p + 1] - src_pattern_ptr[p] > max_src:
            max_src = src_pattern_ptr[p + 1] - src_pattern_ptr[p]
    prefix = np.empty(max_src, dtype=np.float64)

    for p in range(P):
        s0 = src_pattern_ptr[p]
        s1 = src_pattern_ptr[p + 1]
        t0 = tgt_pattern_ptr[p]
        t1 = tgt_pattern_ptr[p + 1]
        for pos in range(s0, s1):
            idx = src[pos]
            if pos == s0 or src_segment[pos] != src_segment[pos - 1]:
                running = alpha[p, idx]
            else:
                running += alpha[p, idx]
            prefix[pos - s0] = running
        for pos in range(t0, t1):
            if tgt_mask[pos] == 0:
                continue
            if count_mask[pos] != 0:
                dx = prefix[gather[pos] - s0]
            else:
                dx = 0.0
            d_all[pos] = dx
            k_all += beta[p, tgt[pos]] * dx
    return d_all, k_all


def flat_weights_complex_core(
    cnp.ndarray[cnp.complex128_t, ndim=2] alpha,
    cnp.ndarray[cnp.complex128_t, ndim=2] beta,
    cnp.ndarray[cnp.int32_t, ndim=1] src,
    cnp.ndarray[cnp.int32_t, ndim=1] src_segment,
    cnp.ndarray[cnp.int32_t, ndim=1] tgt,
    cnp.ndarray[cnp.int32_t, ndim=1] gather,
    cnp.ndarray[cnp.uint8_t, ndim=1] tgt_mask,
    cnp.ndarray[cnp.uint8_t, ndim=1] count_mask,
    cnp.ndarray[cnp.int64_t, ndim=1] src_pattern_ptr,
    cnp.ndarray[cnp.int64_t, ndim=1] tgt_pattern_ptr,
):
    cdef Py_ssize_t P = alpha.shape[0]
    cdef Py_ssize_t p, pos, s0, s1, t0, t1, max_src = 1
    cdef int idx
    cdef cnp.complex128_t running, dx, k_all = 0.0
    cdef cnp.ndarray[cnp.complex128_t, ndim=1] d_all = np.zeros(tgt.shape[0], dtype=np.complex128)
    cdef cnp.ndarray[cnp.complex128_t, ndim=1] prefix

    for p in range(P):
        if src_pattern_ptr[p + 1] - src_pattern_ptr[p] > max_src:
            max_src = src_pattern_ptr[p + 1] - src_pattern_ptr[p]
    prefix = np.empty(max_src, dtype=np.complex128)

    for p in range(P):
        s0 = src_pattern_ptr[p]
        s1 = src_pattern_ptr[p + 1]
        t0 = tgt_pattern_ptr[p]
        t1 = tgt_pattern_ptr[p + 1]
        for pos in range(s0, s1):
            idx = src[pos]
            if pos == s0 or src_segment[pos] != src_segment[pos - 1]:
                running = alpha[p, idx]
            else:
                running += alpha[p, idx]
            prefix[pos - s0] = running
        for pos in range(t0, t1):
            if tgt_mask[pos] == 0:
                continue
            if count_mask[pos] != 0:
                dx = prefix[gather[pos] - s0]
            else:
                dx = 0.0
            d_all[pos] = dx
            k_all += beta[p, tgt[pos]] * dx
    return d_all, k_all


cdef void _flat_real_row(
    Py_ssize_t r,
    cnp.uint8_t[:, ::1] H,
    double[:, ::1] alpha,
    double[:, ::1] beta,
    int[::1] src,
    int[::1] src_segment,
    int[::1] tgt,
    int[::1] gather,
    double[::1] d_all,
    cnp.uint8_t[::1] tgt_mask,
    cnp.uint8_t[::1] count_mask,
    cnp.int64_t[::1] src_pattern_ptr,
    cnp.int64_t[::1] tgt_pattern_ptr,
    double* prefix,
    double[::1] KAA,
    double[::1] KBB,
) noexcept nogil:
    cdef Py_ssize_t p, pos, s0, s1, t0, t1
    cdef int idx
    cdef double running, dx, kaa = 0.0, kbb = 0.0, bval
    for p in range(alpha.shape[0]):
        s0 = src_pattern_ptr[p]
        s1 = src_pattern_ptr[p + 1]
        t0 = tgt_pattern_ptr[p]
        t1 = tgt_pattern_ptr[p + 1]
        for pos in range(s0, s1):
            idx = src[pos]
            running = alpha[p, idx] if H[r, idx] != 0 else 0.0
            if pos != s0 and src_segment[pos] == src_segment[pos - 1]:
                running += prefix[pos - s0 - 1]
            prefix[pos - s0] = running
        for pos in range(t0, t1):
            if tgt_mask[pos] == 0:
                continue
            dx = prefix[gather[pos] - s0] if count_mask[pos] != 0 else 0.0
            idx = tgt[pos]
            bval = beta[p, idx]
            if H[r, idx] != 0:
                kaa += bval * dx
            else:
                kbb += bval * (d_all[pos] - dx)
    KAA[r] = kaa
    KBB[r] = kbb


cdef void _flat_complex_row(
    Py_ssize_t r,
    cnp.uint8_t[:, ::1] H,
    cnp.complex128_t[:, ::1] alpha,
    cnp.complex128_t[:, ::1] beta,
    int[::1] src,
    int[::1] src_segment,
    int[::1] tgt,
    int[::1] gather,
    cnp.complex128_t[::1] d_all,
    cnp.uint8_t[::1] tgt_mask,
    cnp.uint8_t[::1] count_mask,
    cnp.int64_t[::1] src_pattern_ptr,
    cnp.int64_t[::1] tgt_pattern_ptr,
    cnp.complex128_t* prefix,
    cnp.complex128_t[::1] KAA,
    cnp.complex128_t[::1] KBB,
) noexcept nogil:
    cdef Py_ssize_t p, pos, s0, s1, t0, t1
    cdef int idx
    cdef cnp.complex128_t running, dx, kaa = 0.0, kbb = 0.0, bval
    for p in range(alpha.shape[0]):
        s0 = src_pattern_ptr[p]
        s1 = src_pattern_ptr[p + 1]
        t0 = tgt_pattern_ptr[p]
        t1 = tgt_pattern_ptr[p + 1]
        for pos in range(s0, s1):
            idx = src[pos]
            running = alpha[p, idx] if H[r, idx] != 0 else 0.0
            if pos != s0 and src_segment[pos] == src_segment[pos - 1]:
                running += prefix[pos - s0 - 1]
            prefix[pos - s0] = running
        for pos in range(t0, t1):
            if tgt_mask[pos] == 0:
                continue
            dx = prefix[gather[pos] - s0] if count_mask[pos] != 0 else 0.0
            idx = tgt[pos]
            bval = beta[p, idx]
            if H[r, idx] != 0:
                kaa += bval * dx
            else:
                kbb += bval * (d_all[pos] - dx)
    KAA[r] = kaa
    KBB[r] = kbb


def flat_within_sums_real_core(
    cnp.uint8_t[:, ::1] H,
    double[:, ::1] alpha,
    double[:, ::1] beta,
    int[::1] src,
    int[::1] src_segment,
    int[::1] tgt,
    int[::1] gather,
    double[::1] d_all,
    cnp.uint8_t[::1] tgt_mask,
    cnp.uint8_t[::1] count_mask,
    cnp.int64_t[::1] src_pattern_ptr,
    cnp.int64_t[::1] tgt_pattern_ptr,
    double[::1] KAA,
    double[::1] KBB,
):
    cdef Py_ssize_t R = H.shape[0]
    cdef Py_ssize_t P = alpha.shape[0]
    cdef Py_ssize_t p, r, max_src = 1
    cdef cnp.ndarray[cnp.double_t, ndim=1] prefix_array
    cdef double[::1] prefix

    for p in range(P):
        if src_pattern_ptr[p + 1] - src_pattern_ptr[p] > max_src:
            max_src = src_pattern_ptr[p + 1] - src_pattern_ptr[p]
    prefix_array = np.empty(max_src, dtype=np.float64)
    prefix = prefix_array

    with nogil:
        for r in range(R):
            _flat_real_row(
                r, H, alpha, beta, src, src_segment, tgt, gather, d_all,
                tgt_mask, count_mask, src_pattern_ptr, tgt_pattern_ptr,
                &prefix[0], KAA, KBB
            )


def flat_within_sums_complex_core(
    cnp.uint8_t[:, ::1] H,
    cnp.complex128_t[:, ::1] alpha,
    cnp.complex128_t[:, ::1] beta,
    int[::1] src,
    int[::1] src_segment,
    int[::1] tgt,
    int[::1] gather,
    cnp.complex128_t[::1] d_all,
    cnp.uint8_t[::1] tgt_mask,
    cnp.uint8_t[::1] count_mask,
    cnp.int64_t[::1] src_pattern_ptr,
    cnp.int64_t[::1] tgt_pattern_ptr,
    cnp.complex128_t[::1] KAA,
    cnp.complex128_t[::1] KBB,
):
    cdef Py_ssize_t R = H.shape[0]
    cdef Py_ssize_t P = alpha.shape[0]
    cdef Py_ssize_t p, r, max_src = 1
    cdef cnp.ndarray[cnp.complex128_t, ndim=1] prefix_array
    cdef cnp.complex128_t[::1] prefix

    for p in range(P):
        if src_pattern_ptr[p + 1] - src_pattern_ptr[p] > max_src:
            max_src = src_pattern_ptr[p + 1] - src_pattern_ptr[p]
    prefix_array = np.empty(max_src, dtype=np.complex128)
    prefix = prefix_array

    with nogil:
        for r in range(R):
            _flat_complex_row(
                r, H, alpha, beta, src, src_segment, tgt, gather, d_all,
                tgt_mask, count_mask, src_pattern_ptr, tgt_pattern_ptr,
                &prefix[0], KAA, KBB
            )
