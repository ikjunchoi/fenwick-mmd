"""Signed kernel-matrix sum for the CTT permutation statistic.

Adapted from Goodpoints; see SOURCE.txt and LICENSE.
"""
cimport cython

@cython.boundscheck(False) # turn off bounds-checking for this function
@cython.wraparound(False)  # turn off negative index wrapping for this function
@cython.initializedcheck(False) # turn off memoryview initialization checks for this function
@cython.cdivision(True) # Disable C-division checks for this function
cpdef double signed_matrix_sum(const double[:,:] K,
                               const long [:] signs) noexcept nogil:
    """
    Returns sum_{i,j} K[i,j] signs[i] signs[j]
    
    Args:
      K: symmetric matrix of size (n,n) (only lower triangular part is used)
      signs: vector of length n containing +/-1 values
    """
    
    cdef long n = K.shape[0]
    cdef long i, j
    cdef double val = 0
    cdef double sign_i
    
    for i in range(n):
        sign_i = signs[i]
        val += K[i,i]
        for j in range(i):
            # Count K[i,j] twice, since K[i,j] = K[j,i]
            val += 2 * K[i,j] * sign_i * signs[j]
    return val
