"""Product Laplace kernels needed by CTT compression and bin sums."""
cimport cython
from libc.math cimport exp, fabs

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
cdef inline double _laplace_arg(const double[:] X1,
                                const double[:] X2,
                                const double[:] sigma) noexcept nogil:
    cdef long d = X1.shape[0]
    cdef long n_sigma = sigma.shape[0]
    cdef long j
    cdef double arg = 0.0

    if n_sigma == 1:
        for j in range(d):
            arg += sigma[0] * fabs(X1[j] - X2[j])
    else:
        for j in range(d):
            arg += sigma[j] * fabs(X1[j] - X2[j])
    return arg

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
cdef double laplace_kernel_two_points(const double[:] X1,
                                      const double[:] X2,
                                      const double[:] sigma) noexcept nogil:
    """Product Laplace kernel between two points."""
    return exp(-_laplace_arg(X1, X2, sigma))

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
cdef double laplace_kernel_one_point(const double[:] X1,
                                     const double[:] sigma) noexcept nogil:
    """Product Laplace kernel diagonal."""
    return 1.0

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
cpdef double sum_laplace_kernel(const double[:,:] X1,
                                const double[:,:] X2,
                                const double[:] sigma) noexcept nogil:
    cdef double total_sum = 0.0
    cdef long n1 = X1.shape[0]
    cdef long n2 = X2.shape[0]
    cdef long i, j

    for i in range(n1):
        for j in range(n2):
            total_sum += exp(-_laplace_arg(X1[i], X2[j], sigma))
    return total_sum

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
cpdef double sum_laplace_kernel_same(const double[:,:] X1,
                                     const double[:] sigma) noexcept nogil:
    cdef double total_sum = 0.0
    cdef long n1 = X1.shape[0]
    cdef long i, j
    cdef double val

    for i in range(n1):
        total_sum += 1.0
        for j in range(i):
            val = exp(-_laplace_arg(X1[i], X1[j], sigma))
            total_sum += 2.0 * val
    return total_sum

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
cpdef void sum_laplace_kernel_by_bin(const double[:,:] X1,
                                     const double[:,:] X2,
                                     const double[:] sigma,
                                     double[:,:] K_sum) noexcept nogil:
    """
    Partitions X1 and X2 into equal-size bins and stores product Laplace
    kernel sums for each pair of bins.
    """
    cdef long num_bins = K_sum.shape[0]
    cdef long n1 = X1.shape[0]
    cdef long n2 = X2.shape[0]
    cdef long bin_size = (n1 + n2) // num_bins
    cdef long num_bins1 = n1 // bin_size
    cdef long num_bins2 = n2 // bin_size
    cdef const double[:,:] bin1, bin2
    cdef long k1, k2
    cdef long bin1_start = 0
    cdef long bin1_end = bin_size
    cdef long bin2_start
    cdef long bin2_end

    for k1 in range(num_bins1):
        bin1 = X1[bin1_start:bin1_end, :]
        bin2_start = 0
        bin2_end = bin_size
        for k2 in range(k1):
            bin2 = X1[bin2_start:bin2_end, :]
            K_sum[k1, k2] = sum_laplace_kernel(bin1, bin2, sigma)
            K_sum[k2, k1] = K_sum[k1, k2]
            bin2_start = bin2_end
            bin2_end += bin_size
        K_sum[k1, k1] = sum_laplace_kernel_same(bin1, sigma)
        bin1_start = bin1_end
        bin1_end += bin_size

    bin1_start = 0
    bin1_end = bin_size
    for k1 in range(num_bins2):
        bin1 = X2[bin1_start:bin1_end, :]
        bin2_start = 0
        bin2_end = bin_size
        for k2 in range(k1):
            bin2 = X2[bin2_start:bin2_end, :]
            K_sum[num_bins1 + k1, num_bins1 + k2] = sum_laplace_kernel(
                bin1, bin2, sigma)
            K_sum[num_bins1 + k2, num_bins1 + k1] = K_sum[
                num_bins1 + k1, num_bins1 + k2]
            bin2_start = bin2_end
            bin2_end += bin_size
        K_sum[num_bins1 + k1, num_bins1 + k1] = sum_laplace_kernel_same(
            bin1, sigma)
        bin1_start = bin1_end
        bin1_end += bin_size

    bin1_start = 0
    bin1_end = bin_size
    for k1 in range(num_bins1):
        bin1 = X1[bin1_start:bin1_end, :]
        bin2_start = 0
        bin2_end = bin_size
        for k2 in range(num_bins2):
            bin2 = X2[bin2_start:bin2_end, :]
            K_sum[k1, num_bins1 + k2] = sum_laplace_kernel(bin1, bin2, sigma)
            K_sum[num_bins1 + k2, k1] = K_sum[k1, num_bins1 + k2]
            bin2_start = bin2_end
            bin2_end += bin_size
        bin1_start = bin1_end
        bin1_end += bin_size
