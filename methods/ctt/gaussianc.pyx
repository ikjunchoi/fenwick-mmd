"""Gaussian kernels needed by CTT compression and bin sums.

Adapted from Goodpoints; see SOURCE.txt and LICENSE.
"""
cimport cython
from libc.math cimport exp

@cython.boundscheck(False) # turn off bounds-checking for this function
@cython.wraparound(False)  # turn off negative index wrapping for this function
@cython.initializedcheck(False) # turn off memoryview initialization checks for this function
@cython.cdivision(True) # Disable C-division checks for this function
cdef double gaussian_kernel_two_points(const double[:] X1,
                                       const double[:] X2,
                                       const double[:] lam_sqd) noexcept nogil:
    """
    Computes a sum of Gaussian kernels sum_j exp(-||X1-X2||_2^2/lam_sqd[j]) 
    between two points X1 and X2
    
    Args:
      X1: array of size d
      X2: array of size d
      lam_sqd: array of squared kernel bandwidths
    """
    
    cdef long d = X1.shape[0]
    cdef long num_kernels = lam_sqd.shape[0]
    
    cdef long j
    cdef double arg, kernel_sum
    
    # Compute the squared Euclidean distance between X1 and X2
    arg = 0
    for j in range(d):
        arg += (X1[j]-X2[j])**2
    
    # Compute the kernel sum
    kernel_sum = exp(-arg/lam_sqd[0])
    for j in range(1,num_kernels):
        kernel_sum += exp(-arg/lam_sqd[j])
    return(kernel_sum)

@cython.boundscheck(False) # turn off bounds-checking for this function
@cython.wraparound(False)  # turn off negative index wrapping for this function
@cython.initializedcheck(False) # turn off memoryview initialization checks for this function
@cython.cdivision(True) # Disable C-division checks for this function
cdef double gaussian_kernel_one_point(const double[:] X1,
                                      const double[:] lam_sqd) noexcept nogil:
    """
    Computes a sum of Gaussian kernels sum_j exp(-||X1-X1||_2^2/lam_sqd[j]) 
    between X1 and itself
    
    Args:
      X1: 1D array representing a data point
      lam_sqd: 1D array of squared kernel bandwidths
    """
    # sum_j exp(-||X1-X1||_2^2/lam_sqd[j]) = sum_j 1
    return(lam_sqd.shape[0])

@cython.boundscheck(False) # turn off bounds-checking for this function
@cython.wraparound(False)  # turn off negative index wrapping for this function
@cython.initializedcheck(False) # turn off memoryview initialization checks for this function
@cython.cdivision(True) # Disable C-division checks for this function
cpdef double sum_gaussian_kernel(const double[:,:] X1,
                                 const double[:,:] X2,
                                 const double lam_sqd) noexcept nogil:
    """
    Returns the sum of Gaussian kernel evaluations between each row of X1 
    and each row of X2
    
    Args:
      X1: Matrix of size (n1,d)
      X2: Matrix of size (n2,d)
      lam_sqd: double, squared bandwidth of the kernel exp(-||x-y||_2^2/lam^2)
    """
    
    cdef double total_sum = 0
    cdef long n1 = X1.shape[0]
    cdef long n2 = X2.shape[0]
    cdef long d = X1.shape[1]
    
    cdef long i, j
    cdef double arg
    for i in range(n1):
        for j in range(n2):
            arg = 0
            for k in range(d):
                arg += (X1[i,k]-X2[j,k])**2
            total_sum += exp(-arg/lam_sqd)
            
    return(total_sum)

@cython.boundscheck(False) # turn off bounds-checking for this function
@cython.wraparound(False)  # turn off negative index wrapping for this function
@cython.initializedcheck(False) # turn off memoryview initialization checks for this function
@cython.cdivision(True) # Disable C-division checks for this function
cpdef double sum_gaussian_kernel_same(const double[:,:] X1,
                                      const double lam_sqd) noexcept nogil:
    """
    Returns the sum of Gaussian kernel evaluations between each pair of 
    rows of X1
    
    Args:
      X1: Matrix of size (n1,d)
      lam_sqd: double, squared bandwidth of the kernel exp(-||x-y||_2^2/lam^2)
    """
    
    cdef double total_sum = 0
    cdef long n1 = X1.shape[0]
    cdef long d = X1.shape[1]
    
    cdef long i, j
    cdef double arg
    for i in range(n1):
        for j in range(i+1):
            arg = 0
            for k in range(d):
                arg += (X1[i,k]-X1[j,k])**2
            if j < i:    
                total_sum += 2*exp(-arg/lam_sqd)
            else:
                total_sum += exp(-arg/lam_sqd)
            
    return(total_sum)

@cython.boundscheck(False) # turn off bounds-checking for this function
@cython.wraparound(False)  # turn off negative index wrapping for this function
@cython.initializedcheck(False) # turn off memoryview initialization checks for this function
@cython.cdivision(True) # Disable C-division checks for this function
cpdef void sum_gaussian_kernel_by_bin(const double[:,:] X1,
                                      const double[:,:] X2,
                                      const double lam_sqd,
                                      double[:,:] K_sum) noexcept nogil:
    """
    Partitions the rows of X1 and the rows of X2 into bins of size 
    bin_size = (n1+n2) // num_bins, computes sum_gaussian_kernel for 
    each pair of bins, and stores the result in K_sum
    
    Note: Assumes that bin_size evenly divides n1 and n2
    
    Args:
      X1: Matrix of size (n1,d)
      X2: Matrix of size (n2,d)
      lam_sqd: squared bandwidth of the kernel exp(-||x-y||_2^2/lam^2)
      K_sum: Matrix of size (num_bins,num_bins) to store kernel sums
    """
    
    cdef long num_bins = K_sum.shape[0]
    cdef long n1 = X1.shape[0]
    cdef long n2 = X2.shape[0]
    cdef long bin_size = (n1+n2) // num_bins
    cdef long num_bins1 = n1 // bin_size
    cdef long num_bins2 = n2 // bin_size

    # Compute kernel sum for each pair of X1 bins
    cdef const double[:,:] bin1, bin2
    cdef long k1, k2
    cdef long bin1_start = 0
    cdef long bin1_end = bin_size
    cdef long bin2_start
    cdef long bin2_end
    for k1 in range(num_bins1):
        bin1 = X1[bin1_start:bin1_end,:]
        bin2_start = 0
        bin2_end = bin_size
        for k2 in range(k1):
            bin2 = X1[bin2_start:bin2_end,:]
            K_sum[k1,k2] = sum_gaussian_kernel(bin1,bin2,lam_sqd)
            K_sum[k2,k1] = K_sum[k1,k2]
            bin2_start = bin2_end
            bin2_end += bin_size
        K_sum[k1,k1] = sum_gaussian_kernel_same(bin1,lam_sqd)
        bin1_start = bin1_end
        bin1_end += bin_size
                    
    # Compute kernel sum for each pair of X2 bins
    bin1_start = 0
    bin1_end = bin_size
    for k1 in range(num_bins2):
        bin1 = X2[bin1_start:bin1_end,:]
        bin2_start = 0
        bin2_end = bin_size
        for k2 in range(k1):
            bin2 = X2[bin2_start:bin2_end,:]
            K_sum[num_bins1+k1,num_bins1+k2] = sum_gaussian_kernel(bin1,bin2,lam_sqd)
            K_sum[num_bins1+k2,num_bins1+k1] = K_sum[num_bins1+k1,num_bins1+k2]
            bin2_start = bin2_end
            bin2_end += bin_size
        K_sum[num_bins1+k1,num_bins1+k1] = sum_gaussian_kernel_same(bin1,lam_sqd)
        bin1_start = bin1_end
        bin1_end += bin_size
                    
    # Compute kernel sum between each pairing of one X1 and one X2 coreset
    bin1_start = 0
    bin1_end = bin_size
    for k1 in range(num_bins1):
        bin1 = X1[bin1_start:bin1_end,:]
        bin2_start = 0
        bin2_end = bin_size
        for k2 in range(num_bins2):
            bin2 = X2[bin2_start:bin2_end,:]
            K_sum[k1,num_bins1+k2] = sum_gaussian_kernel(bin1,bin2,lam_sqd)
            K_sum[num_bins1+k2,k1] = K_sum[k1,num_bins1+k2]
            bin2_start = bin2_end
            bin2_end += bin_size
        bin1_start = bin1_end
        bin1_end += bin_size
