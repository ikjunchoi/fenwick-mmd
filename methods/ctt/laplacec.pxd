"""Product Laplace kernel declarations used by the native Compress path."""

cdef double laplace_kernel_two_points(const double[:] X1,
                                      const double[:] X2,
                                      const double[:] sigma) noexcept nogil

cdef double laplace_kernel_one_point(const double[:] X1,
                                     const double[:] sigma) noexcept nogil
