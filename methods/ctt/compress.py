"""Recursive Compress with symmetrized target kernel thinning for CTT.

Adapted from Goodpoints; see SOURCE.txt and LICENSE.
"""
import numpy as np
from . import compressc


def compress_kt(X, kernel_type, k_params=np.ones(1), g=0, num_bins=1, 
                delta=0.5, skip_swap=False, seed=None):
    """Returns coreset of size min(n', 2^g sqrt(n' * num_bins)) as row indices 
    into X. Here n' = num_bins times the largest power of 4 less than or equal 
    to n / num_bins. The coreset is obtained by dividing the rows of X into 
    num_bins consecutive bins, running Compress(g) on each bin with the 
    specified kernel and Halve = symmetrized target kernel thinning, and 
    concatenating the resulting per-bin coresets.

    Note: When n / num_bins is not a power of 4, the code reduces the index 
      count to n' by standard thinning (i.e., by selecting every t-th index) 
      backward from the end prior to running Compress.
        
    Args:
      X: Input sequence of sample points with shape (n, d)
      kernel_type: Byte string name of kernel to use:
        b"gaussian" for sum-of-Gaussians kernel 
          sum_j exp(-||x-y||_2^2/k_params[j]);
        b"laplace" for product Laplace with scalar or per-axis inverse bandwidths
      k_params: Double array of kernel parameters
      g: Oversampling parameter, a nonnegative integer
      num_bins: Number of bins, a positive integer <= n
      lam_sqd: Double array of squared Gaussian kernel bandwidths to compute
        the sum-of-Gaussians kernel k(x,y) = sum_j exp(-||x-y||_2^2/lam_sqd[j])
      delta: Failure probability parameter for kernel thinning
      skip_swap: Skip KT-SWAP step of KT?
      seed: Nonnegative integer seed to initialize a random number 
        generator or None to set no seed
    """
    # If the n // num_bins is not a power of 4, thin down to the nearest 
    # power of 4 using standard thinning (i.e., by retaining every t-th index)
    n = X.shape[0]
    n_per_bin = n / num_bins
    nearest_pow_four = largest_power_of_four(int(n_per_bin))
    if nearest_pow_four != n_per_bin:
        # Thin backwards from the end
        new_n = nearest_pow_four*num_bins
        input_indices = np.linspace(n-1, 0, new_n, dtype=int)[::-1]
        X = X[input_indices]
        n = new_n
    else:
        input_indices = None

    # Compress returns every retained point when the requested per-bin
    # coreset is at least the bin size.  Decide this with integer exponents
    # before the native base_size = 4**(g + 1) can overflow a C long.
    if g >= (nearest_pow_four.bit_length() - 1) // 2:
        return np.arange(n, dtype=np.int64) if input_indices is None else input_indices
    
    # Allocate array for storing coreset indices
    coreset_size = min(n, int(np.sqrt(n * num_bins)*(2**g)))    
    output_indices = np.empty(coreset_size, dtype=np.int64)
    
    # Run Compress on each bin
    if np.isscalar(k_params):
        k_params = np.array([k_params], dtype=np.double)
    if seed is None:
        # Pass negative seed value to indicate no seed should be set
        seed = -1
    compressc.compress(X, g, num_bins, kernel_type, k_params, delta, 
                       skip_swap, seed, output_indices)
    if input_indices is None:
        return output_indices
    else:
        # Return indices into the original matrix X
        return input_indices[output_indices]


def largest_power_of_four(n):
    """Returns largest power of four less than or equal to n
    """
    return 4**( (n.bit_length() - 1 )//2)
