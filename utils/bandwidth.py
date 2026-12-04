"""Convert fixed or max-ratio bandwidths to method kernel parameters."""

import numpy as np


def kernel_params_from_bandwidth(bandwidth, d, kernel):
    bandwidth = float(bandwidth)
    if bandwidth <= 0.0:
        raise ValueError("bandwidth must be positive.")
    values = np.full(int(d), bandwidth, dtype=np.float64)
    kernel = str(kernel).lower()
    if kernel == "laplace":
        return {"bandwidth": bandwidth, "sigma": 1.0 / values}
    if kernel == "gaussian":
        return {"bandwidth": bandwidth, "lambdas": values}
    raise ValueError("kernel must be 'laplace' or 'gaussian'.")


__all__ = ["kernel_params_from_bandwidth"]
