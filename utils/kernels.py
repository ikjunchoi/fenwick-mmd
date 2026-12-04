"""Coordinate bandwidth validation shared by the Cython methods."""

import numpy as np


def bandwidth_vector(value, d, name="bandwidth"):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 0 or value.size == 1:
        out = np.full(int(d), float(value.ravel()[0]), dtype=np.float64)
    else:
        out = value.ravel()
    if out.shape != (int(d),):
        raise ValueError(f"{name} must be scalar or shape ({int(d)},), got {out.shape}.")
    if np.any(out <= 0.0):
        raise ValueError(f"{name} entries must be positive.")
    return out


__all__ = ["bandwidth_vector"]
