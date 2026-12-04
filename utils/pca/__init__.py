"""PCA utilities for the high-dimensional MMD experiments."""

from .core import (
    generate_pca_gaussian_mean_shift_two_sample,
    generate_pca_perturbed_uniform_two_sample,
    pca_projection,
)

__all__ = [
    "generate_pca_gaussian_mean_shift_two_sample",
    "generate_pca_perturbed_uniform_two_sample",
    "pca_projection",
]
