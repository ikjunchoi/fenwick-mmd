"""Utilities used by the paper experiment notebooks."""

from .common import make_label_matrix
from .data import generate_gaussian_two_sample, generate_uniform_perturbed_two_sample
from .experiment_runner import (
    MethodSpec,
    default_method_specs,
    estimate_power_vs_sample_size,
    run_method_once,
    save_result,
    select_bandwidth,
)
from .pca import pca_projection

__all__ = [
    "MethodSpec",
    "default_method_specs",
    "estimate_power_vs_sample_size",
    "generate_gaussian_two_sample",
    "generate_uniform_perturbed_two_sample",
    "make_label_matrix",
    "pca_projection",
    "run_method_once",
    "save_result",
    "select_bandwidth",
]
