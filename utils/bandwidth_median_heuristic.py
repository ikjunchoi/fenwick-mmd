"""Pooled median-heuristic bandwidth selection."""

import numpy as np


DEFAULT_MAX_SAMPLES = 500


def _pooled_sample(X, Y, max_samples, seed):
    Z = np.vstack([X, Y])
    indices = np.arange(len(Z))
    if max_samples is not None and len(Z) > int(max_samples):
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(Z), size=int(max_samples), replace=False)
    return Z[indices], indices < len(X)


def median_heuristic_bandwidth(X, Y, metric="l2", max_samples=DEFAULT_MAX_SAMPLES, seed=0):
    """Median of pooled pairwise distances."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Z, _ = _pooled_sample(X, Y, max_samples, seed)
    if len(Z) == 0:
        raise ValueError("X and Y must contain at least one sample.")
    diff = Z[:, None, :] - Z[None, :, :]
    metric = str(metric).lower()
    if metric == "l2":
        distances = np.sqrt(np.sum(diff * diff, axis=2))
    elif metric == "l1":
        distances = np.sum(np.abs(diff), axis=2)
    else:
        raise ValueError("metric must be 'l1' or 'l2'.")

    return float(np.median(distances[np.triu_indices(len(Z))]))


def kernel_params_from_bandwidth(bandwidth, d, kernel):
    """Use Gaussian standard deviation b/sqrt(2), or Laplace inverse scale 1/b."""
    bandwidth = float(bandwidth)
    if bandwidth <= 0.0:
        raise ValueError("median heuristic bandwidth must be positive.")
    kernel = str(kernel).lower()
    if kernel == "laplace":
        values = np.full(int(d), bandwidth, dtype=np.float64)
        return {"bandwidth": bandwidth, "sigma": 1.0 / values}
    if kernel == "gaussian":
        # Local Gaussian helpers use exp(-0.5 * ||(x-y) / lambda||^2).
        values = np.full(int(d), bandwidth / np.sqrt(2.0), dtype=np.float64)
        return {"bandwidth": bandwidth, "lambdas": values}
    raise ValueError("kernel must be 'laplace' or 'gaussian'.")


def select_kernel_bandwidth(X, Y, kernel, metric="l2", max_samples=DEFAULT_MAX_SAMPLES, seed=0):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    d = X.shape[1]
    selected, is_X = _pooled_sample(X, Y, max_samples, seed)
    selection_X, selection_Y = selected[is_X], selected[~is_X]
    bandwidth = median_heuristic_bandwidth(
        selection_X, selection_Y, metric=metric, max_samples=None,
    )
    return {
        **kernel_params_from_bandwidth(bandwidth, d, kernel),
        "selection_X": selection_X,
        "selection_Y": selection_Y,
        "test_X": X,
        "test_Y": Y,
        "details": {
            "bandwidth_source": "median_heuristic",
            "metric": str(metric).lower(),
            "max_samples": max_samples,
            "selection_N_total": int(len(selected)),
            "selection_reused_for_test": True,
            "seed": int(seed),
            "median_distance": bandwidth,
        },
    }


__all__ = [
    "DEFAULT_MAX_SAMPLES",
    "kernel_params_from_bandwidth",
    "median_heuristic_bandwidth",
    "select_kernel_bandwidth",
]
