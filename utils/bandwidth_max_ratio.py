"""Max-ratio bandwidth selection from Gretton et al. (NeurIPS 2012).

Each candidate bandwidth defines one base kernel.  On an independent
selection sample, the selected candidate maximizes

    eta_hat / sqrt(Q_hat_uu + regularization),

where ``eta_hat`` is the linear-time MMD-squared estimate from Eq. (4) and
``Q_hat_uu`` is the paired-difference variance estimate printed in Eq. (7).
The test sample is disjoint from the labeled selection sample. The selected
bandwidth is held fixed for all label permutations.

The experiment grid contains 41 bandwidths from 2**(-5) to 2**15, with adjacent
candidates differing by sqrt(2). Applying the same criterion to the
product-Laplace kernel is a local extension; the paper itself reports Gaussian
base kernels for this experiment.
"""

import numpy as np

from .bandwidth import kernel_params_from_bandwidth


DEFAULT_GRID_SIZE = 41
DEFAULT_GRID_LOW = -5.0
DEFAULT_GRID_HIGH = 15.0
DEFAULT_REGULARIZATION = 1e-5


def _as_two_dimensional_samples(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must both be two-dimensional arrays.")
    if X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must have the same number of features.")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        raise ValueError("X and Y must contain only finite values.")
    return X, Y


def make_max_ratio_bandwidth_grid(
    num=DEFAULT_GRID_SIZE,
    low=DEFAULT_GRID_LOW,
    high=DEFAULT_GRID_HIGH,
):
    """Return the absolute power-of-two grid ``2**linspace(low, high, num)``."""
    num = int(num)
    low = float(low)
    high = float(high)
    if num < 1:
        raise ValueError("num must be at least 1.")
    if not np.isfinite(low) or not np.isfinite(high) or low > high:
        raise ValueError("low and high must be finite with low <= high.")
    exponents = np.linspace(low, high, num, dtype=np.float64)
    bandwidths = np.exp2(exponents)
    if not np.all(np.isfinite(bandwidths)) or np.any(bandwidths <= 0.0):
        raise ValueError("The requested exponent range gives invalid bandwidths.")
    return bandwidths, exponents


def split_selection_test(X, Y, selection_frac=0.5, seed=0):
    """Split X and Y separately into independent selection and test samples."""
    X, Y = _as_two_dimensional_samples(X, Y)
    selection_frac = float(selection_frac)
    if not 0.0 < selection_frac < 1.0:
        raise ValueError("selection_frac must lie strictly between 0 and 1.")

    n = min(len(X), len(Y))
    selection_n = int(selection_frac * n)
    test_n = n - selection_n
    if selection_n < 4:
        raise ValueError(
            "max_ratio needs at least four selection observations per distribution."
        )
    if test_n < 2:
        raise ValueError(
            "max_ratio needs at least two held-out test observations per distribution."
        )

    rng = np.random.default_rng(seed)
    indices_X = rng.permutation(n)
    indices_Y = rng.permutation(n)
    return (
        X[indices_X[:selection_n]],
        X[indices_X[selection_n:]],
        Y[indices_Y[:selection_n]],
        Y[indices_Y[selection_n:]],
    )


def gaussian_kernel_rows_for_max_ratio(A, B, bandwidth):
    """Isotropic Gaussian rows matching ``utils.kernels.gaussian_kernel_rows``."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    squared_distance = np.sum((A - B) ** 2, axis=1)
    return np.exp(-0.5 * squared_distance / float(bandwidth) ** 2)


def product_laplace_kernel_rows_for_max_ratio(A, B, bandwidth):
    """Product-Laplace rows matching the kernels used by the MMD methods."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    l1_distance = np.sum(np.abs(A - B), axis=1)
    return np.exp(-l1_distance / float(bandwidth))


def _kernel_rows_for_name(kernel):
    kernel = str(kernel).lower()
    if kernel == "gaussian":
        return gaussian_kernel_rows_for_max_ratio
    if kernel == "laplace":
        return product_laplace_kernel_rows_for_max_ratio
    raise ValueError("kernel must be 'laplace' or 'gaussian'.")


def linear_mmd_summands_max_ratio(X, Y, kernel, bandwidth):
    """Compute Eq. (4) summands after trimming to a multiple of four samples."""
    X, Y = _as_two_dimensional_samples(X, Y)
    usable_n = min(len(X), len(Y))
    usable_n -= usable_n % 4
    if usable_n < 4:
        raise ValueError(
            "At least four observations per distribution are needed for max_ratio."
        )
    X = X[:usable_n]
    Y = Y[:usable_n]
    kernel_rows = _kernel_rows_for_name(kernel)
    return (
        kernel_rows(X[0::2], X[1::2], bandwidth)
        + kernel_rows(Y[0::2], Y[1::2], bandwidth)
        - kernel_rows(X[0::2], Y[1::2], bandwidth)
        - kernel_rows(X[1::2], Y[0::2], bandwidth)
    )


def max_ratio_statistics(h, regularization=DEFAULT_REGULARIZATION):
    """Return the paper's signal, printed Eq. (7) variance, and ratio.

    Eq. (7) pairs consecutive linear-MMD summands and uses
    ``(4 / m) * sum((h[0::2] - h[1::2])**2)``.  Here ``m=2*len(h)``,
    so the expression is the mean squared paired difference.
    """
    h = np.asarray(h, dtype=np.float64).reshape(-1)
    regularization = float(regularization)
    if len(h) < 2 or len(h) % 2:
        raise ValueError("h must contain a positive even number of summands.")
    if not np.all(np.isfinite(h)):
        raise ValueError("h must contain only finite values.")
    if not np.isfinite(regularization) or regularization <= 0.0:
        raise ValueError("regularization must be finite and strictly positive.")

    eta_hat = float(np.mean(h))
    differences = h[0::2] - h[1::2]
    variance_hat = float(np.mean(differences * differences))
    regularized_sigma_hat = float(np.sqrt(variance_hat + regularization))
    score = float(eta_hat / regularized_sigma_hat)
    return {
        "score": score,
        "eta_hat": eta_hat,
        "variance_hat": variance_hat,
        "regularized_sigma_hat": regularized_sigma_hat,
        "num_h_summands": int(len(h)),
        "num_variance_pairs": int(len(differences)),
    }


def evaluate_max_ratio_grid(
    X,
    Y,
    kernel,
    bandwidth_grid,
    regularization=DEFAULT_REGULARIZATION,
    exponents=None,
):
    """Evaluate all candidate base kernels and return their score records."""
    X, Y = _as_two_dimensional_samples(X, Y)
    kernel = str(kernel).lower()
    _kernel_rows_for_name(kernel)
    bandwidth_grid = np.asarray(bandwidth_grid, dtype=np.float64).reshape(-1)
    if (
        len(bandwidth_grid) == 0
        or not np.all(np.isfinite(bandwidth_grid))
        or np.any(bandwidth_grid <= 0.0)
    ):
        raise ValueError("bandwidth_grid must contain finite positive values.")

    if exponents is None:
        exponents = np.log2(bandwidth_grid)
    else:
        exponents = np.asarray(exponents, dtype=np.float64).reshape(-1)
        if exponents.shape != bandwidth_grid.shape:
            raise ValueError("exponents and bandwidth_grid must have equal lengths.")

    records = []
    for index, (bandwidth, exponent) in enumerate(
        zip(bandwidth_grid, exponents)
    ):
        h = linear_mmd_summands_max_ratio(
            X,
            Y,
            kernel=kernel,
            bandwidth=bandwidth,
        )
        record = max_ratio_statistics(h, regularization=regularization)
        record.update(
            {
                "grid_index": int(index),
                "exponent": float(exponent),
                "bandwidth": float(bandwidth),
            }
        )
        records.append(record)
    return records


def select_kernel_bandwidth(
    X,
    Y,
    kernel,
    num=DEFAULT_GRID_SIZE,
    low=DEFAULT_GRID_LOW,
    high=DEFAULT_GRID_HIGH,
    selection_frac=0.5,
    seed=0,
    regularization=DEFAULT_REGULARIZATION,
):
    """Select a single bandwidth by the paper's max-ratio criterion."""
    kernel = str(kernel).lower()
    _kernel_rows_for_name(kernel)
    selection_X, test_X, selection_Y, test_Y = split_selection_test(
        X, Y, selection_frac=selection_frac, seed=seed,
    )
    bandwidth_grid, exponents = make_max_ratio_bandwidth_grid(
        num=num,
        low=low,
        high=high,
    )
    candidates = evaluate_max_ratio_grid(
        selection_X,
        selection_Y,
        kernel=kernel,
        bandwidth_grid=bandwidth_grid,
        regularization=regularization,
        exponents=exponents,
    )
    selected = max(candidates, key=lambda record: record["score"])
    selected_index = int(selected["grid_index"])
    bandwidth = float(selected["bandwidth"])
    usable_selection_n = 4 * int(selected["num_variance_pairs"])
    details = {
        "bandwidth_source": "max_ratio",
        "kernel": kernel,
        "objective": "eta_hat / sqrt(variance_hat + regularization)",
        "signal_estimator": "linear_time_mmd_squared_eq4",
        "variance_estimator": "paired_difference_printed_eq7",
        "grid_kind": "absolute_power_of_two",
        "grid_size": int(len(bandwidth_grid)),
        "grid_low": float(low),
        "grid_high": float(high),
        "bandwidth_grid": bandwidth_grid,
        "bandwidth_exponents": exponents,
        "candidates": candidates,
        "selected": dict(selected),
        "selected_index": selected_index,
        "selected_score": float(selected["score"]),
        "selected_at_grid_boundary": bool(
            selected_index in {0, len(bandwidth_grid) - 1}
        ),
        "regularization": float(regularization),
        "selection_frac": float(selection_frac),
        "max_samples": None,
        "selection_N_total": int(len(selection_X) + len(selection_Y)),
        "selection_reused_for_test": False,
        "reselect_per_permutation": False,
        "seed": int(seed),
        "selection_n": int(len(selection_X)),
        "usable_selection_n": usable_selection_n,
        "test_n": int(len(test_X)),
    }
    return {
        **kernel_params_from_bandwidth(
            bandwidth,
            selection_X.shape[1],
            kernel,
        ),
        "selection_X": selection_X,
        "selection_Y": selection_Y,
        "test_X": test_X,
        "test_Y": test_Y,
        "details": details,
    }


__all__ = [
    "DEFAULT_GRID_HIGH",
    "DEFAULT_GRID_LOW",
    "DEFAULT_GRID_SIZE",
    "DEFAULT_REGULARIZATION",
    "evaluate_max_ratio_grid",
    "gaussian_kernel_rows_for_max_ratio",
    "linear_mmd_summands_max_ratio",
    "make_max_ratio_bandwidth_grid",
    "max_ratio_statistics",
    "product_laplace_kernel_rows_for_max_ratio",
    "select_kernel_bandwidth",
    "split_selection_test",
]
