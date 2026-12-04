"""Laplace-mixture approximation of Gaussian kernels.

For a supplied expansion budget M, an unspecified Delta is selected by
minimizing the one-dimensional supremum error

    sup_r |exp(-r^2 / 2) - sum_j w_j exp(-sigma_j r)|.

If M is unspecified, eps determines Delta and the expansion budget.
"""

from functools import lru_cache

import numpy as np


DEFAULT_R_MAX = 20.0
DEFAULT_GRID_SIZE = 4097
DEFAULT_DELTA_BOUNDS = (0.2, 2.0)
DEFAULT_COARSE_SIZE = 361
DEFAULT_REFINE_SIZE = 401


def coordinate_bandwidths(lambdas, d, name="lambdas"):
    lambdas = np.asarray(lambdas, dtype=np.float64)
    if lambdas.ndim == 0 or lambdas.size == 1:
        value = float(lambdas.ravel()[0])
        if value <= 0.0:
            raise ValueError(f"{name} entries must be positive.")
        return np.full(int(d), value, dtype=np.float64)

    lambdas = lambdas.ravel()
    if lambdas.shape != (int(d),):
        raise ValueError(f"{name} must be scalar or shape ({int(d)},), got {lambdas.shape}.")
    if np.any(lambdas <= 0.0):
        raise ValueError(f"{name} entries must be positive.")
    return lambdas


def _laplace_gaussian_params_from_delta(M, Delta):
    M = int(M)
    Delta = float(Delta)
    if M < 0:
        raise ValueError("M must be nonnegative.")
    if Delta <= 0.0:
        raise ValueError("Delta must be positive.")

    a = np.pi / (4.0 * Delta)
    js = np.arange(-M, M + 1)
    z = a + 1j * js * Delta
    sigmas = np.sqrt(2.0) * z
    weights = Delta / np.sqrt(np.pi) * np.exp(z**2)
    return weights, sigmas


def gaussian_laplace_1d_values(r, M, Delta):
    r = np.asarray(r, dtype=np.float64)
    weights, sigmas = _laplace_gaussian_params_from_delta(M, Delta)
    values = np.sum(weights[:, None] * np.exp(-sigmas[:, None] * r[None, :]), axis=0)
    return real_array_if_close(values, rtol=1e-6)


def gaussian_laplace_sup_error(M, Delta, r_max=DEFAULT_R_MAX, grid_size=DEFAULT_GRID_SIZE):
    r = np.linspace(0.0, float(r_max), int(grid_size), dtype=np.float64)
    exact = np.exp(-0.5 * r * r)
    approx = gaussian_laplace_1d_values(r, M=M, Delta=Delta)
    return float(np.max(np.abs(approx - exact)))


@lru_cache(maxsize=None)
def optimized_delta_for_M(
    M,
    r_max=DEFAULT_R_MAX,
    grid_size=DEFAULT_GRID_SIZE,
    delta_min=DEFAULT_DELTA_BOUNDS[0],
    delta_max=DEFAULT_DELTA_BOUNDS[1],
    coarse_size=DEFAULT_COARSE_SIZE,
    refine_size=DEFAULT_REFINE_SIZE,
):
    """Return the deterministic numerical minimizer of the 1D sup error.

    The search is deliberately dependency-free: a coarse grid brackets a good
    candidate and a local dense refinement finishes the solve.  This is cheap
    for the small ``M`` values used by the experiments and is cached by ``M``.
    """
    M = int(M)
    if M < 0:
        raise ValueError("M must be nonnegative.")
    delta_min = float(delta_min)
    delta_max = float(delta_max)
    if not (0.0 < delta_min < delta_max):
        raise ValueError("Require 0 < delta_min < delta_max.")

    coarse = np.linspace(delta_min, delta_max, int(coarse_size), dtype=np.float64)
    errors = np.array(
        [
            gaussian_laplace_sup_error(M, Delta, r_max=r_max, grid_size=grid_size)
            for Delta in coarse
        ],
        dtype=np.float64,
    )
    best_idx = int(np.argmin(errors))
    step = (delta_max - delta_min) / max(1, int(coarse_size) - 1)
    lo = max(delta_min, float(coarse[best_idx]) - 2.0 * step)
    hi = min(delta_max, float(coarse[best_idx]) + 2.0 * step)

    refine = np.linspace(lo, hi, int(refine_size), dtype=np.float64)
    refine_errors = np.array(
        [
            gaussian_laplace_sup_error(M, Delta, r_max=r_max, grid_size=grid_size)
            for Delta in refine
        ],
        dtype=np.float64,
    )
    return float(refine[int(np.argmin(refine_errors))])


def precompute_laplace_gaussian_params(eps=1e-9, Delta=None, M=None):
    if M is None:
        if Delta is None:
            Delta = np.pi / np.sqrt(2.0 * np.log(1.0 / eps))
        M = int(np.ceil(3.0 * np.pi / (4.0 * float(Delta) ** 2)))
    elif Delta is None:
        Delta = optimized_delta_for_M(int(M))

    return _laplace_gaussian_params_from_delta(M, Delta)


def precompute_laplace_gaussian_kernel_params(
    lambdas,
    d=None,
    eps=1e-9,
    Delta=None,
    M=None,
    normalized=False,
):
    if d is None:
        lambdas = np.asarray(lambdas, dtype=np.float64)
        d = 1 if lambdas.ndim == 0 else lambdas.size
    lambdas = coordinate_bandwidths(lambdas, d)

    base_weights, base_sigmas = precompute_laplace_gaussian_params(
        eps=eps,
        Delta=Delta,
        M=M,
    )
    params = np.empty((int(d), len(base_weights), 2), dtype=np.complex128)
    for j, lam in enumerate(lambdas):
        coord_weights = base_weights.copy()
        if normalized:
            coord_weights = coord_weights / (np.sqrt(2.0 * np.pi) * lam)
        params[j, :, 0] = coord_weights
        params[j, :, 1] = base_sigmas / lam
    return params


def tensor_laplace_components(params, drop_tol=0.0, max_components=None):
    params = np.asarray(params, dtype=np.complex128)
    if params.ndim != 3 or params.shape[2] != 2:
        raise ValueError("params must have shape (d, L, 2).")

    d, L, _ = params.shape
    total_components = int(L**d)
    if max_components is not None and total_components > int(max_components):
        raise ValueError(
            f"The tensor expansion has L^d = {L}^{d} = {total_components} components, "
            f"which exceeds max_components={int(max_components)}."
        )

    multi = np.indices((L,) * d).reshape(d, -1).T
    coord = np.arange(d)[None, :]
    weights = np.prod(params[coord, multi, 0], axis=1)
    sigmas = params[coord, multi, 1]

    if drop_tol > 0.0:
        keep = np.abs(weights) > float(drop_tol)
        weights = weights[keep]
        sigmas = sigmas[keep]
        multi = multi[keep]
        if weights.size == 0:
            raise ValueError("drop_tol removed all Gaussian Laplace components.")

    return weights, sigmas, multi


def gaussian_laplace_components(
    lambdas,
    d,
    eps=1e-9,
    Delta=None,
    M=None,
    drop_tol=0.0,
    max_components=None,
    normalized=False,
):
    params = precompute_laplace_gaussian_kernel_params(
        lambdas,
        d=d,
        eps=eps,
        Delta=Delta,
        M=M,
        normalized=normalized,
    )
    weights, sigmas, multi = tensor_laplace_components(
        params,
        drop_tol=drop_tol,
        max_components=max_components,
    )
    return weights, sigmas, multi, params


def real_array_if_close(values, rtol=1e-8):
    values = np.real_if_close(values, tol=1000)
    if np.iscomplexobj(values):
        imag = np.max(np.abs(np.imag(values))) if np.size(values) else 0.0
        real = np.max(np.abs(np.real(values))) if np.size(values) else 0.0
        if imag > float(rtol) * max(1.0, real):
            raise FloatingPointError(
                f"Gaussian approximation returned non-negligible imaginary part {imag}."
            )
        values = np.real(values)
    return np.asarray(values, dtype=np.float64)


__all__ = ['coordinate_bandwidths', 'gaussian_laplace_1d_values', 'gaussian_laplace_components', 'gaussian_laplace_sup_error', 'optimized_delta_for_M', 'precompute_laplace_gaussian_kernel_params', 'precompute_laplace_gaussian_params', 'real_array_if_close', 'tensor_laplace_components']
