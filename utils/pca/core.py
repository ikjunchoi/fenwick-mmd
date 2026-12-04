"""PCA helpers for the high-dimensional projected MMD experiments."""

from typing import Any, Callable, Optional

import numpy as np

from ..data import generate_uniform_perturbed_two_sample


def as_rng(random_state=None) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def generate_mean_shift_samples_UV(n, k, mean_shift=0.35, m=None, rng=None):
    """Generate latent samples where only the first coordinate is shifted."""
    rng = as_rng(rng)
    n = int(n)
    m = n if m is None else int(m)
    k = int(k)
    U = rng.normal(size=(n, k))
    V = rng.normal(size=(m, k))
    V[:, 0] += float(mean_shift)
    return U, V


def random_orthonormal_matrix(d: int, k: int, rng=None) -> np.ndarray:
    """Generate a ``d x k`` matrix with orthonormal columns."""
    rng = as_rng(rng)
    d = int(d)
    k = int(k)
    if k > d:
        raise ValueError(f"Need k <= d, got k={k}, d={d}.")
    A = rng.normal(size=(d, k))
    Q, _ = np.linalg.qr(A, mode="reduced")
    return Q[:, :k]


def check_orthonormal_columns(M, atol=1e-8):
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("M must have shape (d, k).")
    gram = M.T @ M
    target = np.eye(M.shape[1], dtype=np.float64)
    if not np.allclose(gram, target, atol=float(atol), rtol=0.0):
        raise ValueError("M must have orthonormal columns.")
    return M


def generate_samples_XY(
    U: np.ndarray,
    V: np.ndarray,
    *,
    d: Optional[int] = None,
    M: Optional[np.ndarray] = None,
    noise_scale: float = 0.1,
    noise_sampler: Optional[Callable[[np.random.Generator, int, int], np.ndarray]] = None,
    random_state=None,
):
    """Embed latent samples into a high-dimensional noisy subspace.

    Implements the PCA experiment model

        x_i = M u_i + xi_i,
        y_i = M v_i + xi'_i.

    ``U`` and ``V`` may have different numbers of rows, but their latent
    dimension must match.
    """
    rng = as_rng(random_state)
    U = np.asarray(U, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if U.ndim != 2 or V.ndim != 2 or U.shape[1] != V.shape[1]:
        raise ValueError("U and V must be 2D arrays with the same latent dimension.")

    n, k = U.shape
    m = V.shape[0]
    if M is None:
        if d is None:
            raise ValueError("Provide d if M is not provided.")
        M = random_orthonormal_matrix(d=d, k=k, rng=rng)
    else:
        M = check_orthonormal_columns(M)
        d_M, k_M = M.shape
        if k_M != k:
            raise ValueError(f"M has {k_M} columns, but U,V have latent dimension k={k}.")
        if d is not None and int(d) != d_M:
            raise ValueError(f"Provided d={d}, but M has ambient dimension d={d_M}.")
        d = d_M

    d = int(d)
    if noise_sampler is None:
        xi = rng.normal(loc=0.0, scale=float(noise_scale), size=(n, d))
        xi_prime = rng.normal(loc=0.0, scale=float(noise_scale), size=(m, d))
    else:
        xi = np.asarray(noise_sampler(rng, n, d), dtype=np.float64)
        xi_prime = np.asarray(noise_sampler(rng, m, d), dtype=np.float64)
        if xi.shape != (n, d) or xi_prime.shape != (m, d):
            raise ValueError("noise_sampler must return arrays of shape (num_samples, d).")

    X = U @ M.T + xi
    Y = V @ M.T + xi_prime
    return X, Y, M


def pca_projection(
    X: np.ndarray,
    Y: np.ndarray,
    k: int,
    *,
    sample_split: bool = False,
    pca_fraction: float = 0.5,
    project_all: bool = True,
    center: bool = False,
    random_state=None,
) -> dict[str, Any]:
    """Project two samples onto the top pooled PCA directions.

    With ``center=False``, the PCA directions are learned
    from centered pooled data, but the returned projections are ``X @ Mhat`` and
    ``Y @ Mhat``.  Set ``center=True`` to return centered PCA coordinates.
    """
    rng = as_rng(random_state)
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must be arrays of shape (n, d) and (m, d).")

    n, d = X.shape
    m = Y.shape[0]
    k = int(k)
    if not (1 <= k <= d):
        raise ValueError(f"k must satisfy 1 <= k <= d; got k={k}, d={d}.")

    pca_n = min(n, m)
    all_x_idx = np.arange(n)
    all_y_idx = np.arange(m)
    if sample_split:
        if not (0.0 < pca_fraction < 1.0):
            raise ValueError("With sample_split=True, pca_fraction must be in (0, 1).")
        pca_size = int(round(float(pca_fraction) * pca_n))
        pca_size = max(1, min(pca_size, pca_n - 1))
        perm_x = rng.permutation(n)
        perm_y = rng.permutation(m)
        pca_x_idx = np.sort(perm_x[:pca_size])
        pca_y_idx = np.sort(perm_y[:pca_size])
        test_x_idx = np.sort(perm_x[pca_size:])
        test_y_idx = np.sort(perm_y[pca_size:])
    else:
        pca_x_idx = all_x_idx
        pca_y_idx = all_y_idx
        test_x_idx = all_x_idx
        test_y_idx = all_y_idx

    Z_pca = np.vstack([X[pca_x_idx], Y[pca_y_idx]])
    mean = Z_pca.mean(axis=0)
    Zc = Z_pca - mean
    cov = (Zc.T @ Zc) / Zc.shape[0]

    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    Mhat = eigvecs[:, order[:k]]
    top_eigvals = eigvals[order[:k]]

    for j in range(k):
        pivot = int(np.argmax(np.abs(Mhat[:, j])))
        if Mhat[pivot, j] < 0:
            Mhat[:, j] *= -1.0

    proj_x_idx = all_x_idx if project_all else test_x_idx
    proj_y_idx = all_y_idx if project_all else test_y_idx
    if center:
        X_proj = (X[proj_x_idx] - mean) @ Mhat
        Y_proj = (Y[proj_y_idx] - mean) @ Mhat
    else:
        X_proj = X[proj_x_idx] @ Mhat
        Y_proj = Y[proj_y_idx] @ Mhat

    return {
        "X_proj": X_proj,
        "Y_proj": Y_proj,
        "Mhat": Mhat,
        "mean": mean,
        "eigenvalues": top_eigvals,
        "pca_x_indices": pca_x_idx,
        "pca_y_indices": pca_y_idx,
        "test_x_indices": test_x_idx,
        "test_y_indices": test_y_idx,
        "projected_x_indices": proj_x_idx,
        "projected_y_indices": proj_y_idx,
        "pca_indices": pca_x_idx,
        "test_indices": test_x_idx,
        "projected_indices": proj_x_idx,
    }


def generate_pca_gaussian_mean_shift_two_sample(
    n=100,
    m=100,
    latent_dim=2,
    ambient_dim=100,
    project_dim=None,
    mean_shift=0.35,
    noise_scale=0.1,
    rng=None,
    M=None,
    pca_kwargs=None,
):
    """Generate high-dimensional Gaussian mean-shift data and PCA-project it."""
    rng = as_rng(rng)
    project_dim = int(latent_dim if project_dim is None else project_dim)
    U, V = generate_mean_shift_samples_UV(
        n=n,
        m=m,
        k=latent_dim,
        mean_shift=mean_shift,
        rng=rng,
    )
    X, Y, M_used = generate_samples_XY(
        U,
        V,
        d=ambient_dim,
        M=M,
        noise_scale=noise_scale,
        random_state=rng,
    )
    out = pca_projection(X, Y, k=project_dim, **(pca_kwargs or {}))
    out["X"] = X
    out["Y"] = Y
    out["M"] = M_used
    return out


def generate_pca_perturbed_uniform_two_sample(
    n=100,
    m=100,
    latent_dim=2,
    ambient_dim=50,
    project_dim=None,
    P=2,
    s=0.3,
    c=None,
    theta=None,
    noise_scale=0.02,
    rng=None,
    M=None,
    pca_kwargs=None,
):
    """Generate high-dimensional perturbed-uniform data and PCA-project it."""
    rng = as_rng(rng)
    project_dim = int(latent_dim if project_dim is None else project_dim)
    U, V = generate_uniform_perturbed_two_sample(
        n=n,
        m=m,
        d=latent_dim,
        P=P,
        s=s,
        c=c,
        theta=theta,
        rng=rng,
    )
    X, Y, M_used = generate_samples_XY(
        U,
        V,
        d=ambient_dim,
        M=M,
        noise_scale=noise_scale,
        random_state=rng,
    )
    out = pca_projection(X, Y, k=project_dim, **(pca_kwargs or {}))
    out["X"] = X
    out["Y"] = Y
    out["M"] = M_used
    return out


__all__ = ['generate_pca_gaussian_mean_shift_two_sample', 'generate_pca_perturbed_uniform_two_sample', 'pca_projection']
