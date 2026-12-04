"""Data generators for the Fenwick-MMD experiments."""

import numpy as np


def bump_G(u):
    u = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u)
    mask_pos = (-1.0 < u) & (u < -0.5)
    t = 4.0 * u[mask_pos] + 3.0
    out[mask_pos] = np.exp(-1.0 / (1.0 - t * t))
    mask_neg = (-0.5 < u) & (u < 0.0)
    t = 4.0 * u[mask_neg] + 1.0
    out[mask_neg] = -np.exp(-1.0 / (1.0 - t * t))
    return out


class PerturbedUniform:
    """Rejection sampler for the perturbed uniform alternative."""

    def __init__(self, d, P, s=1.0, c=None, theta=None, seed=None):
        self.d = int(d)
        self.P = int(P)
        self.s = float(s)
        self.rng = np.random.default_rng(seed)
        if self.d <= 0:
            raise ValueError("d must be positive.")
        if self.P < 0:
            raise ValueError("P must be nonnegative.")
        if c is None:
            c = {1: 2.7, 2: 7.3}.get(self.d, 1.0)
        self.c = float(c)
        if self.P == 0:
            self.theta = None
            self.envelope = 1.0
            return
        if theta is None:
            self.theta = self.rng.choice([-1.0, 1.0], size=(self.P,) * self.d)
        else:
            self.theta = np.asarray(theta, dtype=np.float64)
            expected = (self.P,) * self.d
            if self.theta.shape != expected:
                raise ValueError(f"theta must have shape {expected}, got {self.theta.shape}.")
        self.max_perturbation = self.c * (self.P ** (-self.s)) * np.exp(-self.d)
        if self.max_perturbation > 1.0 + 1e-12:
            raise ValueError("c is too large; density may be negative.")
        self.envelope = 1.0 + self.max_perturbation

    def pdf(self, u):
        u = np.asarray(u, dtype=np.float64)
        if self.d == 1:
            return_scalar = u.ndim == 0
            U = u.reshape(-1, 1)
        else:
            return_scalar = u.ndim == 1
            U = u.reshape(1, self.d) if return_scalar else u.reshape(-1, self.d)
        inside = np.all((0.0 <= U) & (U <= 1.0), axis=1)
        dens = np.zeros(U.shape[0], dtype=np.float64)
        dens[inside] = 1.0
        if self.P == 0 or not np.any(inside):
            return float(dens[0]) if return_scalar else dens
        V = U[inside]
        cell = np.floor(self.P * V).astype(np.int64)
        cell = np.clip(cell, 0, self.P - 1)
        local = self.P * V - (cell + 1)
        prod_g = np.prod(bump_G(local), axis=1)
        theta_vals = self.theta[tuple(cell[:, j] for j in range(self.d))]
        dens[inside] += self.c * (self.P ** (-self.s)) * theta_vals * prod_g
        return float(dens[0]) if return_scalar else dens

    def sample(self, n, batch_size=None):
        n = int(n)
        if n <= 0:
            return np.empty((0, self.d), dtype=np.float64)
        if self.P == 0:
            return self.rng.random((n, self.d))
        samples = []
        total = 0
        while total < n:
            remaining = n - total
            batch = max(1024, int(1.5 * remaining * self.envelope) + 1) if batch_size is None else int(batch_size)
            candidates = self.rng.random((batch, self.d))
            probs = np.clip(self.pdf(candidates) / self.envelope, 0.0, 1.0)
            accepted = candidates[self.rng.random(batch) < probs]
            if len(accepted):
                samples.append(accepted)
                total += len(accepted)
        return np.vstack(samples)[:n]


def generate_gaussian_two_sample(n=100, m=100, d=1, mean_shift=0.2, rng=None):
    rng = np.random.default_rng(rng)
    X = rng.normal(size=(int(n), int(d)))
    shift = np.zeros(int(d), dtype=np.float64)
    shift[0] = float(mean_shift)
    Y = rng.normal(loc=shift, size=(int(m), int(d)))
    return X, Y


def generate_uniform_perturbed_two_sample(n=100, m=100, d=2, P=2, s=0.3, c=None, theta=None, rng=None):
    rng = np.random.default_rng(rng)
    X = rng.random((int(n), int(d)))
    alt_seed = int(rng.integers(0, np.iinfo(np.int64).max))
    alt = PerturbedUniform(d=d, P=P, s=s, c=c, theta=theta, seed=alt_seed)
    Y = alt.sample(int(m))
    return X, Y


__all__ = [
    "PerturbedUniform",
    "bump_G",
    "generate_gaussian_two_sample",
    "generate_uniform_perturbed_two_sample",
]
