"""Cython random Fourier feature MMD permutation test."""

import numpy as np

from methods.rff import core as _core
from methods._cython_utils import kernel_parameters
from utils.common import make_label_matrix, permutation_reject


def _statistic_code(stat_type):
    stat_type = str(stat_type).upper()
    if stat_type == "U":
        return stat_type, 0
    if stat_type == "V":
        return stat_type, 1
    raise ValueError("stat_type must be 'U' or 'V'.")


class RFFMMDPreprocessor:
    def __init__(
        self,
        Z,
        kernel="gaussian",
        sigma=None,
        lambdas=None,
        num_features=100,
        random_state=0,
        stat_type="U",
    ):
        self.Z = np.ascontiguousarray(Z, dtype=np.float64)
        if self.Z.ndim != 2:
            raise ValueError("Z must be a 2D array.")
        self.num_features = int(num_features)
        if self.num_features < 1:
            raise ValueError("num_features must be at least 1.")
        self.stat_type, self.statistic_code = _statistic_code(stat_type)
        self.random_state = random_state
        self.kernel, self.kernel_code, self.bandwidth = kernel_parameters(
            kernel, self.Z.shape[1], sigma=sigma, lambdas=lambdas
        )

        rng = np.random.default_rng(random_state)
        if self.kernel == "gaussian":
            omegas = rng.normal(size=(self.num_features, self.Z.shape[1]))
            omegas /= self.bandwidth[None, :]
        else:
            omegas = rng.standard_cauchy(
                size=(self.num_features, self.Z.shape[1])
            )
            omegas *= self.bandwidth[None, :]
        self.omegas = np.ascontiguousarray(omegas, dtype=np.float64)
        self.features = _core.feature_matrix(self.Z, self.omegas)
        self.features = np.ascontiguousarray(self.features, dtype=np.float64)

    def _validate_labels(self, H, n, m):
        H = np.ascontiguousarray(H, dtype=np.uint8)
        if H.ndim != 2 or H.shape[1] != self.Z.shape[0]:
            raise ValueError(
                "H must be a 2D label matrix with one column per row of Z."
            )
        if H.shape[0] == 0:
            raise ValueError("H must contain at least one label row.")
        if int(n) + int(m) != self.Z.shape[0]:
            raise ValueError("n + m must equal the number of rows in Z.")
        if np.any(H.sum(axis=1) != int(n)):
            raise ValueError("Every row of H must assign exactly n samples to group A.")
        if self.stat_type == "U" and (int(n) < 2 or int(m) < 2):
            raise ValueError("RFF U-statistic needs at least two samples per group.")
        if int(n) < 1 or int(m) < 1:
            raise ValueError("Each group must contain at least one sample.")
        return H

    def mmd_permutations(self, H, n, m, **kwargs):
        H = self._validate_labels(H, n, m)
        stats = _core.permutation_stats(
            self.features,
            H,
            int(n),
            int(m),
            self.statistic_code,
        )
        return stats, {
            "preprocessor": self,
            "num_features": self.num_features,
            "feature_dimension": 2 * self.num_features,
            "permutation_implementation": "serial_feature_sums",
            "random_state": self.random_state,
            "stat_type": self.stat_type,
            "backend": "cy",
        }

    def memory_bytes(self):
        return {
            "omegas_bytes": int(self.omegas.nbytes),
            "features_bytes": int(self.features.nbytes),
        }


def permutation_stats(
    X,
    Y,
    H,
    kernel="gaussian",
    sigma=None,
    lambdas=None,
    num_features=100,
    random_state=0,
    stat_type="U",
):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    pre = RFFMMDPreprocessor(
        np.vstack([X, Y]),
        kernel=kernel,
        sigma=sigma,
        lambdas=lambdas,
        num_features=num_features,
        random_state=random_state,
        stat_type=stat_type,
    )
    return pre.mmd_permutations(H, len(X), len(Y))[0]


def mmdtest(
    X,
    Y,
    H=None,
    B=199,
    alpha=0.05,
    seed=0,
    kernel="gaussian",
    sigma=None,
    lambdas=None,
    num_features=100,
    feature_seed=None,
    stat_type="U",
    return_values=False,
):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    H = (
        make_label_matrix(len(X), len(Y), B, rng=seed)
        if H is None
        else np.asarray(H, dtype=bool)
    )
    stats = permutation_stats(
        X,
        Y,
        H,
        kernel=kernel,
        sigma=sigma,
        lambdas=lambdas,
        num_features=num_features,
        random_state=seed if feature_seed is None else feature_seed,
        stat_type=stat_type,
    )
    reject, threshold, pvalue = permutation_reject(stats, alpha=alpha)
    if return_values:
        return int(reject), float(stats[0]), pvalue, threshold, stats
    return int(reject)


__all__ = ["RFFMMDPreprocessor", "mmdtest", "permutation_stats"]
