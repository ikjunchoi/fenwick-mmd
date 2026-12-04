"""Nyström MMD preparation and permutation-test API."""

import numpy as np

from methods._cython_utils import kernel_parameters
from . import core

permutation_decision = core.permutation_decision
IMPLEMENTATION = "reference_features_serial_permutations_v3"


class NystromMMDPreprocessor:
    """Select pooled landmarks once and construct the reference Nyström features."""

    def __init__(self, Z, kernel="gaussian", sigma=None, lambdas=None,
                 num_landmarks=20, landmark_method="uniform", random_state=0,
                 singular_value_floor=1e-12):
        self.Z = np.ascontiguousarray(Z, dtype=np.float64)
        if self.Z.ndim != 2 or self.Z.shape[0] < 2 or self.Z.shape[1] < 1:
            raise ValueError("Z must have at least two rows and one dimension.")
        if not np.all(np.isfinite(self.Z)):
            raise ValueError("Z must contain only finite values.")
        self.requested_num_landmarks = int(num_landmarks)
        if self.requested_num_landmarks < 1:
            raise ValueError("num_landmarks must be at least 1.")
        self.num_landmarks = min(self.requested_num_landmarks, len(self.Z))
        self.requested_landmark_method = str(landmark_method).lower()
        self.landmark_method = self.requested_landmark_method
        if self.landmark_method == "rlss":
            self.landmark_method = "akrls"
        if self.landmark_method not in {"uniform", "akrls"}:
            raise ValueError("landmark_method must be 'uniform', 'akrls', or 'rlss'.")
        self.random_state = random_state
        self.singular_value_floor = float(singular_value_floor)
        if not np.isfinite(self.singular_value_floor) or self.singular_value_floor <= 0:
            raise ValueError("singular_value_floor must be finite and positive.")
        self.kernel, self.kernel_code, self.bandwidth = kernel_parameters(
            kernel, self.Z.shape[1], sigma=sigma, lambdas=lambdas)

        if self.landmark_method == "uniform":
            self.landmark_indices = np.random.default_rng(random_state).choice(
                len(self.Z), self.num_landmarks, replace=False)
            self.sampling_info = {"num_levels": 0, "lambda_history": ()}
        else:
            self.landmark_indices, self.sampling_info = core.recursive_akrls_indices(
                self.Z, self.num_landmarks, self.bandwidth, self.kernel_code,
                random_state)
        self.features = core.nystrom_features(
            self.Z, self.landmark_indices, self.bandwidth, self.kernel_code,
            self.singular_value_floor)

    def mmd_permutations(self, H, n, m, **kwargs):
        H = np.asarray(H)
        n, m = int(n), int(m)
        if H.ndim != 2 or H.shape[0] < 1 or H.shape[1] != len(self.Z):
            raise ValueError("H must have at least one row and one column per sample.")
        if n < 1 or m < 1 or n + m != len(self.Z):
            raise ValueError("Positive group sizes n + m must equal len(Z).")
        if not np.all((H == 0) | (H == 1)) or np.any(H.sum(axis=1) != n):
            raise ValueError("Every H row must contain exactly n ones and m zeros.")
        stats = core.permutation_stats(self.features, H, n, m)
        return stats, {
            "preprocessor": self,
            "backend": "cy",
            "implementation": IMPLEMENTATION,
            "stat_type": "V",
            "statistic": "squared_nystrom_mmd",
            "landmark_method": self.landmark_method,
            "requested_landmark_method": self.requested_landmark_method,
            "landmark_sampling_info": self.sampling_info,
            "requested_num_landmarks": self.requested_num_landmarks,
            "num_landmarks": self.num_landmarks,
            "feature_dimension": self.features.shape[1],
            "random_state": self.random_state,
            "singular_value_floor": self.singular_value_floor,
        }

    def memory_bytes(self):
        return {"features_bytes": int(self.features.nbytes),
                "landmark_indices_bytes": int(self.landmark_indices.nbytes)}


def permutation_stats(X, Y, H, kernel="gaussian", sigma=None, lambdas=None,
                      num_landmarks=20, landmark_method="uniform", random_state=0,
                      singular_value_floor=1e-12):
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    pre = NystromMMDPreprocessor(
        np.vstack((X, Y)), kernel=kernel, sigma=sigma, lambdas=lambdas,
        num_landmarks=num_landmarks, landmark_method=landmark_method,
        random_state=random_state, singular_value_floor=singular_value_floor)
    return pre.mmd_permutations(H, len(X), len(Y))[0]


def mmdtest(X, Y, H=None, B=199, alpha=0.05, seed=0, kernel="gaussian",
            sigma=None, lambdas=None, num_landmarks=20, landmark_method="uniform",
            landmark_seed=None, singular_value_floor=1e-12, return_values=False):
    """Match NysMMDtest's RNGs, label permutations and randomized threshold ties.

    A supplied H replaces the reference label draws for cross-method experiments.
    Gaussian lambdas are standard deviations; Laplace sigma contains rates.
    """
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if H is None:
        H = core.label_matrix(len(X), len(Y), int(B), rng)
    stats = permutation_stats(
        X, Y, H, kernel=kernel, sigma=sigma, lambdas=lambdas,
        num_landmarks=num_landmarks, landmark_method=landmark_method,
        random_state=seed if landmark_seed is None else landmark_seed,
        singular_value_floor=singular_value_floor)
    reject, threshold = permutation_decision(stats, alpha=alpha, rng=rng)
    if return_values:
        pvalue = float(np.mean(stats >= stats[0]))
        return reject, float(stats[0]), pvalue, threshold, stats
    return reject


__all__ = ["NystromMMDPreprocessor", "mmdtest", "permutation_stats",
           "permutation_decision"]
