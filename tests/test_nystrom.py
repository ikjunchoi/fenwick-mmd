"""Numerical and integration checks for the Nyström backend."""

from pathlib import Path
import sys
import unittest

import numpy as np
import scipy.linalg as spl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from methods.nystrom.mmd import NystromMMDPreprocessor
from utils import generate_gaussian_two_sample
from utils.common import make_label_matrix
from utils.experiment_runner import default_method_specs, run_method_once


class NystromTests(unittest.TestCase):
    def test_laplace_and_anisotropic_adapters_preserve_feature_procedure(self):
        Z = np.random.default_rng(11).normal(size=(64, 3))
        H = make_label_matrix(32, 32, 9, rng=42)
        bandwidth = np.array([0.7, 1.1, 1.5])
        for kernel in ("laplace", "gaussian"):
            params = {"sigma": bandwidth} if kernel == "laplace" else {"lambdas": bandwidth}
            for method in ("uniform", "akrls"):
                with self.subTest(kernel=kernel, method=method):
                    pre = NystromMMDPreprocessor(Z, kernel=kernel, num_landmarks=12,
                                                 landmark_method=method, **params)
                    scaled = Z * bandwidth if kernel == "laplace" else Z / bandwidth
                    if kernel == "laplace":
                        distances = np.abs(
                            scaled[:, None, :] - scaled[pre.landmark_indices][None, :, :]
                        )
                        K = np.exp(-np.sum(distances, axis=2))
                    else:
                        differences = scaled[:, None, :] - scaled[pre.landmark_indices][None, :, :]
                        K = np.exp(-0.5 * np.sum(differences**2, axis=2))
                    U, S, Vt = spl.svd(K[pre.landmark_indices])
                    expected = K @ (np.dot(U / np.sqrt(np.maximum(S, 1e-12)), Vt)).T
                    np.testing.assert_allclose(pre.features, expected, rtol=2e-12, atol=2e-14)
                    if method == "akrls":
                        spec = default_method_specs(include=["nystrom_akrls"],
                            nystrom_num_landmarks=12)[0]
                        result = run_method_once(Z[:32], Z[32:], H, spec, kernel, params)
                        np.testing.assert_array_equal(result["stats"],
                                                      pre.mmd_permutations(H, 32, 32)[0])

    def test_broad_kernels_produce_finite_features_and_statistics(self):
        for n, seed, shift, width in ((1000, 1134, 0.15, 1024.),
                                      (500, 623, 0.1, 32768.)):
            with self.subTest(n=n, width=width):
                X, Y = generate_gaussian_two_sample(n=n, m=n, d=1,
                                                    mean_shift=shift, rng=seed)
                Z = np.vstack((X, Y))
                if n == 500:
                    # Wide-kernel regression input with shuffled within-group ordering.
                    bw_seed = int(np.random.SeedSequence(
                        [seed, 0x42414E44]).generate_state(1, dtype=np.uint32)[0])
                    labels = make_label_matrix(n, n, 99, rng=10_000 + seed)[9]
                    indices_X, indices_Y = np.flatnonzero(labels), np.flatnonzero(~labels)
                    ordering = np.random.default_rng(np.random.SeedSequence([bw_seed, 9]))
                    ordering.shuffle(indices_X)
                    ordering.shuffle(indices_Y)
                    Z = Z[np.r_[indices_X, indices_Y]]
                landmark_seed = int(np.random.SeedSequence(
                    [13579, seed, 0x4E595354]).generate_state(1, dtype=np.uint32)[0])
                with np.errstate(divide="raise", invalid="raise", over="raise"):
                    pre = NystromMMDPreprocessor(
                        Z, lambdas=width, num_landmarks=int(np.sqrt(n)),
                        landmark_method="akrls", random_state=landmark_seed)
                    H = make_label_matrix(n, n, 49, rng=10_000 + seed)
                    stats = pre.mmd_permutations(H, n, n)[0]
                self.assertTrue(np.all(np.isfinite(pre.features)))
                self.assertTrue(np.all(np.isfinite(stats)))
                self.assertTrue(all(v > 0 for v in pre.sampling_info["lambda_history"]))
                self.assertEqual(len(np.unique(pre.landmark_indices)), int(np.sqrt(n)))
                means = H @ pre.features / n - (1 - H) @ pre.features / n
                np.testing.assert_allclose(stats, np.sum(means**2, axis=1),
                                           rtol=2e-10, atol=2e-14)

    def test_runner_randomizes_complete_ties_for_both_timing_modes(self):
        Z = np.zeros((20, 2))
        H = make_label_matrix(10, 10, 99, rng=3)
        for seed in range(20):
            spec = default_method_specs(include=["nystrom_akrls"],
                                         nystrom_seed=seed, nystrom_num_landmarks=5)[0]
            # With all statistics tied, rejection probability equals alpha.
            expected = np.random.default_rng(seed).random() < 0.05
            for sync in (False, True):
                result = run_method_once(Z[:10], Z[10:], H, spec, "gaussian",
                                         {"lambdas": 1.0}, sync_timing=sync)
                self.assertEqual(result["reject_at_alpha"], bool(expected))

    def test_rejects_invalid_labels_and_parameters(self):
        pre = NystromMMDPreprocessor(np.arange(12.0).reshape(6, 2))
        H = make_label_matrix(3, 3, 2, rng=19).astype(float)
        for bad in (H[:, :-1], H[:0], np.full_like(H, 0.5), np.ones_like(H)):
            with self.assertRaises(ValueError):
                pre.mmd_permutations(bad, 3, 3)
        for floor in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                NystromMMDPreprocessor(pre.Z, singular_value_floor=floor)


if __name__ == "__main__":
    unittest.main()
