"""Independent numerical and integration checks for the local CTT backend.

Run from new_codes_v2 with:
    python -m unittest discover -s tests -p 'test_ctt.py' -v
"""

import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ctt_module = importlib.import_module("methods.ctt.ctt")
from methods.ctt import compressc
from utils.common import make_label_matrix
from utils.experiment_runner import default_method_specs, run_method_once


def kernel_matrix(X, Y, kernel, lam):
    differences = X[:, None, :] - Y[None, :, :]
    if kernel == "gauss":
        return np.exp(-np.sum(differences**2, axis=2) / float(lam) ** 2)
    return np.exp(-np.sum(np.abs(differences) * np.asarray(lam), axis=2))


def dense_binned_oracle(X, Y, kernel, lam, B, bin_size, null_seed):
    """Biased MMD from full kernel means, permuting whole equal-sized bins."""
    Z = np.vstack((X, Y))
    K = kernel_matrix(Z, Z, kernel, lam)
    bins_x = len(X) // bin_size
    total_bins = len(Z) // bin_size
    rng = np.random.default_rng(null_seed)

    def statistic(bin_labels):
        labels = np.repeat(bin_labels, bin_size)
        return (
            K[np.ix_(labels, labels)].mean()
            + K[np.ix_(~labels, ~labels)].mean()
            - 2.0 * K[np.ix_(labels, ~labels)].mean()
        )

    values = [
        statistic(rng.permutation(total_bins) < bins_x)
        for _ in range(B)
    ]
    values.append(statistic(np.arange(total_bins) < bins_x))
    return np.asarray(values)


class CttTests(unittest.TestCase):
    def samples(self, n, m=None):
        rng = np.random.default_rng(20261103)
        X = np.ascontiguousarray(rng.normal(size=(n, 3)))
        Y = np.ascontiguousarray(rng.normal(size=(n if m is None else m, 3)))
        Y[:, 0] += 0.3
        return X, Y

    def check_oracle(self, X, Y, *, kernel, lam, g, s, bin_size):
        B, null_seed, alpha = 11, 73, 0.2
        expected = dense_binned_oracle(
            X, Y, kernel, lam, B, bin_size, null_seed
        )
        result = ctt_module.ctt(
            X, Y, g=g, B=B, s=s, lam=lam, kernel=kernel,
            null_seed=null_seed, statistic_seed=19, alpha=alpha,
        )
        # CttResult partitions the replicate array when finding the threshold.
        np.testing.assert_allclose(
            np.sort(result.estimator_values), np.sort(expected),
            rtol=1e-12, atol=1e-12,
        )
        self.assertAlmostEqual(result.statistic_values, expected[-1], places=12)
        threshold_index = int(np.ceil((1.0 - alpha) * (B + 1))) - 1
        self.assertAlmostEqual(
            result.threshold_values, np.sort(expected)[threshold_index], places=12
        )

    def test_uncompressed_statistics_and_bin_permutations_match_dense_oracle(self):
        X, Y = self.samples(16)
        # Four points per bin is a power of four, so neither preliminary
        # thinning nor KT compression removes any points for either g value.
        for kernel, lam in (("gauss", 1.3), ("laplace", [0.4, 0.9, 1.7])):
            for g in (2, 3):
                with self.subTest(kernel=kernel, g=g):
                    self.check_oracle(
                        X, Y, kernel=kernel, lam=lam, g=g, s=4, bin_size=4
                    )

    def test_unbalanced_statistics_match_dense_oracle(self):
        X, Y = self.samples(16, 8)
        for kernel, lam in (("gauss", 1.3), ("laplace", [0.4, 0.9, 1.7])):
            with self.subTest(kernel=kernel):
                self.check_oracle(
                    X, Y, kernel=kernel, lam=lam, g=2, s=3, bin_size=4
                )

    def test_real_compression_is_used_and_seeded_results_repeat(self):
        for n, g, s, expected_coreset_size in ((512, 2, 8, 256), (1024, 3, 4, 512)):
            X, Y = self.samples(n)
            for kernel, lam in (("gauss", 1.3), ("laplace", [0.4, 0.9, 1.7])):
                with self.subTest(n=n, g=g, kernel=kernel):
                    original = ctt_module.compress.compress_kt
                    coreset_sizes = []

                    def record_compression(*args, **kwargs):
                        indices = original(*args, **kwargs)
                        self.assertTrue(np.all((0 <= indices) & (indices < n)))
                        self.assertEqual(len(np.unique(indices)), len(indices))
                        coreset_sizes.append(len(indices))
                        return indices

                    kwargs = dict(
                        g=g, s=s, B=7, kernel=kernel, lam=lam,
                        null_seed=71, statistic_seed=29,
                    )
                    with patch.object(
                        ctt_module.compress, "compress_kt",
                        side_effect=record_compression,
                    ):
                        first = ctt_module.ctt(X, Y, **kwargs)
                    self.assertEqual(
                        coreset_sizes, [expected_coreset_size] * 2
                    )
                    self.assertLess(expected_coreset_size, n)
                    second = ctt_module.ctt(X, Y, **kwargs)
                    np.testing.assert_array_equal(
                        first.estimator_values, second.estimator_values
                    )
                    self.assertEqual(first.statistic_values, second.statistic_values)
                    self.assertTrue(np.all(np.isfinite(first.estimator_values)))
                    self.assertGreaterEqual(first.rejects, 0.0)
                    self.assertLessEqual(first.rejects, 1.0)

    def test_laplace_compression_kernel_matches_anisotropic_numpy_kernel(self):
        X, _ = self.samples(9)
        X[2] = X[0]
        indices = np.asarray([8, 2, 0, 5, 1], dtype=np.int64)
        sigma = np.asarray([0.4, 0.9, 1.7], dtype=np.float64)
        actual = np.empty((len(indices), len(indices)), dtype=np.float64)
        compressc.compute_K(X, indices, b"laplace", sigma, actual)
        expected = kernel_matrix(X[indices], X[indices], "laplace", sigma)
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)

    def test_large_g_matches_uncompressed_ctt(self):
        for n in (16, 18):
            X, Y = self.samples(n)
            for kernel, lam in (("gauss", 1.3), ("laplace", [0.4, 0.9, 1.7])):
                kwargs = dict(
                    s=4, B=7, kernel=kernel, lam=lam,
                    null_seed=71, statistic_seed=29,
                )
                reference = ctt_module.ctt(X, Y, g=2, **kwargs)
                for g in (31, 100000):
                    with self.subTest(n=n, kernel=kernel, g=g):
                        result = ctt_module.ctt(X, Y, g=g, **kwargs)
                        np.testing.assert_array_equal(
                            result.estimator_values, reference.estimator_values
                        )
                        self.assertEqual(
                            result.statistic_values, reference.statistic_values
                        )
                        self.assertTrue(np.all(np.isfinite(result.estimator_values)))

    def test_large_g_returns_retained_indices_without_native_compression(self):
        expected_indices = {
            16: np.arange(16),
            # Standard thinning of 18 points to 16 retains these original
            # positions, including both endpoints, before the g saturation.
            18: np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17]),
        }
        for n, expected in expected_indices.items():
            with self.subTest(n=n):
                X, _ = self.samples(n)
                with patch.object(ctt_module.compress.compressc, "compress") as native:
                    indices = ctt_module.compress.compress_kt(
                        X, b"laplace", k_params=np.asarray([0.4, 0.9, 1.7]),
                        g=100000, num_bins=4, seed=29,
                    )
                native.assert_not_called()
                np.testing.assert_array_equal(indices, expected)

    def test_identical_data_uses_randomized_tie_rejection(self):
        X = np.zeros((16, 3), dtype=np.float64)
        alpha = 0.2
        for kernel, lam in (("gauss", 1.3), ("laplace", [0.4, 0.9, 1.7])):
            with self.subTest(kernel=kernel):
                result = ctt_module.ctt(
                    X, X, g=2, s=4, B=9, kernel=kernel, lam=lam,
                    null_seed=71, statistic_seed=29, alpha=alpha,
                )
                np.testing.assert_array_equal(result.estimator_values, np.zeros(10))
                self.assertEqual(result.statistic_values, 0.0)
                self.assertEqual(result.threshold_values, 0.0)
                self.assertAlmostEqual(result.rejects, alpha)

    def test_registered_g3_method_runs_with_both_kernels(self):
        X, Y = self.samples(16)
        H = make_label_matrix(16, 16, 7, rng=31)
        specs = default_method_specs(
            include=["ctt_cython_g3"],
            ctt_s=4, ctt_seed=59,
        )
        for spec in specs:
            for kernel in ("gaussian", "laplace"):
                with self.subTest(method=spec.name, kernel=kernel):
                    if kernel == "gaussian":
                        params = {"lambdas": np.full(3, 0.8)}
                        K = kernel_matrix(
                            np.vstack((X, Y)), np.vstack((X, Y)),
                            "gauss", np.sqrt(2.0) * 0.8,
                        )
                    else:
                        params = {"sigma": np.asarray([0.4, 0.9, 1.7])}
                        K = kernel_matrix(
                            np.vstack((X, Y)), np.vstack((X, Y)),
                            "laplace", params["sigma"],
                        )
                    expected = K[:16, :16].mean() + K[16:, 16:].mean() - 2.0 * K[:16, 16:].mean()
                    first = run_method_once(X, Y, H, spec, kernel, params)
                    second = run_method_once(X, Y, H, spec, kernel, params)
                    self.assertEqual(first["algorithm"], spec.name)
                    self.assertEqual(first["stats"].shape, (len(H),))
                    self.assertAlmostEqual(first["observed"], expected, places=12)
                    np.testing.assert_array_equal(first["stats"], second["stats"])
                    self.assertEqual(first["pvalue"], second["pvalue"])
                    self.assertGreaterEqual(first["pvalue"], 0.0)
                    self.assertLessEqual(first["pvalue"], 1.0)
                    for phase in ("preprocess_seconds", "permutation_seconds", "postprocess_seconds"):
                        self.assertGreaterEqual(first[phase], 0.0)


if __name__ == "__main__":
    unittest.main()
