"""Independent dense oracles for sequential Full MMD label permutations."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from methods.full import core
from methods.full.mmd import FullMMDPreprocessor, mmdtest
from utils.common import make_label_matrix, permutation_reject
from utils.experiment_runner import default_method_specs, run_method_once


class FullMmdTests(unittest.TestCase):
    def test_statistics_and_within_sums_match_dense_oracle(self):
        for kernel in ("gaussian", "laplace"):
            for n, m in ((2, 5), (7, 13), (13, 7), (11, 11)):
                with self.subTest(kernel=kernel, n=n, m=m):
                    Z = np.random.default_rng(73 + n).normal(size=(n + m, 3))
                    bandwidth = np.asarray([0.4, 0.9, 1.7])
                    delta = Z[:, None, :] - Z[None, :, :]
                    if kernel == "gaussian":
                        K = np.exp(-0.5 * np.sum((delta / bandwidth) ** 2, axis=2))
                        params = {"lambdas": bandwidth}
                    else:
                        K = np.exp(-np.sum(np.abs(delta) * bandwidth, axis=2))
                        params = {"sigma": bandwidth}
                    np.fill_diagonal(K, 0.0)
                    H = make_label_matrix(n, m, 19, rng=29)
                    expected, aa, bb, ab = [], [], [], []
                    for labels in H:
                        xx = K[np.ix_(labels, labels)].sum()
                        yy = K[np.ix_(~labels, ~labels)].sum()
                        xy = K[np.ix_(labels, ~labels)].sum()
                        expected.append(xx / (n * (n - 1)) + yy / (m * (m - 1)) - 2 * xy / (n * m))
                        aa.append(xx / 2)
                        bb.append(yy / 2)
                        ab.append(xy)
                    pre = FullMMDPreprocessor(Z, kernel=kernel, **params)
                    actual, info = pre.mmd_permutations(H, n, m)
                    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
                    np.testing.assert_allclose(info["KAA"], aa, atol=1e-11, rtol=1e-12)
                    np.testing.assert_allclose(info["KBB"], bb, atol=1e-11, rtol=1e-12)
                    np.testing.assert_allclose(info["KAB"], ab, atol=1e-11, rtol=1e-12)
                    within = pre.within_sums(H)
                    np.testing.assert_array_equal(within[0], info["KAA"])
                    np.testing.assert_array_equal(within[1], info["KBB"])
                    singles = [pre.mmd_permutations(row[None, :], n, m)[0][0] for row in H]
                    np.testing.assert_array_equal(actual, singles)

    def test_public_test_api_and_experiment_runner(self):
        rng = np.random.default_rng(20261106)
        X, Y = rng.normal(size=(11, 2)), rng.normal(size=(14, 2))
        H = make_label_matrix(len(X), len(Y), 99, rng=59)
        spec = default_method_specs(include=["full"])[0]
        for kernel, params in (("gaussian", {"lambdas": [0.7, 1.3]}),
                               ("laplace", {"sigma": [0.7, 1.3]})):
            with self.subTest(kernel=kernel):
                result = mmdtest(X, Y, H=H, kernel=kernel, return_values=True, **params)
                reject, threshold, pvalue = permutation_reject(result[-1])
                self.assertEqual(result[:4], (reject, result[-1][0], pvalue, threshold))
                trial = run_method_once(X, Y, H, spec, kernel, params)
                np.testing.assert_array_equal(trial["stats"], result[-1])
                self.assertEqual(trial["pvalue"], pvalue)
                self.assertEqual(trial["reject_at_alpha"], bool(reject))

    def test_native_entry_point_rejects_inconsistent_inputs(self):
        pre = FullMMDPreprocessor(np.arange(12.0).reshape(6, 2))
        H = make_label_matrix(3, 3, 2, rng=19).astype(np.uint8)
        for labels in (H[:, :-1].copy(), H[:0], np.ones_like(H), np.zeros_like(H)):
            with self.subTest(shape=labels.shape, selected=labels.sum()):
                with self.assertRaises(ValueError):
                    core.full_permutation_stats(pre.K, labels, 3, 3)
        with self.assertRaises(ValueError):
            core.full_permutation_stats(pre.K, H, 1, 5)


if __name__ == "__main__":
    unittest.main()
