"""Selection sample limits and permutation calibration with fitted bandwidths."""

import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import experiment_runner as runner
from utils.bandwidth_max_ratio import make_max_ratio_bandwidth_grid
from utils.bandwidth_max_ratio import select_kernel_bandwidth as select_max_ratio
from utils.bandwidth_median_heuristic import select_kernel_bandwidth as select_median
from utils.common import make_label_matrix


class BandwidthTests(unittest.TestCase):
    def samples(self, n, m=None):
        rng = np.random.default_rng(17)
        return rng.normal(size=(n, 2)), rng.normal(0.4, size=(n if m is None else m, 2))

    def test_default_max_ratio_grid_has_sqrt_two_spacing_from_2_pow_minus5_to_15(self):
        grid, exponents = make_max_ratio_bandwidth_grid()
        self.assertEqual(len(grid), 41)
        self.assertEqual(grid[0], 2**-5)
        self.assertEqual(grid[-1], 2**15)
        np.testing.assert_allclose(np.diff(exponents), 0.5)
        np.testing.assert_allclose(grid[1:] / grid[:-1], np.sqrt(2))


    def test_fixed_runner_uses_one_choice_for_all_methods_and_permutations(self):
        n, seed = 24, 123
        specs = runner.default_method_specs(
            include=["full", "fenwick", "ctt_cython_g3"], ctt_s=4,
            gaussian_M=1, gaussian_Delta=1.1107,
        )
        ctt = importlib.import_module("methods.ctt.ctt")
        for jobs in (1, 2):
            with self.subTest(jobs=jobs), \
                    patch.object(runner, "select_bandwidth", wraps=runner.select_bandwidth) as selections, \
                    patch.object(ctt, "ctt", wraps=ctt.ctt) as ctt_calls:
                result = runner.estimate_power_vs_sample_size(
                    [n], lambda n, m, rng: self.samples(n, m), "gaussian", specs,
                    num_trials=jobs, num_permutations=9, seed=seed, n_jobs=jobs,
                    bandwidth_source="median", bandwidth_max_samples=500,
                    show_progress=False,
                )
            self.assertEqual(selections.call_count, jobs)
            self.assertEqual(ctt_calls.call_count, jobs)
            for call in ctt_calls.call_args_list:
                self.assertEqual(call.kwargs["B"], 9)
            for row in result["trial_results"]:
                self.assertFalse(row["bandwidth_reselected_per_permutation"])
                self.assertNotIn("permutation_bandwidths", row)
                self.assertEqual(row["num_statistics"], 10)
                self.assertEqual(row["bandwidth_selection_N_total"], 2*n)
            for trial in range(jobs):
                rows = [r for r in result["trial_results"] if r["trial"] == trial]
                self.assertEqual(len({r["bandwidth"] for r in rows}), 1)
                X, Y = self.samples(n)
                Z = np.vstack((X, Y))
                b = rows[0]["bandwidth"]
                K = np.exp(-np.sum((Z[:, None]-Z[None, :])**2, axis=2)/b**2)
                np.fill_diagonal(K, 0)
                H = make_label_matrix(n, n, 9, rng=10_000+seed+n+trial)
                expected = [K[np.ix_(h, h)].sum()/(n*(n-1))
                            + K[np.ix_(~h, ~h)].sum()/(n*(n-1))
                            - 2*K[np.ix_(h, ~h)].mean() for h in H]
                full = next(r for r in rows if r["algorithm"] == "full")
                self.assertAlmostEqual(full["observed"], expected[0], places=12)
                self.assertAlmostEqual(full["pvalue"], (1+np.sum(np.asarray(expected[1:])>=expected[0]))/10)

    def test_max_ratio_half_split_has_no_sample_cap_or_overlap(self):
        for n in (1200, 1201):
            X, Y = self.samples(n)
            for kernel in ("laplace", "gaussian"):
                selection = runner.select_bandwidth(
                    X, Y, kernel, bandwidth_source="max_ratio",
                    bandwidth_selection_frac=0.5, bandwidth_max_samples=None,
                    bandwidth_seed=37,
                )
                for original, train, test in (
                    (X, selection["selection_X"], selection["test_X"]),
                    (Y, selection["selection_Y"], selection["test_Y"]),
                ):
                    self.assertEqual(len(train), n // 2)
                    self.assertEqual(len(test), n - n // 2)
                    self.assertEqual(np.intersect1d(train[:, 0], test[:, 0]).size, 0)
                    np.testing.assert_array_equal(
                        np.sort(np.r_[train[:, 0], test[:, 0]]), np.sort(original[:, 0]))
                self.assertFalse(selection["details"]["selection_reused_for_test"])
                self.assertFalse(selection["details"]["reselect_per_permutation"])
                self.assertIsNone(selection["details"]["max_samples"])

    def test_half_split_runner_permutations_use_only_test_samples(self):
        X, Y = self.samples(24)
        specs = runner.default_method_specs(include=["full"])
        for jobs in (1, 2):
            with patch.object(runner, "select_bandwidth", wraps=runner.select_bandwidth) as calls:
                result = runner.estimate_power_vs_sample_size(
                    [24], lambda n, m, rng: (X, Y), "gaussian", specs,
                    num_trials=jobs, num_permutations=9, seed=123, n_jobs=jobs,
                    bandwidth_source="max_ratio", bandwidth_selection_frac=0.5,
                    bandwidth_max_samples=None,
                    show_progress=False,
                )
            self.assertEqual(calls.call_count, jobs)
            for row in result["trial_results"]:
                selection = runner.select_bandwidth(
                    X, Y, "gaussian", bandwidth_source="max_ratio",
                    bandwidth_selection_frac=0.5, bandwidth_max_samples=None,
                    bandwidth_seed=row["bandwidth_seed"])
                Z = np.vstack((selection["test_X"], selection["test_Y"]))
                K = np.exp(-0.5*np.sum((Z[:, None]-Z[None, :])**2, axis=2)
                           / selection["bandwidth"]**2)
                np.fill_diagonal(K, 0)
                H = make_label_matrix(12, 12, 9, rng=10_000+123+24+row["trial"])
                stats = np.array([K[np.ix_(h, h)].sum()/(12*11)
                                  + K[np.ix_(~h, ~h)].sum()/(12*11)
                                  - 2*K[np.ix_(h, ~h)].mean() for h in H])
                self.assertEqual(row["requested_n"], 24)
                self.assertEqual(row["n"], 12)
                self.assertEqual(row["N_total"], 24)
                self.assertEqual(row["bandwidth_selection_N_total"], 24)
                self.assertFalse(row["bandwidth_selection_reused_for_test"])
                self.assertFalse(row["bandwidth_reselected_per_permutation"])
                self.assertEqual(row["num_statistics"], 10)
                self.assertAlmostEqual(row["observed"], stats[0], places=12)
                self.assertEqual(row["pvalue"], float(np.mean(stats >= stats[0])))


    def test_median_uses_at_most_500_pooled_points_and_keeps_all_test_points(self):
        for n in (100, 500, 1500):
            X, Y = self.samples(n)
            selection = select_median(X, Y, "gaussian", seed=37)
            selected = np.vstack((selection["selection_X"], selection["selection_Y"]))
            self.assertEqual(len(selected), min(2 * n, 500))
            np.testing.assert_array_equal(selection["test_X"], X)
            np.testing.assert_array_equal(selection["test_Y"], Y)
            Z = np.vstack((X, Y))
            if len(Z) > 500:
                Z = Z[np.random.default_rng(37).choice(len(Z), 500, replace=False)]
            distances = np.linalg.norm(Z[:, None] - Z[None, :], axis=2)
            expected = np.median(distances[np.triu_indices(len(Z))])
            self.assertAlmostEqual(selection["bandwidth"], expected)
            self.assertEqual(selection["details"]["selection_N_total"], len(selected))


    def test_median_gaussian_matches_full_and_ctt_kernels(self):
        from methods.full.mmd import FullMMDPreprocessor

        X, Y = self.samples(16)
        selection = select_median(X, Y, "gaussian")
        b = selection["bandwidth"]
        Z = np.vstack((X, Y))
        K = np.exp(-np.sum((Z[:, None] - Z[None, :])**2, axis=2) / b**2)
        pre = FullMMDPreprocessor(Z, kernel="gaussian", lambdas=selection["lambdas"])
        np.testing.assert_allclose(pre.K, K - np.eye(len(Z)), atol=1e-14)

        ctt = importlib.import_module("methods.ctt.ctt")
        spec = runner.default_method_specs(include=["ctt_cython_g3"], ctt_s=4)[0]
        H = make_label_matrix(len(X), len(Y), 9, rng=31)
        with patch.object(ctt, "ctt", wraps=ctt.ctt) as calls:
            result = runner.run_method_once(X, Y, H, spec, "gaussian", selection)
        expected = K[:16, :16].mean() + K[16:, 16:].mean() - 2 * K[:16, 16:].mean()
        self.assertAlmostEqual(result["observed"], expected, places=12)
        self.assertAlmostEqual(calls.call_args.kwargs["lam"], b)

        laplace = select_median(X, Y, "laplace")
        np.testing.assert_array_equal(laplace["sigma"], np.full(X.shape[1], 1 / b))

    def test_small_max_ratio_selection_is_rejected(self):
        X, Y = self.samples(6)
        with self.assertRaises(ValueError):
            select_max_ratio(X, Y, "gaussian")

    def test_median_runner_accepts_varying_group_selection_counts(self):
        result = runner.estimate_power_vs_sample_size(
            [300], lambda n, m, rng: self.samples(n, m), "laplace",
            runner.default_method_specs(include=["full"]),
            num_trials=3, show_progress=False,
        )
        for row in result["trial_results"]:
            self.assertEqual(row["n"], 300)
            self.assertEqual(row["bandwidth_selection_N_total"], 500)
            self.assertEqual(row["num_statistics"], 100)
            self.assertEqual(row["num_permutations"], 99)
        self.assertEqual(result["power_curve"][0]["selection_N_total"], 500)


if __name__ == "__main__":
    unittest.main()
