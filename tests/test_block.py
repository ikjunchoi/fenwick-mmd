"""Numerical oracles for block MMD with supplied pooled label permutations."""

from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from methods.block.mmd import (
    BlockMMDPreprocessor,
    block_mmd,
    mmdtest,
    permutation_stats,
)
from utils.common import make_label_matrix
from utils.experiment_runner import default_method_specs, run_method_once


def dense_kernel(X, Y, kernel, parameters):
    differences = X[:, None, :] - Y[None, :, :]
    if kernel == "gaussian":
        return np.exp(-0.5 * np.sum((differences / parameters) ** 2, axis=2))
    return np.exp(-np.sum(np.abs(differences) * parameters, axis=2))


def dense_unbiased_mmd(X, Y, kernel, parameters):
    Kxx = dense_kernel(X, X, kernel, parameters)
    Kyy = dense_kernel(Y, Y, kernel, parameters)
    Kxy = dense_kernel(X, Y, kernel, parameters)
    return (
        (Kxx.sum() - np.trace(Kxx)) / (len(X) * (len(X) - 1))
        + (Kyy.sum() - np.trace(Kyy)) / (len(Y) * (len(Y) - 1))
        - 2.0 * Kxy.mean()
    )


def dense_block_oracle(Z, H, block_size, kernel, parameters, *, shuffle=False, seed=0):
    values = []
    for row, labels in enumerate(H):
        indices_x = np.flatnonzero(labels)
        indices_y = np.flatnonzero(~labels)
        if shuffle and row > 0:
            rng = np.random.default_rng(np.random.SeedSequence([seed, row]))
            rng.shuffle(indices_x)
            rng.shuffle(indices_y)
        blocks = []
        for start in range(0, len(indices_x) - block_size + 1, block_size):
            blocks.append(dense_unbiased_mmd(
                Z[indices_x[start:start + block_size]],
                Z[indices_y[start:start + block_size]],
                kernel, parameters,
            ))
        values.append(np.mean(blocks))
    return np.asarray(values)


class BlockMmdTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261103)
        self.n = 11
        self.X = np.ascontiguousarray(rng.normal(size=(self.n, 3)))
        self.Y = np.ascontiguousarray(rng.normal(size=(self.n, 3)))
        self.Y[:, 0] += 0.4
        self.Z = np.vstack((self.X, self.Y))
        self.H = make_label_matrix(self.n, self.n, 5, rng=73)
        # Both members of original pair 0 enter A, while neither member of
        # pair 1 does.  Paired swaps cannot produce this valid pooled label row.
        self.H[1] = False
        self.H[1, [0, *range(2, 11), 11]] = True
        self.parameters = np.asarray([0.4, 0.9, 1.7])

    def kwargs(self, kernel):
        return {
            "kernel": kernel,
            "lambdas" if kernel == "gaussian" else "sigma": self.parameters,
        }

    def test_supplied_pooled_labels_match_dense_block_oracle(self):
        self.assertTrue(self.H[1, 0] and self.H[1, self.n])
        self.assertFalse(self.H[1, 1] or self.H[1, self.n + 1])
        for kernel in ("gaussian", "laplace"):
            with self.subTest(kernel=kernel):
                expected = dense_block_oracle(
                    self.Z, self.H, 4, kernel, self.parameters
                )
                prepared = BlockMMDPreprocessor(self.Z, **self.kwargs(kernel))
                actual = prepared.mmd_permutations(
                    self.H, self.n, self.n, mmd_block_size=4, shuffle=False
                )[0]
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
                standalone = permutation_stats(
                    self.X, self.Y, self.H, mmd_block_size=4,
                    shuffle=False, **self.kwargs(kernel),
                )
                np.testing.assert_allclose(standalone, expected, rtol=1e-12, atol=1e-12)

    def test_incomplete_remainder_is_omitted(self):
        for kernel in ("gaussian", "laplace"):
            with self.subTest(kernel=kernel):
                expected = np.mean([
                    dense_unbiased_mmd(
                        self.X[start:start + 4], self.Y[start:start + 4],
                        kernel, self.parameters,
                    )
                    for start in (0, 4)
                ])
                actual = block_mmd(
                    self.X, self.Y, mmd_block_size=4, **self.kwargs(kernel)
                )
                self.assertAlmostEqual(actual, expected, places=12)
                changed_x, changed_y = self.X.copy(), self.Y.copy()
                changed_x[8:] = 1e6
                changed_y[8:] = -1e6
                changed = block_mmd(
                    changed_x, changed_y, mmd_block_size=4, **self.kwargs(kernel)
                )
                self.assertEqual(actual, changed)

    def test_single_block_is_full_unbiased_mmd(self):
        for kernel in ("gaussian", "laplace"):
            with self.subTest(kernel=kernel):
                expected = np.asarray([
                    dense_unbiased_mmd(
                        self.Z[labels], self.Z[~labels], kernel, self.parameters
                    )
                    for labels in self.H
                ])
                actual = permutation_stats(
                    self.X, self.Y, self.H, mmd_block_size=self.n,
                    shuffle=False, **self.kwargs(kernel),
                )
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_size_two_includes_all_four_cross_pairs(self):
        X = np.asarray([[0.0], [2.0]])
        Y = np.asarray([[1.0], [4.0]])
        sigma = 0.7
        k = lambda x, y: np.exp(-sigma * abs(x - y))
        expected = k(0.0, 2.0) + k(1.0, 4.0) - 0.5 * (
            k(0.0, 1.0) + k(0.0, 4.0) + k(2.0, 1.0) + k(2.0, 4.0)
        )
        actual = block_mmd(X, Y, mmd_block_size=2, kernel="laplace", sigma=sigma)
        self.assertAlmostEqual(actual, expected, places=12)

    def test_shuffle_is_seeded_and_preserves_observed_row(self):
        for kernel in ("gaussian", "laplace"):
            with self.subTest(kernel=kernel):
                kwargs = dict(
                    mmd_block_size=4, shuffle=True, shuffle_seed=59,
                    **self.kwargs(kernel),
                )
                first = permutation_stats(self.X, self.Y, self.H, **kwargs)
                second = permutation_stats(self.X, self.Y, self.H, **kwargs)
                expected = dense_block_oracle(
                    self.Z, self.H, 4, kernel, self.parameters,
                    shuffle=True, seed=59,
                )
                np.testing.assert_allclose(first, expected, rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(first, second)
                observed = block_mmd(
                    self.X, self.Y, mmd_block_size=4, **self.kwargs(kernel)
                )
                self.assertEqual(first[0], observed)

    def test_runner_callable_size_and_public_test_api(self):
        spec = default_method_specs(
            include=["block"], mmd_block_size=lambda n: max(2, int(np.sqrt(n)))
        )[0]
        for kernel in ("gaussian", "laplace"):
            with self.subTest(kernel=kernel):
                params = self.kwargs(kernel)
                params.pop("kernel")
                actual = run_method_once(
                    self.X, self.Y, self.H, spec, kernel, params, alpha=0.2
                )
                expected = dense_block_oracle(
                    self.Z, self.H, 3, kernel, self.parameters,
                    shuffle=True, seed=0,
                )
                np.testing.assert_allclose(
                    actual["stats"], expected, rtol=1e-12, atol=1e-12
                )
                self.assertEqual(actual["algorithm"], "block")
                self.assertAlmostEqual(actual["observed"], expected[0], places=12)
                values = mmdtest(
                    self.X, self.Y, H=self.H, mmd_block_size=3,
                    alpha=0.2, shuffle=True, shuffle_seed=0,
                    return_values=True, **self.kwargs(kernel),
                )
                np.testing.assert_allclose(values[4], expected, rtol=1e-12, atol=1e-12)
                self.assertEqual(values[0], actual["reject_at_alpha"])
                self.assertEqual(values[2], actual["pvalue"])
                self.assertEqual(values[3], actual["threshold"])

    def test_invalid_sizes_groups_and_labels_raise(self):
        for size in (-2, 0, 1, self.n + 1, 2.5):
            with self.subTest(block_size=size), self.assertRaises(ValueError):
                block_mmd(self.X, self.Y, mmd_block_size=size)
        with self.assertRaises(ValueError):
            block_mmd(self.X[:-1], self.Y, mmd_block_size=4)
        prepared = BlockMMDPreprocessor(self.Z)
        bad_labels = [self.H[0], self.H[:0], self.H[:, :-1], np.zeros_like(self.H)]
        for value in (2.0, -1.0, np.nan):
            invalid = self.H.astype(float)
            invalid[0, 0] = value
            bad_labels.append(invalid)
        for index, labels in enumerate(bad_labels):
            with self.subTest(labels=index), self.assertRaises(ValueError):
                prepared.mmd_permutations(labels, self.n, self.n, mmd_block_size=4)
        with self.assertRaises(ValueError):
            prepared.mmd_permutations(self.H, self.n - 1, self.n + 1, mmd_block_size=4)


if __name__ == "__main__":
    unittest.main()
