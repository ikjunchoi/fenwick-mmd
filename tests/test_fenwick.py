"""Independent checks for simple Fenwick sums and reusable preparation."""

import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
simple = importlib.import_module("methods.fenwick.mmd")


def label_rows(n, m, rows=4, seed=23):
    rng = np.random.default_rng(seed)
    labels = np.zeros((rows, n + m), dtype=bool)
    labels[0, :n] = True
    for row in range(1, rows):
        labels[row, rng.choice(n + m, n, replace=False)] = True
    return labels


def points_with_ties(dimension, count=7):
    rng = np.random.default_rng(801 + dimension)
    points = rng.integers(-4, 5, size=(count, dimension)).astype(np.float64) / 8.0
    points[1] = points[0]
    points[3, 0] = points[2, 0]
    if dimension > 1:
        points[4:, 1] = points[0, 1]
    return np.ascontiguousarray(points)


def dense_laplace(points, rates):
    distance = np.abs(points[:, None, :] - points[None, :, :])
    kernel = np.exp(-np.sum(distance * rates, axis=2))
    np.fill_diagonal(kernel, 0.0)
    return kernel


def dense_finite_gaussian(points, bandwidths, M, Delta):
    """Full trapezoidal tensor, independent of backend parameter helpers.

    The product of scalar sums evaluates every tensor component, including
    both signs of every frequency. No conjugate-component folding is used.
    """
    frequencies = np.arange(-M, M + 1)
    z = np.pi / (4.0 * Delta) + 1j * frequencies * Delta
    weights = Delta / np.sqrt(np.pi) * np.exp(z * z)
    kernel = np.ones((len(points), len(points)), dtype=np.complex128)
    for axis, bandwidth in enumerate(bandwidths):
        distance = np.abs(points[:, None, axis] - points[None, :, axis])
        terms = np.exp(-distance[:, :, None] * (np.sqrt(2.0) * z / bandwidth))
        kernel *= np.sum(terms * weights, axis=2)
    np.testing.assert_allclose(kernel.imag, 0.0, atol=1e-12)
    result = kernel.real.copy()
    np.fill_diagonal(result, 0.0)
    return result


def dense_mmd_outputs(kernel, labels, n, m):
    outputs = []
    for row in labels:
        row = np.asarray(row, dtype=bool)
        a, b = np.flatnonzero(row), np.flatnonzero(~row)
        aa = np.tril(kernel[np.ix_(a, a)], -1).sum()
        bb = np.tril(kernel[np.ix_(b, b)], -1).sum()
        ab = kernel[np.ix_(a, b)].sum()
        statistic = (
            2.0 * aa / (n * (n - 1))
            + 2.0 * bb / (m * (m - 1))
            - 2.0 * ab / (n * m)
        )
        outputs.append((statistic, aa, bb, ab))
    return tuple(np.asarray(outputs).T)


def dense_orthant_sweep(points, pattern, updates, queries, labels, reverse):
    """Coordinate-inequality oracle, independent of Fenwick nodes and paths."""
    positions = np.arange(len(points))
    selected = np.asarray(labels, dtype=bool)
    rows = np.zeros(len(points), dtype=np.complex128)
    for i in np.flatnonzero(selected):
        eligible = selected & ((positions > i) if reverse else (positions < i))
        for axis in range(1, points.shape[1]):
            if (pattern >> (axis - 1)) & 1:
                eligible &= (points[:, axis] < points[i, axis] if reverse
                             else points[:, axis] > points[i, axis])
            else:
                eligible &= (points[:, axis] >= points[i, axis] if reverse
                             else points[:, axis] <= points[i, axis])
        rows[i] = queries[i] * updates[eligible].sum()
    return rows


class FenwickTests(unittest.TestCase):
    def check_permutations(self, prepared, labels, n, m, kernel):
        actual = simple.offline_fenwick_mmd2_permutations(prepared, labels, n, m)
        self.assertEqual(len(actual), 5)
        self.assertIsNone(actual[4])
        for name, obtained, expected in zip(
            ("MMD", "KAA", "KBB", "KAB"),
            actual[:4], dense_mmd_outputs(kernel, labels, n, m),
        ):
            with self.subTest(output=name):
                self.assertTrue(np.all(np.isfinite(obtained)))
                np.testing.assert_allclose(obtained, expected, rtol=2e-10, atol=2e-11)
        return actual

    def test_laplace_matches_dense_sums_across_dimensions_and_ties(self):
        n, m = 3, 4
        labels = label_rows(n, m)
        for dimension in (1, 2, 3, 4, 5, 6):
            with self.subTest(dimension=dimension):
                points = points_with_ties(dimension)
                rates = np.linspace(0.3, 0.9, dimension)
                prepared = simple.prepare_offline_fenwick(points, sigma=rates)
                self.check_permutations(
                    prepared, labels, n, m, dense_laplace(points, rates)
                )

    def test_gaussian_uses_the_complete_finite_expansion(self):
        n, m = 3, 4
        labels = label_rows(n, m, rows=3)
        for dimension, M in (
            (1, 0), (2, 0), (3, 0),
            (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
            (1, 2), (2, 2), (3, 2),
        ):
            with self.subTest(dimension=dimension, M=M):
                points = points_with_ties(dimension)
                bandwidths = np.linspace(0.7, 1.4, dimension)
                prepared = simple.prepare_offline_fenwick(
                    points, kernel="gaussian", lambdas=bandwidths, M=M, Delta=1.1
                )
                self.check_permutations(
                    prepared, labels, n, m,
                    dense_finite_gaussian(points, bandwidths, M, 1.1),
                )

    def test_identical_points_preserve_ties_and_singleton_aggregates(self):
        n, m = 3, 4
        labels = label_rows(n, m, rows=3)
        for dimension in (1, 2, 5, 6):
            with self.subTest(dimension=dimension, kernel="laplace"):
                points = np.full((n + m, dimension), 0.25)
                rates = np.linspace(0.4, 1.1, dimension)
                self.check_permutations(
                    simple.prepare_offline_fenwick(points, sigma=rates),
                    labels, n, m, dense_laplace(points, rates),
                )
        points = np.full((n + m, 3), 0.25)
        bandwidths = np.asarray([0.7, 1.0, 1.4])
        self.check_permutations(
            simple.prepare_offline_fenwick(
                points, kernel="gaussian", lambdas=bandwidths, M=1, Delta=1.1
            ),
            labels, n, m, dense_finite_gaussian(points, bandwidths, 1, 1.1),
        )

    def test_native_complex_sum_retains_every_component_and_is_order_invariant(self):
        weights = np.asarray([0.7 + 0.2j, -0.3 + 0.1j, 0.25 - 0.4j])
        for dimension in (1, 2, 3):
            with self.subTest(dimension=dimension):
                points = points_with_ties(dimension)
                sigmas = np.ascontiguousarray(
                    np.linspace(0.3, 1.1, 3 * dimension).reshape(3, dimension)
                    + 1j * np.linspace(-0.4, 0.5, 3 * dimension).reshape(3, dimension)
                )
                distances = np.abs(points[:, None, :] - points[None, :, :])
                kernel = sum(
                    weight * np.exp(-np.sum(distances * sigma, axis=2))
                    for weight, sigma in zip(weights, sigmas)
                )
                np.fill_diagonal(kernel, 0.0)
                expected = np.tril(kernel, -1).sum()
                for order in (np.arange(len(points)), np.asarray([6, 0, 4, 2, 1, 5, 3])):
                    reordered_points = np.ascontiguousarray(points[order])
                    obtained = simple.core.lower_triangle_sum_core(
                        reordered_points, weights, sigmas
                    )
                    self.assertIsInstance(obtained, complex)
                    np.testing.assert_allclose(obtained, expected, rtol=2e-11, atol=2e-12)
                    native = simple.core.prepare_fenwick_core(reordered_points, weights, sigmas)
                    np.testing.assert_allclose(native.Kall, expected, rtol=2e-11, atol=2e-12)
                    np.testing.assert_allclose(
                        native.row_sum, kernel.sum(axis=1)[order], rtol=2e-11, atol=2e-12
                    )
                    reordered_kernel = kernel[np.ix_(order, order)]
                    for mask in (
                        np.zeros(len(points), dtype=np.uint8),
                        np.ones(len(points), dtype=np.uint8),
                        np.asarray([1, 0, 1, 0, 0, 1, 0], dtype=np.uint8),
                    ):
                        selected = np.flatnonzero(mask)
                        expected_aa = np.tril(reordered_kernel[np.ix_(selected, selected)], -1).sum()
                        np.testing.assert_allclose(
                            native.sum(mask), expected_aa, rtol=2e-11, atol=2e-12
                        )
                    # The raw sum supports genuinely complex kernels; the
                    # real-valued MMD driver must reject their imaginary mass.
                    with self.assertRaises(FloatingPointError):
                        native.permutations(label_rows(3, 4, 1).astype(np.uint8), 3, 4)

    def test_preparation_is_reused_without_rebuilding_or_resorting(self):
        n, m = 3, 4
        points = points_with_ties(3)
        labels = label_rows(n, m)
        topology = importlib.import_module("methods.fenwick.topology")
        with patch.object(
            simple.core, "prepare_fenwick_core", wraps=simple.core.prepare_fenwick_core
        ) as prepare_called, patch.object(
            topology, "prepare_topology", wraps=topology.prepare_topology
        ) as topology_called:
            prepared = simple.prepare_offline_fenwick(points, sigma=0.6)
            prepare_called.assert_called_once()
            topology_called.assert_called_once()
            geometry = prepared.native.topology
            factors = (prepared.native.update_factors, prepared.native.query_factors)
            snapshots = tuple(np.array(values, copy=True) for values in factors)
            with patch.object(np, "argsort", side_effect=AssertionError("evaluation resorted data")):
                for H in (labels, labels[::-1]):
                    self.check_permutations(
                        prepared, H, n, m, dense_laplace(points, np.full(3, 0.6))
                    )
            prepare_called.assert_called_once()
            topology_called.assert_called_once()
            self.assertIs(prepared.native.topology, geometry)
            self.assertIs(prepared.native.update_factors, factors[0])
            self.assertIs(prepared.native.query_factors, factors[1])
            for obtained, expected in zip(factors, snapshots):
                np.testing.assert_array_equal(obtained, expected)

    def test_cached_paths_match_each_forward_and_reverse_orthant(self):
        topology_module = importlib.import_module("methods.fenwick.topology")
        for dimension in (1, 2, 3, 4):
            points = points_with_ties(dimension)
            topology = topology_module.prepare_topology(points)
            ordered = np.asarray(topology.ordered_points)
            alpha = np.linspace(0.2, 1.1, len(points)) + 1j * np.linspace(-0.4, 0.3, len(points))
            gamma = np.linspace(1.3, 0.5, len(points)) + 1j * np.linspace(0.6, -0.2, len(points))
            masks = (np.ones(len(points), dtype=np.uint8),
                     np.asarray([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8))
            for pattern in range(topology.pattern_count):
                serial_rows = topology.sweep_rows(pattern, alpha, gamma, np.vstack(masks))
                expected_rows = [dense_orthant_sweep(
                    ordered, pattern, alpha, gamma, labels, False
                ).sum() for labels in masks]
                np.testing.assert_allclose(serial_rows, expected_rows, rtol=2e-11, atol=2e-12)
                for labels in masks:
                    for reverse in (False, True):
                        with self.subTest(dimension=dimension, pattern=pattern,
                                          selected=int(labels.sum()), reverse=reverse):
                            updates, queries = (gamma, alpha) if reverse else (alpha, gamma)
                            expected = dense_orthant_sweep(
                                ordered, pattern, updates, queries, labels, reverse
                            )
                            rows = np.zeros(len(points), dtype=np.complex128)
                            obtained = topology.sweep(
                                pattern, updates, queries, labels, rows, reverse=reverse
                            )
                            np.testing.assert_allclose(rows, expected, rtol=2e-11, atol=2e-12)
                            np.testing.assert_allclose(obtained, expected.sum(), rtol=2e-11, atol=2e-12)

    def test_packed_paths_have_valid_slots_and_clear_only_numeric_state(self):
        topology_module = importlib.import_module("methods.fenwick.topology")
        points = points_with_ties(3)
        topology = topology_module.prepare_topology(points)
        values = topology.values
        offsets, counts = np.asarray(topology.slot_offsets), np.asarray(topology.slot_counts)
        self.assertEqual(values.ndim, 1)
        self.assertEqual(values.dtype, np.dtype(np.complex128))
        self.assertTrue(values.flags.c_contiguous)
        self.assertTrue(values.flags.writeable)
        self.assertEqual(offsets.shape, (topology.pattern_count + 1,))
        self.assertEqual(int(offsets[0]), 0)
        self.assertEqual(int(offsets[-1]), len(values))
        np.testing.assert_array_equal(counts, np.diff(offsets))
        arrays = [np.asarray(topology.order), np.asarray(topology.ordered_points), offsets, counts]
        for prefix in ("query", "update"):
            pointers = np.asarray(getattr(topology, f"{prefix}_ptr"))
            nodes = np.asarray(getattr(topology, f"{prefix}_nodes"))
            self.assertEqual(pointers.shape, (topology.pattern_count, len(points) + 1))
            self.assertTrue(np.all(np.diff(pointers, axis=1) >= 0))
            self.assertTrue(np.all((pointers >= 0) & (pointers <= len(nodes))))
            self.assertEqual(int(pointers[0, 0]), 0)
            self.assertEqual(int(pointers[-1, -1]), len(nodes))
            for pattern in range(topology.pattern_count):
                owner = pattern
                selected_nodes = nodes[pointers[pattern, 0]:pointers[pattern, -1]]
                self.assertTrue(np.all(selected_nodes >= offsets[owner]))
                self.assertTrue(np.all(selected_nodes < offsets[owner + 1]))
            arrays.extend((pointers, nodes))
        for array in arrays:
            self.assertFalse(array.flags.writeable)
            if array.size:
                with self.assertRaises(ValueError):
                    array.flat[0] = array.flat[0]
        snapshots = [array.copy() for array in arrays]
        independent = topology_module.prepare_topology(points)
        self.assertFalse(np.shares_memory(values, independent.values))
        values[:] = 2.5 - 0.7j
        topology.clear()
        self.assertIs(topology.values, values)
        np.testing.assert_array_equal(values, np.zeros_like(values))
        for obtained, expected in zip(arrays, snapshots):
            np.testing.assert_array_equal(obtained, expected)

    def test_last_axis_signs_share_immutable_geometry_with_independent_aggregates(self):
        topology_module = importlib.import_module("methods.fenwick.topology")
        for dimension, count in ((1, 0), (1, 7), (3, 0), (3, 1), (2, 7), (4, 7), (6, 7)):
            with self.subTest(dimension=dimension, count=count):
                points = points_with_ties(dimension) if count == 7 else np.zeros((count, dimension))
                topology = topology_module.prepare_topology(points)
                geometry_ids = np.asarray(topology.geometry_ids)
                self.assertEqual(geometry_ids.shape, (topology.pattern_count,))
                self.assertEqual(geometry_ids.dtype, np.dtype(np.intp))
                if dimension == 1 or count == 0:
                    self.assertEqual(topology.geometry_count, 0)
                    np.testing.assert_array_equal(geometry_ids, -np.ones_like(geometry_ids))
                else:
                    half = topology.pattern_count // 2
                    self.assertEqual(topology.geometry_count, half)
                    self.assertEqual(len(np.unique(geometry_ids)), half)
                    offsets = np.asarray(topology.slot_offsets)
                    for pattern in range(half):
                        partner = pattern + half
                        self.assertEqual(geometry_ids[pattern], geometry_ids[partner])
                        self.assertGreaterEqual(offsets[partner], offsets[pattern + 1])
                owner = geometry_ids
                while isinstance(owner, np.ndarray):
                    self.assertFalse(owner.flags.writeable)
                    with self.assertRaises(ValueError):
                        owner.setflags(write=True)
                    owner = owner.base
                self.assertIsInstance(owner, bytes)

    def test_bulk_paths_match_complex_orthant_oracle_with_singleton_subtrees(self):
        topology_module = importlib.import_module("methods.fenwick.topology")
        count = 37
        for dimension in (3, 4, 6):
            rng = np.random.default_rng(1103 + dimension)
            points = rng.integers(-4, 5, size=(count, dimension)).astype(float) / 8
            # The smallest first tail coordinate has only one unique remaining
            # tail, creating a singleton subtree before the final coordinate.
            points[:12, 1:] = -0.75
            points[12:, 1] = np.resize(np.asarray([0.125, 0.25, 0.375, 0.5]), count - 12)
            points[12:21, 2:] = 0.25
            points[1] = points[0]
            topology = topology_module.prepare_topology(points)
            ordered = np.asarray(topology.ordered_points)
            alpha = np.linspace(0.2, 1.1, count) + 1j * np.linspace(-0.4, 0.3, count)
            gamma = np.linspace(1.3, 0.5, count) + 1j * np.linspace(0.6, -0.2, count)
            masks = (np.ones(count, dtype=np.uint8),
                     np.asarray(np.arange(count) % 3 != 1, dtype=np.uint8))
            for pattern in range(topology.pattern_count):
                for labels in masks:
                    for reverse in (False, True):
                        with self.subTest(dimension=dimension, pattern=pattern,
                                          selected=int(labels.sum()), reverse=reverse):
                            updates, queries = (gamma, alpha) if reverse else (alpha, gamma)
                            expected = dense_orthant_sweep(
                                ordered, pattern, updates, queries, labels, reverse
                            )
                            rows = np.zeros(count, dtype=np.complex128)
                            obtained = topology.sweep(
                                pattern, updates, queries, labels, rows, reverse=reverse
                            )
                            np.testing.assert_allclose(rows, expected, rtol=2e-11, atol=2e-12)
                            np.testing.assert_allclose(obtained, expected.sum(), rtol=2e-11, atol=2e-12)

    def test_pruned_events_have_matching_earlier_updates_and_later_queries(self):
        topology_module = importlib.import_module("methods.fenwick.topology")
        for dimension in (2, 3, 4):
            topology = topology_module.prepare_topology(points_with_ties(dimension))
            for reverse in (False, True):
                query_ptr = np.asarray(topology.update_ptr if reverse else topology.query_ptr)
                update_ptr = np.asarray(topology.query_ptr if reverse else topology.update_ptr)
                query_nodes = np.asarray(topology.update_nodes if reverse else topology.query_nodes)
                update_nodes = np.asarray(topology.query_nodes if reverse else topology.update_nodes)
                for pattern in range(topology.pattern_count):
                    with self.subTest(dimension=dimension, pattern=pattern, reverse=reverse):
                        qnodes = query_nodes[query_ptr[pattern, 0]:query_ptr[pattern, -1]]
                        unodes = update_nodes[update_ptr[pattern, 0]:update_ptr[pattern, -1]]
                        query_times = np.repeat(np.arange(topology.N), np.diff(query_ptr[pattern]))
                        update_times = np.repeat(np.arange(topology.N), np.diff(update_ptr[pattern]))
                        if reverse:
                            query_times = topology.N - 1 - query_times
                            update_times = topology.N - 1 - update_times
                        first_update = np.full(len(topology.values), topology.N, dtype=np.intp)
                        last_query = np.full(len(topology.values), -1, dtype=np.intp)
                        np.minimum.at(first_update, unodes, update_times)
                        np.maximum.at(last_query, qnodes, query_times)
                        self.assertTrue(np.all(query_times > first_update[qnodes]))
                        self.assertTrue(np.all(update_times < last_query[unodes]))
        # With both coordinates increasing, the strict opposite orthant has
        # no qualifying pair in either traversal direction, so no live events.
        monotone = np.repeat(np.arange(4, dtype=float)[:, None], 2, axis=1)
        topology = topology_module.prepare_topology(monotone)
        for prefix in ("query", "update"):
            pointers = np.asarray(getattr(topology, f"{prefix}_ptr"))
            self.assertEqual(int(pointers[1, -1] - pointers[1, 0]), 0)

    def test_public_sweeps_validate_lengths_before_entering_trusted_paths(self):
        topology_module = importlib.import_module("methods.fenwick.topology")
        topology = topology_module.prepare_topology(points_with_ties(3))
        factors = np.ones(topology.N, dtype=np.complex128)
        labels = np.ones(topology.N, dtype=np.uint8)
        for pattern, updates, queries, H, rows in (
            (0, factors[:-1], factors, labels, None),
            (0, factors, factors[:-1], labels, None),
            (0, factors, factors, labels[:-1], None),
            (0, factors, factors, labels, factors[:-1].copy()),
            (-1, factors, factors, labels, None),
            (topology.pattern_count, factors, factors, labels, None),
        ):
            with self.assertRaises(ValueError):
                topology.sweep(pattern, updates, queries, H, rows)
        with self.assertRaises(ValueError):
            topology.sweep_rows(0, factors, factors, labels[None, :-1].copy())
        expected = dense_orthant_sweep(
            np.asarray(topology.ordered_points), 0, factors, factors, labels, False
        ).sum()
        np.testing.assert_allclose(topology.sweep(0, factors, factors, labels), expected)

    def test_cached_rows_and_total_match_the_dense_kernel_in_original_order(self):
        points = points_with_ties(3)[[5, 0, 6, 3, 1, 4, 2]]
        for kernel in ("laplace", "gaussian"):
            with self.subTest(kernel=kernel):
                if kernel == "laplace":
                    parameters = {"sigma": np.asarray([0.3, 0.7, 1.1])}
                    matrix = dense_laplace(points, parameters["sigma"])
                else:
                    parameters = {"lambdas": np.asarray([0.7, 1.0, 1.4]), "M": 2, "Delta": 1.1}
                    matrix = dense_finite_gaussian(points, parameters["lambdas"], 2, 1.1)
                prepared = simple.prepare_offline_fenwick(points, kernel=kernel, **parameters)
                expected_rows = matrix.sum(axis=1)
                expected_total = np.tril(matrix, -1).sum()
                for rows in (prepared.row_sum, prepared.native.row_sum):
                    np.testing.assert_allclose(rows, expected_rows, rtol=2e-10, atol=2e-11)
                for total in (prepared.Kall, prepared.native.Kall):
                    np.testing.assert_allclose(total, expected_total, rtol=2e-10, atol=2e-11)
                np.testing.assert_allclose(prepared.row_sum.sum(), 2 * prepared.Kall,
                                           rtol=2e-10, atol=2e-11)

    def test_repeated_and_complementary_label_rows_do_not_leak_tree_state(self):
        n, m = 3, 4
        points = points_with_ties(3)
        labels = label_rows(n, m)
        repeated = np.vstack((labels, labels[0], labels[::-1], labels[1]))
        for kernel in ("laplace", "gaussian"):
            with self.subTest(kernel=kernel):
                if kernel == "laplace":
                    parameters = {"sigma": np.asarray([0.3, 0.7, 1.1])}
                    matrix = dense_laplace(points, parameters["sigma"])
                else:
                    parameters = {"lambdas": np.asarray([0.7, 1.0, 1.4]), "M": 1, "Delta": 1.1}
                    matrix = dense_finite_gaussian(points, parameters["lambdas"], 1, 1.1)
                prepared = simple.prepare_offline_fenwick(points, kernel=kernel, **parameters)
                first = self.check_permutations(prepared, repeated, n, m, matrix)
                swapped = self.check_permutations(prepared, ~labels, m, n, matrix)
                again = self.check_permutations(prepared, repeated, n, m, matrix)
                for initial, final in zip(first[:4], again[:4]):
                    np.testing.assert_array_equal(initial, final)
                    self.assertEqual(initial[0], initial[len(labels)])
                np.testing.assert_allclose(swapped[0], first[0][:len(labels)], rtol=2e-10, atol=2e-11)
                np.testing.assert_allclose(swapped[1], first[2][:len(labels)], rtol=2e-10, atol=2e-11)
                np.testing.assert_allclose(swapped[2], first[1][:len(labels)], rtol=2e-10, atol=2e-11)
                np.testing.assert_allclose(swapped[3], first[3][:len(labels)], rtol=2e-10, atol=2e-11)

    def test_native_serial_driver_matches_dense_sums_and_recovers_after_bad_rows(self):
        n, m = 3, 4
        points = points_with_ties(3)[[5, 0, 6, 3, 1, 4, 2]]
        labels = label_rows(n, m)
        repeated = np.vstack((labels, labels[0], labels[::-1]))
        for kernel in ("laplace", "gaussian"):
            with self.subTest(kernel=kernel):
                if kernel == "laplace":
                    parameters = {"sigma": np.asarray([0.3, 0.7, 1.1])}
                    matrix = dense_laplace(points, parameters["sigma"])
                else:
                    parameters = {"lambdas": np.asarray([0.7, 1.0, 1.4]), "M": 1, "Delta": 1.1}
                    matrix = dense_finite_gaussian(points, parameters["lambdas"], 1, 1.1)
                native = simple.prepare_offline_fenwick(points, kernel=kernel, **parameters).native
                for H, a_size, b_size in ((repeated, n, m), (~repeated, m, n)):
                    actual = native.permutations(np.ascontiguousarray(H, dtype=np.uint8), a_size, b_size)
                    self.assertEqual(len(actual), 5)
                    self.assertIsNone(actual[4])
                    for obtained, expected in zip(actual[:4], dense_mmd_outputs(matrix, H, a_size, b_size)):
                        np.testing.assert_allclose(obtained, expected, rtol=2e-10, atol=2e-11)
                good = np.ascontiguousarray(labels, dtype=np.uint8)
                bad_count = good.copy()
                bad_count[1, 0] ^= 1
                bad_value = good.copy()
                bad_value[1, 0] = 2
                for invalid in (np.empty((0, len(points)), dtype=np.uint8),
                                good[:, :-1].copy(), bad_count, bad_value):
                    with self.assertRaises(ValueError):
                        native.permutations(invalid, n, m)
                    recovered = native.permutations(good, n, m)
                    for obtained, expected in zip(recovered[:4], dense_mmd_outputs(matrix, labels, n, m)):
                        np.testing.assert_allclose(obtained, expected, rtol=2e-10, atol=2e-11)

    def test_nonfinite_factors_and_overflow_still_raise_in_both_native_apis(self):
        n, m = 3, 4
        points = points_with_ties(1)
        prepared = simple.prepare_offline_fenwick(points, sigma=0.6)
        native = prepared.native
        labels = np.zeros(len(points), dtype=np.uint8)
        labels[np.asarray(native.topology.order)[:n]] = 1
        H = labels[None, :]
        factors = (native.update_factors, native.query_factors)
        snapshots = [array.copy() for array in factors]
        calls = (lambda: native.sum(labels), lambda: native.permutations(H, n, m))
        for factor in factors:
            original = factor[0, 0, 0]
            for poison in (np.inf, np.nan):
                with self.subTest(factor="update" if factor is factors[0] else "query", poison=poison):
                    try:
                        factor[0, 0, 0] = poison
                        for call in calls:
                            with self.assertRaises(FloatingPointError):
                                call()
                    finally:
                        factor[0, 0, 0] = original
        try:
            # Inputs remain finite, but repeated updates overflow an aggregate.
            factors[0][:] = 1e308
            factors[1][:] = 1.0
            for call in calls:
                with self.assertRaises(FloatingPointError):
                    call()
        finally:
            for factor, snapshot in zip(factors, snapshots):
                factor[:] = snapshot
        self.check_permutations(prepared, H, n, m, dense_laplace(points, np.asarray([0.6])))

    def test_prepared_input_is_a_snapshot_and_new_data_gets_new_geometry(self):
        n, m = 3, 4
        points = points_with_ties(3)
        original_points = points.copy()
        rates = np.asarray([0.3, 0.7, 1.1])
        prepared = simple.prepare_offline_fenwick(points, sigma=rates)
        labels = label_rows(n, m)
        points[:, 0] += np.linspace(-0.5, 0.5, len(points))
        points[2, 1] += 0.375
        fresh = simple.prepare_offline_fenwick(points, sigma=rates)
        self.assertIsNot(prepared.native.topology, fresh.native.topology)
        np.testing.assert_array_equal(prepared.Z, original_points)
        self.assertFalse(np.allclose(
            dense_laplace(original_points, rates), dense_laplace(points, rates)
        ))
        self.check_permutations(prepared, labels, n, m, dense_laplace(original_points, rates))
        self.check_permutations(fresh, labels, n, m, dense_laplace(points, rates))

    def test_empty_sums_and_explicit_numerical_failure(self):
        for count in (0, 1):
            with self.subTest(count=count):
                self.assertEqual(simple.lower_triangle_sum(np.zeros((count, 3))), 0.0)
        # Overflowing direct factors must raise an error.
        with self.assertRaises(FloatingPointError):
            simple.lower_triangle_sum(np.asarray([[1000.0], [1001.0]]))

    def test_default_gaussian_parameters_follow_the_paper_error_bound(self):
        points = points_with_ties(1)
        bandwidths = np.asarray([1.2])
        for eps in (1e-3, 0.8):
            T_squared = max(1.0, 2.0 / np.pi**2 * np.log(4.0 / eps))
            Delta = 1.0 / np.sqrt(T_squared)
            for supplied_M in (None, 1):
                M = int(np.ceil(3.0 * np.pi / (4.0 * Delta**2))) if supplied_M is None else supplied_M
                with self.subTest(eps=eps, supplied_M=supplied_M):
                    obtained = simple.lower_triangle_sum(
                        points, kernel="gaussian", lambdas=bandwidths,
                        gaussian_eps=eps, M=supplied_M,
                    )
                    expected = np.tril(
                        dense_finite_gaussian(points, bandwidths, M, Delta), -1
                    ).sum()
                    np.testing.assert_allclose(obtained, expected, rtol=2e-11, atol=2e-12)

    def test_boolean_and_numeric_zero_one_labels_agree(self):
        n, m = 3, 4
        points = points_with_ties(2)
        prepared = simple.prepare_offline_fenwick(points, sigma=[0.4, 0.8])
        labels = label_rows(n, m)
        kernel = dense_laplace(points, np.asarray([0.4, 0.8]))
        for dtype in (bool, np.uint8, np.float64):
            with self.subTest(dtype=dtype):
                self.check_permutations(prepared, labels.astype(dtype), n, m, kernel)

    def test_invalid_label_shapes_values_and_group_counts_raise(self):
        n, m = 3, 4
        points = points_with_ties(2)
        prepared = simple.prepare_offline_fenwick(points)
        labels = label_rows(n, m, rows=2)
        bad_count = labels.copy()
        bad_count[1, 0] = ~bad_count[1, 0]
        invalid = [labels[0], labels[:, :-1], np.empty((0, n + m)), bad_count]
        for value in (-1.0, 0.5, 2.0, np.nan):
            bad_values = labels.astype(float)
            bad_values[0, 0] = value
            invalid.append(bad_values)
        for index, H in enumerate(invalid):
            with self.subTest(case=index):
                with self.assertRaises(ValueError):
                    simple.offline_fenwick_mmd2_permutations(prepared, H, n, m)
        for invalid_n, invalid_m in ((1, 6), (3, 3)):
            with self.subTest(n=invalid_n, m=invalid_m):
                with self.assertRaises(ValueError):
                    simple.offline_fenwick_mmd2_permutations(
                        prepared, labels, invalid_n, invalid_m
                    )

    def test_public_test_accepts_zero_permutations(self):
        n, m = 3, 4
        points = points_with_ties(2)
        for kernel in ("laplace", "gaussian"):
            kwargs = {"sigma": [0.4, 0.8]} if kernel == "laplace" else {
                "lambdas": [0.7, 1.1], "M": 1, "Delta": 1.1,
            }
            expected_kernel = (
                dense_laplace(points, np.asarray([0.4, 0.8]))
                if kernel == "laplace" else
                dense_finite_gaussian(points, np.asarray([0.7, 1.1]), 1, 1.1)
            )
            with self.subTest(kernel=kernel):
                reject, statistic, pvalue, threshold, stats = simple.fenwickMMDtest(
                    points[:n], points[n:], kernel=kernel, B=0,
                    return_values=True, **kwargs,
                )
                expected = dense_mmd_outputs(expected_kernel, label_rows(n, m, 1), n, m)[0][0]
                self.assertFalse(reject)
                self.assertEqual(pvalue, 1.0)
                self.assertEqual(len(stats), 1)
                self.assertEqual(threshold, statistic)
                np.testing.assert_allclose(statistic, expected, rtol=2e-10, atol=2e-11)

    def test_experiment_runner_matches_fenwick(self):
        from utils.experiment_runner import default_method_specs, run_method_once

        n, m = 3, 4
        points = points_with_ties(2)
        labels = label_rows(n, m)
        spec, = default_method_specs(
            include=["fenwick"], gaussian_M=1, gaussian_Delta=1.1
        )
        for kernel in ("laplace", "gaussian"):
            parameters = ({"sigma": np.asarray([0.4, 0.8])} if kernel == "laplace"
                          else {"lambdas": np.asarray([0.7, 1.1])})
            matrix = (dense_laplace(points, parameters["sigma"]) if kernel == "laplace"
                      else dense_finite_gaussian(points, parameters["lambdas"], 1, 1.1))
            expected = dense_mmd_outputs(matrix, labels, n, m)[0]
            for sync_timing in (True, False):
                with self.subTest(kernel=kernel, sync_timing=sync_timing):
                    result = run_method_once(
                        points[:n], points[n:], labels, spec, kernel, parameters,
                        sync_timing=sync_timing,
                    )
                    self.assertEqual(result["algorithm"], "fenwick")
                    np.testing.assert_allclose(
                        result["stats"], expected, rtol=2e-10, atol=2e-11
                    )


class FenwickStorageTests(unittest.TestCase):
    def check_outputs(self, points, labels, gram, **kwargs):
        n = int(labels[0].sum())
        m = len(points) - n
        prepared = simple.prepare_offline_fenwick(points, **kwargs)
        actual = simple.offline_fenwick_mmd2_permutations(prepared, labels, n, m)
        for got, want in zip(actual[:4], dense_mmd_outputs(gram, labels, n, m)):
            np.testing.assert_allclose(got, want, rtol=2e-10, atol=2e-11)
        self.assertIsNone(actual[4])
        np.testing.assert_allclose(prepared.row_sum, gram.sum(axis=1), rtol=2e-10, atol=2e-11)
        np.testing.assert_allclose(prepared.Kall, np.tril(gram, -1).sum(), rtol=2e-10, atol=2e-11)
        for labels_one in (labels[0], labels[-1], np.ones(len(points)), np.zeros(len(points))):
            mask = np.asarray(labels_one, dtype=np.uint8)
            selected = np.flatnonzero(mask)
            expected = np.tril(gram[np.ix_(selected, selected)], -1).sum()
            np.testing.assert_allclose(prepared.native.sum(mask), expected, rtol=2e-10, atol=2e-11)
        repeated = simple.offline_fenwick_mmd2_permutations(prepared, labels[::-1], n, m)
        for got, want in zip(repeated[:4], actual[:4]):
            np.testing.assert_array_equal(got, want[::-1])
        return prepared

    def test_real_laplace_dimensions_ties_and_singletons(self):
        for d in range(1, 7):
            for identical in (False, True):
                with self.subTest(d=d, identical=identical):
                    points = np.full((7, d), .25) if identical else points_with_ties(d)
                    sigma = np.linspace(.3, .9, d)
                    prepared = self.check_outputs(
                        points, label_rows(3, 4), dense_laplace(points, sigma), sigma=sigma,
                    )
                    self.assertTrue(prepared.native.real)
                    self.assertIsInstance(prepared.native.Kall, float)
                    for values in (prepared.native.update_factors, prepared.native.query_factors,
                                   prepared.native.row_sum, prepared.native.topology.values):
                        self.assertEqual(values.dtype, np.float64)

    def test_gaussian_pairs_components_without_changing_the_full_expansion(self):
        cases = [(d, 0) for d in range(1, 7)] + [(d, 1) for d in range(1, 6)]
        cases += [(d, 2) for d in range(1, 4)]
        for d, M in cases:
            with self.subTest(d=d, M=M):
                points = points_with_ties(d)
                bandwidths = np.linspace(.7, 1.4, d)
                prepared = self.check_outputs(
                    points, label_rows(3, 4, rows=3),
                    dense_finite_gaussian(points, bandwidths, M, 1.1),
                    kernel="gaussian", lambdas=bandwidths, M=M, Delta=1.1,
                )
                self.assertFalse(prepared.native.real)
                self.assertTrue(prepared.native.paired)
                shape = (2**(d-1), len(points), ((2*M+1)**d + 1)//2)
                for values in (prepared.native.update_factors, prepared.native.query_factors,
                               prepared.native.update_imag, prepared.native.query_imag):
                    self.assertEqual(values.shape, shape)
                    self.assertEqual(values.dtype, np.float64)
                    self.assertTrue(values.flags.c_contiguous)

    def test_split_factors_match_direct_exponentials(self):
        points = points_with_ties(3)
        gaussian = simple.prepare_offline_fenwick(
            points, kernel="gaussian", lambdas=[.7, 1.0, 1.4], M=2, Delta=1.1,
        )
        weights = np.asarray([.7+.2j, -.3+.1j, .25-.4j])
        sigmas = np.asarray([[.3+.2j, .5-.1j, .7+.4j],
                             [.2-.1j, .6+.3j, .4+.2j],
                             [.8+.4j, .3-.2j, .5+.1j]])
        raw = simple.core.prepare_fenwick_core(points, weights, sigmas)
        self.assertFalse(raw.paired)
        cases = [(gaussian.native, gaussian.weights, gaussian.sigmas), (raw, weights, sigmas)]
        # Huge phases expose rounding lost by exp(a)*exp(b) when a+b rounds
        # differently. The direct-exponent fallback must retain that behavior.
        phase_points = np.column_stack((np.ones(7), [0., 1., 2., 3., -1., -2., .25]))
        phase_sigmas = np.asarray([[1e16j, 1j], [-1e16j, -.75j]])
        phase_weights = np.asarray([.7+.2j, -.3+.1j])
        cases.append((simple.core.prepare_fenwick_core(phase_points, phase_weights, phase_sigmas),
                      phase_weights, phase_sigmas))
        for native, weights, sigmas in cases:
            ordered = native.topology.ordered_points
            for pattern in range(native.topology.pattern_count):
                exponent = ordered[:, :1] * sigmas[None, :, 0]
                for axis in range(1, native.d):
                    term = ordered[:, axis:axis+1] * sigmas[None, :, axis]
                    exponent = exponent - term if (pattern >> (axis-1)) & 1 else exponent + term
                for real, imag, expected in (
                    (native.update_factors, native.update_imag, np.exp(exponent)),
                    (native.query_factors, native.query_imag, weights * np.exp(-exponent)),
                ):
                    np.testing.assert_allclose(real[pattern] + 1j*imag[pattern], expected,
                                               rtol=2e-12, atol=2e-12)

    def test_shared_component_sweeps_match_independent_orthant_oracle(self):
        topology_module = importlib.import_module("methods.fenwick.topology")
        rng = np.random.default_rng(2071)
        N, C = 17, 3
        labels = np.asarray([np.ones(N), np.zeros(N), np.arange(N) % 3 != 0], dtype=np.uint8)
        for d in (1, 2, 3, 4):
            graph = topology_module.prepare_topology(points_with_ties(d, count=N))
            for imaginary in (False, True):
                alpha = rng.normal(size=(N, C)).astype(np.complex128)
                gamma = rng.normal(size=(N, C)).astype(np.complex128)
                if imaginary:
                    alpha += 1j*rng.normal(size=(N, C))
                    gamma += 1j*rng.normal(size=(N, C))
                for pattern in range(graph.pattern_count):
                    expected_batch = []
                    for mask in labels:
                        for reverse in (False, True):
                            update, query = (gamma, alpha) if reverse else (alpha, gamma)
                            parts = [np.ascontiguousarray(values) for values in
                                     (update.real, update.imag, query.real, query.imag)]
                            if not imaginary:
                                parts[1] = parts[3] = np.empty((N, 0))
                            rr, ri = np.zeros((N, C)), np.zeros((N, C))
                            result_r, result_i = graph.sweep_components(
                                pattern, *parts, mask, rr, ri if imaginary else None, reverse=reverse,
                            )
                            expected = np.column_stack([
                                dense_orthant_sweep(graph.ordered_points, pattern, update[:, c],
                                                    query[:, c], mask, reverse) for c in range(C)
                            ])
                            np.testing.assert_allclose(rr + 1j*ri, expected, rtol=2e-12, atol=2e-12)
                            np.testing.assert_allclose(result_r + 1j*result_i, expected.sum(axis=0),
                                                       rtol=2e-12, atol=2e-12)
                            if not reverse:
                                expected_batch.append(expected.sum(axis=0))
                    parts = [np.ascontiguousarray(values) for values in
                             (alpha.real, alpha.imag, gamma.real, gamma.imag)]
                    if not imaginary:
                        parts[1] = parts[3] = np.empty((N, 0))
                    result_r, result_i = graph.sweep_rows_components(pattern, *parts, labels)
                    np.testing.assert_allclose(result_r + 1j*result_i, expected_batch,
                                               rtol=2e-12, atol=2e-12)

    def test_gaussian_rejects_bad_real_and_imaginary_factors_and_recovers(self):
        n, m = 3, 4
        native = simple.prepare_offline_fenwick(
            points_with_ties(2), kernel="gaussian", M=1, Delta=1.1,
        ).native
        mask = np.zeros(n+m, dtype=np.uint8)
        mask[np.asarray(native.topology.order)[:n]] = 1
        H = mask[None, :]
        expected = native.permutations(H, n, m)
        for name in ("update_factors", "query_factors", "update_imag", "query_imag"):
            factor = getattr(native, name)
            original = factor[0, 0, 0]
            for poison in (np.inf, np.nan):
                with self.subTest(channel=name, poison=poison):
                    try:
                        factor[0, 0, 0] = poison
                        for call in (lambda: native.sum(mask), lambda: native.permutations(H, n, m)):
                            with self.assertRaises(FloatingPointError):
                                call()
                    finally:
                        factor[0, 0, 0] = original
                    for got, want in zip(native.permutations(H, n, m)[:4], expected[:4]):
                        np.testing.assert_array_equal(got, want)

    def test_gaussian_component_limit_still_applies_to_the_full_tensor(self):
        points = points_with_ties(2)
        with self.assertRaises(ValueError):
            simple.prepare_offline_fenwick(points, kernel="gaussian", M=1, max_components=5)
        prepared = simple.prepare_offline_fenwick(points, kernel="gaussian", M=1, max_components=9)
        self.assertEqual(prepared.native.update_factors.shape[-1], 5)
        with self.assertRaises(ValueError):
            simple.prepare_offline_fenwick(points, kernel="gaussian", M=1, drop_tol=1e-6)

    def test_gaussian_pairing_does_not_overflow_finite_original_weights(self):
        # Individual full-tensor weights are finite near 1e308. Doubling them
        # before the attenuating exponential would introduce an overflow.
        Delta = .04148914496333826
        points = np.repeat(np.arange(1., 5.)[:, None], 2, axis=1)
        z = np.pi/(4*Delta) + 1j*np.arange(-1, 2)*Delta
        weights = Delta/np.sqrt(np.pi) * np.exp(z*z)
        kernel = np.ones((4, 4), dtype=np.complex128)
        for axis in range(2):
            distance = np.abs(points[:, None, axis] - points[None, :, axis])
            kernel *= np.sum(weights*np.exp(-np.sqrt(2)*distance[:, :, None]*z), axis=-1)
        np.fill_diagonal(kernel, 0.)
        matrix = kernel.real
        labels = np.asarray([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], dtype=np.uint8)
        prepared = simple.prepare_offline_fenwick(
            points, kernel="gaussian", lambdas=1., M=1, Delta=Delta,
        )
        self.assertTrue(np.all(np.isfinite(prepared.weights)))
        actual = simple.offline_fenwick_mmd2_permutations(prepared, labels, 2, 2)
        # One MMD is near zero after cancellation of terms around 1e284.
        atol = 2e-12*np.max(np.abs(matrix))
        for got, want in zip(actual[:4], dense_mmd_outputs(matrix, labels, 2, 2)):
            self.assertTrue(np.all(np.isfinite(got)))
            np.testing.assert_allclose(got, want, rtol=2e-11, atol=atol)
        np.testing.assert_allclose(prepared.Kall, np.tril(matrix, -1).sum(), rtol=2e-11)

    def test_reverse_uses_exact_forward_graph_without_extra_arrays(self):
        for d in (1, 2, 3, 4, 6):
            with self.subTest(d=d):
                points = points_with_ties(d, count=37)
                sigma = np.linspace(.3, .9, d)
                p = self.check_outputs(points, label_rows(17, 20),
                                            dense_laplace(points, sigma), sigma=sigma)
                new_graph = p.native.topology
                for name in ("order", "geometry_ids", "slot_offsets", "slot_counts", "query_ptr",
                             "query_nodes", "update_ptr", "update_nodes"):
                    self.assertFalse(getattr(new_graph, name).flags.writeable)
                    with self.assertRaises(ValueError):
                        getattr(new_graph, name).setflags(write=True)
                for name in ("reverse_query_ptr", "reverse_query_nodes", "reverse_update_ptr", "reverse_update_nodes"):
                    self.assertFalse(hasattr(new_graph, name))
                self.assertEqual(new_graph.values.nbytes, 8 * new_graph.slot_count)

    def test_transposed_sweeps_match_independent_orthant_oracle(self):
        rng = np.random.default_rng(2037)
        for d in (1, 2, 3, 4, 6):
            for real in (True, False):
                with self.subTest(d=d, real=real):
                    graph = importlib.import_module("methods.fenwick.topology").prepare_topology(points_with_ties(d, count=37), real=real)
                    update = rng.normal(size=37)
                    query = rng.normal(size=37)
                    if not real:
                        update = update + 1j * rng.normal(size=37)
                        query = query + 1j * rng.normal(size=37)
                    for labels in (np.ones(37, dtype=np.uint8), rng.integers(0, 2, 37, dtype=np.uint8)):
                        for pattern in range(graph.pattern_count):
                            for reverse in (False, True):
                                rows = np.zeros(37, dtype=graph.values.dtype)
                                answer = graph.sweep(pattern, update, query, labels, rows, reverse=reverse)
                                expected = dense_orthant_sweep(
                                    graph.ordered_points, pattern, update, query, labels, reverse,
                                )
                                np.testing.assert_allclose(rows, expected, rtol=2e-12, atol=2e-12)
                                np.testing.assert_allclose(answer, expected.sum(), rtol=2e-12, atol=2e-12)

    def test_arbitrary_complex_native_kernel_and_real_rejection(self):
        points = points_with_ties(3)
        weights = np.array([.7+.2j, -.3+.1j])
        sigmas = np.array([[.3+.2j, .5-.1j, .7+.4j], [.2-.1j, .6+.3j, .4+.2j]])
        native = simple.core.prepare_fenwick_core(points, weights, sigmas)
        distance = np.abs(points[:, None] - points[None, :])
        kernel = sum(w * np.exp(-np.sum(distance*s, axis=2)) for w, s in zip(weights, sigmas))
        np.fill_diagonal(kernel, 0.0)
        np.testing.assert_allclose(native.row_sum, kernel.sum(axis=1), rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(native.Kall, np.tril(kernel, -1).sum(), rtol=2e-12, atol=2e-12)
        with self.assertRaises(FloatingPointError):
            native.permutations(label_rows(3, 4).astype(np.uint8), 3, 4)
        with self.assertRaises(ValueError):
            simple.core.prepare_fenwick_core(points, weights, sigmas, real=True)

    def test_invalid_inputs_and_state_recovery(self):
        points, labels = points_with_ties(3), label_rows(3, 4)
        for kwargs in ({}, {"kernel": "gaussian", "M": 1, "Delta": 1.1}):
            native = simple.prepare_offline_fenwick(points, **kwargs).native
            H = labels.astype(np.uint8)
            expected = native.permutations(H, 3, 4)
            for bad in (np.full_like(H, 2), np.zeros_like(H), H[:, :-1].copy(), H[:0]):
                with self.assertRaises(ValueError):
                    native.permutations(bad, 3, 4)
            with self.assertRaises(TypeError):
                native.permutations(None, 3, 4)
            with self.assertRaises(TypeError):
                native.sum(None)
            with self.assertRaises(FloatingPointError):
                graph = native.topology
                graph.sweep(0, np.full(7, np.inf, dtype=graph.values.dtype),
                            np.ones(7, dtype=graph.values.dtype), np.ones(7, dtype=np.uint8))
            for got, want in zip(native.permutations(H, 3, 4)[:4], expected[:4]):
                np.testing.assert_array_equal(got, want)
        with self.assertRaises(FloatingPointError):
            simple.prepare_offline_fenwick(np.array([[1000.0], [1001.0]]))

    def test_empty_single_point_and_public_test(self):
        for size in (0, 1):
            for kwargs in ({}, {"kernel": "gaussian", "M": 1, "Delta": 1.1}):
                prepared = simple.prepare_offline_fenwick(np.zeros((size, 3)), **kwargs)
                self.assertEqual(prepared.Kall, 0)
                self.assertEqual(prepared.native.sum(np.ones(size, dtype=np.uint8)), 0j)
        points, labels = points_with_ties(3), label_rows(3, 4)
        for kwargs in ({}, {"kernel": "gaussian", "M": 1, "Delta": 1.1}):
            actual = simple.fenwickMMDtest(points[:3], points[3:], H=labels, return_values=True, **kwargs)
            from utils.common import permutation_reject
            gram = (dense_finite_gaussian(points, np.ones(3), 1, 1.1)
                    if kwargs else dense_laplace(points, np.ones(3)))
            expected = dense_mmd_outputs(gram, labels, 3, 4)[0]
            np.testing.assert_allclose(actual[4], expected, rtol=2e-10, atol=2e-11)
            self.assertEqual(actual[0], permutation_reject(expected, alpha=.05)[0])

    def test_experiment_runner_registration_and_both_timing_paths(self):
        from utils.experiment_runner import default_method_specs, run_method_once

        points, labels = points_with_ties(2), label_rows(3, 4)
        spec, = default_method_specs(include=["fenwick"], gaussian_M=1, gaussian_Delta=1.1)
        self.assertIs(spec.module, simple)
        for kernel in ("laplace", "gaussian"):
            parameters = ({"sigma": np.array([.4, .8])} if kernel == "laplace"
                          else {"lambdas": np.array([.7, 1.1])})
            gram = (dense_laplace(points, parameters["sigma"]) if kernel == "laplace"
                    else dense_finite_gaussian(points, parameters["lambdas"], 1, 1.1))
            for sync_timing in (True, False):
                result = run_method_once(points[:3], points[3:], labels, spec, kernel,
                                         parameters, sync_timing=sync_timing)
                self.assertEqual(result["algorithm"], "fenwick")
                np.testing.assert_allclose(result["stats"], dense_mmd_outputs(gram, labels, 3, 4)[0],
                                           rtol=2e-10, atol=2e-11)



if __name__ == "__main__":
    unittest.main()
