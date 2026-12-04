# cython: language_level=3
"""Shared Fenwick sweeps with contiguous components and split complex data."""

import numpy as np
cimport numpy as cnp
from libc.math cimport isfinite
from . import topology as topology_module

cnp.import_array()


def _finite(value):
    if not np.all(np.isfinite(value)):
        raise FloatingPointError("nonfinite value in the Fenwick sum")
    return value


def real_sums(value):
    """Validate real MMD inputs; paired projection happens in _combine."""
    value = np.asarray(_finite(value))
    if np.any(np.abs(value.imag) > 1e-8 * np.maximum(1.0, np.abs(value.real))):
        raise FloatingPointError("kernel sum has a non-negligible imaginary part")
    return value.real


def _factor_arrays(points, weights, sigmas, real):
    """Reuse coordinate exponentials; evaluate unsafe products directly."""
    N, d = points.shape
    C, P = len(weights), 1 << (d - 1)
    dtype = np.float64 if real else np.complex128
    update = np.zeros((P, N, C), dtype=dtype)
    query = np.zeros_like(update)
    if N >= 2:
        # Bound intermediate magnitudes and phase cancellation. Unsafe inputs
        # use the original full exponent before finite checks, with the same
        # Fenwick schedule and kernel components.
        envelope = np.abs(points) @ np.max(np.abs(sigmas.real), axis=0)
        phase = np.abs(points) @ np.max(np.abs(sigmas.imag), axis=0)
        unsafe = (envelope > 600.0) | (phase > 1024.0)
        positive, negative, indices = [], [], []
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for axis in range(d):
                values, index = np.unique(sigmas[:, axis], return_inverse=True)
                exponent = points[:, axis, None] * values
                positive.append(np.exp(exponent))
                negative.append(np.exp(-exponent))
                indices.append(index)
            for pattern in range(P):
                a = positive[0][:, indices[0]].copy()
                b = negative[0][:, indices[0]].copy()
                for axis in range(1, d):
                    minus = (pattern >> (axis - 1)) & 1
                    a *= (negative if minus else positive)[axis][:, indices[axis]]
                    b *= (positive if minus else negative)[axis][:, indices[axis]]
                if np.any(unsafe):
                    exponent = points[unsafe, 0, None] * sigmas[:, 0]
                    for axis in range(1, d):
                        term = points[unsafe, axis, None] * sigmas[:, axis]
                        exponent = exponent - term if (pattern >> (axis - 1)) & 1 else exponent + term
                    a[unsafe], b[unsafe] = np.exp(exponent), np.exp(-exponent)
                update[pattern], query[pattern] = a, weights * b
        _finite(update)
        _finite(query)
    empty = np.empty((P, N, 0), dtype=np.float64)
    return (np.ascontiguousarray(update.real), empty if real else np.ascontiguousarray(update.imag),
            np.ascontiguousarray(query.real), empty if real else np.ascontiguousarray(query.imag))


cdef class FenwickPreparedCore:
    """Independent component states follow one shared Fenwick node schedule."""

    cdef readonly object topology, update_factors, update_imag, query_factors, query_imag, pair_factors, row_sum, Kall
    cdef readonly Py_ssize_t N, d
    cdef readonly bint real, paired

    def __init__(self, cnp.ndarray[cnp.double_t, ndim=2, mode="c"] points not None,
                 weights, sigmas, bint real=False, bint paired=False):
        self.N, self.d, self.real, self.paired = points.shape[0], points.shape[1], real, paired
        weights, sigmas = np.asarray(weights), np.asarray(sigmas)
        if (self.d < 1 or weights.ndim != 1 or weights.size < 1
                or sigmas.shape != (weights.size, self.d)):
            raise ValueError("points, weights, sigmas must have shapes (N,d), (C,), (C,d)")
        _finite(weights)
        _finite(sigmas)
        if real and (paired or np.any(weights.imag != 0) or np.any(sigmas.imag != 0)):
            raise ValueError("real arithmetic requires real weights and sigmas without pairing")
        dtype = np.float64 if real else np.complex128
        weights = np.ascontiguousarray(weights.real if real else weights, dtype=dtype)
        sigmas = np.ascontiguousarray(sigmas.real if real else sigmas, dtype=dtype)
        self.topology = topology_module.prepare_topology(points, real=real)
        self.update_factors, self.update_imag, self.query_factors, self.query_imag = _factor_arrays(
            self.topology.ordered_points, weights, sigmas, real,
        )
        C = weights.size
        self.pair_factors = np.ones(C)
        if paired:
            self.pair_factors[:-1] = 2.0
        rows_r, rows_i = np.zeros((self.N, C)), np.zeros((self.N, C))
        total_r, total_i = np.zeros(C), np.zeros(C)
        labels = np.ones(self.N, dtype=np.uint8)
        for pattern in range(self.topology.pattern_count):
            lower_r, lower_i = self._sweep(pattern, labels, rows_r, rows_i)
            total_r += lower_r
            total_i += lower_i
            self._sweep(pattern, labels, rows_r, rows_i, True)
            _finite(total_r)
            _finite(total_i)
        self.Kall = self._combine(total_r, total_i).item()
        self.row_sum = np.empty(self.N, dtype=dtype)
        self.row_sum[self.topology.order] = self._combine(rows_r, rows_i)
        self.topology.clear()

    cdef object _combine(self, real, imag):
        """Reduce components, preserving arbitrary complex native kernels."""
        real, imag = _finite(real), _finite(imag)
        if self.paired:
            return _finite((real * self.pair_factors).sum(axis=-1)).astype(np.complex128)
        value = _finite(real.sum(axis=-1) + 1j * imag.sum(axis=-1))
        return value.real if self.real else value

    cdef tuple _sweep(self, Py_ssize_t pattern, labels, rows_r=None, rows_i=None, bint reverse=False):
        ur, ui = self.update_factors[pattern], self.update_imag[pattern]
        qr, qi = self.query_factors[pattern], self.query_imag[pattern]
        if reverse:
            ur, ui, qr, qi = qr, qi, ur, ui
        # The one-channel Laplace case reuses the compact scalar sweep.
        if self.real and ur.shape[1] == 1:
            value = self.topology.sweep(pattern, ur[:, 0], qr[:, 0], labels,
                                        None if rows_r is None else rows_r[:, 0], reverse)
            return np.asarray([value]), np.zeros(1)
        return self.topology.sweep_components(pattern, ur, ui, qr, qi, labels, rows_r, rows_i, reverse)

    def sum(self, cnp.ndarray[cnp.uint8_t, ndim=1, mode="c"] labels not None):
        if labels.shape[0] != self.N or np.any(np.asarray(labels) > 1):
            raise ValueError("labels must contain N zero-one entries")
        labels = np.ascontiguousarray(np.asarray(labels)[self.topology.order])
        total_r = np.zeros(self.update_factors.shape[-1])
        total_i = np.zeros_like(total_r)
        for pattern in range(self.topology.pattern_count):
            real, imag = self._sweep(pattern, labels)
            total_r += real
            total_i += imag
            _finite(total_r)
            _finite(total_i)
        return complex(self._combine(total_r, total_i))

    def permutations(self, cnp.ndarray[cnp.uint8_t, ndim=2, mode="c"] H not None,
                     Py_ssize_t n, Py_ssize_t m):
        cdef Py_ssize_t R = H.shape[0], r, i, count, pattern
        cdef const cnp.uint8_t[:, ::1] source = H
        cdef const cnp.intp_t[::1] order = self.topology.order
        cdef cnp.uint8_t[:, ::1] labels
        cdef double[::1] rows, selected_sum
        cdef double total
        cdef unsigned char label
        if R < 1 or H.shape[1] != self.N:
            raise ValueError("H must have shape (R, N), R >= 1")
        if n < 2 or m < 2 or n + m != self.N:
            raise ValueError("n and m must be at least two and sum to N")
        kall = float(real_sums(self.Kall))
        rows = np.ascontiguousarray(real_sums(self.row_sum)[self.topology.order])
        ordered_labels = np.empty((R, self.N), dtype=np.uint8)
        labels = ordered_labels
        selected_sum = np.empty(R, dtype=np.float64)
        for r in range(R):
            count, total = 0, 0.0
            for i in range(self.N):
                label = source[r, order[i]]
                if label > 1:
                    raise ValueError("H must contain only zero-one labels")
                labels[r, i] = label
                count += label
                total += label * rows[i]
            if count != n:
                raise ValueError("each label row must assign exactly n points to X")
            if not isfinite(total):
                raise FloatingPointError("nonfinite selected Fenwick row sum")
            selected_sum[r] = total
        C = self.update_factors.shape[-1]
        total_r, total_i = np.zeros((R, C)), np.zeros((R, C))
        for pattern in range(self.topology.pattern_count):
            if self.real and C == 1:
                total_r[:, 0] += self.topology.sweep_rows(
                    pattern, self.update_factors[pattern, :, 0], self.query_factors[pattern, :, 0], ordered_labels,
                )
            else:
                real, imag = self.topology.sweep_rows_components(
                    pattern, self.update_factors[pattern], self.update_imag[pattern],
                    self.query_factors[pattern], self.query_imag[pattern], ordered_labels,
                )
                total_r += real
                total_i += imag
            _finite(total_r)
            _finite(total_i)
        aa = real_sums(self._combine(total_r, total_i))
        selected = np.asarray(selected_sum)
        ab = selected - 2.0 * aa
        bb = kall + aa - selected
        stats = 2.0 * aa / (float(n) * (n-1)) + 2.0 * bb / (float(m) * (m-1)) - 2.0 * ab / (float(n) * m)
        _finite(stats)
        _finite(bb)
        _finite(ab)
        return stats, aa, bb, ab, None


def prepare_fenwick_core(points, weights, sigmas, real=False, paired=False):
    return FenwickPreparedCore(points, weights, sigmas, real, paired)


def lower_triangle_sum_core(points, weights, sigmas, real=False):
    return complex(prepare_fenwick_core(points, weights, sigmas, real).Kall)
