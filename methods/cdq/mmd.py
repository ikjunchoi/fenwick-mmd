"""Cython-built CDQ schedule and serial permutation evaluation."""

import numpy as np

from methods.cdq import core
from utils.common import (
    make_label_matrix,
    mmd_from_sums,
    permutation_reject,
    sign_patterns,
)
from utils.gaussian_laplace_v2 import (
    coordinate_bandwidths as _coordinate_lambdas,
    gaussian_laplace_components,
)


def _normalize_sigma(sigma, d, dtype):
    if sigma is None:
        return np.ones(int(d), dtype=dtype)
    sigma = np.asarray(sigma, dtype=dtype)
    if sigma.ndim == 0:
        sigma = np.full(int(d), sigma.item(), dtype=dtype)
    else:
        sigma = sigma.ravel()
    if sigma.shape != (int(d),):
        raise ValueError(f"sigma must be scalar or shape ({int(d)},).")
    if np.any(np.real(sigma) <= 0):
        raise ValueError("sigma entries must have positive real part.")
    return sigma


def _rank_1d(values, ties):
    order = np.lexsort((ties, values))
    ranks = np.empty(values.shape[0], dtype=np.int32)
    ranks[order] = np.arange(1, values.shape[0] + 1, dtype=np.int32)
    return ranks


def _d1_kall(alpha, beta):
    running = np.array(0.0, dtype=alpha.dtype).item()
    k_all = np.array(0.0, dtype=alpha.dtype).item()
    for j in range(alpha.shape[0]):
        k_all = k_all + beta[j] * running
        running = running + alpha[j]
    return k_all


def _next_power_of_two(value):
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()


def _pack_flat_pattern(src, tgt, counts, src_ptr, tgt_ptr):
    src_parts = []
    segment_parts = []
    tgt_parts = []
    gather_parts = []
    tgt_mask_parts = []
    count_mask_parts = []
    src_start = 0
    block_id = 0

    for b in range(len(src_ptr) - 1):
        block_src = np.asarray(src[src_ptr[b] : src_ptr[b + 1]], dtype=np.int32)
        block_tgt = np.asarray(tgt[tgt_ptr[b] : tgt_ptr[b + 1]], dtype=np.int32)
        block_counts = np.asarray(counts[tgt_ptr[b] : tgt_ptr[b + 1]], dtype=np.int32)
        if block_src.size == 0 or block_tgt.size == 0:
            continue
        count_mask = block_counts > 0
        src_parts.append(block_src)
        segment_parts.append(np.full(block_src.size, block_id, dtype=np.int32))
        tgt_parts.append(block_tgt)
        gather_parts.append(
            np.where(count_mask, src_start + block_counts - 1, 0).astype(np.int32)
        )
        tgt_mask_parts.append(np.ones(block_tgt.size, dtype=np.uint8))
        count_mask_parts.append(count_mask.astype(np.uint8))
        src_start += block_src.size
        block_id += 1

    if not src_parts:
        return {
            "src": np.zeros(1, dtype=np.int32),
            "src_segment": np.zeros(1, dtype=np.int32),
            "tgt": np.zeros(1, dtype=np.int32),
            "gather": np.zeros(1, dtype=np.int32),
            "tgt_mask": np.zeros(1, dtype=np.uint8),
            "count_mask": np.zeros(1, dtype=np.uint8),
            "n_blocks": 0,
        }

    flat_src = np.concatenate(src_parts)
    src_segment = np.concatenate(segment_parts)
    flat_tgt = np.concatenate(tgt_parts)
    gather = np.concatenate(gather_parts)
    tgt_mask = np.concatenate(tgt_mask_parts)
    count_mask = np.concatenate(count_mask_parts)
    src_pad = _next_power_of_two(flat_src.size) - flat_src.size
    tgt_pad = _next_power_of_two(flat_tgt.size) - flat_tgt.size
    if src_pad:
        flat_src = np.pad(flat_src, (0, src_pad))
        src_segment = np.pad(src_segment, (0, src_pad), constant_values=block_id)
    if tgt_pad:
        flat_tgt = np.pad(flat_tgt, (0, tgt_pad))
        gather = np.pad(gather, (0, tgt_pad))
        tgt_mask = np.pad(tgt_mask, (0, tgt_pad))
        count_mask = np.pad(count_mask, (0, tgt_pad))
    return {
        "src": np.ascontiguousarray(flat_src, dtype=np.int32),
        "src_segment": np.ascontiguousarray(src_segment, dtype=np.int32),
        "tgt": np.ascontiguousarray(flat_tgt, dtype=np.int32),
        "gather": np.ascontiguousarray(gather, dtype=np.int32),
        "tgt_mask": np.ascontiguousarray(tgt_mask, dtype=np.uint8),
        "count_mask": np.ascontiguousarray(count_mask, dtype=np.uint8),
        "n_blocks": block_id,
    }


def _empty_schedule(dtype):
    return {
        "src": np.zeros(0, dtype=np.int32),
        "src_segment": np.zeros(0, dtype=np.int32),
        "tgt": np.zeros(0, dtype=np.int32),
        "gather": np.zeros(0, dtype=np.int32),
        "d_all": np.zeros(0, dtype=dtype),
        "tgt_mask": np.zeros(0, dtype=np.uint8),
        "count_mask": np.zeros(0, dtype=np.uint8),
        "src_pattern_ptr": np.zeros(1, dtype=np.int64),
        "tgt_pattern_ptr": np.zeros(1, dtype=np.int64),
        "n_blocks": 0,
    }


class _BaseCythonCDQv2Preprocessor:
    _dtype = np.float64

    def __init__(self, Z, sigma, _geometry=None):
        self.Z_orig = np.asarray(Z, dtype=np.float64)
        if self.Z_orig.ndim != 2:
            raise ValueError("Z must have shape (N, d).")
        self.N, self.d = self.Z_orig.shape
        self.sigma = _normalize_sigma(sigma, self.d, self._dtype)
        if _geometry is None:
            self.sort_idx = np.lexsort((np.arange(self.N), self.Z_orig[:, 0]))
            self.Z = np.ascontiguousarray(self.Z_orig[self.sort_idx], dtype=np.float64)
            self.time_index = np.arange(self.N, dtype=np.float64)
            self._rank_tables = self._build_rank_tables()
            self._flat_geometry = self._build_flat_geometry()
        else:
            if self.Z_orig.shape != _geometry.Z_orig.shape or not np.array_equal(
                self.Z_orig, _geometry.Z_orig
            ):
                raise ValueError(
                    "Shared CDQ geometry must be built from the same Z array."
                )
            self.sort_idx = _geometry.sort_idx
            self.Z = _geometry.Z
            self.time_index = _geometry.time_index
            self._rank_tables = _geometry._rank_tables
            self._flat_geometry = _geometry._flat_geometry
        self._packed_v2, self.Kall = self._build_weighted_schedule()

    def _build_rank_tables(self):
        if self.d == 1:
            return np.zeros((2, self.N, 0), dtype=np.int32)
        tables = np.empty((2, self.N, self.d - 1), dtype=np.int32)
        for q in range(self.d - 1):
            values = self.Z[:, q + 1]
            tables[0, :, q] = _rank_1d(-values, -self.time_index)
            tables[1, :, q] = _rank_1d(values, self.time_index)
        return tables

    def _component_arrays(self, sign):
        sign_arr = np.asarray(sign, dtype=np.float64)
        exp_part = self.sigma[0] * self.Z[:, 0]
        if self.d > 1:
            exp_part = exp_part + (self.Z[:, 1:] * (sign_arr * self.sigma[1:])).sum(
                axis=1
            )
        alpha = np.ascontiguousarray(np.exp(exp_part), dtype=self._dtype)
        beta = np.ascontiguousarray(np.exp(-exp_part), dtype=self._dtype)
        return alpha, beta

    def _ranks_for_sign(self, sign):
        ranks = np.empty((self.N, self.d - 1), dtype=np.int32)
        for q, s in enumerate(sign):
            ranks[:, q] = self._rank_tables[1 if s > 0 else 0, :, q]
        return np.ascontiguousarray(ranks, dtype=np.int32)

    def _build_flat_geometry(self):
        geometry = _empty_schedule(np.float64)
        if self.d == 1:
            return geometry

        src_parts = []
        segment_parts = []
        tgt_parts = []
        gather_parts = []
        tgt_mask_parts = []
        count_mask_parts = []
        src_pattern_ptr = [0]
        tgt_pattern_ptr = [0]
        n_blocks = 0
        ones = np.ones(self.N, dtype=np.float64)

        for sign in sign_patterns(self.d - 1):
            ranks = self._ranks_for_sign(sign)
            src, tgt, counts, _, src_ptr, tgt_ptr, _ = (
                core.build_cdq_schedule_real_core(ranks, ones, ones)
            )
            flat = _pack_flat_pattern(src, tgt, counts, src_ptr, tgt_ptr)
            src_offset = src_pattern_ptr[-1]
            flat_gather = np.where(
                flat["count_mask"] != 0,
                flat["gather"] + src_offset,
                0,
            ).astype(np.int32)
            src_parts.append(flat["src"])
            segment_parts.append(flat["src_segment"])
            tgt_parts.append(flat["tgt"])
            gather_parts.append(flat_gather)
            tgt_mask_parts.append(flat["tgt_mask"])
            count_mask_parts.append(flat["count_mask"])
            src_pattern_ptr.append(src_offset + flat["src"].size)
            tgt_pattern_ptr.append(tgt_pattern_ptr[-1] + flat["tgt"].size)
            n_blocks += flat["n_blocks"]

        geometry.update(
            src=np.ascontiguousarray(np.concatenate(src_parts), dtype=np.int32),
            src_segment=np.ascontiguousarray(
                np.concatenate(segment_parts), dtype=np.int32
            ),
            tgt=np.ascontiguousarray(np.concatenate(tgt_parts), dtype=np.int32),
            gather=np.ascontiguousarray(np.concatenate(gather_parts), dtype=np.int32),
            tgt_mask=np.ascontiguousarray(
                np.concatenate(tgt_mask_parts), dtype=np.uint8
            ),
            count_mask=np.ascontiguousarray(
                np.concatenate(count_mask_parts), dtype=np.uint8
            ),
            src_pattern_ptr=np.ascontiguousarray(src_pattern_ptr, dtype=np.int64),
            tgt_pattern_ptr=np.ascontiguousarray(tgt_pattern_ptr, dtype=np.int64),
            n_blocks=int(n_blocks),
        )
        geometry.pop("d_all")
        return geometry

    def _build_weighted_schedule(self):
        alpha_parts = []
        beta_parts = []
        for sign in sign_patterns(self.d - 1):
            alpha, beta = self._component_arrays(sign)
            alpha_parts.append(alpha)
            beta_parts.append(beta)
        packed = dict(self._flat_geometry)
        packed["alpha"] = np.ascontiguousarray(np.stack(alpha_parts), dtype=self._dtype)
        packed["beta"] = np.ascontiguousarray(np.stack(beta_parts), dtype=self._dtype)
        if self.d == 1:
            k_total = sum(
                (
                    _d1_kall(alpha, beta)
                    for alpha, beta in zip(packed["alpha"], packed["beta"])
                ),
                np.array(0.0, dtype=self._dtype).item(),
            )
            packed["d_all"] = np.zeros(0, dtype=self._dtype)
        else:
            d_all, k_total = self._flat_weights_core(
                packed["alpha"],
                packed["beta"],
                packed["src"],
                packed["src_segment"],
                packed["tgt"],
                packed["gather"],
                packed["tgt_mask"],
                packed["count_mask"],
                packed["src_pattern_ptr"],
                packed["tgt_pattern_ptr"],
            )
            packed["d_all"] = np.ascontiguousarray(d_all, dtype=self._dtype)
        return packed, k_total

    def within_sums(self, H, block_size=64):
        H = np.asarray(H)
        if H.ndim != 2 or H.shape[1] != self.N:
            raise ValueError(f"H must have shape (num_permutations, {self.N}).")
        block_size = H.shape[0] if block_size is None else int(block_size)
        if block_size <= 0:
            raise ValueError("block_size must be positive or None.")
        H_sorted_all = np.ascontiguousarray(H[:, self.sort_idx], dtype=np.uint8)
        KAA_out = np.zeros(H.shape[0], dtype=self._dtype)
        KBB_out = np.zeros(H.shape[0], dtype=self._dtype)
        packed = self._packed_v2

        for start in range(0, H.shape[0], block_size):
            end = min(start + block_size, H.shape[0])
            H_sorted = np.ascontiguousarray(H_sorted_all[start:end], dtype=np.uint8)
            KAA = np.zeros(end - start, dtype=self._dtype)
            KBB = np.zeros(end - start, dtype=self._dtype)
            if self.d == 1:
                self._d1_core(H_sorted, packed["alpha"], packed["beta"], KAA, KBB)
            else:
                self._flat_core(
                    H_sorted,
                    packed["alpha"],
                    packed["beta"],
                    packed["src"],
                    packed["src_segment"],
                    packed["tgt"],
                    packed["gather"],
                    packed["d_all"],
                    packed["tgt_mask"],
                    packed["count_mask"],
                    packed["src_pattern_ptr"],
                    packed["tgt_pattern_ptr"],
                    KAA,
                    KBB,
                )
            KAA_out[start:end] = KAA
            KBB_out[start:end] = KBB
        return KAA_out, KBB_out

    def mmd_permutations(self, H, n, m, block_size=64):
        KAA, KBB = self.within_sums(H, block_size=block_size)
        stats = mmd_from_sums(KAA, KBB, self.Kall, n, m)
        return np.real_if_close(stats, tol=1000), {
            "Kall": np.real_if_close(self.Kall, tol=1000),
            "KAA": np.real_if_close(KAA, tol=1000),
            "KBB": np.real_if_close(KBB, tol=1000),
            "preprocessor": self,
        }

    def memory_bytes(self, block_size=1):
        packed = self._packed_v2
        return {
            "packed_schedule_bytes": int(
                packed["src"].nbytes
                + packed["src_segment"].nbytes
                + packed["tgt"].nbytes
                + packed["gather"].nbytes
                + packed["d_all"].nbytes
                + packed["tgt_mask"].nbytes
                + packed["count_mask"].nbytes
                + packed["src_pattern_ptr"].nbytes
                + packed["tgt_pattern_ptr"].nbytes
            ),
            "packed_alpha_beta_bytes": int(
                packed["alpha"].nbytes + packed["beta"].nbytes
            ),
            "label_block_bytes": int(
                self.N * (1 if block_size is None else int(block_size))
            ),
            "n_cdq_blocks": int(packed["n_blocks"]),
            "sorted_data_bytes": int(self.Z.nbytes),
            "rank_table_bytes": int(self._rank_tables.nbytes),
        }


class CythonCDQMMDPreprocessor(_BaseCythonCDQv2Preprocessor):
    _dtype = np.float64

    @staticmethod
    def _flat_weights_core(
        alpha,
        beta,
        src,
        src_segment,
        tgt,
        gather,
        tgt_mask,
        count_mask,
        src_ptr,
        tgt_ptr,
    ):
        return core.flat_weights_real_core(
            alpha,
            beta,
            src,
            src_segment,
            tgt,
            gather,
            tgt_mask,
            count_mask,
            src_ptr,
            tgt_ptr,
        )

    @staticmethod
    def _d1_core(H, alpha, beta, KAA, KBB):
        core.d1_within_sums_real_core(H, alpha, beta, KAA, KBB)

    @staticmethod
    def _flat_core(
        H,
        alpha,
        beta,
        src,
        src_segment,
        tgt,
        gather,
        d_all,
        tgt_mask,
        count_mask,
        src_ptr,
        tgt_ptr,
        KAA,
        KBB,
    ):
        core.flat_within_sums_real_core(
            H,
            alpha,
            beta,
            src,
            src_segment,
            tgt,
            gather,
            d_all,
            tgt_mask,
            count_mask,
            src_ptr,
            tgt_ptr,
            KAA,
            KBB,
        )


class CythonCDQMMDPreprocessorComplex(_BaseCythonCDQv2Preprocessor):
    _dtype = np.complex128

    @staticmethod
    def _flat_weights_core(
        alpha,
        beta,
        src,
        src_segment,
        tgt,
        gather,
        tgt_mask,
        count_mask,
        src_ptr,
        tgt_ptr,
    ):
        return core.flat_weights_complex_core(
            alpha,
            beta,
            src,
            src_segment,
            tgt,
            gather,
            tgt_mask,
            count_mask,
            src_ptr,
            tgt_ptr,
        )

    @staticmethod
    def _d1_core(H, alpha, beta, KAA, KBB):
        core.d1_within_sums_complex_core(H, alpha, beta, KAA, KBB)

    @staticmethod
    def _flat_core(
        H,
        alpha,
        beta,
        src,
        src_segment,
        tgt,
        gather,
        d_all,
        tgt_mask,
        count_mask,
        src_ptr,
        tgt_ptr,
        KAA,
        KBB,
    ):
        core.flat_within_sums_complex_core(
            H,
            alpha,
            beta,
            src,
            src_segment,
            tgt,
            gather,
            d_all,
            tgt_mask,
            count_mask,
            src_ptr,
            tgt_ptr,
            KAA,
            KBB,
        )


class WeightedLaplaceMixtureMMDPreprocessor:
    """Combine weighted Cython-CDQ v2 Laplace preprocessors for Gaussian kernels."""

    def __init__(
        self,
        Z,
        component_weights,
        component_sigmas,
        base_cls,
        drop_tol=0.0,
        base_ctor_kwargs=None,
    ):
        self.Z = np.asarray(Z, dtype=np.float64)
        self.component_weights = np.asarray(component_weights, dtype=np.complex128)
        self.component_sigmas = np.asarray(component_sigmas, dtype=np.complex128)
        self.base_cls = base_cls
        self.drop_tol = float(drop_tol)
        self.base_ctor_kwargs = (
            {} if base_ctor_kwargs is None else dict(base_ctor_kwargs)
        )

        self.components = []
        self.Kall = np.complex128(0.0)
        geometry = None
        for weight, sigma in zip(self.component_weights, self.component_sigmas):
            if abs(weight) <= self.drop_tol:
                continue
            prep = base_cls(self.Z, sigma, _geometry=geometry, **self.base_ctor_kwargs)
            if geometry is None:
                geometry = prep
            self.components.append((weight, prep))
            self.Kall += weight * prep.Kall

    def within_sums(self, H, block_size=64):
        KAA = np.zeros(np.asarray(H).shape[0], dtype=np.complex128)
        KBB = np.zeros(np.asarray(H).shape[0], dtype=np.complex128)
        for weight, prep in self.components:
            A, B = prep.within_sums(H, block_size=block_size)
            KAA += weight * A
            KBB += weight * B
        return np.real_if_close(KAA, tol=1000), np.real_if_close(KBB, tol=1000)

    def mmd_permutations(self, H, n, m, block_size=64):
        KAA, KBB = self.within_sums(H, block_size=block_size)
        stats = mmd_from_sums(KAA, KBB, self.Kall, n, m)
        KAB = self.Kall - KAA - KBB
        return np.real_if_close(stats, tol=1000), {
            "Kall": np.real_if_close(self.Kall, tol=1000),
            "KAA": np.real_if_close(KAA, tol=1000),
            "KBB": np.real_if_close(KBB, tol=1000),
            "KAB": np.real_if_close(KAB, tol=1000),
            "preprocessor": self,
            "n_components": len(self.components),
        }

    def memory_bytes(self, block_size=1):
        out = {
            "packed_schedule_bytes": 0,
            "packed_alpha_beta_bytes": 0,
            "label_block_bytes": 0,
            "n_cdq_blocks": 0,
            "sorted_data_bytes": 0,
            "rank_table_bytes": 0,
        }
        for _, prep in self.components:
            sub = prep.memory_bytes(block_size=block_size)
            for key in out:
                out[key] += int(sub.get(key, 0))
        return out


class GaussianCDQMMDPreprocessor(WeightedLaplaceMixtureMMDPreprocessor):
    """Gaussian approximation using Cython-scheduled CDQ components."""

    def __init__(
        self,
        Z,
        lambdas,
        eps=1e-9,
        Delta=None,
        M=None,
        drop_tol=0.0,
        max_components=None,
    ):
        self.lambdas = _coordinate_lambdas(lambdas, np.asarray(Z).shape[1])
        weights, sigmas, multi, self.params_1d = gaussian_laplace_components(
            self.lambdas,
            d=np.asarray(Z).shape[1],
            eps=eps,
            Delta=Delta,
            M=M,
            drop_tol=drop_tol,
            max_components=max_components,
        )
        self.multi_indices = multi
        super().__init__(
            Z, weights, sigmas, CythonCDQMMDPreprocessorComplex, drop_tol=drop_tol
        )


def prepare_cdq(
    Z,
    kernel="laplace",
    sigma=None,
    lambdas=None,
    gaussian_eps=1e-9,
    Delta=None,
    M=None,
    drop_tol=0.0,
    max_components=None,
):
    kernel = str(kernel).lower()
    if kernel == "laplace":
        return CythonCDQMMDPreprocessor(Z, sigma=sigma)
    if kernel == "gaussian":
        return GaussianCDQMMDPreprocessor(
            Z,
            lambdas=lambdas,
            eps=gaussian_eps,
            Delta=Delta,
            M=M,
            drop_tol=drop_tol,
            max_components=max_components,
        )
    raise ValueError("kernel must be 'laplace' or 'gaussian'.")


def permutation_stats(
    X,
    Y,
    H,
    kernel="laplace",
    sigma=None,
    lambdas=None,
    block_size=64,
    gaussian_eps=1e-9,
    Delta=None,
    M=None,
    drop_tol=0.0,
    max_components=None,
):
    Z = np.vstack([np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)])
    pre = prepare_cdq(
        Z,
        kernel=kernel,
        sigma=sigma,
        lambdas=lambdas,
        gaussian_eps=gaussian_eps,
        Delta=Delta,
        M=M,
        drop_tol=drop_tol,
        max_components=max_components,
    )
    return pre.mmd_permutations(H, len(X), len(Y), block_size=block_size)[0]


def mmdtest(
    X,
    Y,
    H=None,
    B=199,
    alpha=0.05,
    seed=0,
    kernel="laplace",
    sigma=None,
    lambdas=None,
    block_size=64,
    return_values=False,
    **kwargs,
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
        block_size=block_size,
        **kwargs,
    )
    stats = np.asarray(np.real_if_close(stats, tol=1000), dtype=np.float64)
    reject, threshold, pvalue = permutation_reject(stats, alpha=alpha)
    if return_values:
        return int(reject), float(stats[0]), pvalue, threshold, stats
    return int(reject)


CDQMMDPreprocessor = CythonCDQMMDPreprocessor


__all__ = [
    "CDQMMDPreprocessor",
    "CythonCDQMMDPreprocessor",
    "CythonCDQMMDPreprocessorComplex",
    "GaussianCDQMMDPreprocessor",
    "WeightedLaplaceMixtureMMDPreprocessor",
    "mmdtest",
    "permutation_stats",
    "prepare_cdq",
]
