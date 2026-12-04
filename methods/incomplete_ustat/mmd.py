"""Serial Cython incomplete U-statistic MMD permutation test."""

import numpy as np

from methods.incomplete_ustat import core as _core
from methods._cython_utils import kernel_parameters, permutation_indices
from utils.common import make_label_matrix, permutation_reject


incomplete_pair_indices = _core.incomplete_pair_indices


class IncompleteUstatMMDPreprocessor:
    def __init__(
        self,
        Z,
        kernel="laplace",
        sigma=None,
        lambdas=None,
        num_pairs=1000,
        design_size=None,
        num_superdiagonals=None,
        design="random",
        replace=False,
        random_state=None,
    ):
        self.Z = np.ascontiguousarray(Z, dtype=np.float64)
        if self.Z.ndim != 2:
            raise ValueError("Z must be a 2D array.")
        self.kernel, self.kernel_code, self.bandwidth = kernel_parameters(
            kernel, self.Z.shape[1], sigma=sigma, lambdas=lambdas
        )
        self.num_pairs = num_pairs
        self.design_size = design_size
        self.num_superdiagonals = num_superdiagonals
        self.design = design
        self.replace = replace
        self.random_state = random_state
        self.i, self.j = self._make_design(
            self.Z.shape[0] // 2,
            num_pairs=num_pairs,
            design_size=design_size,
            num_superdiagonals=num_superdiagonals,
            design=design,
            replace=replace,
            random_state=random_state,
        )

    @staticmethod
    def _make_design(n, **kwargs):
        i, j = incomplete_pair_indices(n, **kwargs)
        return (
            np.ascontiguousarray(i, dtype=np.int64),
            np.ascontiguousarray(j, dtype=np.int64),
        )

    def mmd_permutations(
        self,
        H,
        n,
        m,
        shuffle=False,
        shuffle_seed=0,
        **kwargs,
    ):
        if int(n) != int(m):
            raise ValueError("Incomplete U-statistic implementation assumes n == m.")
        _, A_idx, B_idx = permutation_indices(
            H, n, m, _core, shuffle=shuffle, shuffle_seed=shuffle_seed
        )
        stats = _core.incomplete_permutation_stats(
            self.Z, A_idx, B_idx, self.i, self.j, self.bandwidth, self.kernel_code
        )
        return stats, {
            "preprocessor": self,
            "design_size": int(self.i.shape[0]),
            "shuffle": bool(shuffle),
            "shuffle_seed": int(shuffle_seed),
            "backend": "cy",
        }


def incomplete_ustat_mmd(
    X,
    Y,
    num_pairs=1000,
    kernel="laplace",
    sigma=None,
    lambdas=None,
    replace=False,
    random_state=None,
    design_size=None,
    num_superdiagonals=None,
    design="random",
):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    H = np.zeros((1, len(X) + len(Y)), dtype=bool)
    H[0, : len(X)] = True
    pre = IncompleteUstatMMDPreprocessor(
        np.vstack([X, Y]),
        kernel=kernel,
        sigma=sigma,
        lambdas=lambdas,
        num_pairs=num_pairs,
        design_size=design_size,
        num_superdiagonals=num_superdiagonals,
        design=design,
        replace=replace,
        random_state=random_state,
    )
    return float(pre.mmd_permutations(H, len(X), len(Y))[0][0])


def permutation_stats(
    X, Y, H, num_pairs=1000, kernel="laplace", sigma=None, lambdas=None, **kwargs
):
    preprocess_keys = {
        "design_size",
        "num_superdiagonals",
        "design",
        "replace",
        "random_state",
    }
    preprocess_kwargs = {
        key: kwargs.pop(key) for key in list(kwargs) if key in preprocess_keys
    }
    pre = IncompleteUstatMMDPreprocessor(
        np.vstack([X, Y]),
        kernel=kernel,
        sigma=sigma,
        lambdas=lambdas,
        num_pairs=num_pairs,
        **preprocess_kwargs,
    )
    return pre.mmd_permutations(H, len(X), len(Y), **kwargs)[0]


def mmdtest(
    X,
    Y,
    H=None,
    B=199,
    alpha=0.05,
    seed=0,
    num_pairs=1000,
    kernel="laplace",
    sigma=None,
    lambdas=None,
    shuffle=True,
    shuffle_seed=0,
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
        num_pairs=num_pairs,
        kernel=kernel,
        sigma=sigma,
        lambdas=lambdas,
        shuffle=shuffle,
        shuffle_seed=shuffle_seed,
        **kwargs,
    )
    reject, threshold, pvalue = permutation_reject(stats, alpha=alpha)
    if return_values:
        return int(reject), float(stats[0]), pvalue, threshold, stats
    return int(reject)


__all__ = [
    "IncompleteUstatMMDPreprocessor",
    "incomplete_pair_indices",
    "incomplete_ustat_mmd",
    "mmdtest",
    "permutation_stats",
]
