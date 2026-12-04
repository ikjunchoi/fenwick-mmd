"""Experiment runner for the Fenwick-MMD paper-style simulations."""

from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path
import pickle
import threading
import time

import numpy as np

from .bandwidth_max_ratio import (
    DEFAULT_GRID_HIGH as DEFAULT_MAX_RATIO_GRID_HIGH,
)
from .bandwidth_max_ratio import (
    DEFAULT_GRID_LOW as DEFAULT_MAX_RATIO_GRID_LOW,
)
from .bandwidth_max_ratio import (
    DEFAULT_GRID_SIZE as DEFAULT_MAX_RATIO_GRID_SIZE,
)
from .bandwidth_max_ratio import (
    DEFAULT_REGULARIZATION as DEFAULT_MAX_RATIO_REGULARIZATION,
)
from .bandwidth_max_ratio import (
    select_kernel_bandwidth as select_max_ratio_kernel_bandwidth,
)
from .bandwidth_median_heuristic import (
    DEFAULT_MAX_SAMPLES as DEFAULT_BANDWIDTH_MAX_SAMPLES,
)
from .bandwidth_median_heuristic import (
    select_kernel_bandwidth as select_median_kernel_bandwidth,
)
from .common import make_label_matrix


@dataclass(frozen=True)
class MethodSpec:
    name: str
    module: object
    eval_kwargs: dict = field(default_factory=dict)
    ctor_kwargs: dict = field(default_factory=dict)


AVAILABLE_METHODS = (
    "full",
    "rff",
    "nystrom_akrls",
    "fenwick",
    "fake_fenwick",
    "cdq",
    "ctt_cython_g3",
    "linear",
    "block",
    "incomplete_ustat",
)

METHOD_MODULES = {
    "full": "methods.full.mmd",
    "rff": "methods.rff.mmd",
    "nystrom_akrls": "methods.nystrom.mmd",
    "fenwick": "methods.fenwick.mmd",
    "fake_fenwick": "methods.fake_fenwick.mmd",
    "cdq": "methods.cdq.mmd",
    "linear": "methods.linear.mmd",
    "block": "methods.block.mmd",
    "incomplete_ustat": "methods.incomplete_ustat.mmd",
}


def _is_ctt_method(method_name):
    return str(method_name) == "ctt_cython_g3"


def _is_nystrom_method(method_name):
    return str(method_name) == "nystrom_akrls"


def _parse_ctt_g(method_name):
    prefix = "ctt_cython_g"
    method_name = str(method_name)
    if not _is_ctt_method(method_name):
        raise ValueError(
            f"CTT method names must look like {prefix}<integer>, got {method_name!r}."
        )
    return int(method_name[len(prefix) :])


def _normalize_method_names(names):
    if names is None:
        return None
    if isinstance(names, str):
        names = [names]
    return tuple(str(name) for name in names)


def _import_method_module(method_name):
    if _is_ctt_method(method_name):
        return import_module("methods.ctt.ctt")
    if method_name not in AVAILABLE_METHODS:
        raise ValueError(
            f"Unknown method: {method_name}; available={list(AVAILABLE_METHODS)}"
        )
    return import_module(METHOD_MODULES[method_name])


def default_method_specs(
    include=None,
    cdq_block_size=None,
    mmd_block_size=None,
    incmmd_R=100,
    gaussian_M=1,
    gaussian_Delta=None,
    rff_num_features=100,
    rff_seed=0,
    nystrom_num_landmarks=20,
    nystrom_seed=0,
    nystrom_singular_value_floor=1e-12,
    ctt_s=16,
    ctt_delta=0.5,
    ctt_seed=24680,
):
    method_names = _normalize_method_names(include)
    if method_names is None:
        raise ValueError(
            f"include must list method names; available={list(AVAILABLE_METHODS)}"
        )

    unknown = sorted(set(method_names) - set(AVAILABLE_METHODS))
    if unknown:
        raise ValueError(
            f"Unknown method(s): {unknown}; available={list(AVAILABLE_METHODS)}"
        )

    eval_kwargs = {
        "full": {},
        "rff": {
            "num_features": rff_num_features,
            "random_state": rff_seed,
            "stat_type": "U",
        },
        "nystrom_akrls": {
            "num_landmarks": nystrom_num_landmarks,
            "landmark_method": "akrls",
            "random_state": nystrom_seed,
            "singular_value_floor": nystrom_singular_value_floor,
        },
        "fenwick": {"M": gaussian_M, "Delta": gaussian_Delta},
        "fake_fenwick": {
            "M": gaussian_M,
            "Delta": gaussian_Delta,
        },
        "cdq": {"block_size": cdq_block_size, "M": gaussian_M, "Delta": gaussian_Delta},
        "linear": {"shuffle": True, "shuffle_seed": 0},
        "block": {"mmd_block_size": mmd_block_size, "shuffle": True, "shuffle_seed": 0},
        "incomplete_ustat": {
            "num_pairs": None,
            "design_size": None,
            "num_superdiagonals": incmmd_R,
            "design": "superdiagonal",
            "replace": False,
            "random_state": 0,
            "shuffle": True,
            "shuffle_seed": 0,
        },
    }

    out = []
    for method_name in method_names:
        module = _import_method_module(method_name)
        if _is_ctt_method(method_name):
            out.append(
                MethodSpec(
                    method_name,
                    module,
                    {
                        "g": _parse_ctt_g(method_name),
                        "s": int(ctt_s),
                        "delta": float(ctt_delta),
                        "seed": int(ctt_seed),
                    },
                )
            )
        else:
            out.append(MethodSpec(method_name, module, eval_kwargs[method_name]))
    return out


def _resolved_eval_kwargs(spec, n):
    out = {}
    for key, value in spec.eval_kwargs.items():
        if value is None and key not in {"block_size", "num_pairs", "design_size"}:
            continue
        out[key] = value(n) if callable(value) else value
    return out


def select_bandwidth(
    X,
    Y,
    kernel,
    bandwidth_source="median",
    bandwidth_metric="l2",
    bandwidth_max_samples=DEFAULT_BANDWIDTH_MAX_SAMPLES,
    bandwidth_grid_size=None,
    bandwidth_low=None,
    bandwidth_high=None,
    bandwidth_selection_frac=0.5,
    bandwidth_seed=0,
    bandwidth_ridge=None,
):
    """Select kernel bandwidths; max-ratio can reserve a disjoint test split."""
    source = str(bandwidth_source).lower()
    if source in {"median", "median_heuristic"}:
        selection = select_median_kernel_bandwidth(
            X,
            Y,
            kernel=kernel,
            metric=bandwidth_metric,
            max_samples=bandwidth_max_samples,
            seed=bandwidth_seed,
        )
        details = dict(selection.get("details", {}))
        details.setdefault("bandwidth_source", "median_heuristic")
        selection["details"] = details
        return selection
    if source in {"max_ratio", "max-ratio", "maxratio"}:
        grid_size = (
            DEFAULT_MAX_RATIO_GRID_SIZE
            if bandwidth_grid_size is None
            else int(bandwidth_grid_size)
        )
        grid_low = (
            DEFAULT_MAX_RATIO_GRID_LOW
            if bandwidth_low is None
            else float(bandwidth_low)
        )
        grid_high = (
            DEFAULT_MAX_RATIO_GRID_HIGH
            if bandwidth_high is None
            else float(bandwidth_high)
        )
        regularization = (
            DEFAULT_MAX_RATIO_REGULARIZATION
            if bandwidth_ridge is None
            else float(bandwidth_ridge)
        )
        return select_max_ratio_kernel_bandwidth(
            X,
            Y,
            kernel=kernel,
            num=grid_size,
            low=grid_low,
            high=grid_high,
            selection_frac=bandwidth_selection_frac,
            seed=bandwidth_seed,
            regularization=regularization,
        )
    raise ValueError(
        "bandwidth_source must be 'median' or 'max_ratio'."
    )


def _summarize_stats_fast(stats, alpha):
    """Summarize permutation statistics."""
    q_index = int(np.ceil(stats.shape[0] * (1.0 - float(alpha)))) - 1
    stats = np.real_if_close(np.asarray(stats), tol=1000)
    threshold = float(np.sort(stats)[q_index])
    observed = float(stats[0])
    pvalue = float((1.0 + np.sum(stats[1:] >= stats[0])) / stats.shape[0])
    return {
        "reject": bool(observed > threshold),
        "observed": observed,
        "pvalue": pvalue,
        "threshold": threshold,
        "stats": stats,
    }


def _summarize_method_stats(stats, alpha, spec):
    summary = _summarize_stats_fast(stats, alpha)
    if _is_nystrom_method(spec.name):
        seed = spec.ctor_kwargs.get("random_state", spec.eval_kwargs.get("random_state", 0))
        reject, threshold = spec.module.permutation_decision(
            summary["stats"], alpha=alpha, rng=np.random.default_rng(seed))
        summary.update(reject=bool(reject), threshold=threshold)
    return summary


def _split_method_kwargs(method_name, kwargs):
    method_name = str(method_name)
    if _is_ctt_method(method_name):
        return {}, {k: v for k, v in kwargs.items() if k in {"g", "s", "delta", "seed"}}
    preprocess_keys = {
        "M",
        "gaussian_eps",
        "Delta",
        "drop_tol",
        "max_components",
    }
    eval_keys = set()
    if method_name == "cdq":
        eval_keys.add("block_size")
    if method_name == "block":
        eval_keys |= {"mmd_block_size", "shuffle", "shuffle_seed"}
    if method_name == "linear":
        eval_keys |= {"shuffle", "shuffle_seed"}
    if method_name == "rff":
        preprocess_keys |= {"num_features", "random_state", "stat_type"}
    if _is_nystrom_method(method_name):
        preprocess_keys |= {
            "num_landmarks",
            "landmark_method",
            "random_state",
            "singular_value_floor",
        }
    if method_name == "incomplete_ustat":
        preprocess_keys |= {
            "num_pairs",
            "design_size",
            "num_superdiagonals",
            "design",
            "replace",
            "random_state",
        }
        eval_keys |= {"shuffle", "shuffle_seed"}
    return (
        {k: v for k, v in kwargs.items() if k in preprocess_keys},
        {k: v for k, v in kwargs.items() if k in eval_keys},
    )


def _build_method_preprocessor(X, Y, spec, kernel, kernel_params):
    kwargs = _resolved_eval_kwargs(spec, len(X))
    kwargs.update(spec.ctor_kwargs)
    preprocess_kwargs, eval_kwargs = _split_method_kwargs(spec.name, kwargs)
    call_kernel_params = {
        k: v for k, v in kernel_params.items() if k in {"sigma", "lambdas"}
    }
    Z = np.vstack([np.asarray(X), np.asarray(Y)])
    module = spec.module

    t0 = time.perf_counter()
    if _is_ctt_method(spec.name):
        kernel = str(kernel).lower()
        if kernel == "gaussian":
            lambdas = np.asarray(
                kernel_params.get("lambdas", kernel_params.get("bandwidth")),
                dtype=np.float64,
            ).ravel()
            if lambdas.size == 0:
                raise ValueError("Gaussian CTT needs a positive bandwidth.")
            ctt_kernel = "gauss"
            ctt_lam = float(np.sqrt(2.0) * lambdas[0])
        elif kernel == "laplace":
            sigma = np.asarray(kernel_params.get("sigma"), dtype=np.float64).ravel()
            if sigma.size == 0:
                raise ValueError("Laplace CTT needs a positive sigma.")
            ctt_kernel = "laplace"
            ctt_lam = np.ascontiguousarray(sigma, dtype=np.double)
        else:
            raise ValueError("CTT is only available for laplace or gaussian kernels.")
        return (
            {
                "X": np.ascontiguousarray(np.asarray(X), dtype=np.double),
                "Y": np.ascontiguousarray(np.asarray(Y), dtype=np.double),
                "kernel": ctt_kernel,
                "lam": ctt_lam,
            },
            eval_kwargs,
            time.perf_counter() - t0,
        )

    if spec.name == "fenwick":
        prepared = module.prepare_offline_fenwick(
            Z,
            kernel=kernel,
            **call_kernel_params,
            **preprocess_kwargs,
        )
    elif spec.name == "cdq":
        prepared = module.prepare_cdq(
            Z,
            kernel=kernel,
            **call_kernel_params,
            **preprocess_kwargs,
        )
    else:
        class_by_method = {
            "full": "FullMMDPreprocessor",
            "rff": "RFFMMDPreprocessor",
            "nystrom_akrls": "NystromMMDPreprocessor",
            "linear": "LinearMMDPreprocessor",
            "block": "BlockMMDPreprocessor",
            "incomplete_ustat": "IncompleteUstatMMDPreprocessor",
            "fake_fenwick": "FakeFenwickMMDPreprocessor",
        }
        cls = getattr(module, class_by_method[spec.name])
        prepared = cls(
            Z,
            kernel=kernel,
            **call_kernel_params,
            **preprocess_kwargs,
        )
    return prepared, eval_kwargs, time.perf_counter() - t0


def _evaluate_prepared_method(
    prepared, H, spec, n, m, eval_kwargs, alpha, sync_timing=True
):
    module = spec.module
    t0 = time.perf_counter()
    if _is_ctt_method(spec.name):
        seed = (
            int(eval_kwargs.get("seed", 0))
            + 1_000_003 * int(n)
            + 1_009 * _parse_ctt_g(spec.name)
        )
        rng = np.random.default_rng(seed)
        null_seed = int(rng.integers(0, np.iinfo(np.uint32).max))
        statistic_seed = int(rng.integers(0, np.iinfo(np.uint32).max))
        result = module.ctt(
            prepared["X"],
            prepared["Y"],
            g=int(eval_kwargs.get("g", _parse_ctt_g(spec.name))),
            B=int(H.shape[0] - 1),
            s=int(eval_kwargs.get("s", 16)),
            lam=prepared["lam"],
            kernel=prepared["kernel"],
            null_seed=null_seed,
            statistic_seed=statistic_seed,
            alpha=float(alpha),
            delta=float(eval_kwargs.get("delta", 0.5)),
        )
        permutation_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        stats = np.asarray(result.estimator_values, dtype=np.float64)
        observed = float(result.statistic_values)
        threshold = float(result.threshold_values)
        pvalue = float(np.mean(stats >= observed))
        reject = float(result.rejects)
        postprocess_seconds = time.perf_counter() - t0
        return {
            "reject": reject,
            "observed": observed,
            "pvalue": pvalue,
            "threshold": threshold,
            "stats": stats,
            "permutation_seconds": permutation_seconds,
            "postprocess_seconds": postprocess_seconds,
        }

    if spec.name == "fenwick":
        stats = module.offline_fenwick_mmd2_permutations(
            prepared,
            H,
            int(n),
            int(m),
        )[0]
    else:
        stats = prepared.mmd_permutations(H, int(n), int(m), **eval_kwargs)[0]
    if not sync_timing:
        return _summarize_method_stats(stats, alpha, spec)

    permutation_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    summary = _summarize_method_stats(stats, alpha, spec)
    postprocess_seconds = time.perf_counter() - t0
    return {
        **summary,
        "permutation_seconds": permutation_seconds,
        "postprocess_seconds": postprocess_seconds,
    }


def run_method_once(
    X,
    Y,
    H,
    spec,
    kernel,
    kernel_params,
    alpha=0.05,
    sync_timing=True,
):
    if not sync_timing:
        prepared, eval_kwargs, _ = _build_method_preprocessor(
            X, Y, spec, kernel, kernel_params,
        )
        evaluated = _evaluate_prepared_method(
            prepared, H, spec, len(X), len(Y), eval_kwargs, alpha,
            sync_timing=False,
        )
        return {
            "algorithm": spec.name,
            "reject_at_alpha": evaluated["reject"],
            "observed": evaluated["observed"],
            "pvalue": evaluated["pvalue"],
            "threshold": evaluated["threshold"],
            "stats": evaluated["stats"],
        }

    wall_clock_start = time.perf_counter()
    prepared, eval_kwargs, preprocess_seconds = _build_method_preprocessor(
        X,
        Y,
        spec,
        kernel,
        kernel_params,
    )
    evaluated = _evaluate_prepared_method(
        prepared, H, spec, len(X), len(Y), eval_kwargs, alpha
    )
    permutation_seconds = evaluated["permutation_seconds"]
    postprocess_seconds = evaluated["postprocess_seconds"]
    elapsed = time.perf_counter() - wall_clock_start
    return {
        "algorithm": spec.name,
        "reject_at_alpha": evaluated["reject"],
        "observed": evaluated["observed"],
        "pvalue": evaluated["pvalue"],
        "threshold": evaluated["threshold"],
        "elapsed_seconds": elapsed,
        "trial_method_seconds": elapsed,
        "preprocess_seconds": preprocess_seconds,
        "permutation_seconds": permutation_seconds,
        "postprocess_seconds": postprocess_seconds,
        "stats": evaluated["stats"],
    }


def _run_trial_for_n(
    n,
    trial,
    trial_seed,
    data_generator,
    kernel,
    method_specs,
    num_permutations,
    alpha,
    bandwidth_source,
    bandwidth_metric,
    bandwidth_max_samples,
    bandwidth_grid_size,
    bandwidth_low,
    bandwidth_high,
    bandwidth_selection_frac,
    bandwidth_ridge,
):
    X, Y = data_generator(n=n, m=n, rng=trial_seed)
    bandwidth_seed = int(
        np.random.SeedSequence(
            [int(trial_seed), 0x42414E44]
        ).generate_state(1, dtype=np.uint32)[0]
    )
    selection_kwargs = dict(
        kernel=kernel,
        bandwidth_source=bandwidth_source,
        bandwidth_metric=bandwidth_metric,
        bandwidth_max_samples=bandwidth_max_samples,
        bandwidth_grid_size=bandwidth_grid_size,
        bandwidth_low=bandwidth_low,
        bandwidth_high=bandwidth_high,
        bandwidth_selection_frac=bandwidth_selection_frac,
        bandwidth_seed=bandwidth_seed,
        bandwidth_ridge=bandwidth_ridge,
    )
    bandwidth_start = time.perf_counter()
    selection = select_bandwidth(X, Y, **selection_kwargs)
    bandwidth_seconds = time.perf_counter() - bandwidth_start
    X_test = selection["test_X"]
    Y_test = selection["test_Y"]
    bandwidth_details = selection.get("details", {})
    if kernel == "laplace":
        bandwidth_key = "laplace_bandwidth"
    elif kernel == "gaussian":
        bandwidth_key = "gaussian_bandwidth"
    else:
        raise ValueError("kernel must be 'laplace' or 'gaussian'.")

    test_n = min(len(X_test), len(Y_test))
    H = make_label_matrix(test_n, test_n, num_permutations, rng=10_000 + trial_seed)
    rows = []
    for spec in method_specs:
        trial_spec = spec
        trial_landmark_seed = None
        if _is_nystrom_method(spec.name):
            nystrom_kwargs = dict(spec.eval_kwargs)
            nystrom_ctor_kwargs = dict(spec.ctor_kwargs)
            base_seed = nystrom_ctor_kwargs.pop(
                "random_state",
                nystrom_kwargs.get("random_state", 0),
            )
            if callable(base_seed):
                base_seed = base_seed(test_n)
            if base_seed is None:
                base_seed = 0
            if not isinstance(base_seed, (int, np.integer)):
                raise ValueError(
                    "The shared runner requires nystrom_seed to be an integer "
                    "or None so it can derive an independent seed per trial."
                )
            trial_landmark_seed = int(
                np.random.SeedSequence(
                    [int(base_seed), int(trial_seed), 0x4E595354]
                ).generate_state(1, dtype=np.uint32)[0]
            )
            nystrom_kwargs["random_state"] = trial_landmark_seed
            trial_spec = MethodSpec(
                spec.name,
                spec.module,
                nystrom_kwargs,
                nystrom_ctor_kwargs,
            )
        result = run_method_once(
            X_test,
            Y_test,
            H,
            trial_spec,
            kernel,
            selection,
            alpha=alpha,
            sync_timing=False,
        )
        if trial_landmark_seed is not None:
            result = dict(result)
            result["landmark_seed"] = trial_landmark_seed
        rows.append(
            {
                "N_total": 2 * test_n,
                "n": test_n,
                "d": X_test.shape[1],
                "requested_n": n,
                "requested_N_total": 2 * n,
                "selection_n": len(selection["selection_X"]),
                "test_n": test_n,
                "test_N_total": 2 * test_n,
                "trial": trial,
                "bandwidth_seed": bandwidth_seed,
                "bandwidth_selection_N_total": bandwidth_details.get(
                    "selection_N_total", len(selection["selection_X"]) + len(selection["selection_Y"])
                ),
                "bandwidth_selection_seconds": bandwidth_seconds,
                "bandwidth_selection_reused_for_test": bandwidth_details.get(
                    "selection_reused_for_test", False
                ),
                "bandwidth_reselected_per_permutation": False,
                "num_permutations": int(num_permutations),
                "num_statistics": int(len(H)),
                "kernel": kernel,
                "bandwidth_source": bandwidth_details.get(
                    "bandwidth_source", bandwidth_source
                ),
                "bandwidth": selection["bandwidth"],
                "bandwidth_score": bandwidth_details.get(
                    "selected_score", np.nan
                ),
                "bandwidth_grid_index": bandwidth_details.get(
                    "selected_index", np.nan
                ),
                "bandwidth_at_grid_boundary": bandwidth_details.get(
                    "selected_at_grid_boundary", False
                ),
                "bandwidth_regularization": bandwidth_details.get(
                    "regularization", np.nan
                ),
                bandwidth_key: selection["bandwidth"],
                "observed_mmd2": result["observed"],
                "p_value": result["pvalue"],
                **{k: v for k, v in result.items() if k != "stats"},
            }
        )
    return rows


def _split_trial_args(trial_args, worker_count):
    chunks = [[] for _ in range(int(worker_count))]
    for idx, trial_arg in enumerate(trial_args):
        chunks[idx % len(chunks)].append(trial_arg)
    return [chunk for chunk in chunks if chunk]


def _progress_update(progress, progress_lock=None):
    if progress is None:
        return
    if progress_lock is None:
        progress.update(1)
        return
    with progress_lock:
        progress.update(1)


def _run_trial_chunk_for_n(
    n,
    trial_args,
    data_generator,
    kernel,
    method_specs,
    num_permutations,
    alpha,
    bandwidth_source,
    bandwidth_metric,
    bandwidth_max_samples,
    bandwidth_grid_size,
    bandwidth_low,
    bandwidth_high,
    bandwidth_selection_frac,
    bandwidth_ridge,
    progress=None,
    progress_lock=None,
):
    rows = []
    for trial, trial_seed in trial_args:
        rows.extend(
            _run_trial_for_n(
                n,
                trial,
                trial_seed,
                data_generator,
                kernel,
                method_specs,
                num_permutations,
                alpha,
                bandwidth_source,
                bandwidth_metric,
                bandwidth_max_samples,
                bandwidth_grid_size,
                bandwidth_low,
                bandwidth_high,
                bandwidth_selection_frac,
                bandwidth_ridge,
            )
        )
        _progress_update(progress, progress_lock=progress_lock)
    return rows


def _progress_bar(total, show_progress, desc, position=None):
    if not show_progress:
        return None
    from tqdm.auto import tqdm

    return tqdm(
        total=int(total),
        desc=desc,
        unit="trial",
        leave=True,
        dynamic_ncols=True,
        position=position,
    )


def estimate_power_vs_sample_size(
    n_values,
    data_generator,
    kernel,
    method_specs,
    num_trials=100,
    num_permutations=99,
    alpha=0.05,
    seed=123,
    bandwidth_source="median",
    bandwidth_metric="l2",
    bandwidth_max_samples=DEFAULT_BANDWIDTH_MAX_SAMPLES,
    bandwidth_grid_size=None,
    bandwidth_low=None,
    bandwidth_high=None,
    bandwidth_selection_frac=0.5,
    bandwidth_ridge=None,
    n_jobs=1,
    parallel_backend="thread",
    show_progress=True,
):
    trial_results = []
    power_curve = []
    n_jobs = int(n_jobs)
    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1.")
    parallel_backend = str(parallel_backend).lower()
    if parallel_backend not in {"thread", "serial"}:
        raise ValueError("parallel_backend must be 'thread' or 'serial'.")
    method_order = {spec.name: idx for idx, spec in enumerate(method_specs)}
    n_values = [int(n) for n in n_values]
    outer_progress = _progress_bar(
        len(n_values),
        show_progress,
        f"{kernel} settings",
        position=0,
    )
    try:
        for n in n_values:
            trial_args = [
                (trial, int(seed) + int(n) + trial) for trial in range(int(num_trials))
            ]
            n_rows = []
            trial_progress = _progress_bar(
                len(trial_args),
                show_progress,
                f"{kernel} n={n}",
                position=1,
            )
            try:
                if n_jobs == 1 or parallel_backend == "serial":
                    n_rows.extend(
                        _run_trial_chunk_for_n(
                            n,
                            trial_args,
                            data_generator,
                            kernel,
                            method_specs,
                            num_permutations,
                            alpha,
                            bandwidth_source,
                            bandwidth_metric,
                            bandwidth_max_samples,
                            bandwidth_grid_size,
                            bandwidth_low,
                            bandwidth_high,
                            bandwidth_selection_frac,
                            bandwidth_ridge,
                            progress=trial_progress,
                        )
                    )
                else:
                    worker_count = min(n_jobs, len(trial_args))
                    trial_chunks = _split_trial_args(trial_args, worker_count)
                    progress_lock = threading.Lock()
                    with ThreadPoolExecutor(max_workers=len(trial_chunks)) as executor:
                        futures = [
                            executor.submit(
                                _run_trial_chunk_for_n,
                                n,
                                chunk,
                                data_generator,
                                kernel,
                                method_specs,
                                num_permutations,
                                alpha,
                                bandwidth_source,
                                bandwidth_metric,
                                bandwidth_max_samples,
                                bandwidth_grid_size,
                                bandwidth_low,
                                bandwidth_high,
                                bandwidth_selection_frac,
                                bandwidth_ridge,
                                trial_progress,
                                progress_lock,
                            )
                            for chunk in trial_chunks
                        ]
                        for future in as_completed(futures):
                            n_rows.extend(future.result())
            finally:
                if trial_progress is not None:
                    trial_progress.close()
            n_rows.sort(
                key=lambda row: (
                    row["trial"],
                    method_order.get(row["algorithm"], 10**9),
                )
            )
            trial_results.extend(n_rows)
            for spec in method_specs:
                sub = [r for r in n_rows if r["algorithm"] == spec.name]
                if not sub:
                    continue
                bandwidth_field = (
                    "laplace_bandwidth" if kernel == "laplace" else "gaussian_bandwidth"
                )
                test_sizes = {int(r["test_n"]) for r in sub}
                selection_sizes = {int(r["selection_n"]) for r in sub}
                bandwidth_sources = {str(r["bandwidth_source"]) for r in sub}
                if len(test_sizes) != 1:
                    raise RuntimeError(
                        "All trials for one sample-size setting must use equal test sizes."
                    )
                if len(bandwidth_sources) != 1:
                    raise RuntimeError(
                        "All trials for one sample-size setting must use one "
                        "bandwidth source."
                    )
                test_n = test_sizes.pop()
                selection_n = (
                    next(iter(selection_sizes)) if len(selection_sizes) == 1
                    else float(np.mean([r["selection_n"] for r in sub]))
                )
                bandwidth_scores = np.asarray(
                    [r["bandwidth_score"] for r in sub],
                    dtype=np.float64,
                )
                bandwidth_grid_indices = np.asarray(
                    [r["bandwidth_grid_index"] for r in sub],
                    dtype=np.float64,
                )
                finite_scores = bandwidth_scores[np.isfinite(bandwidth_scores)]
                finite_grid_indices = bandwidth_grid_indices[
                    np.isfinite(bandwidth_grid_indices)
                ]
                power_curve.append(
                    {
                        "n": test_n,
                        "N_total": 2 * test_n,
                        "requested_n": n,
                        "requested_N_total": 2 * n,
                        "selection_n": selection_n,
                        "selection_N_total": int(np.mean([
                            r["bandwidth_selection_N_total"] for r in sub
                        ])),
                        "test_n": test_n,
                        "kernel": kernel,
                        "algorithm": spec.name,
                        "bandwidth_source": bandwidth_sources.pop(),
                        "power": float(np.mean([r["reject_at_alpha"] for r in sub])),
                        "mean_p_value": float(np.mean([r["p_value"] for r in sub])),
                        "mean_observed_mmd2": float(
                            np.mean([r["observed_mmd2"] for r in sub])
                        ),
                        "mean_bandwidth": float(
                            np.mean([r[bandwidth_field] for r in sub])
                        ),
                        "mean_bandwidth_score": (
                            float(np.mean(finite_scores))
                            if len(finite_scores)
                            else np.nan
                        ),
                        "mean_bandwidth_grid_index": (
                            float(np.mean(finite_grid_indices))
                            if len(finite_grid_indices)
                            else np.nan
                        ),
                        "grid_boundary_fraction": float(
                            np.mean(
                                [
                                    r["bandwidth_at_grid_boundary"]
                                    for r in sub
                                ]
                            )
                        ),
                        "num_trials": len(sub),
                    }
                )
            if outer_progress is not None:
                outer_progress.update(1)
    finally:
        if outer_progress is not None:
            outer_progress.close()
    return {"trial_results": trial_results, "power_curve": power_curve}


def save_result(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(result, f)
    return path


__all__ = ['AVAILABLE_METHODS', 'MethodSpec', 'default_method_specs', 'estimate_power_vs_sample_size', 'run_method_once', 'save_result', 'select_bandwidth']
