#!/usr/bin/env python3
"""Measure batched likelihood throughput using the catalogue analysis configuration."""

import argparse
import json
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from scripts.shared.paths import BASE_DIR
from scripts.shared.settings import SAMPLER_RUN_IDS

jax.config.update("jax_enable_x64", True)

from scripts.analysis.jim.event_config import setup_complete_configuration

# Configuration

_REPO_ROOT = BASE_DIR
_OUTDIR = _REPO_ROOT / "outdir"
_NS_AW_SUBDIR = SAMPLER_RUN_IDS["blackjax-ns-aw"]

EVENTS = {
    "cheap_xphm": {
        "label": "GW190521 / XPHM",
        "event_name": "GW190521_030229",
        "waveform_name": "IMRPhenomXPHM",
        "likelihood_type": 0,
    },
    "cheap_xas": {
        "label": "GW190521 / XAS",
        "event_name": "GW190521_030229",
        "waveform_name": "IMRPhenomXAS",
        "likelihood_type": 0,
    },
    "cheap_pv2": {
        "label": "GW190521 / Pv2",
        "event_name": "GW190521_030229",
        "waveform_name": "IMRPhenomPv2",
        "likelihood_type": 0,
    },
    "cheap_pv2pm": {
        "label": "GW190521 / Pv2 (PM)",
        "event_name": "GW190521_030229",
        "waveform_name": "IMRPhenomPv2",
        "likelihood_type": 1,
    },
    "median_xphm": {
        "label": "GW150914 / XPHM",
        "event_name": "GW150914_095045",
        "waveform_name": "IMRPhenomXPHM",
        "likelihood_type": 0,
    },
    "median_xas": {
        "label": "GW150914 / XAS",
        "event_name": "GW150914_095045",
        "waveform_name": "IMRPhenomXAS",
        "likelihood_type": 0,
    },
    "median_pv2": {
        "label": "GW150914 / Pv2",
        "event_name": "GW150914_095045",
        "waveform_name": "IMRPhenomPv2",
        "likelihood_type": 0,
    },
    "median_pv2pm": {
        "label": "GW150914 / Pv2 (PM)",
        "event_name": "GW150914_095045",
        "waveform_name": "IMRPhenomPv2",
        "likelihood_type": 1,
    },
    "expensive_xphm": {
        "label": "GW190924 / XPHM",
        "event_name": "GW190924_021846",
        "waveform_name": "IMRPhenomXPHM",
        "likelihood_type": 0,
    },
    "expensive_xas": {
        "label": "GW190924 / XAS",
        "event_name": "GW190924_021846",
        "waveform_name": "IMRPhenomXAS",
        "likelihood_type": 0,
    },
    "expensive_pv2": {
        "label": "GW190924 / Pv2",
        "event_name": "GW190924_021846",
        "waveform_name": "IMRPhenomPv2",
        "likelihood_type": 0,
    },
    "expensive_pv2pm": {
        "label": "GW190924 / Pv2 (PM)",
        "event_name": "GW190924_021846",
        "waveform_name": "IMRPhenomPv2",
        "likelihood_type": 1,
    },
}

# Powers of two and the odd sizes just below them: the cost per evaluation depends on how often
# the batch size divides by two, so both are timed
BATCH_SIZES = sorted({2**k for k in range(16)} | {2**k - 1 for k in range(1, 16)})

N_WARMUP = 3
N_TIMING = 5
N_LOOP = 20


def _is_oom(exc: Exception) -> bool:
    msg = str(exc)
    return "RESOURCE_EXHAUSTED" in msg or "Out of memory" in msg or "OOM" in msg


def _setup_config(event_name: str, waveform_name: str, likelihood_type: int) -> dict:
    """Likelihood and transforms exactly as the production NS AW run builds them."""
    return setup_complete_configuration(
        event_name,
        sampler_type="blackjax-ns-aw",
        outdir=str(_OUTDIR),
        waveform=waveform_name,
        likelihood_type=likelihood_type,
    )


def _load_likelihood_params(
    cfg: dict, waveform_name: str, likelihood_type: int, points: str, max_n: int, seed: int = 42
) -> dict:
    """Draw points in prior space and map them to likelihood space."""
    names = list(cfg["prior"].parameter_names)
    if points == "posterior":
        wf_dir = waveform_name if likelihood_type == 0 else f"{waveform_name}_PM"
        csv_path = (
            _OUTDIR / wf_dir / "blackjax-ns-aw" / _NS_AW_SUBDIR / cfg["event_name"] / "samples.csv"
        )
        df = pd.read_csv(csv_path)
        idx = np.random.default_rng(seed).choice(len(df), size=max_n, replace=True)
        prior_params = {k: jnp.asarray(df[k].to_numpy()[idx]) for k in names}
    else:
        prior_params = cfg["prior"].sample(jax.random.key(seed), max_n)

    def to_likelihood(p):
        for transform in cfg["likelihood_transforms"]:
            p = transform.forward(p)
        return p

    return jax.jit(jax.vmap(to_likelihood))(prior_params)


def _environment() -> dict:
    """Device, driver and package versions of this run."""
    try:
        gpu, driver = (
            subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version",
                    "--format=csv,noheader",
                    "--id=0",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .split(", ")
        )
    except (OSError, subprocess.CalledProcessError, ValueError):
        gpu, driver = None, None
    return {
        "device": str(jax.devices()[0]),
        "gpu_name": gpu,
        "driver_version": driver,
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "xla_allocator": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR"),
        "xla_preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        "packages": {p: version(p) for p in ("jax", "jaxlib", "ripplegw", "jimgw")},
    }


def _time_batch(
    likelihood, all_params: dict, bs: int, n_freq: int, n_warmup: int, n_timing: int, n_loop: int
) -> dict | None:
    """Time vmap(likelihood.evaluate) at one batch size; None on OOM."""
    n_points = len(next(iter(all_params.values())))
    idx = (np.arange(n_loop * bs) % n_points).reshape(n_loop, bs)
    params = {k: v[idx] for k, v in all_params.items()}
    batched_eval = jax.jit(lambda p: jax.lax.map(jax.vmap(likelihood.evaluate), p))

    print(f"\n  batch_size = {bs:>7d}", end=" ", flush=True)

    try:
        t0 = time.perf_counter()
        logL = batched_eval(params)
        logL.block_until_ready()
        jit_time = time.perf_counter() - t0
        print(f"  compile+run: {jit_time:.3f}s", end="", flush=True)
    except Exception as exc:
        if _is_oom(exc):
            print("  → OOM, stopping.")
            return None
        raise

    try:
        for _ in range(n_warmup):
            logL = batched_eval(params)
            logL.block_until_ready()
    except Exception as exc:
        if _is_oom(exc):
            print("  → OOM on warmup, stopping.")
            return None
        raise

    times: list[float] = []
    for _ in range(n_timing):
        try:
            t0 = time.perf_counter()
            logL = batched_eval(params)
            logL.block_until_ready()
            times.append(time.perf_counter() - t0)
        except Exception as exc:
            if _is_oom(exc):
                print(f"  → OOM during timing, discarding batch_size={bs}.")
                return None
            raise

    # The median is robust to single calls slowed by other jobs on the node
    times = [t / n_loop for t in times]
    median_t = float(np.median(times))
    mean_t = float(np.mean(times))
    std_t = float(np.std(times, ddof=1)) if len(times) > 1 else 0.0
    throughput = bs / median_t

    print(
        f"  →  median {median_t * 1000:.2f} ms, mean {mean_t * 1000:.2f} ± {std_t * 1000:.2f} ms"
        f"  ({throughput:.0f} evals/s)"
    )

    return {
        "batch_size": bs,
        "n_freq": n_freq,
        "jit_time_s": float(jit_time),
        "median_time_s": median_t,
        "mean_time_s": mean_t,
        "std_time_s": std_t,
        "throughput_evals_per_s": throughput,
        "n_timing_runs": len(times),
        "times_s": times,
        "n_batches_per_call": n_loop,
        "mean_logL": float(np.mean(np.asarray(logL))),
    }


def run_benchmark(
    event_key: str,
    batch_sizes: list[int],
    extra_batch_sizes: list[int],
    n_warmup: int,
    n_timing: int,
    n_loop: int,
    points: str,
) -> tuple[list[dict], list[dict]]:
    """Time the batch-size grid, then each extra (sampler) batch size."""
    cfg = EVENTS[event_key]
    event_name = cfg["event_name"]
    waveform_name = cfg["waveform_name"]
    likelihood_type = cfg["likelihood_type"]

    print(f"\n{'=' * 70}")
    print(f"  Config   : {cfg['label']}")
    print(f"  PM       : {likelihood_type == 1}")
    print(f"  Points   : {points}")
    print(f"{'=' * 70}")

    run_cfg = _setup_config(event_name, waveform_name, likelihood_type)
    likelihood = run_cfg["likelihood"]
    n_freq = len(likelihood.frequencies)
    print(f"  n_freq   : {n_freq}")

    max_bs = max(batch_sizes)
    print(f"  Loading {points} points (n={max_bs}) ...", flush=True)
    all_params = _load_likelihood_params(run_cfg, waveform_name, likelihood_type, points, max_bs)

    results: list[dict] = []
    first_oom = float("inf")
    for bs in batch_sizes:
        r = _time_batch(likelihood, all_params, bs, n_freq, n_warmup, n_timing, n_loop)
        if r is None:
            first_oom = bs
            break
        results.append(r)

    # Sampler batch sizes within the grid range and below the first OOM, timed exactly instead of
    # interpolated (an OOM here just skips that batch)
    extra_results: list[dict] = []
    for bs in sorted(set(extra_batch_sizes)):
        if bs < first_oom and bs <= max(batch_sizes) and bs not in batch_sizes:
            r = _time_batch(likelihood, all_params, bs, n_freq, n_warmup, n_timing, n_loop)
            if r is not None:
                extra_results.append(r)

    return results, extra_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Likelihood batch scaling benchmark (single config)"
    )
    parser.add_argument("--event-key", required=True, choices=list(EVENTS.keys()))
    parser.add_argument(
        "--outdir",
        default=str(_REPO_ROOT / "outdir" / "benchmarks" / "likelihood"),
        help="Directory for result JSON",
    )
    parser.add_argument("--n-warmup", type=int, default=N_WARMUP)
    parser.add_argument("--n-timing", type=int, default=N_TIMING)
    parser.add_argument(
        "--n-loop",
        type=int,
        default=N_LOOP,
        help="Batches evaluated per timed call inside one compiled loop",
    )
    parser.add_argument("--max-batch", type=int, default=32768)
    parser.add_argument(
        "--extra-batches",
        type=int,
        nargs="*",
        default=[],
        help="Extra batch sizes (e.g. the production samplers' own) timed after the grid",
    )
    parser.add_argument(
        "--points",
        choices=("posterior", "prior"),
        default="posterior",
        help="Evaluate at production NS AW posterior samples or at prior draws",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    batch_sizes = [bs for bs in BATCH_SIZES if bs <= args.max_batch]

    environment = _environment()
    print("Environment:", json.dumps(environment))
    print(f"Event key: {args.event_key}")
    print(f"Batch sizes: {batch_sizes}")

    results, extra_results = run_benchmark(
        args.event_key,
        batch_sizes,
        args.extra_batches,
        args.n_warmup,
        args.n_timing,
        args.n_loop,
        args.points,
    )

    cfg = EVENTS[args.event_key]
    out = {
        "event_key": args.event_key,
        "event_name": cfg["event_name"],
        "waveform_name": cfg["waveform_name"],
        "likelihood_type": cfg["likelihood_type"],
        "label": cfg["label"],
        "n_warmup": args.n_warmup,
        "n_timing": args.n_timing,
        "n_loop": args.n_loop,
        "points": args.points,
        "environment": environment,
        "results": results,
        "extra_results": extra_results,
    }

    json_path = outdir / f"likelihood_{args.event_key}.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {json_path}")


if __name__ == "__main__":
    main()
