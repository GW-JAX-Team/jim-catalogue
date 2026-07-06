#!/usr/bin/env python3
"""
Batch scaling benchmark: waveform throughput vs batch size (single config).

Run one (waveform, freq-key) combination per SLURM job. Use submit_benchmarks.sh
to dispatch all combinations in parallel.

Usage:
    python batch_scaling_waveform.py --waveform IMRPhenomXPHM --freq-key median
"""

import json
import time
import argparse
from pathlib import Path

import pandas as pd
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from ripplegw import waveform_preset
from jimgw.core.single_event.transforms import SpinAnglesToCartesianSpinTransform

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUTDIR = _REPO_ROOT / "outdir"
_NS_AW_SUBDIR = "batch_Nlive-1k"

# f_ref matches the bilby reference frequency used in the analysis runs.
FREQ_CONFIGS = {
    "cheap": {
        "event": "GW190521_030229",
        "f_min": 20.0,
        "f_max": 224.25,   # +1 df so arange includes 224.0, matching bilby's n_freq
        "duration": 4.0,
        "f_ref": 10.0,
    },
    "median": {
        "event": "GW150914_095045",
        "f_min": 20.0,
        "f_max": 896.25,   # +1 df so arange includes 896.0, matching bilby's n_freq
        "duration": 4.0,
        "f_ref": 20.0,
    },
    "expensive": {
        "event": "GW190924_021846",
        "f_min": 20.0,
        "f_max": 3584.03125,   # +1 df so arange includes 3584.0, matching bilby's n_freq
        "duration": 32.0,
        "f_ref": 20.0,
    },
}

WAVEFORMS = ["IMRPhenomPv2", "IMRPhenomXPHM", "IMRPhenomXAS"]

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096,
               8192, 16384, 32768, 65536, 131072]

N_WARMUP = 3
N_TIMING = 5


def _is_oom(exc: Exception) -> bool:
    msg = str(exc)
    return "RESOURCE_EXHAUSTED" in msg or "Out of memory" in msg or "OOM" in msg


def _load_posterior_params(
    event_name: str,
    waveform_name: str,
    max_n: int,
    f_ref: float,
    seed: int = 42,
) -> dict:
    """Load posterior samples and convert to waveform parameter space."""
    if waveform_name == "IMRPhenomXAS":
        sample_wf = "IMRPhenomXAS"
    elif waveform_name == "IMRPhenomPv2":
        sample_wf = "IMRPhenomPv2"
    else:
        sample_wf = "IMRPhenomXPHM"
    csv_path = _OUTDIR / sample_wf / "blackjax-ns-aw" / _NS_AW_SUBDIR / event_name / "samples.csv"

    df = pd.read_csv(csv_path)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=max_n, replace=True)
    df = df.iloc[idx].reset_index(drop=True)

    M_c = jnp.array(df["M_c"].values)
    q = jnp.array(df["q"].values)
    eta = q / (1.0 + q) ** 2
    d_L = jnp.array(df["d_L"].values)
    phase_c = jnp.array(df["phase_c"].values)

    if waveform_name == "IMRPhenomXAS":
        return {
            "M_c": M_c,
            "eta": eta,
            "s1_z": jnp.array(df["s1_z"].values),
            "s2_z": jnp.array(df["s2_z"].values),
            "iota": jnp.array(df["iota"].values),
            "d_L": d_L,
            "phase_c": phase_c,
        }

    # Precessing: apply SpinAnglesToCartesianSpinTransform
    spin_t = SpinAnglesToCartesianSpinTransform(freq_ref=f_ref, fixed_phase=False)
    spin_in = {
        "M_c": M_c,
        "q": q,
        "phase_c": phase_c,
        "a_1": jnp.array(df["a_1"].values),
        "a_2": jnp.array(df["a_2"].values),
        "tilt_1": jnp.array(df["tilt_1"].values),
        "tilt_2": jnp.array(df["tilt_2"].values),
        "phi_jl": jnp.array(df["phi_jl"].values),
        "phi_12": jnp.array(df["phi_12"].values),
        "theta_jn": jnp.array(df["theta_jn"].values),
    }
    out = jax.vmap(spin_t.forward)(spin_in)
    return {
        "M_c": M_c,
        "eta": eta,
        "s1_x": out["s1_x"],
        "s1_y": out["s1_y"],
        "s1_z": out["s1_z"],
        "s2_x": out["s2_x"],
        "s2_y": out["s2_y"],
        "s2_z": out["s2_z"],
        "iota": out["iota"],
        "d_L": d_L,
        "phase_c": phase_c,
    }


def run_benchmark(
    waveform_name: str,
    freq_key: str,
    batch_sizes: list[int],
    n_warmup: int,
    n_timing: int,
) -> list[dict]:
    cfg = FREQ_CONFIGS[freq_key]
    f_ref = cfg["f_ref"]

    f = jnp.arange(cfg["f_min"], cfg["f_max"], 1.0 / cfg["duration"])
    n_freq = len(f)

    print(f"\n{'='*70}")
    print(f"  Waveform : {waveform_name}")
    print(f"  Event    : {cfg['event']}  (n_freq={n_freq})")
    print(f"{'='*70}")

    waveform = waveform_preset[waveform_name](f_ref=f_ref)

    max_bs = max(batch_sizes)
    print(f"  Loading posterior samples (n={max_bs}) ...", flush=True)
    all_params = _load_posterior_params(cfg["event"], waveform_name, max_bs, f_ref)

    results: list[dict] = []

    for bs in batch_sizes:
        params = {k: v[:bs] for k, v in all_params.items()}
        batched_fn = jax.jit(jax.vmap(lambda p: waveform(f, p)))

        print(f"\n  batch_size = {bs:>7d}", end=" ", flush=True)

        try:
            t0 = time.perf_counter()
            out = batched_fn(params)
            out["p"].block_until_ready()
            out["c"].block_until_ready()
            jit_time = time.perf_counter() - t0
            print(f"  compile+run: {jit_time:.3f}s", end="", flush=True)
        except Exception as exc:
            if _is_oom(exc):
                print("  → OOM, stopping.")
                break
            raise

        try:
            for _ in range(n_warmup):
                out = batched_fn(params)
                out["p"].block_until_ready()
                out["c"].block_until_ready()
        except Exception as exc:
            if _is_oom(exc):
                print("  → OOM on warmup, stopping.")
                break
            raise

        times: list[float] = []
        oom_in_timing = False
        for _ in range(n_timing):
            try:
                t0 = time.perf_counter()
                out = batched_fn(params)
                out["p"].block_until_ready()
                out["c"].block_until_ready()
                times.append(time.perf_counter() - t0)
            except Exception as exc:
                if _is_oom(exc):
                    oom_in_timing = True
                    break
                raise

        if oom_in_timing or not times:
            print(f"  → OOM during timing, discarding batch_size={bs}.")
            break

        mean_t = float(np.mean(times))
        std_t = float(np.std(times, ddof=1)) if len(times) > 1 else 0.0
        throughput = bs / mean_t

        print(
            f"  →  {mean_t*1000:.2f} ± {std_t*1000:.2f} ms"
            f"  ({throughput:.0f} wf/s)"
        )

        results.append({
            "batch_size": bs,
            "n_freq": n_freq,
            "jit_time_s": float(jit_time),
            "mean_time_s": mean_t,
            "std_time_s": std_t,
            "throughput_wf_per_s": throughput,
            "n_timing_runs": len(times),
        })

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Waveform batch scaling benchmark (single config)"
    )
    parser.add_argument("--waveform", required=True, choices=WAVEFORMS)
    parser.add_argument("--freq-key", required=True, choices=list(FREQ_CONFIGS.keys()))
    parser.add_argument(
        "--outdir", default=str(_REPO_ROOT / "outdir" / "benchmarks"),
        help="Directory for result JSON",
    )
    parser.add_argument("--n-warmup", type=int, default=N_WARMUP)
    parser.add_argument("--n-timing", type=int, default=N_TIMING)
    parser.add_argument("--max-batch", type=int, default=131072)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    batch_sizes = [bs for bs in BATCH_SIZES if bs <= args.max_batch]

    print("JAX devices:", jax.devices())
    print(f"Waveform : {args.waveform}")
    print(f"Freq key : {args.freq_key}")
    print(f"Batch sizes: {batch_sizes}")

    results = run_benchmark(
        args.waveform, args.freq_key, batch_sizes, args.n_warmup, args.n_timing
    )

    out = {
        "waveform": args.waveform,
        "freq_key": args.freq_key,
        "freq_config": FREQ_CONFIGS[args.freq_key],
        "n_warmup": args.n_warmup,
        "n_timing": args.n_timing,
        "results": results,
    }

    json_path = outdir / f"waveform_{args.waveform}_{args.freq_key}.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {json_path}")


if __name__ == "__main__":
    main()
