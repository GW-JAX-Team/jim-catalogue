#!/usr/bin/env python3
"""
Batch scaling benchmark: likelihood evaluation throughput vs batch size (single config).

Run one event-key per SLURM job. Use submit_benchmarks.sh to dispatch all
combinations in parallel.

Usage:
    python batch_scaling_likelihood.py --event-key median_xphm
"""


import glob
import json
import pickle
import time
import argparse
from pathlib import Path

import pandas as pd
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jim.common_config import (
    setup_waveform,
    setup_detectors,
    setup_likelihood,
)
from jimgw.core.single_event.transforms import (
    SpinAnglesToCartesianSpinTransform,
    SkyFrameToDetectorFrameSkyPositionTransform,
)
from jimgw.core.transforms import reverse_bijective_transform

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUTDIR = _REPO_ROOT / "outdir"
_NS_AW_SUBDIR = "batch_Nlive-1k"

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

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]

N_WARMUP = 3
N_TIMING = 5


def _is_oom(exc: Exception) -> bool:
    msg = str(exc)
    return "RESOURCE_EXHAUSTED" in msg or "Out of memory" in msg or "OOM" in msg


def _find_data_dump(event_name: str, waveform_name: str, likelihood_type: int) -> str:
    wf_dir = waveform_name if likelihood_type == 0 else f"{waveform_name}_PM"
    event_dir = _OUTDIR / wf_dir / "bilby" / event_name / "data"
    pattern = str(event_dir / f"{event_name}_data0_*_generation_data_dump.pickle")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No data dump found at {pattern}")
    return matches[0]


def _setup_likelihood(event_name: str, waveform_name: str, likelihood_type: int):
    dump_path = _find_data_dump(event_name, waveform_name, likelihood_type)
    print(f"  Loading data dump: {dump_path}")

    with open(dump_path, "rb") as f:
        data_dump = pickle.load(f)

    f_ref = float(data_dump.meta_data["command_line_args"]["reference_frequency"])
    waveform, _aligned_spin = setup_waveform(waveform_name, f_ref)
    ifos = setup_detectors(data_dump)
    likelihood = setup_likelihood(data_dump, ifos, waveform, likelihood_type=likelihood_type)

    return likelihood, data_dump, ifos, f_ref


def _load_posterior_likelihood_params(
    event_name: str,
    waveform_name: str,
    likelihood_type: int,
    data_dump,
    ifos,
    f_ref: float,
    max_n: int,
    seed: int = 42,
) -> dict:
    """Load posterior samples and convert to likelihood parameter space."""
    wf_dir = waveform_name if likelihood_type == 0 else f"{waveform_name}_PM"
    csv_path = _OUTDIR / wf_dir / "blackjax-ns-aw" / _NS_AW_SUBDIR / event_name / "samples.csv"

    df = pd.read_csv(csv_path)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=max_n, replace=True)
    df = df.iloc[idx].reset_index(drop=True)

    M_c = jnp.array(df["M_c"].values)
    q = jnp.array(df["q"].values)
    eta = q / (1.0 + q) ** 2
    d_L = jnp.array(df["d_L"].values)
    t_c = jnp.array(df["t_c"].values)
    psi = jnp.array(df["psi"].values)

    # Convert azimuth/zenith → ra/dec.
    # All events use reference_frame=H1L1V1, so the sky transform uses H1 and L1.
    ifos_dict = {ifo.name: ifo for ifo in ifos}
    sky_t = reverse_bijective_transform(
        SkyFrameToDetectorFrameSkyPositionTransform(
            trigger_time=data_dump.trigger_time,
            ifos=[ifos_dict["H1"], ifos_dict["L1"]],
        )
    )
    sky_out = jax.vmap(sky_t.forward)({
        "zenith": jnp.array(df["zenith"].values),
        "azimuth": jnp.array(df["azimuth"].values),
    })
    ra = sky_out["ra"]
    dec = sky_out["dec"]

    is_aligned = (waveform_name == "IMRPhenomXAS")
    is_pm = (likelihood_type == 1)

    if is_aligned:
        return {
            "M_c": M_c,
            "eta": eta,
            "s1_z": jnp.array(df["s1_z"].values),
            "s2_z": jnp.array(df["s2_z"].values),
            "iota": jnp.array(df["iota"].values),
            "d_L": d_L,
            "t_c": t_c,
            "psi": psi,
            "phase_c": jnp.array(df["phase_c"].values),
            "ra": ra,
            "dec": dec,
        }

    spin_t = SpinAnglesToCartesianSpinTransform(freq_ref=f_ref, fixed_phase=is_pm)
    spin_in = {
        "M_c": M_c,
        "q": q,
        "a_1": jnp.array(df["a_1"].values),
        "a_2": jnp.array(df["a_2"].values),
        "tilt_1": jnp.array(df["tilt_1"].values),
        "tilt_2": jnp.array(df["tilt_2"].values),
        "phi_jl": jnp.array(df["phi_jl"].values),
        "phi_12": jnp.array(df["phi_12"].values),
        "theta_jn": jnp.array(df["theta_jn"].values),
    }
    if not is_pm:
        spin_in["phase_c"] = jnp.array(df["phase_c"].values)

    spun = jax.vmap(spin_t.forward)(spin_in)
    result = {
        "M_c": M_c,
        "eta": eta,
        "s1_x": spun["s1_x"],
        "s1_y": spun["s1_y"],
        "s1_z": spun["s1_z"],
        "s2_x": spun["s2_x"],
        "s2_y": spun["s2_y"],
        "s2_z": spun["s2_z"],
        "iota": spun["iota"],
        "d_L": d_L,
        "t_c": t_c,
        "psi": psi,
        "ra": ra,
        "dec": dec,
    }
    if not is_pm:
        result["phase_c"] = jnp.array(df["phase_c"].values)
    return result


def run_benchmark(
    event_key: str,
    batch_sizes: list[int],
    n_warmup: int,
    n_timing: int,
) -> list[dict]:
    cfg = EVENTS[event_key]
    event_name = cfg["event_name"]
    waveform_name = cfg["waveform_name"]
    likelihood_type = cfg["likelihood_type"]

    print(f"\n{'='*70}")
    print(f"  Config   : {cfg['label']}")
    print(f"  PM       : {likelihood_type == 1}")
    print(f"{'='*70}")

    likelihood, data_dump, ifos, f_ref = _setup_likelihood(
        event_name, waveform_name, likelihood_type
    )
    n_freq = len(likelihood.frequencies)
    print(f"  n_freq   : {n_freq}")

    max_bs = max(batch_sizes)
    print(f"  Loading posterior samples (n={max_bs}) ...", flush=True)
    all_params = _load_posterior_likelihood_params(
        event_name, waveform_name, likelihood_type, data_dump, ifos, f_ref, max_bs
    )

    def single_eval(p):
        return likelihood.evaluate(p)

    results: list[dict] = []

    for bs in batch_sizes:
        params = {k: v[:bs] for k, v in all_params.items()}
        batched_eval = jax.jit(jax.vmap(single_eval))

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
                break
            raise

        try:
            for _ in range(n_warmup):
                logL = batched_eval(params)
                logL.block_until_ready()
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
                logL = batched_eval(params)
                logL.block_until_ready()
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
            f"  ({throughput:.0f} evals/s)"
        )

        results.append({
            "batch_size": bs,
            "n_freq": n_freq,
            "jit_time_s": float(jit_time),
            "mean_time_s": mean_t,
            "std_time_s": std_t,
            "throughput_evals_per_s": throughput,
            "n_timing_runs": len(times),
        })

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Likelihood batch scaling benchmark (single config)"
    )
    parser.add_argument("--event-key", required=True, choices=list(EVENTS.keys()))
    parser.add_argument(
        "--outdir", default=str(_REPO_ROOT / "outdir" / "benchmarks"),
        help="Directory for result JSON",
    )
    parser.add_argument("--n-warmup", type=int, default=N_WARMUP)
    parser.add_argument("--n-timing", type=int, default=N_TIMING)
    parser.add_argument("--max-batch", type=int, default=32768)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    batch_sizes = [bs for bs in BATCH_SIZES if bs <= args.max_batch]

    print("JAX devices:", jax.devices())
    print(f"Event key: {args.event_key}")
    print(f"Batch sizes: {batch_sizes}")

    results = run_benchmark(
        args.event_key, batch_sizes, args.n_warmup, args.n_timing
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
        "results": results,
    }

    json_path = outdir / f"likelihood_{args.event_key}.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {json_path}")


if __name__ == "__main__":
    main()
