#!/usr/bin/env python3
"""Compare saved likelihood benchmarks with catalogue sampler throughput."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.shared.performance import (
    SAMPLER_MACRO_KEY,
    WF_MACRO_KEY,
    _escape_tex_event_name,
    _newcommand,
)
from scripts.shared.results import load_bilby_single_eval_times
from scripts.shared.settings import SAMPLER_RUN_IDS

BENCH_WAVEFORMS = {"xas": "IMRPhenomXAS", "pv2": "IMRPhenomPv2", "xphm": "IMRPhenomXPHM"}
EVENT_KEYS = {"cheap": "Low", "median": "Median", "expensive": "High"}
# Representative events (as in scripts/benchmarks/batch_scaling_likelihood.py)
BENCH_EVENTS = {
    "cheap": "GW190521_030229",
    "median": "GW150914_095045",
    "expensive": "GW190924_021846",
}
REFERENCE_BATCH = 4096
SATURATION_FRACTION = 0.9
# Smallest power of two in the batch-size (parity) slowdown statistic
PARITY_MIN_BATCH = 64
MIN_TIMED_FRACTION = 0.05

BATCH_QUANTITIES = ("PeakBatch", "SaturationBatch", "MaxBatch")


def _load_benchmark(bench_dir: Path, event_key: str, wf_key: str) -> tuple[str, pd.DataFrame]:
    path = bench_dir / f"likelihood_{event_key}_{wf_key}.json"
    with open(path) as f:
        d = json.load(f)
    assert d["event_name"] == BENCH_EVENTS[event_key], f"{path}: unexpected event {d['event_name']}"
    grid = pd.DataFrame(d["results"])
    grid["t_per_eval"] = grid["median_time_s"] / grid["batch_size"]
    # The time per evaluation depends on how often the batch size divides by two, so the grid
    # pairs each power of two with the odd size just below it; keep the faster of each pair
    grid["step"] = np.round(np.log2(grid["batch_size"])).astype(int)
    bench = (
        grid.loc[grid.groupby("step")["t_per_eval"].idxmin()]
        .sort_values("batch_size")
        .reset_index(drop=True)
    )
    bench["gain"] = bench["t_per_eval"].iloc[0] / bench["t_per_eval"]
    assert bench["batch_size"].iloc[0] == 1, f"{path}: no batch-size-one timing"
    bench.attrs["max_batch"] = int(grid["batch_size"].max())
    bench.attrs["grid_t_per_eval"] = dict(zip(grid["batch_size"].astype(int), grid["t_per_eval"]))
    # Timings at the samplers' own batch sizes, kept out of the grid statistics
    bench.attrs["extra_t_per_eval"] = {
        int(r["batch_size"]): r["median_time_s"] / r["batch_size"]
        for r in d.get("extra_results", [])
    }
    return d["event_name"], bench


def _interp_t_per_eval(bench: pd.DataFrame, batch: int, saturate: bool = False) -> float:
    """Benchmark time per evaluation at `batch`."""
    exact = bench.attrs["grid_t_per_eval"] | bench.attrs.get("extra_t_per_eval", {})
    if batch in exact:
        return float(exact[batch])
    if batch > bench.attrs["max_batch"]:
        # The samplers' batches beyond the grid are all even, so they take the time of the largest
        # (power-of-two) grid batch, not of the faster odd one
        max_batch = bench.attrs["max_batch"]
        return float(bench.attrs["grid_t_per_eval"][max_batch]) if saturate else float("nan")
    return float(
        np.exp(np.interp(np.log(batch), np.log(bench["batch_size"]), np.log(bench["t_per_eval"])))
    )


def _split(n: int, size: int) -> list[int]:
    """Sizes of the consecutive blocks of at most `size` that cover n items."""
    return [size] * (n // size) + ([n % size] if n % size else [])


def _sampler_batch_mix(sampler: str, meta: dict) -> dict[int, float]:
    """Batch sizes of the batched likelihood calls in a production run, with the fraction of the
    counted evaluations made at each.
    """
    if sampler in ("blackjax-ns-aw", "blackjax-nss"):
        return {int(meta["n_delete"]): 1.0}
    if sampler != "flowmc":
        n_particles, bs = int(meta["n_particles"]), int(meta.get("batch_size") or 0)
        blocks = _split(n_particles, bs) if 0 < bs < n_particles else [n_particles]
        return {b: blocks.count(b) * b / n_particles for b in set(blocks)}

    n_chains, n_local, n_global = (
        int(meta[k]) for k in ("n_chains", "n_local_steps", "n_global_steps")
    )
    chain_batch = int(meta.get("chain_batch_size") or 0)
    chain_blocks = _split(n_chains, chain_batch) if 1 < chain_batch < n_chains else [n_chains]
    nf_batch = int(meta["n_NFproposal_batch_size"])
    nf_blocks = _split(n_global, nf_batch) if n_global > nf_batch else [n_global]

    evals: dict[int, float] = {}
    for c in chain_blocks:
        evals[c] = evals.get(c, 0.0) + c * n_local
        for b in nf_blocks:
            evals[c * b] = evals.get(c * b, 0.0) + c * b
    total = n_chains * (n_local + n_global)
    assert np.isclose(sum(evals.values()), total), (
        "flowMC batch mix does not cover every evaluation"
    )
    return {batch: n / total for batch, n in evals.items()}


def _t_per_eval_at_mix(bench: pd.DataFrame, mix: dict[int, float]) -> float:
    """Evaluation-weighted benchmark time per evaluation over a batch mix."""
    return float(
        sum(frac * _interp_t_per_eval(bench, batch, saturate=True) for batch, frac in mix.items())
    )


def _saturation_batch(bench: pd.DataFrame) -> int:
    """Smallest grid batch reaching SATURATION_FRACTION of the peak throughput."""
    peak_gain = bench["gain"].max()
    return int(bench.loc[bench["gain"] >= SATURATION_FRACTION * peak_gain, "batch_size"].min())


def _parity_slowdown(bench: pd.DataFrame) -> float:
    """Median time-per-evaluation ratio t(2^k) / t(2^k - 1) over the grid pairs with 2^k >=
    PARITY_MIN_BATCH, where the two batch sizes differ by under 2%.
    """
    t = bench.attrs["grid_t_per_eval"]
    ratios = [
        t[2**k] / t[2**k - 1]
        for k in range(2, 32)
        if 2**k in t and 2**k - 1 in t and 2**k >= PARITY_MIN_BATCH
    ]
    return float(np.median(ratios)) if ratios else float("nan")


def _parity_lines(benches: dict) -> list[str]:
    lines = []
    for wf_key, waveform in BENCH_WAVEFORMS.items():
        slowdowns = []
        for event_key, key in EVENT_KEYS.items():
            value = _parity_slowdown(benches[(wf_key, event_key)][1])
            if np.isfinite(value):
                lines.append(
                    _newcommand(
                        rf"\valBench{WF_MACRO_KEY[waveform]}{key}ParitySlowdown", f"{value:.4f}"
                    )
                )
                slowdowns.append(value)
        if slowdowns:
            lines.append(
                _newcommand(
                    rf"\valBench{WF_MACRO_KEY[waveform]}ParitySlowdownMin", f"{min(slowdowns):.4f}"
                )
            )
            lines.append(
                _newcommand(
                    rf"\valBench{WF_MACRO_KEY[waveform]}ParitySlowdownMax", f"{max(slowdowns):.4f}"
                )
            )
    return lines


def _benchmark_lines(benches: dict) -> list[str]:
    lines = [
        _newcommand(r"\valBenchRefBatch", str(REFERENCE_BATCH)),
        _newcommand(r"\valBenchRefBatchExp", str(int(np.log2(REFERENCE_BATCH)))),
    ]
    for event_key, key in EVENT_KEYS.items():
        event, bench = benches[("xphm", event_key)]
        lines.append(_newcommand(rf"\benchEvent{key}Name", _escape_tex_event_name(event)))
        lines.append(_newcommand(rf"\valBench{key}NFreq", str(int(bench["n_freq"].iloc[0]))))

    for (wf_key, event_key), (_, bench) in benches.items():
        prefix = rf"\valBench{WF_MACRO_KEY[BENCH_WAVEFORMS[wf_key]]}{EVENT_KEYS[event_key]}"
        peak = bench["gain"].idxmax()
        values = {
            "GainAtRefBatch": bench["t_per_eval"].iloc[0]
            / _interp_t_per_eval(bench, REFERENCE_BATCH),
            "PeakGain": bench["gain"].iloc[peak],
            "PeakBatch": int(bench["batch_size"].iloc[peak]),
            "SaturationBatch": _saturation_batch(bench),
            "MaxBatch": bench.attrs["max_batch"],
        }
        for name, value in values.items():
            if name in BATCH_QUANTITIES:
                lines.append(_newcommand(prefix + name, str(value)))
                lines.append(_newcommand(prefix + name + "Exp", str(round(np.log2(value)))))
            elif np.isfinite(value):
                lines.append(_newcommand(prefix + name, f"{value:.4f}"))

    high_max = min(benches[(wf, "expensive")][1].attrs["max_batch"] for wf in ("xas", "pv2"))
    lines.append(_newcommand(r"\valBenchXasPvTwoHighMaxBatch", str(high_max)))
    lines.append(_newcommand(r"\valBenchXasPvTwoHighMaxBatchExp", str(round(np.log2(high_max)))))
    return lines


def _cpu_reference_lines(base_dir: Path, benches: dict) -> list[str]:
    lines = []
    for (wf_key, event_key), (event, bench) in benches.items():
        waveform = BENCH_WAVEFORMS[wf_key]
        t_cpu = load_bilby_single_eval_times(waveform, base_dir)[event]
        prefix = rf"\valBench{WF_MACRO_KEY[waveform]}{EVENT_KEYS[event_key]}Cpu"
        values = {
            "TimeMs": t_cpu * 1e3,
            "SpeedupSingle": t_cpu / bench["t_per_eval"].iloc[0],
            "SpeedupAtRefBatch": t_cpu / _interp_t_per_eval(bench, REFERENCE_BATCH),
            "PeakSpeedup": t_cpu / bench["t_per_eval"].min(),
        }
        lines += [
            _newcommand(prefix + name, f"{value:.4f}")
            for name, value in values.items()
            if np.isfinite(value)
        ]
    return lines


def _sampler_metadata(base_dir: Path, waveform: str, event: str):
    """Yield (sampler, metadata) for each production run of `event`."""
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        meta_path = base_dir / "outdir" / waveform / sampler / run_id / event / "metadata.json"
        if not meta_path.exists():
            print(f"  Warning: no {sampler} run for {waveform} / {event}", file=sys.stderr)
            continue
        with open(meta_path) as f:
            yield sampler, json.load(f)


def compute_headroom(base_dir: Path, benches: dict) -> pd.DataFrame:
    rows = []
    for (wf_key, event_key), (event, bench) in benches.items():
        waveform = BENCH_WAVEFORMS[wf_key]
        t_best = min([bench["t_per_eval"].min(), *bench.attrs["extra_t_per_eval"].values()])
        for sampler, meta in _sampler_metadata(base_dir, waveform, event):
            mix = _sampler_batch_mix(sampler, meta)
            t_sampler = meta["sampling_time_minutes"] * 60.0 / meta["n_likelihood_evaluations"]
            rows.append(
                {
                    "waveform": waveform,
                    "event_key": event_key,
                    "sampler": sampler,
                    "batch": max(mix, key=mix.get),
                    "headroom": t_sampler / t_best,
                    "overhead": t_sampler / _t_per_eval_at_mix(bench, mix),
                }
            )
    df = pd.DataFrame(rows)
    df["efficiency"] = 100.0 / df["headroom"]
    # Values slightly above 100% come from small timing differences between the sampler and the
    # benchmark; the paper shows them as 100%.
    df["likelihood_share"] = np.minimum(100.0 / df["overhead"], 100.0)
    return df


def _headroom_lines(df: pd.DataFrame) -> list[str]:
    lines = []
    for _, r in df.iterrows():
        suffix = WF_MACRO_KEY[r.waveform] + EVENT_KEYS[r.event_key] + SAMPLER_MACRO_KEY[r.sampler]
        lines.append(_newcommand(r"\valHeadroom" + suffix, f"{r.headroom:.4f}"))
        lines.append(_newcommand(r"\valEfficiency" + suffix, f"{r.efficiency:.4f}"))
        if np.isfinite(r.overhead):
            lines.append(_newcommand(r"\valOverhead" + suffix, f"{r.overhead:.4f}"))
            lines.append(_newcommand(r"\valLikelihoodShare" + suffix, f"{r.likelihood_share:.4f}"))

    typical = df[df["event_key"].isin(["cheap", "median"])]
    ranges = {
        "HeadroomTypical": typical["headroom"],
        "OverheadTypical": typical["overhead"],
        "HeadroomTypicalSmc": typical.loc[typical["sampler"] == "blackjax-smc", "headroom"],
        "HeadroomHigh": df.loc[df["event_key"] == "expensive", "headroom"],
        "EfficiencyTypical": typical["efficiency"],
        "EfficiencyTypicalSmc": typical.loc[typical["sampler"] == "blackjax-smc", "efficiency"],
        "EfficiencyHigh": df.loc[df["event_key"] == "expensive", "efficiency"],
        "LikelihoodShareTypical": typical["likelihood_share"],
        "LikelihoodShareHigh": df.loc[df["event_key"] == "expensive", "likelihood_share"],
    }
    for name, values in ranges.items():
        lines.append(_newcommand(rf"\val{name}Min", f"{values.min():.4f}"))
        lines.append(_newcommand(rf"\val{name}Max", f"{values.max():.4f}"))
    return lines
