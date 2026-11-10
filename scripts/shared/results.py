"""Load catalogue results and cached runtime statistics."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.shared.paths import comparison_directory, run_directory
from scripts.shared.settings import BILBY_TIMING_RUN


def normalize_param_name(param_name: str) -> str:
    if param_name in ["geocent_time", "H1_time", "L1_time", "V1_time"]:
        return "time"
    if param_name in ["ra", "azimuth"]:
        return "ra_or_azimuth"
    if param_name in ["dec", "zenith"]:
        return "dec_or_zenith"
    return param_name


@dataclass
class SamplerData:
    """Container for sampler run data."""

    sampler: str
    run_id: str
    events: list = field(default_factory=list)
    runtime_minutes: dict = field(default_factory=dict)
    n_likelihood_evals: dict = field(default_factory=dict)
    ess: dict = field(default_factory=dict)
    ess_per_param: dict = field(default_factory=dict)
    log_evidence: dict = field(default_factory=dict)
    log_evidence_err: dict = field(default_factory=dict)
    js_divergences: dict = field(default_factory=dict)
    n_detectors: dict = field(default_factory=dict)
    network_snr: dict = field(default_factory=dict)
    passed: dict = field(default_factory=dict)
    single_eval_time: dict = field(default_factory=dict)


def load_sampler_data(
    sampler: str, run_id: str, waveform: str, base_dir: Path
) -> SamplerData | None:
    """Load all available data for a sampler run."""
    run_dir = base_dir / "outdir" / waveform / sampler / run_id
    if not run_dir.exists():
        print(f"  Warning: Run directory not found: {run_dir}")
        return None

    data = SamplerData(sampler=sampler, run_id=run_id)

    event_dirs = [d for d in run_dir.iterdir() if d.is_dir() and d.name.startswith("GW")]

    for event_dir in event_dirs:
        event = event_dir.name
        metadata_file = event_dir / "metadata.json"

        if not metadata_file.exists():
            print(f"  Warning: No metadata for {sampler}/{run_id}/{event}")
            continue

        data.events.append(event)

        with open(metadata_file) as f:
            meta = json.load(f)

        if "sampling_time_minutes" in meta:
            data.runtime_minutes[event] = meta["sampling_time_minutes"]
        else:
            print(f"  Warning: Missing 'sampling_time_minutes' for {sampler}/{run_id}/{event}")

        if "n_likelihood_evaluations" in meta:
            data.n_likelihood_evals[event] = meta["n_likelihood_evaluations"]
        else:
            print(f"  Warning: Missing 'n_likelihood_evaluations' for {sampler}/{run_id}/{event}")

        if "effective_sample_size" in meta:
            ess = meta["effective_sample_size"]
            if isinstance(ess, dict):
                normalized_ess = {normalize_param_name(k): v for k, v in ess.items()}
                data.ess_per_param[event] = normalized_ess
                data.ess[event] = min(normalized_ess.values())
            else:
                data.ess[event] = ess
        elif "kish_ess" in meta:
            data.ess[event] = meta["kish_ess"]
        else:
            print(f"  Warning: Missing ESS for {sampler}/{run_id}/{event}")

        if "logZ" in meta:
            data.log_evidence[event] = meta["logZ"]
        if "logZ_err" in meta:
            data.log_evidence_err[event] = meta["logZ_err"]

    js_file = comparison_directory(waveform, sampler, run_id, base_dir) / "js_divergences.csv"
    if js_file.exists():
        js_df = pd.read_csv(js_file)
        for _, row in js_df.iterrows():
            event = row["event"]
            if "flagged" in js_df.columns:
                data.passed[event] = not bool(row["flagged"])
            # Parameter columns are the median JSD only; skip the companion
            # _jsd_upper/_jsd_lower/_n_eff columns written alongside each parameter (see
            # plot_jim.py's CSV writer) so they don't get treated as fake extra "parameters" here.
            param_cols = [
                c
                for c in js_df.columns
                if c not in ("event", "flagged")
                and not c.endswith(("_jsd_upper", "_jsd_lower", "_n_eff"))
            ]
            js_dict = {normalize_param_name(p): row[p] for p in param_cols if pd.notna(row[p])}
            data.js_divergences[event] = js_dict

    return data


def load_bilby_data(waveform: str, base_dir: Path, run_id: str = BILBY_TIMING_RUN) -> SamplerData:
    """Load Bilby reference data, using a cache if available."""
    from bilby.gw.result import CBCResult

    bilby_dir = run_directory(waveform, "bilby", run_id, base_dir)
    data = SamplerData(sampler="bilby", run_id=run_id)

    if not bilby_dir.exists():
        return data

    cache_file = comparison_directory(waveform, "bilby", run_id, base_dir) / "statistics.json"

    if cache_file.exists():
        try:
            cache_mtime = cache_file.stat().st_mtime
            result_files = list(bilby_dir.glob("*/result/*_result.hdf5"))
            with cache_file.open() as stream:
                cache = json.load(stream)
            cache_valid = set(cache["events"]) == {p.parent.parent.name for p in result_files}
            cache_valid = cache_valid and all(f.stat().st_mtime < cache_mtime for f in result_files)

            if cache_valid:
                print("  Loading from cache...")

                data.events = cache["events"]
                data.runtime_minutes = cache["runtime_minutes"]
                data.n_likelihood_evals = cache["n_likelihood_evals"]
                data.ess = cache["ess"]
                data.log_evidence = cache["log_evidence"]
                data.log_evidence_err = cache["log_evidence_err"]
                data.n_detectors = cache["n_detectors"]
                data.network_snr = cache.get("network_snr", {})
                return data
        except Exception as e:
            print(f"  Warning: Failed to load cache: {e}")
            print("  Reloading from HDF5 files...")

    event_dirs = [d for d in bilby_dir.iterdir() if d.is_dir() and d.name.startswith("GW")]

    for event_dir in event_dirs:
        event = event_dir.name
        result_files = list((event_dir / "result").glob("*_result.hdf5"))

        if not result_files:
            continue

        data.events.append(event)

        try:
            res = CBCResult.from_hdf5(str(result_files[0]))

            if hasattr(res, "log_bayes_factor") and res.log_bayes_factor is not None:
                data.log_evidence[event] = res.log_bayes_factor
            if hasattr(res, "log_evidence_err") and res.log_evidence_err is not None:
                data.log_evidence_err[event] = res.log_evidence_err

            if hasattr(res, "sampling_time") and res.sampling_time is not None:
                data.runtime_minutes[event] = res.sampling_time.total_seconds() / 60.0

            if (
                hasattr(res, "num_likelihood_evaluations")
                and res.num_likelihood_evaluations is not None
            ):
                data.n_likelihood_evals[event] = res.num_likelihood_evaluations

            if "command_line_args" in res.meta_data:
                if "detectors" in res.meta_data["command_line_args"]:
                    data.n_detectors[event] = len(res.meta_data["command_line_args"]["detectors"])

            if hasattr(res, "nested_samples") and res.nested_samples is not None:
                # Kish ESS of the nested-sampling weights, unrounded as for the GPU nested
                # samplers; Bilby's run_statistics["neffsamples"] is the same value rounded down.
                weights = res.nested_samples["weights"].to_numpy()
                data.ess[event] = float(weights.sum() ** 2 / np.sum(weights**2))

            if hasattr(res, "posterior") and res.posterior is not None:
                mf_snr_cols = [
                    c for c in res.posterior.columns if c.endswith("_matched_filter_snr")
                ]
                if mf_snr_cols:
                    snr_sq = sum(np.abs(res.posterior[c].values) ** 2 for c in mf_snr_cols)
                    data.network_snr[event] = float(np.median(np.sqrt(snr_sq)))

        except Exception as e:
            print(f"  Warning: Failed to load Bilby result for {event}: {e}")
            continue

    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache = {
            "events": data.events,
            "runtime_minutes": {k: float(v) for k, v in data.runtime_minutes.items()},
            "n_likelihood_evals": {k: int(v) for k, v in data.n_likelihood_evals.items()},
            "ess": {k: float(v) for k, v in data.ess.items()},
            "log_evidence": {k: float(v) for k, v in data.log_evidence.items()},
            "log_evidence_err": {k: float(v) for k, v in data.log_evidence_err.items()},
            "n_detectors": {k: int(v) for k, v in data.n_detectors.items()},
            "network_snr": {k: float(v) for k, v in data.network_snr.items()},
        }
        with open(cache_file, "w") as f:
            json.dump(cache, f, indent=2)
        print(f"  Saved cache to: {cache_file}")
    except Exception as e:
        print(f"  Warning: Failed to save cache: {e}")

    return data


_SINGLE_EVAL_RE = re.compile(r"Single likelihood evaluation took\s+([0-9.eE+-]+)\s*s")


def load_bilby_single_eval_times(
    waveform: str, base_dir: Path, run_id: str = BILBY_TIMING_RUN
) -> dict:
    """Parse single-CPU likelihood-evaluation time (seconds) from bilby logs per event."""
    bilby_dir = run_directory(waveform, "bilby", run_id, base_dir)
    times: dict = {}
    if not bilby_dir.exists():
        return times

    cache_file = (
        comparison_directory(waveform, "bilby", run_id, base_dir) / "single_evaluation_times.json"
    )
    if cache_file.exists():
        try:
            with open(cache_file) as f:
                return json.load(f)
        except Exception as e:
            print(f"  Warning: Failed to load single-eval-time cache: {e}")

    for err_file in bilby_dir.glob("*/log_data_analysis/*.err"):
        event = err_file.parent.parent.name
        if event in times:
            continue
        try:
            text = err_file.read_text(errors="ignore")
        except Exception:
            continue
        m = _SINGLE_EVAL_RE.search(text)
        if m:
            try:
                times[event] = float(m.group(1))
            except ValueError:
                continue

    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w") as f:
            json.dump(times, f, indent=2)
    except Exception as e:
        print(f"  Warning: Failed to save single-eval-time cache: {e}")

    return times


def get_common_events(sampler_data: dict, bilby_data: SamplerData) -> list:
    """Get events common across all samplers and Bilby."""
    common = set(bilby_data.events)
    for data in sampler_data.values():
        if data is not None:
            common &= set(data.events)
    return sorted(common)


def get_pass_events(sampler_data: dict, common_events: list) -> list:
    """Events where every sampler's run was not flagged (intersection)."""
    return [
        e
        for e in common_events
        if all(data is None or data.passed.get(e, True) for data in sampler_data.values())
    ]


def get_pass_events_per_sampler(sampler_data: dict, common_events: list) -> dict:
    """Per-sampler set of passing events within common_events."""
    return {
        sampler: {e for e in common_events if data is None or data.passed.get(e, True)}
        for sampler, data in sampler_data.items()
    }


def fill_missing_n_detectors(sampler_data: dict, bilby_data: SamplerData):
    """Fill missing n_detectors for Jim samplers from Bilby data."""
    for sampler, data in sampler_data.items():
        if data is None:
            continue
        for event in data.events:
            if event not in data.n_detectors and event in bilby_data.n_detectors:
                data.n_detectors[event] = bilby_data.n_detectors[event]
