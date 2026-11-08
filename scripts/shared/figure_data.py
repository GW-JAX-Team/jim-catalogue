#!/usr/bin/env python3
"""Load the catalogue data used by posterior-agreement and evidence figures."""

from pathlib import Path

import pandas as pd

from scripts.shared.reference_runs import five_run_evidence
from scripts.shared.results import (
    SamplerData,
    fill_missing_n_detectors,
    get_common_events,
    get_pass_events,
    get_pass_events_per_sampler,
    load_bilby_data,
    load_bilby_single_eval_times,
    load_sampler_data,
)
from scripts.shared.settings import SAMPLER_RUN_IDS, SEED_PAIR_JSD_FILE, SEED_VALIDATION_WAVEFORM
from scripts.shared.validation import load_seed_jsds, seed_validation

# The criterion varies by waveform; this label applies to every marked event.
_OUTSIDE_CRITERION_LABEL = "Outside validation criterion"


def prepare_waveform(waveform: str, base_dir: Path, excluded_events: set) -> dict | None:
    """Load and prepare all data for one waveform."""
    print(f"\n{'#' * 60}")
    print(f"Loading waveform: {waveform}")
    print(f"{'#' * 60}")

    # Output base directory (plots go into all/ and pass/ subdirs)
    output_dir = base_dir / "plots" / "paper"

    # Load Bilby reference data
    print("\nLoading Bilby reference data...")
    bilby_data = load_bilby_data(waveform, base_dir)
    print(f"  Found {len(bilby_data.events)} events")

    # Single-CPU likelihood-eval time (τ) parsed from bilby analysis logs
    bilby_data.single_eval_time = load_bilby_single_eval_times(waveform, base_dir)
    print(f"  Single-eval τ available for {len(bilby_data.single_eval_time)} events")

    # Load sampler data
    print("\nLoading sampler data...")
    sampler_data = {}
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        print(f"  Loading {sampler} ({run_id})...")
        sampler_data[sampler] = load_sampler_data(sampler, run_id, waveform, base_dir)
        if sampler_data[sampler]:
            print(f"    Found {len(sampler_data[sampler].events)} events")
        else:
            print("    No data found")

    # Get common events (intersection across all samplers + Bilby)
    common_events = get_common_events(sampler_data, bilby_data)
    if excluded_events:
        unknown = excluded_events - set(common_events)
        if unknown:
            print(f"  Warning: excluded events not found in common set: {sorted(unknown)}")
        common_events = [e for e in common_events if e not in excluded_events]
    print(f"\nCommon events across all samplers: {len(common_events)}")

    if not common_events:
        print(f"  No common events for {waveform} — skipping.")
        return None

    # XPHM: five Bilby runs, none special (see _apply_five_bilby_runs)
    five_runs = False
    if waveform == SEED_VALIDATION_WAVEFORM:
        _apply_five_bilby_runs(sampler_data, bilby_data)
        five_runs = True

    # Common pass events — intersection of all samplers' pass sets (for comparative plots)
    common_pass_events = get_pass_events(sampler_data, common_events)
    flagged_events = sorted(set(common_events) - set(common_pass_events))
    print(
        f"Common pass events (all samplers passed): {len(common_pass_events)}/{len(common_events)}"
    )
    if flagged_events:
        print(f"  Flagged in at least one sampler: {flagged_events}")

    # Per-sampler pass sets — each sampler only drops its own failed events
    pass_per_sampler = get_pass_events_per_sampler(sampler_data, common_events)
    for sampler, evs in pass_per_sampler.items():
        n_flagged = len(common_events) - len(evs)
        if n_flagged:
            print(f"  {sampler}: {len(evs)}/{len(common_events)} pass ({n_flagged} flagged)")

    # Fill missing n_detectors from Bilby data
    fill_missing_n_detectors(sampler_data, bilby_data)

    print(f"  Network SNR available for {len(bilby_data.network_snr)} Bilby events")

    # Failed sets for marking in all/ plots (complement of per-sampler pass sets)
    failed_per_sampler = {
        sampler: set(common_events) - evs for sampler, evs in pass_per_sampler.items()
    }

    return {
        "waveform": waveform,
        "output_dir": output_dir,
        "sampler_data": sampler_data,
        "bilby_data": bilby_data,
        "common_events": common_events,
        "common_pass_events": common_pass_events,
        "pass_per_sampler": pass_per_sampler,
        "failed_per_sampler": failed_per_sampler,
        "five_runs": five_runs,
    }


def _apply_five_bilby_runs(sampler_data: dict, bilby_data: SamplerData) -> dict:
    """For XPHM: pass flags from the 5-seed criterion (seed_validation), each event's JSDs against
    its closest Bilby run, and the Bilby evidence as the five-run mean, with the mean reported
    error of the five runs.
    """
    pairs = pd.read_csv(SEED_PAIR_JSD_FILE)
    for sampler, data in sampler_data.items():
        if data is None:
            continue
        seed_jsds = load_seed_jsds(sampler)
        for event, (passed, seed, _, _) in seed_validation(sampler, pairs).items():
            data.passed[event] = passed
            data.js_divergences[event] = seed_jsds[seed][event]
    mean_logz, mean_err = five_run_evidence(sorted(set(pairs.event)))
    bilby_data.log_evidence.update(mean_logz)
    bilby_data.log_evidence_err.update(mean_err)
