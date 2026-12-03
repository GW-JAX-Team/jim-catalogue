"""Load the catalogue data used by posterior-agreement and evidence figures."""

from pathlib import Path

import pandas as pd

from scripts.shared.reference_runs import reference_evidence
from scripts.shared.results import (
    get_common_events,
    load_bilby_data,
    load_bilby_single_eval_times,
    load_sampler_data,
)
from scripts.shared.settings import SAMPLER_RUN_IDS, SEED_PAIR_JSD_FILE, SEED_VALIDATION_WAVEFORM
from scripts.shared.validation import load_seed_jsds, seed_validation


def prepare_waveform(waveform: str, base_dir: Path) -> dict | None:
    """Load and prepare all data for one waveform."""
    print(f"\n{'#' * 60}")
    print(f"Loading waveform: {waveform}")
    print(f"{'#' * 60}")

    # Load Bilby reference data
    print("\nLoading Bilby reference data...")
    bilby_data = load_bilby_data(waveform, base_dir)
    print(f"  Found {len(bilby_data.events)} events")

    # Single-CPU likelihood-eval time (τ) parsed from the Bilby analysis logs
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
    print(f"\nCommon events across all samplers: {len(common_events)}")

    if not common_events:
        print(f"  No common events for {waveform} — skipping.")
        return None

    if waveform == SEED_VALIDATION_WAVEFORM:
        _apply_reference_validation(sampler_data)
        reference = reference_evidence(common_events)
        bilby_data.log_evidence.update(reference.ln_b.to_dict())
        bilby_data.log_evidence_err.update(reference.ln_b_err.to_dict())

    for sampler, data in sampler_data.items():
        flagged = [e for e in common_events if data is not None and not data.passed.get(e, True)]
        if flagged:
            print(f"  {sampler}: {len(common_events) - len(flagged)}/{len(common_events)} pass")

    return {
        "waveform": waveform,
        "sampler_data": sampler_data,
        "bilby_data": bilby_data,
        "common_events": common_events,
    }


def _apply_reference_validation(sampler_data: dict) -> None:
    """Apply the five-seed posterior criterion and each event's closest-reference JSDs."""
    pairs = pd.read_csv(SEED_PAIR_JSD_FILE)
    for sampler, data in sampler_data.items():
        if data is None:
            continue
        seed_jsds = load_seed_jsds(sampler)
        for event, (passed, seed, _, _) in seed_validation(sampler, pairs).items():
            data.passed[event] = passed
            data.js_divergences[event] = seed_jsds[seed][event]
