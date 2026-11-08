"""Compute marginal JSDs against one explicitly selected Bilby run."""

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from scripts.shared.comparison import (
    ALIGNED_SPIN_WAVEFORMS,
    JSD_N_SAMPLES,
    JSD_N_TESTS,
    JSD_XSTEPS,
    calculate_js_divergence,
    get_common_params,
    get_param_mapping,
    load_bilby,
    load_jim,
)
from scripts.shared.kde import DEFAULT_UNBOUNDED_OVERRIDE
from scripts.shared.paths import BASE_DIR, comparison_directory, run_directory
from scripts.shared.reference_runs import event_rng
from scripts.shared.settings import BILBY_TIMING_RUN, JSD_FLAGGING_THRESHOLD


def compare_event(
    event: str,
    sampler: str,
    run_id: str,
    waveform: str,
    reference_run: str,
    base_dir: Path = BASE_DIR,
) -> dict:
    candidate = load_jim(run_directory(waveform, sampler, run_id, base_dir) / event / "samples.csv")
    files = list(
        (run_directory(waveform, "bilby", reference_run, base_dir) / event / "result").glob(
            "*_result.hdf5"
        )
    )
    if len(files) != 1:
        raise RuntimeError(f"{event}: expected one Bilby result, found {len(files)}")
    reference, time_frame, sky_frame, priors = load_bilby(files[0])
    aligned = waveform.removesuffix("_PM") in ALIGNED_SPIN_WAVEFORMS
    mapping = get_param_mapping(time_frame, sky_frame, aligned_spin=aligned)
    params = get_common_params(candidate, reference, mapping, aligned_spin=aligned)
    values = calculate_js_divergence(
        reference,
        candidate,
        params,
        mapping,
        priors,
        event_rng(event),
        n_tests=JSD_N_TESTS,
        n_samples=JSD_N_SAMPLES,
        xsteps=JSD_XSTEPS,
        unbounded_override=DEFAULT_UNBOUNDED_OVERRIDE,
    )
    row = {
        "event": event,
        "flagged": any(v.median > JSD_FLAGGING_THRESHOLD for v in values.values()),
    }
    for parameter, value in values.items():
        row[parameter] = value.median
        row[f"{parameter}_jsd_upper"] = value.upper
        row[f"{parameter}_jsd_lower"] = value.lower
        row[f"{parameter}_n_eff"] = value.n_samples_used
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampler")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reference-run", default=BILBY_TIMING_RUN)
    parser.add_argument("--waveform", default="IMRPhenomXPHM")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--events", nargs="+")
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV destination; paper comparisons use the configured timing run",
    )
    parser.add_argument(
        "--recompute", action="store_true", help="Replace already cached event comparisons"
    )
    args = parser.parse_args()
    run = run_directory(args.waveform, args.sampler, args.run_id, args.base_dir)
    events = args.events or sorted(p.name for p in run.glob("GW*") if (p / "samples.csv").is_file())
    if not events:
        raise RuntimeError(f"No samples in {run}")
    if args.reference_run != BILBY_TIMING_RUN and args.output is None:
        parser.error("Use --output for a comparison against a different reference run")
    output = (
        args.output
        or comparison_directory(args.waveform, args.sampler, args.run_id, args.base_dir)
        / "js_divergences.csv"
    )
    if output.exists() and not args.recompute:
        cached_events = set(pd.read_csv(output, usecols=["event"]).event)
        events = [event for event in events if event not in cached_events]
        if not events:
            print(f"All requested event comparisons are cached in {output}")
            return

    compare = partial(
        compare_event,
        sampler=args.sampler,
        run_id=args.run_id,
        waveform=args.waveform,
        reference_run=args.reference_run,
        base_dir=args.base_dir,
    )
    with Pool(min(args.processes, len(events))) as pool:
        rows = list(pool.imap(compare, events))
    if output.exists():
        existing = pd.read_csv(output)
        existing = existing[~existing.event.isin(events)]
        table = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    else:
        table = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
