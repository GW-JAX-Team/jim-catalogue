"""Compute cached posterior comparisons using the SMC-GW estimator."""

import argparse
import pickle
from itertools import combinations
from multiprocessing import Pool

import pandas as pd

from scripts.shared.comparison import JSD_N_SAMPLES, load_jim
from scripts.shared.paths import BASE_DIR
from scripts.shared.reference_runs import (
    CONTROL_SAMPLER,
    CONTROL_TOLERANCE,
    REFERENCE_SEED,
    SEEDS,
    WAVEFORM,
    jsd,
    load_runs,
    result_file,
    sample_sizes,
    sampler_jsd_table,
)
from scripts.shared.results import normalize_param_name
from scripts.shared.settings import SAMPLER_RUN_IDS, SEED_PAIR_JSD_FILE

OUTPUT = SEED_PAIR_JSD_FILE
CACHE_DIR = SEED_PAIR_JSD_FILE.parent / "seed_pair_jsd_cache"


def fingerprint(event, sizes):
    files = [result_file(event, seed) for seed in SEEDS]
    return [(str(f), f.stat().st_size, f.stat().st_mtime) for f in files], sizes


def analyse_event(task):
    """All pair JSDs of one event at each of its sample sizes."""
    event, sizes = task
    runs, priors, mapping = load_runs(event)
    rows = []
    for seed_a, seed_b in combinations(SEEDS, 2):
        candidate = {jim: runs[seed_b][bilby] for jim, bilby in mapping.items()}
        for n_label, n in sizes.items():
            for param, value in jsd(runs[seed_a], candidate, mapping, priors, event, n).items():
                rows.append(
                    {
                        "event": event,
                        "seed_a": seed_a,
                        "seed_b": seed_b,
                        "n_label": n_label,
                        "parameter": normalize_param_name(param),
                        "parameter_raw": param,
                        "n_samples": value.n_samples_used,
                        "jsd_mbits": value.median,
                        "jsd_upper": value.upper,
                        "jsd_lower": value.lower,
                    }
                )

    control_dir = (
        BASE_DIR / "outdir" / WAVEFORM / CONTROL_SAMPLER / SAMPLER_RUN_IDS[CONTROL_SAMPLER]
    )
    recomputed = jsd(
        runs[REFERENCE_SEED],
        load_jim(control_dir / event / "samples.csv"),
        mapping,
        priors,
        event,
        JSD_N_SAMPLES,
    )
    stored = sampler_jsd_table(CONTROL_SAMPLER).loc[event]
    control = max(abs(value.median - stored[param]) for param, value in recomputed.items())

    with (CACHE_DIR / f"{event}.pkl").open("wb") as stream:
        pickle.dump(
            {"fingerprint": fingerprint(event, sizes), "rows": rows, "control": control}, stream
        )
    return event, rows, control


def load_cached(event, sizes):
    path = CACHE_DIR / f"{event}.pkl"
    if not path.exists():
        return None
    with path.open("rb") as stream:
        cached = pickle.load(stream)
    return cached if cached["fingerprint"] == fingerprint(event, sizes) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--events", nargs="+", help="only these events (default: all)")
    args = parser.parse_args()

    all_events = sorted(sampler_jsd_table(CONTROL_SAMPLER).index)
    events = args.events or all_events
    complete = [e for e in events if all(result_file(e, seed) for seed in SEEDS)]
    for event in sorted(set(events) - set(complete)):
        missing = [seed for seed in SEEDS if result_file(event, seed) is None]
        print(f"Skipping {event}: no finished run for seed(s) {missing}")

    sizes = sample_sizes(complete)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for event in complete:
        cached = load_cached(event, sizes[event])
        if cached is not None:
            results[event] = (cached["rows"], cached["control"])
    todo = [e for e in complete if e not in results]
    print(
        f"{len(complete)} events with all {len(SEEDS)} runs: {len(results)} cached, {len(todo)} to compute",
        flush=True,
    )
    if todo:
        with Pool(min(args.processes, len(todo))) as pool:
            for event, rows, control in pool.imap_unordered(
                analyse_event, [(e, sizes[e]) for e in todo]
            ):
                results[event] = (rows, control)
                print(f"  {event} ({len(results)}/{len(complete)})", flush=True)

    worst = max(control for _, control in results.values())
    print(
        f"Check: {CONTROL_SAMPLER} vs the selected baseline reproduces the stored JSDs to {worst:.1e} mbits"
    )
    if worst > CONTROL_TOLERANCE:
        bad = [e for e, (_, control) in results.items() if control > CONTROL_TOLERANCE]
        raise SystemExit(f"Recomputed JSDs differ from the stored ones for {bad}; nothing written")

    if args.events is None:
        table = pd.DataFrame([row for event in complete for row in results[event][0]])
        table.to_csv(OUTPUT, index=False)
        print(
            f"{len(complete)} events, {table.groupby(['event', 'seed_a', 'seed_b']).ngroups} pairs "
            f"written to {OUTPUT}"
        )
    else:
        print("Subset of events: results cached, table not written")


if __name__ == "__main__":
    main()
