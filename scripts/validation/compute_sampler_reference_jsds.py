"""Compute cached marginal posterior comparisons."""

import argparse
import pickle
from multiprocessing import Pool

import pandas as pd

from scripts.shared.comparison import JSD_N_SAMPLES, load_jim
from scripts.shared.paths import BASE_DIR, comparison_directory
from scripts.shared.reference_runs import (
    CONTROL_TOLERANCE,
    REFERENCE_PREFIXES,
    REFERENCE_SEED,
    SEEDS,
    WAVEFORM,
    jsd,
    load_runs,
    result_file,
)
from scripts.shared.results import normalize_param_name
from scripts.shared.settings import SAMPLER_RUN_IDS, SEED_PAIR_JSD_FILE
from scripts.shared.validation import sampler_seed_jsd_file

SAMPLERS = ("blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")


def cache_dir(reference):
    prefix = REFERENCE_PREFIXES[reference]
    return SEED_PAIR_JSD_FILE.parent / f"{prefix}sampler_seed_jsd_cache"


def samples_file(sampler, event):
    return (
        BASE_DIR / "outdir" / WAVEFORM / sampler / SAMPLER_RUN_IDS[sampler] / event / "samples.csv"
    )


def fingerprint(event, reference):
    files = [result_file(event, seed, reference=reference) for seed in SEEDS] + [
        samples_file(s, event) for s in SAMPLERS
    ]
    return [(str(f), f.stat().st_size, f.stat().st_mtime) for f in files]


def analyse_event(task):
    """All sampler-vs-seed JSDs of one event."""
    event, reference = task
    runs, priors, mapping = load_runs(event, reference=reference)
    rows = []
    for sampler in SAMPLERS:
        samples = load_jim(samples_file(sampler, event))
        for seed in SEEDS:
            for param, value in jsd(
                runs[seed], samples, mapping, priors, event, JSD_N_SAMPLES
            ).items():
                rows.append(
                    {
                        "event": event,
                        "sampler": sampler,
                        "seed": seed,
                        "parameter": normalize_param_name(param),
                        "parameter_raw": param,
                        "n_samples": value.n_samples_used,
                        "jsd_mbits": value.median,
                    }
                )
    with (cache_dir(reference) / f"{event}.pkl").open("wb") as stream:
        pickle.dump({"fingerprint": fingerprint(event, reference), "rows": rows}, stream)
    return event, rows


def load_cached(event, reference):
    path = cache_dir(reference) / f"{event}.pkl"
    if not path.exists():
        return None
    with path.open("rb") as stream:
        cached = pickle.load(stream)
    return cached["rows"] if cached["fingerprint"] == fingerprint(event, reference) else None


def stored_jsds(sampler):
    path = comparison_directory(WAVEFORM, sampler, SAMPLER_RUN_IDS[sampler]) / "js_divergences.csv"
    table = pd.read_csv(path)
    columns = [
        c
        for c in table.columns
        if c not in ("event", "flagged") and not c.endswith(("_jsd_upper", "_jsd_lower", "_n_eff"))
    ]
    return {
        (row["event"], column): row[column]
        for _, row in table.iterrows()
        for column in columns
        if pd.notna(row[column])
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument(
        "--events", nargs="+", help="only these events (default: all in the pair table)"
    )
    parser.add_argument(
        "--reference",
        choices=sorted(REFERENCE_PREFIXES),
        default="full",
        help="reference ensemble: the main runs or the distance-marginalised repeats",
    )
    args = parser.parse_args()
    reference = args.reference

    events = args.events or sorted(set(pd.read_csv(SEED_PAIR_JSD_FILE).event))
    complete = [e for e in events if all(result_file(e, s, reference=reference) for s in SEEDS)]
    if reference == "full":
        for event in sorted(set(events) - set(complete)):
            print(f"Skipping {event}: not all {len(SEEDS)} Bilby runs have finished")
    else:
        print(f"{len(complete)} events with all {len(SEEDS)} {reference} runs")

    cache_dir(reference).mkdir(parents=True, exist_ok=True)
    results = {}
    for event in complete:
        rows = load_cached(event, reference)
        if rows is not None:
            results[event] = rows
    todo = [e for e in complete if e not in results]
    print(f"{len(complete)} events: {len(results)} cached, {len(todo)} to compute", flush=True)
    if todo:
        with Pool(min(args.processes, len(todo))) as pool:
            for event, rows in pool.imap_unordered(analyse_event, [(e, reference) for e in todo]):
                results[event] = rows
                print(f"  {event} ({len(results)}/{len(complete)})", flush=True)

    table = pd.DataFrame([row for event in complete for row in results[event]])
    worst = {sampler: 0.0 for sampler in SAMPLERS}
    # Control on the main runs: the stored sampler comparisons against the selected baseline run.
    for sampler in SAMPLERS if reference == "full" else ():
        stored = stored_jsds(sampler)
        control = table[(table.sampler == sampler) & (table.seed == REFERENCE_SEED)]
        worst[sampler] = max(
            abs(value - stored[(event, raw)])
            for event, raw, value in zip(control.event, control.parameter_raw, control.jsd_mbits)
        )
        print(
            f"Check: {sampler} vs seed {REFERENCE_SEED} reproduces the stored JSDs to {worst[sampler]:.1e} mbits"
        )
    if max(worst.values()) > CONTROL_TOLERANCE:
        raise SystemExit(
            "Recomputed selected baseline JSDs differ from the stored ones; nothing written"
        )

    if args.events is None:
        for sampler in SAMPLERS:
            out = sampler_seed_jsd_file(sampler, reference)
            table[table.sampler == sampler].drop(columns="sampler").to_csv(out, index=False)
            print(f"Saved: {out}")
    else:
        print("Subset of events: results cached, tables not written")


if __name__ == "__main__":
    main()
