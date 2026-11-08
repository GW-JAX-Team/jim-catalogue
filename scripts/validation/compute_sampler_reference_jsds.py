"""Compute cached posterior comparisons using the SMC-GW estimator."""

import argparse
import pickle
from multiprocessing import Pool

import pandas as pd

from scripts.shared.comparison import JSD_N_SAMPLES, load_jim
from scripts.shared.paths import BASE_DIR, comparison_directory
from scripts.shared.reference_runs import (
    CONTROL_TOLERANCE,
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
CACHE_DIR = SEED_PAIR_JSD_FILE.parent / "sampler_seed_jsd_cache"


def samples_file(sampler, event):
    return (
        BASE_DIR / "outdir" / WAVEFORM / sampler / SAMPLER_RUN_IDS[sampler] / event / "samples.csv"
    )


def fingerprint(event):
    files = [result_file(event, seed) for seed in SEEDS] + [
        samples_file(s, event) for s in SAMPLERS
    ]
    return [(str(f), f.stat().st_size, f.stat().st_mtime) for f in files]


def analyse_event(event):
    """All sampler-vs-seed JSDs of one event."""
    runs, priors, mapping = load_runs(event)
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
    with (CACHE_DIR / f"{event}.pkl").open("wb") as stream:
        pickle.dump({"fingerprint": fingerprint(event), "rows": rows}, stream)
    return event, rows


def load_cached(event):
    path = CACHE_DIR / f"{event}.pkl"
    if not path.exists():
        return None
    with path.open("rb") as stream:
        cached = pickle.load(stream)
    return cached["rows"] if cached["fingerprint"] == fingerprint(event) else None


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
    args = parser.parse_args()

    events = args.events or sorted(set(pd.read_csv(SEED_PAIR_JSD_FILE).event))
    complete = [e for e in events if all(result_file(e, seed) for seed in SEEDS)]
    for event in sorted(set(events) - set(complete)):
        print(f"Skipping {event}: not all {len(SEEDS)} Bilby runs have finished")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for event in complete:
        rows = load_cached(event)
        if rows is not None:
            results[event] = rows
    todo = [e for e in complete if e not in results]
    print(f"{len(complete)} events: {len(results)} cached, {len(todo)} to compute", flush=True)
    if todo:
        with Pool(min(args.processes, len(todo))) as pool:
            for event, rows in pool.imap_unordered(analyse_event, todo):
                results[event] = rows
                print(f"  {event} ({len(results)}/{len(complete)})", flush=True)

    table = pd.DataFrame([row for event in complete for row in results[event]])
    worst = {}
    for sampler in SAMPLERS:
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
            out = sampler_seed_jsd_file(sampler)
            table[table.sampler == sampler].drop(columns="sampler").to_csv(out, index=False)
            print(f"Saved: {out}")
    else:
        print("Subset of events: results cached, tables not written")


if __name__ == "__main__":
    main()
