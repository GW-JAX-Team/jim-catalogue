#!/usr/bin/env python3
"""
Compute per-waveform, per-sampler summary statistics and write CSV.

Output: plots/{waveform}/summary/sampler_stats.csv  (one file per waveform)

Each CSV has one row per sampler. For each ratio metric three columns are written
for use in A^{+b}_{-c} notation: median (A), upper (b = Q75-A), lower (-c = Q25-A).
Metrics:
  runtime_ratio            T_sampler / T_bilby
  n_likelihood_ratio       N_sampler / N_bilby
  per_eval_runtime_ratio   (T/N)_sampler / (T/N)_bilby
  ess_ratio                ESS_sampler / ESS_bilby
Plus:
  n_pass_events            events that passed the JSD check

Usage:
    python summarize_wf.py
    python summarize_wf.py -w IMRPhenomXAS IMRPhenomXPHM
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from common import (
    WAVEFORMS,
    SAMPLER_RUN_IDS,
    BASE_DIR,
    load_sampler_data,
    load_bilby_data,
    get_common_events,
    get_pass_events_per_sampler,
)


def _stats(arr: list) -> tuple[float, float, float]:
    """Return (median, upper, lower) for A^{+upper}_{lower} notation.

    upper = Q75 - median  (positive)
    lower = Q25 - median  (negative)
    """
    if not arr:
        nan = float('nan')
        return nan, nan, nan
    a = np.asarray(arr)
    med = float(np.median(a))
    return med, float(np.percentile(a, 75)) - med, float(np.percentile(a, 25)) - med


def compute_waveform_stats(waveform: str, base_dir: Path) -> list[dict]:
    """Compute per-sampler summary stats for one waveform.

    Returns a list of row dicts (one per sampler) or [] if no common events.
    """
    print(f"\nProcessing {waveform}...")

    bilby_data = load_bilby_data(waveform, base_dir)

    sampler_data = {}
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        sampler_data[sampler] = load_sampler_data(sampler, run_id, waveform, base_dir)

    common_events = get_common_events(sampler_data, bilby_data)
    if not common_events:
        print(f"  No common events — skipping")
        return []

    pass_per_sampler = get_pass_events_per_sampler(sampler_data, common_events)

    bilby_times = bilby_data.runtime_minutes
    bilby_evals = bilby_data.n_likelihood_evals
    bilby_ess   = bilby_data.ess

    rows = []
    for sampler, data in sampler_data.items():
        if data is None:
            continue

        rt_ratios: list       = []
        nl_ratios: list       = []
        per_eval_ratios: list = []
        ess_ratios: list      = []

        for event in common_events:
            bt = bilby_times.get(event, 0.0)
            be = bilby_evals.get(event, 0)
            st = data.runtime_minutes.get(event, 0.0)
            se = data.n_likelihood_evals.get(event, 0)

            if bt > 0 and st > 0:
                rt_ratios.append(st / bt)
            if be > 0 and se > 0:
                nl_ratios.append(se / be)
            if bt > 0 and be > 0 and st > 0 and se > 0:
                per_eval_ratios.append((st / se) / (bt / be))

            bess = bilby_ess.get(event, 0.0)
            sess = data.ess.get(event, 0.0)
            if bess > 0 and sess > 0:
                ess_ratios.append(sess / bess)

        n_pass = len(pass_per_sampler.get(sampler, set()))

        rt_med,  rt_up,  rt_lo  = _stats(rt_ratios)
        nl_med,  nl_up,  nl_lo  = _stats(nl_ratios)
        pe_med,  pe_up,  pe_lo  = _stats(per_eval_ratios)
        ess_med, ess_up, ess_lo = _stats(ess_ratios)

        row = {
            'sampler':                        sampler,
            'runtime_ratio_median':           rt_med,
            'runtime_ratio_upper':            rt_up,
            'runtime_ratio_lower':            rt_lo,
            'n_likelihood_ratio_median':      nl_med,
            'n_likelihood_ratio_upper':       nl_up,
            'n_likelihood_ratio_lower':       nl_lo,
            'per_eval_runtime_ratio_median':  pe_med,
            'per_eval_runtime_ratio_upper':   pe_up,
            'per_eval_runtime_ratio_lower':   pe_lo,
            'ess_ratio_median':               ess_med,
            'ess_ratio_upper':                ess_up,
            'ess_ratio_lower':                ess_lo,
            'n_pass_events':                  n_pass,
        }
        rows.append(row)

        print(f"  {sampler}: N_common={len(common_events)}, N_pass={n_pass}, "
              f"rt={rt_med:.3f}+{rt_up:.3f}{rt_lo:.3f}, "
              f"nl={nl_med:.3f}+{nl_up:.3f}{nl_lo:.3f}, "
              f"pe={pe_med:.3f}+{pe_up:.3f}{pe_lo:.3f}, "
              f"ess={ess_med:.3f}+{ess_up:.3f}{ess_lo:.3f}")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-waveform per-sampler summary stats and write CSV."
    )
    parser.add_argument(
        '-w', '--waveforms', nargs='+', metavar='WAVEFORM', default=WAVEFORMS,
        help="Waveforms to process (default: all)"
    )
    args = parser.parse_args()

    base_dir = BASE_DIR

    for wf in args.waveforms:
        rows = compute_waveform_stats(wf, base_dir)
        if not rows:
            continue

        out_dir = base_dir / 'plots' / wf / 'summary'
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / 'sampler_stats.csv'
        pd.DataFrame(rows).to_csv(out, index=False, float_format='%.4f')
        print(f"Saved: {out}")


if __name__ == '__main__':
    main()
