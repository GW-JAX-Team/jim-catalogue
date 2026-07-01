#!/usr/bin/env python3
"""
Cross-waveform summary plots aggregated over all samplers and waveforms.

Plots saved to plots/all_wf_summary/{all,pass}/:

  runtime_violin.pdf
      Violin of sampling runtime (minutes) per (waveform, sampler).
      Waveform is the first-level group on the x-axis; sampler is the
      second-level group within each waveform, coloured consistently.

Usage:
    python plot_all_wf_summary.py
    python plot_all_wf_summary.py -w IMRPhenomXAS IMRPhenomXPHM
"""

import argparse
import sys
from pathlib import Path

from typing import Optional

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from common import (
    WAVEFORMS,
    SAMPLER_RUN_IDS,
    BASE_DIR,
    DPI,
    COLORS,
    SAMPLER_NAMES,
    WF_LABELS,
    WF_ORDER,
    load_sampler_data,
    load_bilby_data,
    load_bilby_single_eval_times,
    get_common_events,
    get_pass_events,
    get_pass_events_per_sampler,
    fill_missing_n_detectors,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SAMPLER_ORDER = list(SAMPLER_RUN_IDS.keys())


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare_waveform(waveform: str, base_dir: Path) -> Optional[dict]:
    """Load all data for one waveform. Returns None if no common events."""
    print(f"\nLoading {waveform}...")

    bilby_data = load_bilby_data(waveform, base_dir)
    bilby_data.single_eval_time = load_bilby_single_eval_times(waveform, base_dir)

    sampler_data = {}
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        sampler_data[sampler] = load_sampler_data(sampler, run_id, waveform, base_dir)

    common_events = get_common_events(sampler_data, bilby_data)
    if not common_events:
        print(f"  No common events for {waveform} — skipping.")
        return None

    common_pass_events = get_pass_events(sampler_data, common_events)
    pass_per_sampler = get_pass_events_per_sampler(sampler_data, common_events)
    fill_missing_n_detectors(sampler_data, bilby_data)

    print(f"  {len(common_events)} common events, {len(common_pass_events)} pass events")
    return {
        'waveform':           waveform,
        'sampler_data':       sampler_data,
        'bilby_data':         bilby_data,
        'common_events':      common_events,
        'common_pass_events': common_pass_events,
        'pass_per_sampler':   pass_per_sampler,
    }


def collect_runtime_records(preps: list, subset: str) -> pd.DataFrame:
    """Build a flat DataFrame of runtime_minutes, one row per (waveform, sampler, event).

    subset='all'  — all common events
    subset='pass' — common_pass_events (intersection across all samplers)
    """
    records = []
    for prep in preps:
        waveform = prep['waveform']
        sampler_data = prep['sampler_data']
        events = (
            prep['common_pass_events'] if subset == 'pass' else prep['common_events']
        )

        for sampler, data in sampler_data.items():
            if data is None:
                continue
            for event in events:
                if event not in data.runtime_minutes:
                    continue
                records.append({
                    'waveform': waveform,
                    'wf_label': WF_LABELS.get(waveform, waveform),
                    'sampler':  sampler,
                    'event':    event,
                    'runtime':  data.runtime_minutes[event],
                })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Violin plot
# ---------------------------------------------------------------------------

def plot_runtime_violin(df: pd.DataFrame, plots_dir: Path, subset: str) -> None:
    """Violin of runtime (minutes) grouped by waveform, coloured by sampler.

    KDE is computed in log space for symmetric density on the log-scale y-axis.
    """
    from scipy.stats import gaussian_kde

    wf_order  = [WF_LABELS[w] for w in WF_ORDER if w in df['waveform'].values]
    smp_order = [s for s in SAMPLER_ORDER if s in df['sampler'].values]
    n_smp = len(smp_order)

    group_width = 0.72
    slot = group_width / n_smp

    fig, ax = plt.subplots(figsize=(max(6, len(wf_order) * 2.2), 5))

    for i, wf_label in enumerate(wf_order):
        for j, sampler in enumerate(smp_order):
            mask = (df['wf_label'] == wf_label) & (df['sampler'] == sampler)
            vals = df.loc[mask, 'runtime'].dropna().values
            if len(vals) == 0:
                continue
            vals_log = np.log10(vals)

            x_ctr = i + (j - (n_smp - 1) / 2.0) * slot

            if len(vals_log) >= 5:
                kde = gaussian_kde(vals_log, bw_method='scott')
                y_grid = np.linspace(vals_log.min() - 0.05, vals_log.max() + 0.05, 300)
                density = kde(y_grid)
                density = density / density.max() * slot * 0.44
                ax.fill_betweenx(10 ** y_grid, x_ctr - density, x_ctr + density,
                                 alpha=0.35, color=COLORS[sampler])

            med = 10 ** np.median(vals_log)
            ax.hlines(med, x_ctr - slot * 0.28, x_ctr + slot * 0.28,
                      colors=COLORS[sampler], linewidth=2.2, zorder=4)

    ax.set_yscale('log')
    ax.set_xticks(range(len(wf_order)))
    ax.set_xticklabels(wf_order, fontsize=12)
    ax.set_xlabel('Waveform', fontsize=12)
    ax.set_ylabel('Sampling Runtime (minutes)', fontsize=12)
    ax.grid(True, alpha=0.25, axis='y', linestyle='--')

    n_per_sampler = df.groupby('sampler').size().to_dict()
    legend_handles = [
        Line2D([0], [0], color=COLORS[s], linewidth=2.5,
               label=f"{SAMPLER_NAMES[s]} (N={n_per_sampler.get(s, 0)})")
        for s in smp_order
    ]
    ax.legend(handles=legend_handles, loc='best', fontsize=9)

    fig.tight_layout()
    out = plots_dir / f"runtime_violin.pdf"
    plt.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-waveform summary plots for all samplers and waveforms."
    )
    parser.add_argument(
        '-w', '--waveforms', nargs='+', metavar='WAVEFORM', default=WAVEFORMS,
        help=f"Waveforms to include (default: all)"
    )
    args = parser.parse_args()

    base_dir = BASE_DIR

    preps = []
    for wf in args.waveforms:
        prep = prepare_waveform(wf, base_dir)
        if prep is not None:
            preps.append(prep)

    if not preps:
        print("No usable waveform data found.")
        return

    for subset in ('all', 'pass'):
        plots_dir = base_dir / 'plots' / 'all_wf_summary' / subset
        plots_dir.mkdir(parents=True, exist_ok=True)

        df = collect_runtime_records(preps, subset)
        if df.empty:
            print(f"No runtime data for subset='{subset}' — skipping.")
            continue

        n_wf = df['waveform'].nunique()
        n_smp = df['sampler'].nunique()
        n_ev = df['event'].nunique()
        print(f"\n[{subset}] {len(df)} records: {n_wf} waveforms × {n_smp} samplers × ~{n_ev} events")

        print(f"Generating runtime violin ({subset})...")
        plot_runtime_violin(df, plots_dir, subset)

    print("\nDone.")


if __name__ == '__main__':
    main()
