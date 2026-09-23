#!/usr/bin/env python3
"""
Generate summary comparison plots for different samplers.

This script creates a suite of summary plots comparing sampler performance
against Bilby reference results, for each waveform in WAVEFORMS.

Usage:
    python plot_per_wf_summary.py                       # all waveforms in WAVEFORMS
    python plot_per_wf_summary.py -w IMRPhenomXPHM      # a subset of waveforms

Output: plots/{waveform}/summary/{all,pass}/{plot_name}.pdf
"""

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from kde_utils import JSD_UNIT
from common import (
    WAVEFORMS,
    SAMPLER_RUN_IDS,
    BASE_DIR,
    DPI,
    FIGSIZE_SCALE,
    JSD_FLAGGING_THRESHOLD,
    COLORS,
    SAMPLER_NAMES,
    MARKERS,
    PARAM_LABELS,
    SamplerData,
    apply_prd_style,
    load_sampler_data,
    load_bilby_data,
    load_bilby_single_eval_times,
    get_common_events,
    get_pass_events,
    get_pass_events_per_sampler,
    fill_missing_n_detectors,
)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from typing import Optional

apply_prd_style()


# =============================================================================
# Shared axis-limit handling (consistent ranges across waveforms)
# =============================================================================

# Half-decade padding applied around the data extent on log axes.
AXIS_PAD = 0.2


def compute_ratio_axis_limits(preps: list, pad: float = AXIS_PAD) -> dict:
    """Shared log-axis limits for the time-ratio vs likelihood-ratio plot.

    Both axes of that plot are normalised by the dynesty reference (runtime and
    likelihood evaluations), so a common scale across waveforms is meaningful
    and lets the figures be compared side by side. This is the only plot whose
    limits are shared — the absolute ESS / runtime / likelihood plots keep
    their own per-waveform autoscaling.

    Values are gathered over all common events (no pass filtering) and all Jim
    samplers, so the resulting limits bound both the 'all' and 'pass' subsets.
    Returns {'xlim': (lo, hi) or None, 'ylim': (lo, hi) or None}.
    """
    xs, ys = [], []
    for prep in preps:
        bilby_times = prep['bilby_data'].runtime_minutes
        bilby_evals = prep['bilby_data'].n_likelihood_evals
        for data in prep['sampler_data'].values():
            if data is None:
                continue
            for event in prep['common_events']:
                if event not in data.n_detectors:
                    continue
                if event not in bilby_times or event not in bilby_evals:
                    continue
                if event not in data.runtime_minutes or event not in data.n_likelihood_evals:
                    continue
                xs.append(data.n_likelihood_evals[event] / bilby_evals[event])
                ys.append(data.runtime_minutes[event] / bilby_times[event])

    def _lim(values):
        pos = [v for v in values if v > 0]
        if not pos:
            return None
        return (10 ** (np.log10(min(pos)) - pad),
                10 ** (np.log10(max(pos)) + pad))

    return {'xlim': _lim(xs), 'ylim': _lim(ys)}


def compute_speedup_axis_limits(preps: list, pad: float = AXIS_PAD):
    """Shared log x-axis limits for the parallelisation-speedup histogram.

    M = T_GPU / N_jim / τ_CPU is gathered over all common events (no pass
    filtering) and all Jim samplers across every waveform, so each waveform's
    histogram can use the same x-range and bins and be compared side by side.
    Returns (lo, hi) padded by `pad` decades, or None if no data.
    """
    vals = []
    for prep in preps:
        tau = prep['bilby_data'].single_eval_time
        if not tau:
            continue
        for data in prep['sampler_data'].values():
            if data is None:
                continue
            for event in prep['common_events']:
                if event not in tau:
                    continue
                if event not in data.runtime_minutes or event not in data.n_likelihood_evals:
                    continue
                n_evals = data.n_likelihood_evals[event]
                t_sec = data.runtime_minutes[event] * 60.0
                if t_sec <= 0 or n_evals <= 0 or tau[event] <= 0:
                    continue
                m = t_sec / n_evals / tau[event]
                if m > 0:
                    vals.append(m)
    if not vals:
        return None
    return (10 ** (np.log10(min(vals)) - pad),
            10 ** (np.log10(max(vals)) + pad))


# =============================================================================
# Plotting functions
# =============================================================================


def plot_time_vs_snr(sampler_data: dict, bilby_data: SamplerData,
                     common_events: list, output_dir: Path,
                     pass_per_sampler: dict = None,
                     failed_per_sampler: dict = None):
    """Plot sampling time vs network matched-filter SNR derived from Bilby posteriors.

    Log-log scatter plot with:
    - X-axis: network matched-filter SNR (median of sqrt(Σ|ρ_mf|²) over posterior)
    - Y-axis: sampling time (minutes)
    - Colors: different samplers
    - Shapes: number of detectors

    Matched-filter SNR uses the actual data (d|h)/(h|h)^½ and therefore reflects
    the observed signal strength against the noise realisation — a proxy for how
    'difficult' each event is to analyse.
    """
    print("\nPlotting sampling time vs network SNR...")

    network_snr = bilby_data.network_snr
    if not network_snr:
        print("  No network SNR available from Bilby — skipping plot")
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    all_data = {**sampler_data, 'bilby': bilby_data}

    samplers_plotted: set = set()
    n_dets_plotted: set = set()
    has_failed: bool = False
    sampler_arrays: dict = {}

    for sampler, data in all_data.items():
        if data is None:
            print(f"  Warning: No data for {sampler}")
            continue

        snr_list = []
        time_list = []
        n_det_list = []
        pass_list = []

        sampler_events = (
            [e for e in common_events if e in pass_per_sampler[sampler]]
            if (pass_per_sampler and sampler in pass_per_sampler) else common_events
        )
        failed_set = (failed_per_sampler or {}).get(sampler, set())
        for event in sampler_events:
            if event not in network_snr:
                continue
            if event not in data.runtime_minutes:
                continue
            if event not in data.n_detectors:
                continue

            snr_list.append(network_snr[event])
            time_list.append(data.runtime_minutes[event])
            n_det_list.append(data.n_detectors[event])
            pass_list.append(event not in failed_set)

        if not snr_list:
            print(f"  Warning: No valid data points for {sampler}")
            continue

        n_ev = len(snr_list)
        print(f"  {sampler}: {n_ev} events")
        samplers_plotted.add(sampler)
        sampler_arrays[sampler] = {
            'x': np.array(snr_list),
            'y': np.array(time_list),
            'pass': np.array(pass_list),
        }

        pass_arr = np.array(pass_list)
        for n_det in sorted(set(n_det_list)):
            det_mask = np.array(n_det_list) == n_det
            if not np.any(det_mask):
                continue

            snr_arr = np.array(snr_list)[det_mask]
            time_arr = np.array(time_list)[det_mask]
            pass_mask = pass_arr[det_mask]
            n_dets_plotted.add(n_det)

            if np.any(pass_mask):
                ax.scatter(snr_arr[pass_mask], time_arr[pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=0)
            if np.any(~pass_mask):
                ax.scatter(snr_arr[~pass_mask], time_arr[~pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=1.5, edgecolors='red')
                has_failed = True

    legend_elements = []
    for sampler in sorted(samplers_plotted, key=lambda x: list(all_data.keys()).index(x)):
        name = SAMPLER_NAMES[sampler]
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor=COLORS[sampler], markersize=8,
                                      label=name, markeredgewidth=0))
    legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
    for n_det in sorted(n_dets_plotted):
        legend_elements.append(Line2D([0], [0], marker=MARKERS[n_det], color='w',
                                      markerfacecolor='black', markersize=8,
                                      label=f'{n_det} detectors', markeredgewidth=0))
    if has_failed:
        legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor='gray', markersize=8,
                                      markeredgecolor='red', markeredgewidth=0.8,
                                      label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'Network Matched-Filter SNR (median over \textsc{dynesty} posterior)', fontsize=12)
    ax.set_ylabel('Sampling Time (minutes)', fontsize=12)
    ax.grid(True, alpha=0.3, which='both', linestyle='--')
    ax.legend(handles=legend_elements, loc='best', fontsize=9)

    plt.tight_layout()
    output_file = output_dir / "time_vs_snr_ndet.pdf"
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_file.name}")

    # Simple plot (no n_det encoding)
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    simple_has_failed = False
    for sampler, arrs in sampler_arrays.items():
        x_a, y_a, pass_a = arrs['x'], arrs['y'], arrs['pass']
        if np.any(pass_a):
            ax2.scatter(x_a[pass_a], y_a[pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0)
        if np.any(~pass_a):
            ax2.scatter(x_a[~pass_a], y_a[~pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0.8, edgecolors='red')
            simple_has_failed = True
    leg2 = []
    for sampler in sorted(sampler_arrays, key=lambda s: list(all_data.keys()).index(s)):
        name = SAMPLER_NAMES[sampler]
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=COLORS[sampler], markersize=8,
                           label=name, markeredgewidth=0))
    if simple_has_failed:
        leg2.append(Line2D([0], [0], marker='', color='w', label=''))
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor='gray', markersize=8,
                           markeredgecolor='red', markeredgewidth=0.8,
                           label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel(r'Network Matched-Filter SNR (median over \textsc{dynesty} posterior)', fontsize=12)
    ax2.set_ylabel('Sampling Time (minutes)', fontsize=12)
    ax2.grid(True, alpha=0.3, which='both', linestyle='--')
    ax2.legend(handles=leg2, loc='best', fontsize=9)
    fig2.tight_layout()
    output_file = output_dir / "time_vs_snr.pdf"
    fig2.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Saved: {output_file.name}")


def plot_time_vs_bilby_time(sampler_data: dict, bilby_data: SamplerData,
                            common_events: list, output_dir: Path,
                            pass_per_sampler: dict = None,
                            failed_per_sampler: dict = None):
    """Plot sampler runtime vs Bilby runtime for each event.

    Log-log scatter plot with:
    - X-axis: Bilby (dynesty) runtime (minutes) per event
    - Y-axis: Jim sampler runtime (minutes) per event
    - Colors: different Jim samplers
    - Shapes: number of detectors
    - Diagonal reference lines at 1x, 0.1x, 0.01x Bilby runtime
    """
    print("\nPlotting sampler runtime vs Bilby runtime...")

    bilby_times = bilby_data.runtime_minutes
    if not bilby_times:
        print("  No runtime data available from Bilby — skipping plot")
        return

    fig, ax = plt.subplots(figsize=(8, 8))

    samplers_plotted: set = set()
    n_dets_plotted: set = set()
    all_sampler_times: list = []
    all_bilby_plotted: list = []
    has_failed: bool = False
    sampler_arrays: dict = {}

    all_bilby = [bilby_times[e] for e in common_events if e in bilby_times]
    if not all_bilby:
        print("  No overlapping events — skipping plot")
        plt.close()
        return

    for sampler, data in sampler_data.items():
        if data is None:
            print(f"  Warning: No data for {sampler}")
            continue

        bilby_time_list = []
        sampler_time_list = []
        n_det_list = []
        pass_list = []

        sampler_events = (
            [e for e in common_events if e in pass_per_sampler[sampler]]
            if (pass_per_sampler and sampler in pass_per_sampler) else common_events
        )
        failed_set = (failed_per_sampler or {}).get(sampler, set())
        for event in sampler_events:
            if event not in bilby_times:
                continue
            if event not in data.runtime_minutes:
                continue
            if event not in data.n_detectors:
                continue

            bilby_time_list.append(bilby_times[event])
            sampler_time_list.append(data.runtime_minutes[event])
            n_det_list.append(data.n_detectors[event])
            pass_list.append(event not in failed_set)

        if not bilby_time_list:
            print(f"  Warning: No valid data points for {sampler}")
            continue

        n_ev = len(bilby_time_list)
        print(f"  {sampler}: {n_ev} events")
        samplers_plotted.add(sampler)
        sampler_arrays[sampler] = {
            'x': np.array(bilby_time_list),
            'y': np.array(sampler_time_list),
            'pass': np.array(pass_list),
        }

        pass_arr = np.array(pass_list)
        for n_det in sorted(set(n_det_list)):
            det_mask = np.array(n_det_list) == n_det
            if not np.any(det_mask):
                continue

            bt_arr = np.array(bilby_time_list)[det_mask]
            st_arr = np.array(sampler_time_list)[det_mask]
            pass_mask = pass_arr[det_mask]
            n_dets_plotted.add(n_det)

            if np.any(pass_mask):
                ax.scatter(bt_arr[pass_mask], st_arr[pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=0)
            if np.any(~pass_mask):
                ax.scatter(bt_arr[~pass_mask], st_arr[~pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=1.5, edgecolors='red')
                has_failed = True
            all_sampler_times.extend(st_arr.tolist())
            all_bilby_plotted.extend(bt_arr.tolist())

    # Add diagonal reference lines — span many decades so they reach the axes edges
    t_range = np.array([1e-3, 1e6])
    ax.plot(t_range, t_range, 'k-', lw=1.0, alpha=0.6, label=r'1× \textsc{dynesty}')
    for factor, ls in [(0.1, '--'), (0.01, ':')]:
        ax.plot(t_range, factor * t_range, color='grey', lw=1.0, alpha=0.6,
                linestyle=ls, label=rf'{factor}× \textsc{{dynesty}}')

    # Build legend
    legend_elements = []
    for sampler in sorted(samplers_plotted, key=lambda x: list(sampler_data.keys()).index(x)):
        name = SAMPLER_NAMES[sampler]
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor=COLORS[sampler], markersize=8,
                                      label=name, markeredgewidth=0))
    legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
    for n_det in sorted(n_dets_plotted):
        legend_elements.append(Line2D([0], [0], marker=MARKERS[n_det], color='w',
                                      markerfacecolor='black', markersize=8,
                                      label=f'{n_det} detectors', markeredgewidth=0))
    legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
    legend_elements.append(Line2D([0], [0], color='k', lw=1.0, label=r'1× \textsc{dynesty}'))
    legend_elements.append(Line2D([0], [0], color='grey', lw=1.0, linestyle='--', label=r'0.1× \textsc{dynesty}'))
    legend_elements.append(Line2D([0], [0], color='grey', lw=1.0, linestyle=':', label=r'0.01× \textsc{dynesty}'))
    if has_failed:
        legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor='gray', markersize=8,
                                      markeredgecolor='red', markeredgewidth=0.8,
                                      label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'\textsc{dynesty} Runtime (minutes)', fontsize=12)
    ax.set_ylabel('Sampler Runtime (minutes)', fontsize=12)
    pad = 0.2  # half-decade padding
    if all_bilby_plotted:
        ax.set_xlim(10 ** (np.log10(min(all_bilby_plotted)) - pad),
                    10 ** (np.log10(max(all_bilby_plotted)) + pad))
    if all_sampler_times:
        ax.set_ylim(10 ** (np.log10(min(all_sampler_times)) - pad),
                    10 ** (np.log10(max(all_sampler_times)) + pad))
    ax.grid(True, alpha=0.3, which='both', linestyle='--')
    ax.legend(handles=legend_elements, loc='best', fontsize=9)

    plt.tight_layout()
    output_file = output_dir / "time_vs_bilby_time_ndet.pdf"
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_file.name}")

    # Simple plot (no n_det encoding)
    fig2, ax2 = plt.subplots(figsize=(8, 8))
    simple_has_failed = False
    for sampler, arrs in sampler_arrays.items():
        x_a, y_a, pass_a = arrs['x'], arrs['y'], arrs['pass']
        if np.any(pass_a):
            ax2.scatter(x_a[pass_a], y_a[pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0)
        if np.any(~pass_a):
            ax2.scatter(x_a[~pass_a], y_a[~pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0.8, edgecolors='red')
            simple_has_failed = True
    t_range = np.array([1e-3, 1e6])
    ax2.plot(t_range, t_range, 'k-', lw=1.0, alpha=0.6, label=r'1× \textsc{dynesty}')
    for factor, ls in [(0.1, '--'), (0.01, ':')]:
        ax2.plot(t_range, factor * t_range, color='grey', lw=1.0, alpha=0.6,
                 linestyle=ls, label=rf'{factor}× \textsc{{dynesty}}')
    leg2 = []
    for sampler in sorted(sampler_arrays, key=lambda s: list(sampler_data.keys()).index(s)):
        name = SAMPLER_NAMES[sampler]
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=COLORS[sampler], markersize=8,
                           label=name, markeredgewidth=0))
    if simple_has_failed:
        leg2.append(Line2D([0], [0], marker='', color='w', label=''))
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor='gray', markersize=8,
                           markeredgecolor='red', markeredgewidth=0.8,
                           label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel(r'\textsc{dynesty} Runtime (minutes)', fontsize=12)
    ax2.set_ylabel('Sampler Runtime (minutes)', fontsize=12)
    pad = 0.2  # half-decade padding
    all_x_s = np.concatenate([a['x'] for a in sampler_arrays.values()])
    all_y_s = np.concatenate([a['y'] for a in sampler_arrays.values()])
    if len(all_x_s) > 0:
        ax2.set_xlim(10 ** (np.log10(min(all_x_s)) - pad),
                     10 ** (np.log10(max(all_x_s)) + pad))
    if len(all_y_s) > 0:
        ax2.set_ylim(10 ** (np.log10(min(all_y_s)) - pad),
                     10 ** (np.log10(max(all_y_s)) + pad))
    ax2.grid(True, alpha=0.3, which='both', linestyle='--')
    ax2.legend(handles=leg2, loc='best', fontsize=9)
    fig2.tight_layout()
    output_file = output_dir / "time_vs_bilby_time.pdf"
    fig2.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Saved: {output_file.name}")


def plot_time_vs_likelihood_evals(sampler_data: dict, bilby_data: SamplerData,
                                   common_events: list, output_dir: Path,
                                   pass_per_sampler: dict = None,
                                   failed_per_sampler: dict = None):
    """Plot sampling time vs number of likelihood evaluations.
    
    Log-log scatter plot with:
    - X-axis: number of likelihood evaluations
    - Y-axis: sampling time (minutes)
    - Colors: different samplers
    - Shapes: number of detectors
    """
    print("\nPlotting sampling time vs likelihood evaluations...")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Combine all sampler data including Bilby
    all_data = {**sampler_data, 'bilby': bilby_data}
    
    # Track which samplers and detector counts we actually have
    samplers_plotted = set()
    n_dets_plotted = set()
    has_failed: bool = False
    sampler_arrays: dict = {}

    for sampler, data in all_data.items():
        if data is None:
            print(f"  Warning: No data for {sampler}")
            continue

        # Collect data for events
        n_evals_list = []
        time_list = []
        n_det_list = []
        pass_list = []

        sampler_events = (
            [e for e in common_events if e in pass_per_sampler[sampler]]
            if (pass_per_sampler and sampler in pass_per_sampler) else common_events
        )
        failed_set = (failed_per_sampler or {}).get(sampler, set())
        for event in sampler_events:
            # Check if all required data is present
            missing = []
            if event not in data.n_likelihood_evals:
                missing.append('n_likelihood_evals')
            if event not in data.runtime_minutes:
                missing.append('runtime_minutes')
            if event not in data.n_detectors:
                missing.append('n_detectors')

            if missing:
                print(f"  Warning: {sampler} missing {missing} for {event}")
                continue

            n_evals_list.append(data.n_likelihood_evals[event])
            time_list.append(data.runtime_minutes[event])
            n_det_list.append(data.n_detectors[event])
            pass_list.append(event not in failed_set)

        if not n_evals_list:
            print(f"  Warning: No valid data points for {sampler}")
            continue

        n_ev = len(n_evals_list)
        print(f"  {sampler}: {n_ev} events")
        samplers_plotted.add(sampler)
        sampler_arrays[sampler] = {
            'x': np.array(n_evals_list),
            'y': np.array(time_list),
            'pass': np.array(pass_list),
        }

        pass_arr = np.array(pass_list)
        for n_det in sorted(set(n_det_list)):
            det_mask = np.array(n_det_list) == n_det
            if not np.any(det_mask):
                continue

            n_evals_arr = np.array(n_evals_list)[det_mask]
            time_arr = np.array(time_list)[det_mask]
            pass_mask = pass_arr[det_mask]
            n_dets_plotted.add(n_det)

            if np.any(pass_mask):
                ax.scatter(n_evals_arr[pass_mask], time_arr[pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=0)
            if np.any(~pass_mask):
                ax.scatter(n_evals_arr[~pass_mask], time_arr[~pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=1.5, edgecolors='red')
                has_failed = True

    # Create custom legend with separate entries for colors and shapes
    legend_elements = []
    for sampler in sorted(samplers_plotted, key=lambda x: list(all_data.keys()).index(x)):
        name = SAMPLER_NAMES[sampler]
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor=COLORS[sampler], markersize=8,
                                      label=name, markeredgewidth=0))
    legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
    for n_det in sorted(n_dets_plotted):
        legend_elements.append(Line2D([0], [0], marker=MARKERS[n_det], color='w',
                                      markerfacecolor='black', markersize=8,
                                      label=f'{n_det} detectors', markeredgewidth=0))
    if has_failed:
        legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor='gray', markersize=8,
                                      markeredgecolor='red', markeredgewidth=0.8,
                                      label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Number of Likelihood Evaluations', fontsize=12)
    ax.set_ylabel('Sampling Time (minutes)', fontsize=12)
    ax.grid(True, alpha=0.3, which='both', linestyle='--')
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9)

    plt.tight_layout()
    output_file = output_dir / "time_vs_likelihood_evals_ndet.pdf"
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_file.name}")

    # Simple plot (no n_det encoding)
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    simple_has_failed = False
    for sampler, arrs in sampler_arrays.items():
        x_a, y_a, pass_a = arrs['x'], arrs['y'], arrs['pass']
        if np.any(pass_a):
            ax2.scatter(x_a[pass_a], y_a[pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0)
        if np.any(~pass_a):
            ax2.scatter(x_a[~pass_a], y_a[~pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0.8, edgecolors='red')
            simple_has_failed = True
    leg2 = []
    for sampler in sorted(sampler_arrays, key=lambda s: list(all_data.keys()).index(s)):
        name = SAMPLER_NAMES[sampler]
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=COLORS[sampler], markersize=8,
                           label=name, markeredgewidth=0))
    if simple_has_failed:
        leg2.append(Line2D([0], [0], marker='', color='w', label=''))
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor='gray', markersize=8,
                           markeredgecolor='red', markeredgewidth=0.8,
                           label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Number of Likelihood Evaluations', fontsize=12)
    ax2.set_ylabel('Sampling Time (minutes)', fontsize=12)
    ax2.grid(True, alpha=0.3, which='both', linestyle='--')
    ax2.legend(handles=leg2, loc='upper left', fontsize=9)
    fig2.tight_layout()
    output_file = output_dir / "time_vs_likelihood_evals.pdf"
    fig2.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Saved: {output_file.name}")


def plot_time_ratio_vs_likelihood_ratio(sampler_data: dict, bilby_data: SamplerData,
                                        common_events: list, output_dir: Path,
                                        pass_per_sampler: dict = None,
                                        failed_per_sampler: dict = None,
                                        xlim=None, ylim=None):
    """Plot (sampler time / Bilby time) vs (sampler N_likelihood / Bilby N_likelihood).

    Log-log scatter plot with:
    - X-axis: sampler likelihood evaluations normalised by Bilby's for the same event
    - Y-axis: sampler runtime normalised by Bilby's for the same event
    - Colors: different Jim samplers
    - Shapes: number of detectors
    - Diagonal reference line at y = x (equal cost ratio)
    """
    print("\nPlotting time ratio vs likelihood ratio relative to Bilby...")

    bilby_times = bilby_data.runtime_minutes
    bilby_evals = bilby_data.n_likelihood_evals

    if not bilby_times or not bilby_evals:
        print("  No Bilby runtime/likelihood data available — skipping plot")
        return

    fig, ax = plt.subplots(figsize=(8, 8))

    samplers_plotted: set = set()
    n_dets_plotted: set = set()
    all_x: list = []
    all_y: list = []
    has_failed: bool = False
    sampler_arrays: dict = {}

    for sampler, data in sampler_data.items():
        if data is None:
            print(f"  Warning: No data for {sampler}")
            continue

        x_list = []
        y_list = []
        n_det_list = []
        pass_list = []

        sampler_events = (
            [e for e in common_events if e in pass_per_sampler[sampler]]
            if (pass_per_sampler and sampler in pass_per_sampler) else common_events
        )
        failed_set = (failed_per_sampler or {}).get(sampler, set())
        for event in sampler_events:
            if event not in bilby_times or event not in bilby_evals:
                continue
            if event not in data.runtime_minutes or event not in data.n_likelihood_evals:
                continue
            if event not in data.n_detectors:
                continue

            x_list.append(data.n_likelihood_evals[event] / bilby_evals[event])
            y_list.append(data.runtime_minutes[event] / bilby_times[event])
            n_det_list.append(data.n_detectors[event])
            pass_list.append(event not in failed_set)

        if not x_list:
            print(f"  Warning: No valid data points for {sampler}")
            continue

        n_ev = len(x_list)
        print(f"  {sampler}: {n_ev} events")
        samplers_plotted.add(sampler)
        sampler_arrays[sampler] = {
            'x': np.array(x_list),
            'y': np.array(y_list),
            'pass': np.array(pass_list),
        }

        pass_arr = np.array(pass_list)
        for n_det in sorted(set(n_det_list)):
            det_mask = np.array(n_det_list) == n_det
            if not np.any(det_mask):
                continue

            x_arr = np.array(x_list)[det_mask]
            y_arr = np.array(y_list)[det_mask]
            pass_mask = pass_arr[det_mask]
            n_dets_plotted.add(n_det)

            if np.any(pass_mask):
                ax.scatter(x_arr[pass_mask], y_arr[pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=0)
            if np.any(~pass_mask):
                ax.scatter(x_arr[~pass_mask], y_arr[~pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=1.5, edgecolors='red')
                has_failed = True
            all_x.extend(x_arr.tolist())
            all_y.extend(y_arr.tolist())

    # Reference lines at 1x cost ratio
    ax.axvline(1, color='k', lw=1.0, linestyle='--', label='Equal Likelihood Evals')
    ax.axhline(1, color='k', lw=1.0, linestyle='--', label='Equal Runtime')

    # Build legend
    legend_elements = []
    for sampler in sorted(samplers_plotted, key=lambda s: list(sampler_data.keys()).index(s)):
        name = SAMPLER_NAMES[sampler]
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor=COLORS[sampler], markersize=8,
                                      label=name, markeredgewidth=0))
    legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
    for n_det in sorted(n_dets_plotted):
        legend_elements.append(Line2D([0], [0], marker=MARKERS[n_det], color='w',
                                      markerfacecolor='black', markersize=8,
                                      label=f'{n_det} detectors', markeredgewidth=0))
    if has_failed:
        legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor='gray', markersize=8,
                                      markeredgecolor='red', markeredgewidth=0.8,
                                      label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'Likelihood Evaluations / \textsc{dynesty} Likelihood Evaluations', fontsize=12)
    ax.set_ylabel(r'Runtime / \textsc{dynesty} Runtime', fontsize=12)
    pad = 0.2  # half-decade padding
    if xlim is not None:
        ax.set_xlim(xlim)
    elif all_x:
        ax.set_xlim(10 ** (np.log10(min(all_x)) - pad),
                    10 ** (np.log10(max(all_x)) + pad))
    if ylim is not None:
        ax.set_ylim(ylim)
    elif all_y:
        ax.set_ylim(10 ** (np.log10(min(all_y)) - pad),
                    10 ** (np.log10(max(all_y)) + pad))
    ax.grid(True, alpha=0.3, which='both', linestyle='--')
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

    plt.tight_layout()
    output_file = output_dir / "time_ratio_vs_likelihood_ratio_ndet.pdf"
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_file.name}")

    # Simple plot (no n_det encoding)
    fig2, ax2 = plt.subplots(figsize=(8, 8))
    simple_has_failed = False
    for sampler, arrs in sampler_arrays.items():
        x_a, y_a, pass_a = arrs['x'], arrs['y'], arrs['pass']
        if np.any(pass_a):
            ax2.scatter(x_a[pass_a], y_a[pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0)
        if np.any(~pass_a):
            ax2.scatter(x_a[~pass_a], y_a[~pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0.8, edgecolors='red')
            simple_has_failed = True
    ax2.axvline(1, color='k', lw=1.0, linestyle='--', label='Equal Likelihood Evals')
    ax2.axhline(1, color='k', lw=1.0, linestyle='--', label='Equal Runtime')
    leg2 = []
    for sampler in sorted(sampler_arrays, key=lambda s: list(sampler_data.keys()).index(s)):
        name = SAMPLER_NAMES[sampler]
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=COLORS[sampler], markersize=8,
                           label=name, markeredgewidth=0))
    if simple_has_failed:
        leg2.append(Line2D([0], [0], marker='', color='w', label=''))
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor='gray', markersize=8,
                           markeredgecolor='red', markeredgewidth=0.8,
                           label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel(r'Likelihood Evaluations / \textsc{dynesty} Likelihood Evaluations', fontsize=12)
    ax2.set_ylabel(r'Runtime / \textsc{dynesty} Runtime', fontsize=12)
    pad = 0.2  # half-decade padding
    all_x_s = np.concatenate([a['x'] for a in sampler_arrays.values()])
    all_y_s = np.concatenate([a['y'] for a in sampler_arrays.values()])
    if xlim is not None:
        ax2.set_xlim(xlim)
    elif len(all_x_s) > 0:
        ax2.set_xlim(10 ** (np.log10(min(all_x_s)) - pad),
                     10 ** (np.log10(max(all_x_s)) + pad))
    if ylim is not None:
        ax2.set_ylim(ylim)
    elif len(all_y_s) > 0:
        ax2.set_ylim(10 ** (np.log10(min(all_y_s)) - pad),
                     10 ** (np.log10(max(all_y_s)) + pad))
    ax2.grid(True, alpha=0.3, which='both', linestyle='--')
    ax2.legend(handles=leg2, loc='lower right', fontsize=9)
    fig2.tight_layout()
    output_file = output_dir / "time_ratio_vs_likelihood_ratio.pdf"
    fig2.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Saved: {output_file.name}")


def plot_time_per_ess_vs_likelihood_per_ess(sampler_data: dict, bilby_data: SamplerData,
                                             common_events: list, output_dir: Path,
                                             pass_per_sampler: dict = None,
                                             failed_per_sampler: dict = None):
    """Plot sampling time per ESS vs likelihood evaluations per ESS.
    
    Log-log scatter plot with:
    - X-axis: number of likelihood evaluations per effective sample
    - Y-axis: sampling time per effective sample (minutes)
    - Colors: different samplers
    - Shapes: number of detectors
    """
    print("Plotting time per ESS vs likelihood evals per ESS...")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Combine all sampler data including Bilby
    all_data = {**sampler_data, 'bilby': bilby_data}
    
    # Track which samplers and detector counts we actually have
    samplers_plotted = set()
    n_dets_plotted = set()
    has_failed: bool = False
    sampler_arrays: dict = {}

    for sampler, data in all_data.items():
        if data is None:
            print(f"  Warning: No data for {sampler}")
            continue

        # Collect data for events
        n_evals_per_ess_list = []
        time_per_ess_list = []
        n_det_list = []
        pass_list = []

        sampler_events = (
            [e for e in common_events if e in pass_per_sampler[sampler]]
            if (pass_per_sampler and sampler in pass_per_sampler) else common_events
        )
        failed_set = (failed_per_sampler or {}).get(sampler, set())
        for event in sampler_events:
            # Check if all required data is present
            missing = []
            if event not in data.n_likelihood_evals:
                missing.append('n_likelihood_evals')
            if event not in data.runtime_minutes:
                missing.append('runtime_minutes')
            if event not in data.n_detectors:
                missing.append('n_detectors')
            if event not in data.ess:
                missing.append('ess')

            if missing:
                print(f"  Warning: {sampler} missing {missing} for {event}")
                continue

            ess = data.ess[event]
            if ess <= 0:
                print(f"  Warning: {sampler} has invalid ESS ({ess}) for {event}")
                continue

            n_evals_per_ess_list.append(data.n_likelihood_evals[event] / ess)
            time_per_ess_list.append(data.runtime_minutes[event] / ess)
            n_det_list.append(data.n_detectors[event])
            pass_list.append(event not in failed_set)

        if not n_evals_per_ess_list:
            print(f"  Warning: No valid data points for {sampler}")
            continue

        n_ev = len(n_evals_per_ess_list)
        print(f"  {sampler}: {n_ev} events")
        samplers_plotted.add(sampler)
        sampler_arrays[sampler] = {
            'x': np.array(n_evals_per_ess_list),
            'y': np.array(time_per_ess_list),
            'pass': np.array(pass_list),
        }

        pass_arr = np.array(pass_list)
        for n_det in sorted(set(n_det_list)):
            det_mask = np.array(n_det_list) == n_det
            if not np.any(det_mask):
                continue

            n_evals_arr = np.array(n_evals_per_ess_list)[det_mask]
            time_arr = np.array(time_per_ess_list)[det_mask]
            pass_mask = pass_arr[det_mask]
            n_dets_plotted.add(n_det)

            if np.any(pass_mask):
                ax.scatter(n_evals_arr[pass_mask], time_arr[pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=0)
            if np.any(~pass_mask):
                ax.scatter(n_evals_arr[~pass_mask], time_arr[~pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=1.5, edgecolors='red')
                has_failed = True

    # Create custom legend with separate entries for colors and shapes
    legend_elements = []
    for sampler in sorted(samplers_plotted, key=lambda x: list(all_data.keys()).index(x)):
        name = SAMPLER_NAMES[sampler]
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor=COLORS[sampler], markersize=8,
                                      label=name, markeredgewidth=0))
    legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
    for n_det in sorted(n_dets_plotted):
        legend_elements.append(Line2D([0], [0], marker=MARKERS[n_det], color='w',
                                      markerfacecolor='black', markersize=8,
                                      label=f'{n_det} detectors', markeredgewidth=0))
    if has_failed:
        legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor='gray', markersize=8,
                                      markeredgecolor='red', markeredgewidth=0.8,
                                      label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Likelihood Evaluations per Effective Sample', fontsize=12)
    ax.set_ylabel('Sampling Time per Effective Sample (minutes)', fontsize=12)
    ax.grid(True, alpha=0.3, which='both', linestyle='--')
    ax.legend(handles=legend_elements, loc='best', fontsize=9)

    plt.tight_layout()
    output_file = output_dir / "time_per_ess_vs_likelihood_per_ess_ndet.pdf"
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_file.name}")

    # Simple plot (no n_det encoding)
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    simple_has_failed = False
    for sampler, arrs in sampler_arrays.items():
        x_a, y_a, pass_a = arrs['x'], arrs['y'], arrs['pass']
        if np.any(pass_a):
            ax2.scatter(x_a[pass_a], y_a[pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0)
        if np.any(~pass_a):
            ax2.scatter(x_a[~pass_a], y_a[~pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0.8, edgecolors='red')
            simple_has_failed = True
    leg2 = []
    for sampler in sorted(sampler_arrays, key=lambda s: list(all_data.keys()).index(s)):
        name = SAMPLER_NAMES[sampler]
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=COLORS[sampler], markersize=8,
                           label=name, markeredgewidth=0))
    if simple_has_failed:
        leg2.append(Line2D([0], [0], marker='', color='w', label=''))
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor='gray', markersize=8,
                           markeredgecolor='red', markeredgewidth=0.8,
                           label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Likelihood Evaluations per Effective Sample', fontsize=12)
    ax2.set_ylabel('Sampling Time per Effective Sample (minutes)', fontsize=12)
    ax2.grid(True, alpha=0.3, which='both', linestyle='--')
    ax2.legend(handles=leg2, loc='best', fontsize=9)
    fig2.tight_layout()
    output_file = output_dir / "time_per_ess_vs_likelihood_per_ess.pdf"
    fig2.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Saved: {output_file.name}")


def plot_ess_vs_time(sampler_data, bilby_data, common_events, output_dir, pass_per_sampler=None, failed_per_sampler=None):
    """Plot ESS vs sampling time."""
    print("Plotting ESS vs sampling time...")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Combine all sampler data including Bilby
    all_data = {**sampler_data, 'bilby': bilby_data}
    
    samplers_plotted = set()
    n_dets_plotted = set()
    has_failed: bool = False
    sampler_arrays: dict = {}

    for sampler, data in all_data.items():
        if not data:
            continue

        ess_list = []
        time_list = []
        n_det_list = []
        pass_list = []

        sampler_events = (
            [e for e in common_events if e in pass_per_sampler[sampler]]
            if (pass_per_sampler and sampler in pass_per_sampler) else common_events
        )
        failed_set = (failed_per_sampler or {}).get(sampler, set())
        for event in sampler_events:
            if event not in data.ess or event not in data.runtime_minutes or event not in data.n_detectors:
                continue
            ess_list.append(data.ess[event])
            time_list.append(data.runtime_minutes[event])
            n_det_list.append(data.n_detectors[event])
            pass_list.append(event not in failed_set)

        n_ev = len(ess_list)
        print(f"  {sampler}: {n_ev} events")
        samplers_plotted.add(sampler)
        sampler_arrays[sampler] = {
            'x': np.array(time_list),
            'y': np.array(ess_list),
            'pass': np.array(pass_list) if pass_list else np.array([], dtype=bool),
        }

        pass_arr = np.array(pass_list) if pass_list else np.array([], dtype=bool)
        for n_det in sorted(set(n_det_list)):
            det_mask = np.array(n_det_list) == n_det
            if not np.any(det_mask):
                continue

            ess_arr = np.array(ess_list)[det_mask]
            time_arr = np.array(time_list)[det_mask]
            pass_mask = pass_arr[det_mask]
            n_dets_plotted.add(n_det)

            if np.any(pass_mask):
                ax.scatter(time_arr[pass_mask], ess_arr[pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=0)
            if np.any(~pass_mask):
                ax.scatter(time_arr[~pass_mask], ess_arr[~pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=1.5, edgecolors='red')
                has_failed = True

    legend_elements = []
    for sampler in sorted(samplers_plotted, key=lambda x: list(all_data.keys()).index(x)):
        name = SAMPLER_NAMES[sampler]
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor=COLORS[sampler], markersize=8,
                                      label=name, markeredgewidth=0))
    legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
    for n_det in sorted(n_dets_plotted):
        legend_elements.append(Line2D([0], [0], marker=MARKERS[n_det], color='w',
                                      markerfacecolor='black', markersize=8,
                                      label=f'{n_det} detectors', markeredgewidth=0))
    if has_failed:
        legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor='gray', markersize=8,
                                      markeredgecolor='red', markeredgewidth=0.8,
                                      label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Sampling Time (minutes)', fontsize=12)
    ax.set_ylabel('Effective Sample Size', fontsize=12)
    ax.grid(True, alpha=0.3, which='both', linestyle='--')
    ax.legend(handles=legend_elements, loc='best', fontsize=9)

    plt.tight_layout()
    output_file = output_dir / "ess_vs_time_ndet.pdf"
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_file.name}")

    # Simple plot (no n_det encoding)
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    simple_has_failed = False
    for sampler, arrs in sampler_arrays.items():
        x_a, y_a, pass_a = arrs['x'], arrs['y'], arrs['pass']
        if np.any(pass_a):
            ax2.scatter(x_a[pass_a], y_a[pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0)
        if np.any(~pass_a):
            ax2.scatter(x_a[~pass_a], y_a[~pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0.8, edgecolors='red')
            simple_has_failed = True
    leg2 = []
    for sampler in sorted(sampler_arrays, key=lambda s: list(all_data.keys()).index(s)):
        name = SAMPLER_NAMES[sampler]
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=COLORS[sampler], markersize=8,
                           label=name, markeredgewidth=0))
    if simple_has_failed:
        leg2.append(Line2D([0], [0], marker='', color='w', label=''))
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor='gray', markersize=8,
                           markeredgecolor='red', markeredgewidth=0.8,
                           label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Sampling Time (minutes)', fontsize=12)
    ax2.set_ylabel('Effective Sample Size', fontsize=12)
    ax2.grid(True, alpha=0.3, which='both', linestyle='--')
    ax2.legend(handles=leg2, loc='best', fontsize=9)
    fig2.tight_layout()
    output_file = output_dir / "ess_vs_time.pdf"
    fig2.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Saved: {output_file.name}")


def plot_ess_vs_likelihood_evals(sampler_data, bilby_data, common_events, output_dir, pass_per_sampler=None, failed_per_sampler=None):
    """Plot ESS vs likelihood evaluations."""
    print("Plotting ESS vs likelihood evaluations...")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Combine all sampler data including Bilby
    all_data = {**sampler_data, 'bilby': bilby_data}
    
    samplers_plotted = set()
    n_dets_plotted = set()
    has_failed: bool = False
    sampler_arrays: dict = {}

    for sampler, data in all_data.items():
        if not data:
            continue

        ess_list = []
        n_evals_list = []
        n_det_list = []
        pass_list = []

        sampler_events = (
            [e for e in common_events if e in pass_per_sampler[sampler]]
            if (pass_per_sampler and sampler in pass_per_sampler) else common_events
        )
        failed_set = (failed_per_sampler or {}).get(sampler, set())
        for event in sampler_events:
            if event not in data.ess or event not in data.n_likelihood_evals or event not in data.n_detectors:
                continue
            ess_list.append(data.ess[event])
            n_evals_list.append(data.n_likelihood_evals[event])
            n_det_list.append(data.n_detectors[event])
            pass_list.append(event not in failed_set)

        n_ev = len(ess_list)
        print(f"  {sampler}: {n_ev} events")
        samplers_plotted.add(sampler)
        sampler_arrays[sampler] = {
            'x': np.array(n_evals_list),
            'y': np.array(ess_list),
            'pass': np.array(pass_list) if pass_list else np.array([], dtype=bool),
        }

        pass_arr = np.array(pass_list) if pass_list else np.array([], dtype=bool)
        for n_det in sorted(set(n_det_list)):
            det_mask = np.array(n_det_list) == n_det
            if not np.any(det_mask):
                continue

            ess_arr = np.array(ess_list)[det_mask]
            n_evals_arr = np.array(n_evals_list)[det_mask]
            pass_mask = pass_arr[det_mask]
            n_dets_plotted.add(n_det)

            if np.any(pass_mask):
                ax.scatter(n_evals_arr[pass_mask], ess_arr[pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=0)
            if np.any(~pass_mask):
                ax.scatter(n_evals_arr[~pass_mask], ess_arr[~pass_mask],
                           color=COLORS[sampler], marker=MARKERS[n_det],
                           s=50, alpha=0.5, linewidths=1.5, edgecolors='red')
                has_failed = True

    legend_elements = []
    for sampler in sorted(samplers_plotted, key=lambda x: list(all_data.keys()).index(x)):
        name = SAMPLER_NAMES[sampler]
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor=COLORS[sampler], markersize=8,
                                      label=name,
                                     markeredgewidth=0))

    legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
    for n_det in sorted(n_dets_plotted):
        legend_elements.append(Line2D([0], [0], marker=MARKERS[n_det], color='w',
                                      markerfacecolor='black', markersize=8,
                                      label=f'{n_det} detectors', markeredgewidth=0))
    if has_failed:
        legend_elements.append(Line2D([0], [0], marker='', color='w', label=''))
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor='gray', markersize=8,
                                      markeredgecolor='red', markeredgewidth=0.8,
                                      label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Likelihood Evaluations', fontsize=12)
    ax.set_ylabel('Effective Sample Size', fontsize=12)
    ax.grid(True, alpha=0.3, which='both', linestyle='--')
    ax.legend(handles=legend_elements, loc='best', fontsize=9)

    plt.tight_layout()
    output_file = output_dir / "ess_vs_likelihood_evals_ndet.pdf"
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_file.name}")

    # Simple plot (no n_det encoding)
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    simple_has_failed = False
    for sampler, arrs in sampler_arrays.items():
        x_a, y_a, pass_a = arrs['x'], arrs['y'], arrs['pass']
        if np.any(pass_a):
            ax2.scatter(x_a[pass_a], y_a[pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0)
        if np.any(~pass_a):
            ax2.scatter(x_a[~pass_a], y_a[~pass_a], color=COLORS[sampler],
                        marker='o', s=50, alpha=0.5, linewidths=0.8, edgecolors='red')
            simple_has_failed = True
    leg2 = []
    for sampler in sorted(sampler_arrays, key=lambda s: list(all_data.keys()).index(s)):
        name = SAMPLER_NAMES[sampler]
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=COLORS[sampler], markersize=8,
                           label=name, markeredgewidth=0))
    if simple_has_failed:
        leg2.append(Line2D([0], [0], marker='', color='w', label=''))
        leg2.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor='gray', markersize=8,
                           markeredgecolor='red', markeredgewidth=0.8,
                           label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Likelihood Evaluations', fontsize=12)
    ax2.set_ylabel('Effective Sample Size', fontsize=12)
    ax2.grid(True, alpha=0.3, which='both', linestyle='--')
    ax2.legend(handles=leg2, loc='best', fontsize=9)
    fig2.tight_layout()
    output_file = output_dir / "ess_vs_likelihood_evals.pdf"
    fig2.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Saved: {output_file.name}")


def plot_js_divergence_violins(sampler_data, bilby_data, common_events, output_dir, n_events=None):
    """Plot JS divergence distributions with violin plots.
    
    Creates a plot with:
    - X-axis: Parameters (all individual params + 3 summary rows for min/median/max)
    - Y-axis: JS divergence
    - Each parameter column: violin plots for each sampler (5 violins in parallel)
    """
    print("\nPlotting JS divergence violin plots...")
    
    # Combine all sampler data (exclude bilby since it's the reference)
    all_data = sampler_data
    
    # Collect all JS divergences per parameter per sampler
    # Structure: {param: {sampler: [list of js values]}}
    param_js_data = {}
    
    for sampler, data in all_data.items():
        if not data:
            continue
        
        for event in common_events:
            if event not in data.js_divergences:
                continue
            
            js_dict = data.js_divergences[event]
            for param, js_value in js_dict.items():
                if param not in param_js_data:
                    param_js_data[param] = {}
                if sampler not in param_js_data[param]:
                    param_js_data[param][sampler] = []
                param_js_data[param][sampler].append(js_value)
    
    if not param_js_data:
        print("  No JS divergence data found")
        return
    
    # Order parameters as in PARAM_LABELS dict
    # Get params that are in both param_js_data and PARAM_LABELS, in PARAM_LABELS order
    all_params = [p for p in PARAM_LABELS.keys() if p in param_js_data]
    # Add any remaining params not in PARAM_LABELS (shouldn't happen but be safe)
    all_params += sorted([p for p in param_js_data.keys() if p not in all_params])
    n_params = len(all_params)
    
    # Calculate summary statistics (min, median, max) across parameters for each event
    summary_data = {'min': {}, 'median': {}, 'max': {}}
    
    for sampler, data in all_data.items():
        if not data:
            continue
        
        summary_data['min'][sampler] = []
        summary_data['median'][sampler] = []
        summary_data['max'][sampler] = []
        
        for event in common_events:
            if event not in data.js_divergences:
                continue
            
            js_values = list(data.js_divergences[event].values())
            if js_values:
                summary_data['min'][sampler].append(np.min(js_values))
                summary_data['median'][sampler].append(np.median(js_values))
                summary_data['max'][sampler].append(np.max(js_values))
    
    # Total columns: individual params + 3 summary columns
    col_labels = all_params + ['min', 'median', 'max']
    n_cols = len(col_labels)
    
    # Get samplers that have data, in the same order used everywhere else in
    # the paper (Table 1, the Samplers section, plot_wall_time.py's
    # ROW_ORDER): NS AW, NSS, flowMC, SMC. Not alphabetical -- sorted() on
    # the internal keys puts blackjax-smc before flowmc, which doesn't match.
    SAMPLER_ORDER = ('blackjax-ns-aw', 'blackjax-nss', 'flowmc', 'blackjax-smc')
    samplers_with_data = [s for s in SAMPLER_ORDER if all_data.get(s)]
    n_samplers = len(samplers_with_data)

    # This is a figure* (full double-column-width) plot, included at
    # width=0.95\textwidth in the paper -- unlike the paper's single-column
    # figures, which are drawn at COLUMN_WIDTH_IN * FIGSIZE_SCALE and
    # included at width=\linewidth. Its text sizes below are tuned for
    # FIGSIZE_SCALE==1 and multiplied by FIGSIZE_SCALE, the same convention
    # apply_prd_style() uses for fonts (see common.py) -- without this,
    # explicit fontsize= values here silently bypass the rcParams
    # apply_prd_style() sets and come out much smaller than every other
    # figure in the paper once LaTeX shrinks this one down. Line/marker
    # sizes are deliberately left unscaled -- at FIGSIZE_SCALE they read as
    # too heavy for this densely-packed a plot.
    _TICK_LABEL_FONTSIZE = 9 * FIGSIZE_SCALE
    _YLABEL_FONTSIZE = 10 * FIGSIZE_SCALE
    _LEGEND_FONTSIZE = 9 * FIGSIZE_SCALE
    _ANNOTATION_FONTSIZE = 7 * FIGSIZE_SCALE
    _THRESHOLD_LINEWIDTH = 1.2
    _BOX_LINEWIDTH = 0.8
    _MEDIAN_LINEWIDTH = 1.5
    _FLIER_MARKERSIZE = 3
    _FLIER_EDGEWIDTH = 0.5
    _SEPARATOR_LINEWIDTH = 1.0

    # Create figure (flipped dimensions for horizontal layout)
    fig, ax = plt.subplots(figsize=(max(12, n_cols * 0.8), 8))

    # Pass/fail threshold (an event fails if any parameter's median JSD exceeds
    # this, i.e. exactly the quantity shown in the MAX column). Drawn first so
    # the box plots and their outlier points sit on top of it, not the other
    # way around.
    ax.axhline(y=JSD_FLAGGING_THRESHOLD, color='red', linestyle='--', linewidth=_THRESHOLD_LINEWIDTH, alpha=0.7,
               zorder=1)

    # X positions for each parameter (with spacing)
    param_spacing = 1.5  # Space between parameter groups
    x_positions = np.arange(n_cols) * param_spacing
    
    # Width and spacing for boxes
    box_width = 0.2
    box_spacing = 0.25
    
    # Plot box plots for each parameter
    for i, col_label in enumerate(col_labels):
        x_pos = x_positions[i]
        
        # Determine if this is a summary column or parameter column
        if col_label in ['min', 'median', 'max']:
            data_source = summary_data[col_label]
        else:
            data_source = param_js_data[col_label]
        
        for j, sampler in enumerate(samplers_with_data):
            if sampler not in data_source or not data_source[sampler]:
                continue
            
            # X offset for this sampler
            x_offset = (j - (n_samplers - 1) / 2) * box_spacing
            
            # Create box plot. whis=[5, 95]: whiskers reach the 5th/95th
            # percentile (a 90% range) instead of matplotlib's default
            # 1.5x-IQR (Tukey) rule; points outside that range are still
            # shown individually via showfliers.
            bp = ax.boxplot([data_source[sampler]],
                           positions=[x_pos + x_offset],
                           widths=box_width,
                           patch_artist=True,
                           showfliers=True,
                           whis=[5, 95],
                           boxprops=dict(facecolor=COLORS[sampler], alpha=0.7, edgecolor='black', linewidth=_BOX_LINEWIDTH),
                           whiskerprops=dict(color='black', linewidth=_BOX_LINEWIDTH),
                           capprops=dict(color='black', linewidth=_BOX_LINEWIDTH),
                           medianprops=dict(color='black', linewidth=_MEDIAN_LINEWIDTH),
                           flierprops=dict(marker='o', markerfacecolor=COLORS[sampler], markersize=_FLIER_MARKERSIZE,
                                         markeredgecolor='black', markeredgewidth=_FLIER_EDGEWIDTH, alpha=0.5))

    # Set x-axis labels
    x_tick_labels = []
    for label in col_labels:
        if label in ['min', 'median', 'max']:
            x_tick_labels.append(label.upper())
        else:
            # Use pretty label if available
            x_tick_labels.append(PARAM_LABELS.get(label, label))

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_tick_labels, fontsize=_TICK_LABEL_FONTSIZE, rotation=45, ha='right')
    ax.set_ylabel(rf'Jensen-Shannon Divergence [{JSD_UNIT}]', fontsize=_YLABEL_FONTSIZE)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--', which='both')

    # Add legend for samplers
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, fc=COLORS[s], alpha=0.7, edgecolor='black',
                     label=SAMPLER_NAMES[s])
        for s in samplers_with_data
    ]
    # Placed above the axes as a horizontal row rather than inside a corner:
    # this plot's boxes/outliers are dense enough that no interior corner is
    # reliably free of data, especially now that the legend text is properly
    # sized (a small legend could hide in a gap; this one no longer can).
    ax.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 1.0),
              ncol=len(samplers_with_data), fontsize=_LEGEND_FONTSIZE)

    # Add vertical separator between params and summary
    if n_params > 0:
        separator_x = (x_positions[n_params - 1] + x_positions[n_params]) / 2
        ax.axvline(x=separator_x, color='black', linestyle='-', linewidth=_SEPARATOR_LINEWIDTH)

    if n_events is not None:
        ax.text(0.99, 0.99, f"N = {n_events} events",
                transform=ax.transAxes, ha='right', va='top',
                fontsize=_ANNOTATION_FONTSIZE, style='italic', color='gray')

    plt.tight_layout()
    output_file = output_dir / "js_divergence_violins.pdf"
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_file.name}")


def plot_evidence_comparison(sampler_data: dict, bilby_data: SamplerData,
                             common_events: list, output_dir: Path,
                             n_events: int = None,
                             failed_per_sampler: dict = None):
    """Compare log-evidence between jim samplers and Bilby across all events.

    Produces four figures (flowMC excluded — no evidence estimate):
      evidence_residuals_ns.pdf / evidence_scatter_ns.pdf  — NS-AW and NSS
      evidence_residuals_smc.pdf / evidence_scatter_smc.pdf — SMC only

    Violin plots show the pull distribution = (logZ_sampler - logZ_Bilby) / σ_Bilby.
    Scatter plots show per-event pulls (uniform x-spacing, sorted by Bilby log-Z).
    """
    print("\nPlotting evidence comparison...")

    evidence_samplers = {
        s: d for s, d in sampler_data.items()
        if s != 'flowmc' and d is not None and d.log_evidence
    }

    if not evidence_samplers or not bilby_data.log_evidence:
        print("  No evidence data available — skipping plot")
        return

    bilby_ev  = bilby_data.log_evidence
    bilby_err = bilby_data.log_evidence_err

    # Collect all events with Bilby σ > 0 and at least one sampler result
    candidate_events = [
        e for e in bilby_ev
        if bilby_err.get(e, 0.0) > 0
        and any(e in d.log_evidence for d in evidence_samplers.values())
    ]
    if not candidate_events:
        print("  No events with Bilby uncertainty — skipping plot")
        return

    # Sort events by ascending Bilby log-Z for the scatter x-axis
    events_sorted = sorted(candidate_events, key=lambda e: bilby_ev[e])
    event_to_idx  = {e: i for i, e in enumerate(events_sorted)}
    n_ev = len(events_sorted)

    # Build per-sampler pull arrays
    pull_data: dict[str, dict] = {}
    for sampler, data in evidence_samplers.items():
        evs, p_list, pe_list = [], [], []
        for event in events_sorted:
            if event not in data.log_evidence:
                continue
            bv = bilby_ev[event]
            be = bilby_err[event]
            sv = data.log_evidence[event]
            se = data.log_evidence_err.get(event, 0.0)
            evs.append(event)
            p_list.append((sv - bv) / be)
            pe_list.append(se / be)
        if not evs:
            continue
        pull_data[sampler] = {
            'events':    evs,
            'pulls':     np.array(p_list),
            'pull_errs': np.array(pe_list),
        }
        p_arr = pull_data[sampler]['pulls']
        print(f"  {sampler}: {len(evs)} events  "
              f"median pull={np.median(p_arr):.2f}  std={np.std(p_arr):.2f}")

    if not pull_data:
        print("  No pull data — skipping plot")
        return

    y_label = (
        r'$(\ln Z_\mathrm{sampler} - \ln Z_\textsc{dynesty})'
        r'\;/\;\sigma_\textsc{dynesty}$'
    )
    x_label = r'\textsc{dynesty} $\ln Z$ (events sorted low$\to$high)'

    # Split samplers into two groups
    ns_keys  = [s for s in pull_data if 'smc' not in s]
    smc_keys = [s for s in pull_data if 'smc' in s]
    groups   = [('ns', ns_keys), ('smc', smc_keys)]

    rng = np.random.default_rng(0)

    for suffix, sampler_keys in groups:
        if not sampler_keys:
            continue

        # ---------------------------------------------------------------- #
        # Violin                                                            #
        # ---------------------------------------------------------------- #
        positions = np.arange(1, len(sampler_keys) + 1)
        violin_vals = [pull_data[s]['pulls'] for s in sampler_keys]

        fig_v, ax_v = plt.subplots(figsize=(max(5, 2 * len(sampler_keys) + 1), 5))
        parts = ax_v.violinplot(violin_vals, positions=positions,
                                showmedians=True, showextrema=False)
        for body, sampler in zip(parts['bodies'], sampler_keys):
            body.set_facecolor(COLORS[sampler])
            body.set_edgecolor(COLORS[sampler])
            body.set_alpha(0.4)
        parts['cmedians'].set_color('k')
        parts['cmedians'].set_linewidth(1.8)

        ax_v.boxplot(violin_vals, positions=positions, widths=0.12,
                     patch_artist=False, showfliers=False,
                     medianprops=dict(color='k', lw=1.8),
                     whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                     boxprops=dict(lw=0.8))

        for pos, sampler in zip(positions, sampler_keys):
            p = pull_data[sampler]['pulls']
            jitter = rng.uniform(-0.12, 0.12, size=len(p))
            ax_v.scatter(pos + jitter, p, s=8, color=COLORS[sampler],
                         alpha=0.35, linewidths=0, zorder=3)

        ax_v.axhspan(-1, 1, color='grey', alpha=0.12, zorder=0, label=r'$\pm 1\sigma$')
        ax_v.axhspan(-2, 2, color='grey', alpha=0.06, zorder=0, label=r'$\pm 2\sigma$')
        ax_v.axhline(0.0, color='k', lw=1.0, linestyle='--', alpha=0.5)
        ax_v.set_xticks(positions)
        ax_v.set_xticklabels([SAMPLER_NAMES[s] for s in sampler_keys], fontsize=10)
        ax_v.set_ylabel(y_label, fontsize=11)
        ax_v.grid(True, alpha=0.3, linestyle='--', axis='y')
        ax_v.legend(loc='upper right', fontsize=9)
        if n_events is not None:
            ax_v.text(0.99, 0.01, f"N = {n_events} events",
                      transform=ax_v.transAxes, ha='right', va='bottom',
                      fontsize=9, style='italic', color='gray')

        fig_v.tight_layout()
        out_v = output_dir / f"evidence_residuals_{suffix}.pdf"
        fig_v.savefig(out_v, dpi=DPI, bbox_inches='tight')
        plt.close(fig_v)
        print(f"  Saved: {out_v.name}")

        # ---------------------------------------------------------------- #
        # Scatter                                                           #
        # ---------------------------------------------------------------- #
        fig_sc, ax_sc = plt.subplots(figsize=(min(14, max(8, n_ev * 0.08)), 5))
        ax_sc.axhspan(-1, 1, color='grey', alpha=0.12, zorder=0, label=r'$\pm 1\sigma$')
        ax_sc.axhspan(-2, 2, color='grey', alpha=0.06, zorder=0, label=r'$\pm 2\sigma$')
        ax_sc.axhline(0.0, color='k', lw=1.0, linestyle='--', alpha=0.5)

        n_sam   = len(sampler_keys)
        offsets = np.linspace(-0.25, 0.25, n_sam) if n_sam > 1 else [0.0]

        sc_has_failed = False
        for i, sampler in enumerate(sampler_keys):
            d  = pull_data[sampler]
            failed_set = (failed_per_sampler or {}).get(sampler, set())
            pass_xs, pass_p, pass_e = [], [], []
            fail_xs, fail_p, fail_e = [], [], []
            for j, event in enumerate(d['events']):
                x = event_to_idx[event] + offsets[i]
                if event in failed_set:
                    fail_xs.append(x); fail_p.append(d['pulls'][j]); fail_e.append(d['pull_errs'][j])
                else:
                    pass_xs.append(x); pass_p.append(d['pulls'][j]); pass_e.append(d['pull_errs'][j])
            if pass_xs:
                ax_sc.errorbar(pass_xs, pass_p, yerr=pass_e,
                               fmt='o', color=COLORS[sampler], label=SAMPLER_NAMES[sampler],
                               markersize=3, capsize=1.5, linewidth=0.5, elinewidth=0.5,
                               alpha=0.65, zorder=2)
            if fail_xs:
                ax_sc.errorbar(fail_xs, fail_p, yerr=fail_e,
                               fmt='o', color=COLORS[sampler], label=None,
                               markersize=3, capsize=1.5, linewidth=0.5, elinewidth=0.5,
                               alpha=0.65, mec='red', mew=0.8, zorder=2)
                sc_has_failed = True

        n_ticks  = min(8, n_ev)
        tick_idx = np.round(np.linspace(0, n_ev - 1, n_ticks)).astype(int)
        ax_sc.set_xticks(tick_idx)
        ax_sc.set_xticklabels(
            [f"{bilby_ev[events_sorted[i]]:.0f}" for i in tick_idx], fontsize=8,
        )
        ax_sc.set_xlim(-0.5, n_ev - 0.5)
        ax_sc.set_xlabel(x_label, fontsize=11)
        ax_sc.set_ylabel(y_label, fontsize=11)
        ax_sc.grid(True, alpha=0.3, linestyle='--', axis='y')
        if sc_has_failed:
            handles, labels = ax_sc.get_legend_handles_labels()
            handles.append(Line2D([0], [0], marker='', color='w', label=''))
            handles.append(Line2D([0], [0], marker='o', color='w',
                                  markerfacecolor='gray', markersize=6,
                                  markeredgecolor='red', markeredgewidth=0.8,
                                  label=f'max(JSD) > {JSD_FLAGGING_THRESHOLD:.0f} {JSD_UNIT}'))
            ax_sc.legend(handles=handles, loc='best', fontsize=9)
        else:
            ax_sc.legend(loc='best', fontsize=9)
        if n_events is not None:
            ax_sc.text(0.99, 0.99, f"N = {n_events} events",
                       transform=ax_sc.transAxes, ha='right', va='top',
                       fontsize=9, style='italic', color='gray')

        fig_sc.tight_layout()
        out_sc = output_dir / f"evidence_scatter_{suffix}.pdf"
        fig_sc.savefig(out_sc, dpi=DPI, bbox_inches='tight')
        plt.close(fig_sc)
        print(f"  Saved: {out_sc.name}")


def plot_evidence_histograms(sampler_data: dict, bilby_data: SamplerData,
                             common_events: list, output_dir: Path,
                             n_events: int = None,
                             pass_per_sampler: dict = None):
    """Histogram comparison of log-evidence estimates vs Bilby (dynesty).

    For each group (NS and SMC), produces a 3-panel figure:
      Top:    logZ_sampler - logZ_Bilby          (absolute diff in point estimate)
      Middle: (logZ_sampler - logZ_Bilby) / |logZ_Bilby|  (relative diff)
      Bottom: σ_sampler - σ_Bilby               (absolute diff in uncertainty)

    A failed posterior (per that sampler's own JSD pass/fail) has no reason to
    give a trustworthy evidence estimate either, so when pass_per_sampler is
    given, each sampler's histograms are restricted to its own passing events
    -- independently per sampler, not the events common to every sampler.

    Output: evidence_hist_ns.pdf, evidence_hist_smc.pdf
    """
    print("\nPlotting evidence histograms...")

    evidence_samplers = {
        s: d for s, d in sampler_data.items()
        if s != 'flowmc' and d is not None and d.log_evidence
    }

    if not evidence_samplers or not bilby_data.log_evidence:
        print("  No evidence data available — skipping plot")
        return

    bilby_ev  = bilby_data.log_evidence
    bilby_err = bilby_data.log_evidence_err

    ns_keys  = [s for s in evidence_samplers if 'smc' not in s]
    smc_keys = [s for s in evidence_samplers if 'smc'     in s]

    for suffix, sampler_keys in [('ns', ns_keys), ('smc', smc_keys)]:
        if not sampler_keys:
            continue

        # Collect per-sampler arrays
        sampler_vals: dict = {}
        for sampler in sampler_keys:
            d = evidence_samplers[sampler]
            delta_logz    = []
            rel_delta_logz = []
            delta_err     = []

            sampler_events = (
                [e for e in common_events if e in pass_per_sampler[sampler]]
                if (pass_per_sampler and sampler in pass_per_sampler) else common_events
            )
            for event in sampler_events:
                if event not in d.log_evidence or event not in bilby_ev:
                    continue
                bv = bilby_ev[event]
                sv = d.log_evidence[event]
                be = bilby_err.get(event)
                se = d.log_evidence_err.get(event)

                delta_logz.append(sv - bv)
                if abs(bv) > 1e-10:
                    rel_delta_logz.append((sv - bv) / abs(bv))
                if be is not None and se is not None:
                    delta_err.append(se - be)

            if not delta_logz:
                continue

            sampler_vals[sampler] = {
                'delta_logz':     np.array(delta_logz),
                'rel_delta_logz': np.array(rel_delta_logz) if rel_delta_logz else None,
                'delta_err':      np.array(delta_err)      if delta_err      else None,
            }
            print(f"  {sampler}: {len(delta_logz)} events")

        if not sampler_vals:
            continue

        fig, (ax_top, ax_mid, ax_bot) = plt.subplots(3, 1, figsize=(7, 9))

        for sampler, vals in sampler_vals.items():
            color = COLORS[sampler]
            label = SAMPLER_NAMES[sampler]

            def _hist(ax, arr, lbl=None):
                if arr is None or len(arr) == 0:
                    return
                bins = max(5, min(20, len(arr) // 2))
                ax.hist(arr, bins=bins, color=color, alpha=0.4,
                        histtype='stepfilled', edgecolor=color, linewidth=1.2,
                        label=lbl)

            _hist(ax_top, vals['delta_logz'],     label)
            _hist(ax_mid, vals['rel_delta_logz'], label)
            _hist(ax_bot, vals['delta_err'],      label)

        # No explicit fontsize= here: this figure ends up shrunk to roughly a
        # single-column width inside a subfigure (much more than the
        # full-width figures elsewhere in this file), so it relies on the
        # rcParams apply_prd_style() sets (scaled by FIGSIZE_SCALE) rather
        # than a small fixed size that reads as tiny once shrunk that far.
        for ax in (ax_top, ax_mid, ax_bot):
            ax.axvline(0, color='k', lw=1.0, linestyle='--', alpha=0.6)
            ax.set_ylabel('Counts')
            ax.grid(True, alpha=0.3, linestyle='--', axis='x')

        ax_top.set_xlabel(r'$\Delta\ln \mathcal{Z}$')
        ax_mid.set_xlabel(r'$\Delta\ln \mathcal{Z}\;/\;|\ln \mathcal{Z}_\textsc{Bilby}|$')
        ax_bot.set_xlabel(r'$\Delta\sigma[\ln \mathcal{Z}]$')

        ax_top.legend(loc='best')

        if n_events is not None:
            ax_top.text(0.99, 0.99, f"N = {n_events} events",
                        transform=ax_top.transAxes, ha='right', va='top',
                        style='italic', color='gray')

        fig.tight_layout()
        out = output_dir / f"evidence_hist_{suffix}.pdf"
        fig.savefig(out, dpi=DPI, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {out.name}")


def plot_runtime_ratio_histogram(sampler_data: dict, bilby_data: SamplerData,
                                  common_events: list, output_dir: Path,
                                  pass_per_sampler: dict = None,
                                  xlim=None):
    """Histogram of sampler runtime / dynesty runtime per event.

    Shows how much faster (or slower) each sampler is relative to dynesty on a
    per-event basis.  A reference line at x=1 marks equal runtime.

    Output: runtime_ratio_histogram.pdf
    """
    print("\nPlotting runtime ratio vs dynesty histogram...")

    bilby_times = bilby_data.runtime_minutes
    if not bilby_times:
        print("  No Bilby runtime data — skipping")
        return

    fig, ax = plt.subplots(figsize=(8, 4))

    all_vals: list = []
    sampler_vals: dict = {}
    for sampler, data in sampler_data.items():
        if data is None:
            continue

        sampler_events = (
            [e for e in common_events if e in pass_per_sampler[sampler]]
            if (pass_per_sampler and sampler in pass_per_sampler) else common_events
        )

        vals = []
        for event in sampler_events:
            if event not in bilby_times or event not in data.runtime_minutes:
                continue
            if bilby_times[event] <= 0:
                continue
            vals.append(data.runtime_minutes[event] / bilby_times[event])

        if not vals:
            print(f"  Warning: No valid data points for {sampler}")
            continue

        sampler_vals[sampler] = np.array(vals)
        all_vals.extend(vals)
        print(f"  {sampler}: {len(vals)} events")

    if not all_vals:
        print("  No data — skipping")
        plt.close(fig)
        return

    lo, hi = xlim if xlim is not None else (min(all_vals), max(all_vals))
    edges = np.logspace(np.log10(lo), np.log10(hi), 25)

    for sampler in sampler_data:
        if sampler not in sampler_vals:
            continue
        vals = sampler_vals[sampler]
        ax.hist(vals, bins=edges, color=COLORS[sampler], alpha=0.4,
                histtype='stepfilled', edgecolor=COLORS[sampler], linewidth=1.2,
                label=SAMPLER_NAMES[sampler])

    ax.axvline(1, color='k', lw=1.0, linestyle='--', alpha=0.6, label='Equal runtime')
    ax.set_xscale('log')
    if xlim is not None:
        ax.set_xlim(xlim)
    ax.set_xlabel(r'Sampler Runtime / \textsc{dynesty} Runtime', fontsize=12)
    ax.set_ylabel('Counts', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--', axis='x')
    ax.legend(loc='best', fontsize=9)

    fig.tight_layout()
    out = output_dir / "runtime_ratio_histogram.pdf"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out.name}")


def plot_parallelisation_speedup(sampler_data: dict, bilby_data: SamplerData,
                                 common_events: list, output_dir: Path,
                                 pass_per_sampler: Optional[dict] = None,
                                 xlim=None):
    """Histogram of GPU per-evaluation cost relative to a single CPU evaluation.

    Per event: M = T_GPU / N_jim / τ_CPU, where T_GPU is the sampler runtime,
    N_jim the likelihood-eval count, and τ_CPU is bilby's single-CPU likelihood-
    eval time (from the analysis .err log). T/N is the effective wall-time per
    evaluation; dividing by τ_CPU removes the per-eval cost (effect 1) and the
    eval count (effect 2). M < 1 means each evaluation is effectively cheaper than
    one serial CPU eval — i.e. the algorithm parallelised (effect 3); M ≈ 1/P.

    τ_CPU is a single-core, batch-1 cost, so strictly M = (τ_GPU,single/τ_CPU)/P.
    Because a single *unbatched* evaluation is not meaningfully faster on a GPU
    than a CPU (GPUs only win when batched), τ_GPU,single ≈ τ_CPU and M ≈ 1/P,
    the inverse effective parallelisation. Treat it as an estimate.

    Output: parallelisation_speedup.pdf
    """
    print("\nPlotting per-evaluation GPU cost relative to CPU (T/N/τ)...")

    tau = bilby_data.single_eval_time
    if not tau:
        print("  No bilby single-eval τ available — skipping plot")
        return

    fig, ax = plt.subplots(figsize=(10, 4))

    sampler_vals: dict = {}
    all_vals: list = []
    for sampler, data in sampler_data.items():
        if data is None:
            continue

        sampler_events = (
            [e for e in common_events if e in pass_per_sampler[sampler]]
            if (pass_per_sampler and sampler in pass_per_sampler) else common_events
        )

        vals = []
        for event in sampler_events:
            if event not in data.runtime_minutes or event not in data.n_likelihood_evals:
                continue
            if event not in tau:
                continue
            n_evals = data.n_likelihood_evals[event]
            t_sec = data.runtime_minutes[event] * 60.0
            if t_sec <= 0 or n_evals <= 0 or tau[event] <= 0:
                continue
            m = t_sec / n_evals / tau[event]
            if m > 0:
                vals.append(m)

        if not vals:
            print(f"  Warning: No valid data points for {sampler}")
            continue

        sampler_vals[sampler] = np.array(vals)
        all_vals.extend(vals)
        print(f"  {sampler}: {len(vals)} events")

    if not all_vals:
        print("  No data — skipping plot")
        plt.close(fig)
        return

    # Shared (lo, hi) across waveforms when provided, so bins and x-range match
    lo, hi = xlim if xlim is not None else (min(all_vals), max(all_vals))
    edges = np.logspace(np.log10(lo), np.log10(hi), 25)
    for sampler in sampler_data:  # sampler order for a stable legend
        if sampler not in sampler_vals:
            continue
        vals = sampler_vals[sampler]
        ax.hist(vals, bins=edges, color=COLORS[sampler], alpha=0.4,
                histtype='stepfilled', edgecolor=COLORS[sampler], linewidth=1.2,
                label=SAMPLER_NAMES[sampler])

    ax.set_xscale('log')
    if xlim is not None:
        ax.set_xlim(xlim)
    ax.set_xlabel('Total Runtime / Number of Likelihood Evaluations / CPU Single Likelihood Evaluation Time',
                  fontsize=12)
    ax.set_ylabel('Counts', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--', axis='x')
    ax.legend(loc='best', fontsize=9)

    fig.tight_layout()
    out = output_dir / "parallelisation_speedup.pdf"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out.name}")


# =============================================================================
# Main function
# =============================================================================

def prepare_waveform(waveform: str, base_dir: Path, excluded_events: set) -> Optional[dict]:
    """Load and prepare all data for one waveform.

    Returns a dict with everything the plotting pass needs, or None if no
    common events are available. n_detectors are filled from Bilby here so the
    extents computed afterwards match what the plots will actually draw.
    """
    print(f"\n{'#' * 60}")
    print(f"Loading waveform: {waveform}")
    print(f"{'#' * 60}")

    # Output base directory (plots go into all/ and pass/ subdirs)
    summary_dir = "summary" if not excluded_events else f"summary_excl{len(excluded_events)}"
    output_dir = base_dir / "plots" / waveform / summary_dir
    output_dir.mkdir(parents=True, exist_ok=True)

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
            print(f"    No data found")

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

    # Common pass events — intersection of all samplers' pass sets (for comparative plots)
    common_pass_events = get_pass_events(sampler_data, common_events)
    flagged_events = sorted(set(common_events) - set(common_pass_events))
    print(f"Common pass events (all samplers passed): {len(common_pass_events)}/{len(common_events)}")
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
        sampler: set(common_events) - evs
        for sampler, evs in pass_per_sampler.items()
    }

    return {
        'waveform': waveform,
        'output_dir': output_dir,
        'sampler_data': sampler_data,
        'bilby_data': bilby_data,
        'common_events': common_events,
        'common_pass_events': common_pass_events,
        'pass_per_sampler': pass_per_sampler,
        'failed_per_sampler': failed_per_sampler,
    }


def generate_waveform_plots(prep: dict, ratio_limits: dict, speedup_xlim=None):
    """Generate all summary plots for one prepared waveform.

    ratio_limits = {'xlim': ..., 'ylim': ...} and speedup_xlim = (lo, hi) are
    shared across waveforms and applied only to the time-ratio vs likelihood-ratio
    plot and the parallelisation-speedup histogram respectively, so those figures
    can be compared side by side. All other plots keep their own per-waveform
    autoscaling.
    """
    waveform = prep['waveform']
    output_dir = prep['output_dir']
    sampler_data = prep['sampler_data']
    bilby_data = prep['bilby_data']
    common_events = prep['common_events']
    common_pass_events = prep['common_pass_events']
    pass_per_sampler = prep['pass_per_sampler']
    failed_per_sampler = prep['failed_per_sampler']

    print(f"\n{'#' * 60}")
    print(f"Plotting waveform: {waveform} -> {output_dir}")
    print(f"{'#' * 60}")

    # Generate plots for both subsets
    for subset_name in ["all", "pass"]:
        subset_dir = output_dir / subset_name
        subset_dir.mkdir(parents=True, exist_ok=True)

        is_pass = subset_name == "pass"
        # Per-sampler independent plots
        pps = pass_per_sampler if is_pass else None      # filter in pass/, None in all/
        fps = failed_per_sampler if not is_pass else None  # mark failures in all/, None in pass/
        # Cross-sampler comparative plots
        cross_events = common_pass_events if is_pass else common_events
        n_ev_comparative = len(cross_events) if is_pass else None

        print(f"\n{'=' * 50}")
        print(f"Generating '{subset_name}' plots -> {subset_dir}")
        if is_pass:
            print(f"  Independent plots: per-sampler pass filtering")
            print(f"  Comparative plots: {len(cross_events)} common-pass events")
        else:
            print(f"  All plots: {len(common_events)} events (failed events marked with red edge)")
        print("-" * 50)

        # Independent per-sampler scatter plots (per-waveform autoscaling, except
        # the dynesty-normalised ratio plot which uses shared limits)
        plot_runtime_ratio_histogram(sampler_data, bilby_data, common_events, subset_dir,
                                     pass_per_sampler=pps,
                                     xlim=ratio_limits['ylim'])
        plot_time_vs_snr(sampler_data, bilby_data, common_events, subset_dir,
                         pass_per_sampler=pps, failed_per_sampler=fps)
        plot_time_vs_bilby_time(sampler_data, bilby_data, common_events, subset_dir,
                                pass_per_sampler=pps, failed_per_sampler=fps)
        plot_time_vs_likelihood_evals(sampler_data, bilby_data, common_events, subset_dir,
                                      pass_per_sampler=pps, failed_per_sampler=fps)
        plot_parallelisation_speedup(sampler_data, bilby_data, common_events, subset_dir,
                                     pass_per_sampler=pps, xlim=speedup_xlim)
        plot_time_ratio_vs_likelihood_ratio(sampler_data, bilby_data, common_events, subset_dir,
                                            pass_per_sampler=pps, failed_per_sampler=fps,
                                            xlim=ratio_limits['xlim'], ylim=ratio_limits['ylim'])
        plot_time_per_ess_vs_likelihood_per_ess(sampler_data, bilby_data, common_events, subset_dir,
                                                pass_per_sampler=pps, failed_per_sampler=fps)
        plot_ess_vs_time(sampler_data, bilby_data, common_events, subset_dir,
                         pass_per_sampler=pps, failed_per_sampler=fps)
        plot_ess_vs_likelihood_evals(sampler_data, bilby_data, common_events, subset_dir,
                                     pass_per_sampler=pps, failed_per_sampler=fps)

        # Cross-sampler comparative plots (common pass events in pass/, N annotation)
        plot_js_divergence_violins(sampler_data, bilby_data, cross_events, subset_dir,
                                   n_events=n_ev_comparative)
        plot_evidence_comparison(sampler_data, bilby_data, cross_events, subset_dir,
                                 n_events=n_ev_comparative,
                                 failed_per_sampler=fps)
        # A failed posterior gives no reason to trust that event's evidence
        # estimate either, so this always filters per sampler to its own
        # passing events, regardless of the all/ vs pass/ subset loop above.
        plot_evidence_histograms(sampler_data, bilby_data, cross_events, subset_dir,
                                 n_events=n_ev_comparative,
                                 pass_per_sampler=pass_per_sampler)

        print("-" * 50)
        print(f"  All '{subset_name}' plots saved to: {subset_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate summary comparison plots for different samplers.")
    parser.add_argument(
        "-e", "--exclude", nargs="+", metavar="EVENT", default=[],
        help="Event names to exclude from all summary plots (e.g. --exclude GW150914 GW151012)"
    )
    parser.add_argument(
        "-w", "--waveforms", nargs="+", metavar="WAVEFORM", default=WAVEFORMS,
        help=f"Waveform directories to process (default: {' '.join(WAVEFORMS)})"
    )
    args = parser.parse_args()
    excluded_events = set(args.exclude)
    waveforms = args.waveforms

    base_dir = Path(BASE_DIR)

    print(f"Generating summary plots for: {', '.join(waveforms)}")
    print(f"Base directory: {base_dir}")
    if excluded_events:
        print(f"Excluding events: {sorted(excluded_events)}")

    # Pass 1: load every waveform.
    preps = []
    for waveform in waveforms:
        prep = prepare_waveform(waveform, base_dir, excluded_events)
        if prep is not None:
            preps.append(prep)

    if not preps:
        print("\nNo waveforms with usable data. Exiting.")
        return

    # Shared limits for the dynesty-normalised time-ratio vs likelihood-ratio
    # plot, computed across all waveforms so those figures can be compared
    # side by side. All other plots keep per-waveform autoscaling.
    ratio_limits = compute_ratio_axis_limits(preps)
    speedup_xlim = compute_speedup_axis_limits(preps)
    print(f"\n{'=' * 60}")
    print("Shared axis limits for time_ratio_vs_likelihood_ratio across waveforms:")
    print(f"  xlim={ratio_limits['xlim']}, ylim={ratio_limits['ylim']}")
    print("Shared x-axis limit for parallelisation_speedup across waveforms:")
    print(f"  xlim={speedup_xlim}")

    # Pass 2: generate plots for each waveform.
    for prep in preps:
        generate_waveform_plots(prep, ratio_limits, speedup_xlim)

    print(f"\nDone. Processed {len(preps)} waveform(s): "
          f"{', '.join(p['waveform'] for p in preps)}")


if __name__ == "__main__":
    main()
