#!/usr/bin/env python3
"""
Compare sampler configurations: median runtime vs median max JSD per run.

Each batch_ run is reduced to a single point (median max JSD, median runtime)
with IQR error bars. The Pareto frontier (runs not dominated in both metrics)
is highlighted, making it easy to pick the best accuracy/speed configuration.

Two PDFs are produced:
  config_comparison_all.pdf    — each run aggregated over all its own events
  config_comparison_common.pdf — each run aggregated over events common to all runs

Usage:
    python plot_diagnostics.py [--waveform WAVEFORM] [--sampler SAMPLER]

Output: plots/{waveform}/{sampler}/summary/config_comparison_{all,common}.pdf
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from seaborn import color_palette

from kde_utils import JSD_UNIT

# =============================================================================
# Configuration
# =============================================================================

WAVEFORM = "IMRPhenomXPHM"
SAMPLER = "blackjax-smc"
BASE_DIR = Path.home() / "projects/jim-catalogue"

DPI = 150

# =============================================================================
# Helpers
# =============================================================================


def discover_batch_runs(waveform: str, base_dir: Path) -> list:
    """Return sorted list of (sampler, run_id) for all batch_ runs."""
    outdir = base_dir / "outdir" / waveform
    if not outdir.exists():
        return []

    runs = []
    for sampler_dir in sorted(outdir.iterdir()):
        if not sampler_dir.is_dir() or sampler_dir.name in ("bilby", "slurm_logs"):
            continue
        for run_dir in sorted(sampler_dir.iterdir()):
            if run_dir.is_dir() and run_dir.name.startswith("batch_"):
                runs.append((sampler_dir.name, run_dir.name))
    return runs


def load_run_data(sampler: str, run_id: str, waveform: str, base_dir: Path) -> dict:
    """Load per-event runtime and JSD statistics for one run.

    Returns:
        {event: {'runtime_minutes': float,
                 'jsd_median': float, 'jsd_min': float, 'jsd_max': float}}
        Only events with both runtime and JSD data are included.
    """
    run_data: dict = {}

    # Runtime from metadata.json
    run_dir = base_dir / "outdir" / waveform / sampler / run_id
    if run_dir.exists():
        for event_dir in run_dir.iterdir():
            if not event_dir.is_dir() or event_dir.name == "slurm_logs":
                continue
            meta_file = event_dir / "metadata.json"
            if not meta_file.exists():
                continue
            with open(meta_file) as f:
                meta = json.load(f)
            if "sampling_time_minutes" in meta:
                run_data.setdefault(event_dir.name, {})["runtime_minutes"] = meta["sampling_time_minutes"]

    # JSD from js_divergences.csv (median / min / max ACROSS PARAMETERS for
    # one event -- not to be confused with each parameter cell's own value,
    # which is itself already a median across kde_utils.jsd_1d's 10 repeats
    # for that one parameter. Two different, unrelated aggregations that
    # happen to share the word "median".)
    js_file = base_dir / "plots" / waveform / sampler / run_id / "js_divergences.csv"
    if js_file.exists():
        js_df = pd.read_csv(js_file)
        # Parameter columns only -- skip the companion _jsd_upper/_jsd_lower/
        # _n_eff columns written alongside each parameter (see plot_jim.py's
        # CSV writer), which are not themselves parameters.
        param_cols = [
            c for c in js_df.columns
            if c not in ("event", "flagged")
            and not c.endswith(("_jsd_upper", "_jsd_lower", "_n_eff"))
        ]
        for _, row in js_df.iterrows():
            event = row["event"]
            values = [row[p] for p in param_cols if pd.notna(row[p])]
            if not values:
                continue
            run_data.setdefault(event, {}).update(
                {
                    "jsd_median": float(np.median(values)),
                    "jsd_min": float(np.min(values)),
                    "jsd_max": float(np.max(values)),
                }
            )

    # Keep only events with both pieces of data
    return {
        e: v
        for e, v in run_data.items()
        if "runtime_minutes" in v and "jsd_median" in v
    }


def build_colors(run_keys: list) -> dict:
    """Assign a distinct color to each (sampler, run_id) key."""
    palette = color_palette("tab20", n_colors=max(len(run_keys), 1))
    return {k: palette[i] for i, k in enumerate(run_keys)}


def plot_config_comparison(
    runs_data: dict,
    events: list,
    output_file: Path,
    colors: dict,
    title_suffix: str = "",
):
    """One aggregated point per run: median runtime vs median max JSD.

    IQR (Q25–Q75) shown as error bars. Pareto-optimal runs are connected
    by a dashed frontier line. Each point is annotated with its run_id
    (batch_ prefix stripped).
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    event_set = set(events)
    agg_points = []  # (x_med, y_med, run_key) — used for Pareto

    for run_key, event_data in runs_data.items():
        jsd_vals, time_vals = [], []

        for event in event_set:
            d = event_data.get(event)
            if d is None:
                continue
            jsd_vals.append(d["jsd_max"])
            time_vals.append(d["runtime_minutes"])

        if not jsd_vals:
            continue

        x_med = float(np.median(jsd_vals))
        y_med = float(np.median(time_vals))
        x_q25, x_q75 = np.percentile(jsd_vals, [25, 75])
        y_q25, y_q75 = np.percentile(time_vals, [25, 75])

        ax.errorbar(
            x_med, y_med,
            xerr=[[x_med - x_q25], [x_q75 - x_med]],
            yerr=[[y_med - y_q25], [y_q75 - y_med]],
            fmt="o",
            color=colors[run_key],
            markersize=9,
            capsize=4,
            capthick=1.2,
            elinewidth=1.2,
            linewidth=0,
            zorder=3,
        )

        short_label = run_key[1].removeprefix("batch_")
        ax.annotate(
            short_label,
            (x_med, y_med),
            textcoords="offset points",
            xytext=(7, 4),
            fontsize=8,
            color=colors[run_key],
            zorder=4,
        )

        agg_points.append((x_med, y_med, run_key))
        print(
            f"    {short_label}: {len(jsd_vals)} events, "
            f"median JSD={x_med:.2f} {JSD_UNIT}, median runtime={y_med:.1f} min"
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"Median max JSD across parameters [{JSD_UNIT}]  [IQR error bars]", fontsize=11)
    ax.set_ylabel("Median sampling time (minutes)  [IQR error bars]", fontsize=11)
    if title_suffix:
        ax.set_title(title_suffix, fontsize=11)
    ax.grid(True, alpha=0.3, which="both", linestyle="--")

    legend_elements = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=colors[k], markersize=8,
               label=k[1].removeprefix("batch_"), markeredgewidth=0)
        for _, _, k in agg_points
    ]
    ax.legend(handles=legend_elements, loc="best", fontsize=8)

    plt.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_file}")


# =============================================================================
# Main
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Plot sampling time vs JSD for batch_ runs."
    )
    parser.add_argument(
        "-w", "--waveform", default=WAVEFORM, help="Waveform directory name"
    )
    parser.add_argument(
        "-s", "--sampler", default=SAMPLER,
        help="Sampler to include (default: blackjax-smc). Pass 'all' to include every sampler."
    )
    args = parser.parse_args()

    base_dir = Path(BASE_DIR)
    waveform = args.waveform
    sampler_filter = None if args.sampler == "all" else args.sampler

    print(f"Waveform : {waveform}")
    print(f"Sampler  : {args.sampler}")
    print(f"Base dir : {base_dir}")

    batch_runs = discover_batch_runs(waveform, base_dir)
    if sampler_filter is not None:
        batch_runs = [(s, r) for s, r in batch_runs if s == sampler_filter]
    if not batch_runs:
        print("No batch_ runs found. Exiting.")
        return

    print(f"\nFound {len(batch_runs)} batch_ run(s):")
    for sampler, run_id in batch_runs:
        print(f"  {sampler} / {run_id}")

    print("\nLoading data...")
    runs_data = {}
    for sampler, run_id in batch_runs:
        key = (sampler, run_id)
        runs_data[key] = load_run_data(sampler, run_id, waveform, base_dir)
        print(f"  {sampler}/{run_id}: {len(runs_data[key])} events with complete data")

    # Drop runs that have no usable data
    runs_data = {k: v for k, v in runs_data.items() if v}
    if not runs_data:
        print("No usable data. Exiting.")
        return

    run_keys = list(runs_data.keys())
    colors = build_colors(run_keys)

    all_events = sorted({e for v in runs_data.values() for e in v})
    common_events = sorted(
        set.intersection(*[set(v.keys()) for v in runs_data.values()])
    )

    print(f"\nAll events  (union)       : {len(all_events)}")
    print(f"Common events (intersection): {len(common_events)}")

    output_dir = base_dir / "plots" / waveform / args.sampler / "summary"

    print("\nGenerating plots...")
    print("-" * 50)

    print("\n[1/2] Config comparison — all events (each run uses its own events)")
    plot_config_comparison(
        runs_data,
        all_events,
        output_dir / "config_comparison_all.pdf",
        colors,
        title_suffix=f"All available events per run  ({args.sampler})",
    )

    print("\n[2/2] Config comparison — common events only (fair comparison)")
    if common_events:
        plot_config_comparison(
            runs_data,
            common_events,
            output_dir / "config_comparison_common.pdf",
            colors,
            title_suffix=f"Events common to all runs (N={len(common_events)})  ({args.sampler})",
        )
    else:
        print("  No events common to all runs — skipping.")

    print("-" * 50)
    print(f"\nDone. Output: {output_dir}")


if __name__ == "__main__":
    main()
