#!/usr/bin/env python3
"""Plot the catalogue marginal-JSD distributions against the closest reference run."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from scripts.shared.kde import JSD_UNIT
from scripts.shared.paths import BASE_DIR
from scripts.shared.plot_style import (
    COLORS,
    DPI,
    FIGSIZE_SCALE,
    PARAM_LABELS,
    SAMPLER_NAMES,
    apply_prd_style,
)
from scripts.shared.settings import SEED_PAIR_JSD_FILE
from scripts.shared.validation import validation_floor

apply_prd_style()

# The criterion varies by waveform; this label applies to every marked event.
_OUTSIDE_CRITERION_LABEL = "Outside validation criterion"


def plot_js_divergence_violins(
    sampler_data,
    bilby_data,
    common_events,
    output_dir,
    n_events=None,
    floor=None,
):
    """Plot JS divergence distributions with violin plots, with the floor X as a dashed line."""
    print("\nPlotting JS divergence violin plots...")

    # Combine all sampler data (exclude bilby since it's the reference)
    all_data = sampler_data

    # Collect all JS divergences per parameter per sampler Structure: {param: {sampler: [list of
    # js values]}}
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

    # Order parameters as in PARAM_LABELS dict Get params that are in both param_js_data and
    # PARAM_LABELS, in PARAM_LABELS order
    all_params = [p for p in PARAM_LABELS.keys() if p in param_js_data]
    # Add any remaining params not in PARAM_LABELS (shouldn't happen but be safe)
    all_params += sorted([p for p in param_js_data.keys() if p not in all_params])
    n_params = len(all_params)

    # Calculate summary statistics (min, median, max) across parameters for each event
    summary_data = {"min": {}, "median": {}, "max": {}}

    for sampler, data in all_data.items():
        if not data:
            continue

        summary_data["min"][sampler] = []
        summary_data["median"][sampler] = []
        summary_data["max"][sampler] = []

        for event in common_events:
            if event not in data.js_divergences:
                continue

            js_values = list(data.js_divergences[event].values())
            if js_values:
                summary_data["min"][sampler].append(np.min(js_values))
                summary_data["median"][sampler].append(np.median(js_values))
                summary_data["max"][sampler].append(np.max(js_values))

    # Total columns: individual params + 3 summary columns
    col_labels = all_params + ["min", "median", "max"]
    n_cols = len(col_labels)

    # Get samplers that have data, in the same order used everywhere else in the paper (Table 1,
    # the Samplers section, plot_wall_time.py's ROW_ORDER): NS AW, NSS, flowMC, SMC.
    SAMPLER_ORDER = ("blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")
    samplers_with_data = [s for s in SAMPLER_ORDER if all_data.get(s)]
    n_samplers = len(samplers_with_data)

    # This is a figure* (full double-column-width) plot, included at width=0.95\textwidth in the
    # paper -- unlike the paper's single-column figures, which are drawn at COLUMN_WIDTH_IN *
    # FIGSIZE_SCALE and included at width=\linewidth.
    _TICK_LABEL_FONTSIZE = 9 * FIGSIZE_SCALE
    _YLABEL_FONTSIZE = 10 * FIGSIZE_SCALE
    _LEGEND_FONTSIZE = 9 * FIGSIZE_SCALE
    _ANNOTATION_FONTSIZE = 7 * FIGSIZE_SCALE
    _BOX_LINEWIDTH = 0.8
    _MEDIAN_LINEWIDTH = 1.5
    _FLIER_MARKERSIZE = 3
    _FLIER_EDGEWIDTH = 0.5
    _SEPARATOR_LINEWIDTH = 1.0
    _FLOOR_LINEWIDTH = 1.2

    # Create figure (flipped dimensions for horizontal layout)
    fig, ax = plt.subplots(figsize=(max(12, n_cols * 0.8), 8))
    ax.set_axisbelow(True)
    if floor is not None:
        ax.axhline(floor, color="0.35", linestyle="--", linewidth=_FLOOR_LINEWIDTH, zorder=1)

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
        if col_label in ["min", "median", "max"]:
            data_source = summary_data[col_label]
        else:
            data_source = param_js_data[col_label]

        for j, sampler in enumerate(samplers_with_data):
            if sampler not in data_source or not data_source[sampler]:
                continue

            # X offset for this sampler
            x_offset = (j - (n_samplers - 1) / 2) * box_spacing

            # Create box plot.
            ax.boxplot(
                [data_source[sampler]],
                positions=[x_pos + x_offset],
                widths=box_width,
                patch_artist=True,
                showfliers=True,
                whis=[5, 95],
                boxprops=dict(
                    facecolor=COLORS[sampler],
                    alpha=0.7,
                    edgecolor="black",
                    linewidth=_BOX_LINEWIDTH,
                ),
                whiskerprops=dict(color="black", linewidth=_BOX_LINEWIDTH),
                capprops=dict(color="black", linewidth=_BOX_LINEWIDTH),
                medianprops=dict(color="black", linewidth=_MEDIAN_LINEWIDTH),
                flierprops=dict(
                    marker="o",
                    markerfacecolor=COLORS[sampler],
                    markersize=_FLIER_MARKERSIZE,
                    markeredgecolor="black",
                    markeredgewidth=_FLIER_EDGEWIDTH,
                    alpha=0.5,
                ),
            )

    # Set x-axis labels
    x_tick_labels = []
    for label in col_labels:
        if label in ["min", "median", "max"]:
            x_tick_labels.append(label.upper())
        else:
            # Use pretty label if available
            x_tick_labels.append(PARAM_LABELS.get(label, label))

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_tick_labels, fontsize=_TICK_LABEL_FONTSIZE, rotation=45, ha="right")
    ax.set_ylabel(rf"Jensen-Shannon Divergence [{JSD_UNIT}]", fontsize=_YLABEL_FONTSIZE)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, axis="y", linestyle="--", which="both")

    # Add legend for samplers
    legend_elements = [
        plt.Rectangle(
            (0, 0), 1, 1, fc=COLORS[s], alpha=0.7, edgecolor="black", label=SAMPLER_NAMES[s]
        )
        for s in samplers_with_data
    ]
    if floor is not None:
        legend_elements.append(
            Line2D(
                [],
                [],
                color="0.35",
                linestyle="--",
                linewidth=_FLOOR_LINEWIDTH,
                label=r"$D_{\mathrm{floor}}$",
            )
        )
    # Placed above the axes as a horizontal row rather than inside a corner:
    ax.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(legend_elements),
        fontsize=_LEGEND_FONTSIZE,
    )

    # Add vertical separator between params and summary
    if n_params > 0:
        separator_x = (x_positions[n_params - 1] + x_positions[n_params]) / 2
        ax.axvline(x=separator_x, color="black", linestyle="-", linewidth=_SEPARATOR_LINEWIDTH)

    if n_events is not None:
        ax.text(
            0.99,
            0.99,
            f"N = {n_events} events",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=_ANNOTATION_FONTSIZE,
            style="italic",
            color="gray",
        )

    plt.tight_layout()
    output_file = output_dir / "js-divergence-violins-xphm-all.pdf"
    plt.savefig(output_file, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_file.name}")


def main():
    from scripts.shared.figure_data import prepare_waveform
    from scripts.shared.paths import PAPER_PLOTS_DIR

    parser = argparse.ArgumentParser(description="Plot posterior agreement for the catalogue.")
    parser.add_argument("--plots-dir", type=Path, default=PAPER_PLOTS_DIR)
    args = parser.parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    prep = prepare_waveform("IMRPhenomXPHM", BASE_DIR, set())
    if prep is None:
        raise RuntimeError("No common events for the paper figure")
    plot_js_divergence_violins(
        prep["sampler_data"],
        prep["bilby_data"],
        prep["common_events"],
        args.plots_dir,
        # The floor at the default sample size; the matched-size floors differ by < 1 mbit.
        floor=validation_floor(pd.read_csv(SEED_PAIR_JSD_FILE)),
    )


if __name__ == "__main__":
    main()
