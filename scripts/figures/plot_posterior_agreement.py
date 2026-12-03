"""Plot the catalogue marginal-JSD distributions against the closest reference run."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from scripts.shared.kde import JSD_MAX, JSD_UNIT
from scripts.shared.paths import BASE_DIR
from scripts.shared.plot_style import (
    COLORS,
    DPI,
    FIGSIZE_SCALE,
    PARAM_LABELS,
    SAMPLER_NAMES,
    TEXT_WIDTH_PT,
    apply_prd_style,
    fit_to_page,
    page_size,
)
from scripts.shared.settings import SEED_PAIR_JSD_FILE
from scripts.shared.validation import validation_floor

apply_prd_style()


def plot_jsd_boxes(
    sampler_data,
    bilby_data,
    common_events,
    output_dir,
    n_events=None,
    floor=None,
):
    """Plot JSD distributions as box plots, with the floor as a dashed line."""
    print("\nPlotting JSD box plots...")

    # All sampler data; Bilby is the reference
    all_data = sampler_data

    # {param: {sampler: [JS divergences]}}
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

    # Parameters in PARAM_LABELS order
    all_params = [p for p in PARAM_LABELS.keys() if p in param_js_data]
    # Then any parameters without a label
    all_params += sorted([p for p in param_js_data.keys() if p not in all_params])
    n_params = len(all_params)

    # Per event: min, median and max over parameters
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

    # Samplers in paper order
    SAMPLER_ORDER = ("blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")
    samplers_with_data = [s for s in SAMPLER_ORDER if all_data.get(s)]
    n_samplers = len(samplers_with_data)

    _ANNOTATION_FONTSIZE = 9 * FIGSIZE_SCALE
    _THIN_LINEWIDTH = 1.1
    _MEDIAN_LINEWIDTH = 1.5
    # Outlier points 1 mm across in print
    _FLIER_MARKERSIZE = 5.9
    _SEPARATOR_LINEWIDTH = 1.1
    _FLOOR_LINEWIDTH = 1.2
    _AXIS_BOTTOM = 0.02

    # Full text width; printed height in TeX points
    fig, ax = plt.subplots(figsize=page_size(TEXT_WIDTH_PT, 263))
    ax.set_axisbelow(True)
    if floor is not None:
        # Under the boxes and outliers, so it shows through them faintly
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

            # Create box plot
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
                    linewidth=_THIN_LINEWIDTH,
                ),
                whiskerprops=dict(color="black", linewidth=_THIN_LINEWIDTH),
                capprops=dict(color="black", linewidth=_THIN_LINEWIDTH),
                medianprops=dict(color="black", linewidth=_MEDIAN_LINEWIDTH),
                flierprops=dict(
                    marker="o",
                    markerfacecolor=COLORS[sampler],
                    markersize=_FLIER_MARKERSIZE,
                    markeredgewidth=0,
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
    ax.set_xticklabels(x_tick_labels, rotation=45, ha="right")
    ax.set_ylabel(f"Jensen--Shannon divergence ({JSD_UNIT})")
    ax.set_yscale("log")
    # The JSD is at most 1 bit; the lower limit leaves room under the whiskers for the legend
    ax.set_ylim(_AXIS_BOTTOM, JSD_MAX)
    ax.grid(True, axis="y", which="both", linewidth=_THIN_LINEWIDTH)
    ax.tick_params(axis="y", which="minor", width=_THIN_LINEWIDTH)

    # Add legend for samplers
    legend_elements = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            fc=COLORS[s],
            alpha=0.7,
            edgecolor="black",
            linewidth=_THIN_LINEWIDTH,
            label=SAMPLER_NAMES[s],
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
    # Add vertical separator between params and summary
    legend_centre = 0.5
    if n_params > 0:
        separator_x = (x_positions[n_params - 1] + x_positions[n_params]) / 2
        left, right = ax.get_xlim()
        legend_centre = (separator_x - left) / (right - left) / 2
        ax.axvline(x=separator_x, color="black", linestyle="-", linewidth=_SEPARATOR_LINEWIDTH)

    # Legend in one row along the bottom, centred under the parameter columns to clear the separator
    ax.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(legend_centre, 0),
        ncol=len(legend_elements),
    )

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

    fit_to_page(fig)
    output_file = output_dir / "jsd-boxes-xphm-all.pdf"
    fig.savefig(output_file, dpi=DPI)
    plt.close()
    print(f"  Saved: {output_file.name}")


def main():
    from scripts.shared.figure_data import prepare_waveform
    from scripts.shared.paths import PAPER_PLOTS_DIR

    parser = argparse.ArgumentParser(description="Plot posterior agreement for the catalogue.")
    parser.add_argument("--plots-dir", type=Path, default=PAPER_PLOTS_DIR)
    args = parser.parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    prep = prepare_waveform("IMRPhenomXPHM", BASE_DIR)
    if prep is None:
        raise RuntimeError("No common events for the paper figure")
    plot_jsd_boxes(
        prep["sampler_data"],
        prep["bilby_data"],
        prep["common_events"],
        args.plots_dir,
        floor=validation_floor(pd.read_csv(SEED_PAIR_JSD_FILE)),
    )


if __name__ == "__main__":
    main()
