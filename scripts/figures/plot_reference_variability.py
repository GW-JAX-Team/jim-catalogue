"""Plot the variability between reference runs and the calibration of the validation floor."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter
from seaborn import color_palette

from scripts.shared.kde import JSD_MAX, JSD_UNIT
from scripts.shared.paths import PAPER_PLOTS_DIR
from scripts.shared.plot_style import (
    COLORS,
    COLUMN_WIDTH_PT,
    DPI,
    FIGSIZE_SCALE,
    PARAM_LABELS,
    apply_prd_style,
    fit_to_page,
    page_size,
)
from scripts.shared.settings import (
    JSD_FLOOR_MAX_FALSE_REJECTIONS,
    SEED_PAIR_JSD_FILE,
    SEED_PAIR_JSD_FILES,
)
from scripts.shared.validation import (
    expected_false_rejections,
    floor_for_sample_size,
    held_out_required_floors,
    validation_floor,
)

# Fixed threshold of published sampler comparisons (Williams et al. 2025), in mbits.
FIXED_THRESHOLD = 2.0
# Lower limit of the per-parameter panel, leaving room under the whiskers for the legend row
PARAM_PANEL_BOTTOM = 0.02

LINE_COLOR = "0.35"
LINEWIDTH = 0.5 * FIGSIZE_SCALE
THRESHOLD_LINEWIDTH = 0.8 * FIGSIZE_SCALE

# Floors scanned for the calibration curves, in mbits
FLOOR_GRID = np.geomspace(5.0, 1000.0, 600)
# Expected false rejections shown (inverted axis)
REJECTION_RANGE = (3.0, 0.2)
# A palette colour not used by any other paper figure
MARKER_COLOR = color_palette("colorblind")[5]


def plot_reference_variability(
    pairs: pd.DataFrame, output_dir: Path, distmarg_pairs: pd.DataFrame | None = None
) -> Path:
    """Main-run pair JSDs by parameter (top) and the largest JSD per event (bottom).

    Open triangles add the per-parameter maxima of the available distance-marginalised repeats.
    """
    apply_prd_style()
    default = pairs[pairs.n_label == "default"]
    params = [p for p in PARAM_LABELS if p in set(default.parameter)]
    values = [default.loc[default.parameter == p, "jsd_mbits"].to_numpy() for p in params]
    event_max = default.groupby("event").jsd_mbits.max()
    lines = (
        (FIXED_THRESHOLD, ":", None),
        (validation_floor(pairs), "--", r"$D_{\mathrm{floor}}$"),
    )
    color = COLORS["bilby"]

    # Printed height in TeX points
    fig, (ax_param, ax_event) = plt.subplots(
        2,
        1,
        figsize=page_size(COLUMN_WIDTH_PT, 257),
        gridspec_kw={"height_ratios": (1.4, 1.0), "hspace": 0.4},
    )

    ax_param.boxplot(
        values,
        positions=range(len(params)),
        widths=0.6,
        patch_artist=True,
        whis=[5, 95],
        showfliers=False,
        boxprops=dict(facecolor=color, alpha=0.85, edgecolor=LINE_COLOR, linewidth=LINEWIDTH),
        whiskerprops=dict(color=LINE_COLOR, linewidth=LINEWIDTH),
        capprops=dict(color=LINE_COLOR, linewidth=LINEWIDTH),
        medianprops=dict(color="k", linewidth=0.8 * FIGSIZE_SCALE),
    )
    ax_param.scatter(
        range(len(params)),
        [v.max() for v in values],
        marker="v",
        s=(2.9 * FIGSIZE_SCALE) ** 2,
        color="0.25",
        zorder=3,
        label="Max.",
    )
    if distmarg_pairs is not None and len(distmarg_pairs):
        marginalised_max = (
            distmarg_pairs[distmarg_pairs.n_label == "default"]
            .groupby("parameter")
            .jsd_mbits.max()
            .reindex(params)
        )
        ax_param.scatter(
            range(len(params)),
            marginalised_max,
            marker="v",
            s=(3.5 * FIGSIZE_SCALE) ** 2,
            facecolors="none",
            edgecolors="0.25",
            alpha=0.7,
            linewidths=0.6 * FIGSIZE_SCALE,
            zorder=4,
            label=r"Max. ($d_L$ marg.)",
        )
    for value, style, label in lines:
        ax_param.axhline(
            value,
            color=LINE_COLOR,
            linestyle=style,
            linewidth=THRESHOLD_LINEWIDTH,
            label=label,
            zorder=0,
        )
    ax_param.set_yscale("log")
    # The JSD is at most 1 bit, so the axis ends at JSD_MAX
    ax_param.set_ylim(PARAM_PANEL_BOTTOM, JSD_MAX)
    ax_param.set_xticks(
        range(len(params)),
        [PARAM_LABELS[p] for p in params],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax_param.set_xlim(-0.7, len(params) - 0.3)
    ax_param.set_ylabel(f"JS divergence ({JSD_UNIT})")
    ax_param.legend(
        loc="lower center",
        ncol=3,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=0.8,
        borderaxespad=0.3,
    )

    bins = np.geomspace(1.0, JSD_MAX, 31)
    ax_event.hist(
        event_max,
        bins=bins,
        color=color,
        alpha=0.85,
        edgecolor="white",
        linewidth=LINEWIDTH,
    )
    for value, style, _ in lines:
        ax_event.axvline(value, color=LINE_COLOR, linestyle=style, linewidth=THRESHOLD_LINEWIDTH)
    ax_event.set_xscale("log")
    ax_event.set_xlim(bins[0], bins[-1])
    ax_event.yaxis.set_major_locator(plt.MaxNLocator(nbins=4, integer=True))
    ax_event.set_xlabel(f"Largest JS divergence of each event ({JSD_UNIT})")
    ax_event.set_ylabel("Count")

    for ax in (ax_param, ax_event):
        ax.grid(True, which="both")
        ax.set_axisbelow(True)
    fig.align_ylabels((ax_param, ax_event))
    fig.subplots_adjust(top=0.98, bottom=0.10, left=0.14, right=0.97)
    fit_to_page(fig)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "bilby-pair-jsd.pdf"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {path}")
    return path


def plot_criterion_calibration(pairs: pd.DataFrame, output_dir: Path) -> Path:
    """Expected false rejections of a held-out Bilby run against the floor D_floor, at the sample
    size that sets the floor (the other sizes give lower floors); the star marks the chosen floor."""
    apply_prd_style()
    n_events = pairs.event.nunique()
    floor = validation_floor(pairs)
    n_label = max(set(pairs.n_label), key=lambda label: floor_for_sample_size(pairs, label))
    required = held_out_required_floors(pairs, n_label)
    rejected = np.array([expected_false_rejections(required, x) for x in FLOOR_GRID])
    shown = rejected > 0

    # Printed height in TeX points
    fig, ax = plt.subplots(figsize=page_size(COLUMN_WIDTH_PT, 179))
    ax.axvline(
        JSD_FLOOR_MAX_FALSE_REJECTIONS,
        color=LINE_COLOR,
        linestyle=":",
        linewidth=THRESHOLD_LINEWIDTH,
        zorder=0,
    )
    # The count changes only when a trial flips, so the floor rises at a fixed count
    ax.plot(rejected[shown], FLOOR_GRID[shown], color="0.2", drawstyle="steps-pre")
    ax.plot(
        expected_false_rejections(required, floor),
        floor,
        "*",
        markerfacecolor=MARKER_COLOR,
        markeredgecolor="0.2",
        markeredgewidth=0.5 * FIGSIZE_SCALE,
        markersize=6.5 * FIGSIZE_SCALE,
        zorder=3,
        clip_on=False,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlim(*REJECTION_RANGE)
    visible = shown & (rejected <= REJECTION_RANGE[0]) & (rejected >= REJECTION_RANGE[1])
    ax.set_ylim(FLOOR_GRID[visible].min() / 1.25, FLOOR_GRID[visible].max() * 1.4)
    ax.set_xlabel(f"Expected false rejections in {n_events} events")
    ax.set_ylabel(rf"$\widetilde{{D}}_{{\mathrm{{floor}}}}$ ({JSD_UNIT})")
    ax.grid(True, which="both")
    ax.set_axisbelow(True)
    fit_to_page(fig)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "criterion-calibration.pdf"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-dir", type=Path, default=PAPER_PLOTS_DIR)
    args = parser.parse_args()
    pairs = pd.read_csv(SEED_PAIR_JSD_FILE)
    distmarg_file = SEED_PAIR_JSD_FILES["distmarg"]
    distmarg_pairs = pd.read_csv(distmarg_file) if distmarg_file.is_file() else None
    plot_reference_variability(pairs, args.plots_dir, distmarg_pairs)
    plot_criterion_calibration(pairs, args.plots_dir)


if __name__ == "__main__":
    main()
