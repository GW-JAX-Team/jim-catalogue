#!/usr/bin/env python3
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

from scripts.shared.accuracy import held_out_pass
from scripts.shared.kde import JSD_UNIT
from scripts.shared.paths import PAPER_PLOTS_DIR
from scripts.shared.plot_style import (
    COLORS,
    COLUMN_WIDTH_IN,
    DPI,
    FIGSIZE_SCALE,
    PARAM_LABELS,
    apply_prd_style,
)
from scripts.shared.settings import JSD_FIXED_PERCENTILE, SEED_PAIR_JSD_FILE
from scripts.shared.validation import seed_fixed_threshold

# Fixed threshold of earlier sampler comparisons, in mbits.
FIXED_THRESHOLD = 2.0
# The base-2 JSD is at most 1 bit.
JSD_MAX = 1000.0

LINE_COLOR = "0.35"
LINEWIDTH = 0.4 * FIGSIZE_SCALE
THRESHOLD_LINEWIDTH = 0.8 * FIGSIZE_SCALE

# Percentiles scanned for the floor X, evenly spaced in 100 - percentile.
PERCENTILES = np.unique(np.append(100.0 - np.logspace(1, -2, 37), JSD_FIXED_PERCENTILE))
LABELLED_PERCENTILES = (95, 98, 99, 99.9)
# Expected false rejections shown (inverted axis).
REJECTION_RANGE = (10.0, 0.3)
# A palette colour not used by any other paper figure.
MARKER_COLOR = color_palette("colorblind")[5]


def plot_reference_variability(pairs: pd.DataFrame, output_dir: Path) -> Path:
    """Pair JSDs at the default posterior size: per parameter over all events and run pairs
    (top), and the largest JSD of each event (bottom)."""
    apply_prd_style()
    default = pairs[pairs.n_label == "default"]
    params = [p for p in PARAM_LABELS if p in set(default.parameter)]
    values = [default.loc[default.parameter == p, "jsd_mbits"].to_numpy() for p in params]
    event_max = default.groupby("event").jsd_mbits.max()
    lines = (
        (FIXED_THRESHOLD, ":", None),
        (seed_fixed_threshold(pairs, "default"), "--", r"$D_{\mathrm{floor}}$"),
    )
    color = COLORS["bilby"]

    width = COLUMN_WIDTH_IN * FIGSIZE_SCALE
    fig, (ax_param, ax_event) = plt.subplots(
        2,
        1,
        figsize=(width, 1.05 * width),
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
        s=(2.2 * FIGSIZE_SCALE) ** 2,
        color="0.25",
        zorder=3,
        label="Maximum",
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
    ax_param.set_ylim(top=JSD_MAX)
    ax_param.set_xticks(
        range(len(params)),
        [PARAM_LABELS[p] for p in params],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax_param.set_xlim(-0.7, len(params) - 0.3)
    ax_param.set_ylabel(f"JSD [{JSD_UNIT}]")
    ax_param.legend(loc="upper left", handlelength=2.5)

    bins = np.geomspace(1.0, JSD_MAX, 31)
    ax_event.hist(
        event_max, bins=bins, color=color, alpha=0.85, edgecolor="white", linewidth=LINEWIDTH
    )
    for value, style, _ in lines:
        ax_event.axvline(value, color=LINE_COLOR, linestyle=style, linewidth=THRESHOLD_LINEWIDTH)
    ax_event.set_xscale("log")
    ax_event.set_xlim(bins[0], bins[-1])
    ax_event.yaxis.set_major_locator(plt.MaxNLocator(nbins=4, integer=True))
    ax_event.set_xlabel(f"Largest JSD of each event [{JSD_UNIT}]")
    ax_event.set_ylabel("Count")

    for ax in (ax_param, ax_event):
        ax.grid(True, which="both", alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)
    fig.align_ylabels((ax_param, ax_event))
    fig.subplots_adjust(top=0.98, bottom=0.10, left=0.12, right=0.97)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "bilby-pair-jsd.pdf"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {path}")
    return path


def plot_criterion_calibration(pairs: pd.DataFrame, output_dir: Path) -> Path:
    """Floor D_floor against the expected false rejections of a perfect sampler, the held-out
    reference runs, at the default posterior size; one step per scanned percentile."""
    apply_prd_style()
    n_events = pairs.event.nunique()
    rejected = np.array(
        [(1 - held_out_pass(pairs, "default", q).mean()) * n_events for q in PERCENTILES]
    )
    floor = np.array([seed_fixed_threshold(pairs, "default", q) for q in PERCENTILES])
    shown = rejected > 0

    width = COLUMN_WIDTH_IN * FIGSIZE_SCALE
    fig, ax = plt.subplots(figsize=(width, 0.75 * width))
    ax.axvline(1, color=LINE_COLOR, linestyle=":", linewidth=THRESHOLD_LINEWIDTH, zorder=0)
    # The count changes only when a trial flips, so X rises at a fixed count, then steps across.
    ax.plot(rejected[shown], floor[shown], color="0.2", drawstyle="steps-pre")
    for q in (*LABELLED_PERCENTILES, JSD_FIXED_PERCENTILE):
        i = np.argmin(abs(np.log10(100 - PERCENTILES) - np.log10(100 - q)))
        chosen = q == JSD_FIXED_PERCENTILE
        ax.plot(
            rejected[i],
            floor[i],
            "*" if chosen else "o",
            markerfacecolor=MARKER_COLOR,
            markeredgecolor="0.2",
            markeredgewidth=0.3 * FIGSIZE_SCALE,
            markersize=(6.5 if chosen else 2.4) * FIGSIZE_SCALE,
            zorder=3,
            clip_on=False,
        )
        # Below right of each point; 99 sits next to the one-event line, so directly below.
        below = q == 99
        ax.annotate(
            f"{q:g}",
            (rejected[i], floor[i]),
            textcoords="offset points",
            xytext=(0, -5) if below else (7, -6) if chosen else (4, -4),
            ha="center" if below else "left",
            va="top",
            fontsize=6 * FIGSIZE_SCALE,
            bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"),
            zorder=4,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlim(*REJECTION_RANGE)
    visible = (rejected <= REJECTION_RANGE[0]) & (rejected >= REJECTION_RANGE[1])
    ax.set_ylim(floor[visible].min() / 1.25, floor[visible].max() * 1.4)
    ax.set_xlabel(f"Expected false rejections in {n_events} events")
    ax.set_ylabel(rf"$D_{{\mathrm{{floor}}}}$ [{JSD_UNIT}]")
    ax.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()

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
    plot_reference_variability(pairs, args.plots_dir)
    plot_criterion_calibration(pairs, args.plots_dir)


if __name__ == "__main__":
    main()
