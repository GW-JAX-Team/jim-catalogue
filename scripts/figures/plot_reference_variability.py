#!/usr/bin/env python3
"""Plot the marginal JSDs between reference runs that differ only in their sampling seed."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
from scripts.shared.settings import SEED_PAIR_JSD_FILE
from scripts.shared.validation import seed_fixed_threshold

# Fixed threshold of earlier sampler comparisons, in mbits.
FIXED_THRESHOLD = 2.0
# The base-2 JSD is at most 1 bit.
JSD_MAX = 1000.0

LINE_COLOR = "0.35"
LINEWIDTH = 0.4 * FIGSIZE_SCALE
THRESHOLD_LINEWIDTH = 0.8 * FIGSIZE_SCALE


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
        (seed_fixed_threshold(pairs, "default"), "--", "Floor $X$"),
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
    fig.subplots_adjust(top=0.98, bottom=0.09, left=0.15, right=0.97)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "bilby-pair-jsd.pdf"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-dir", type=Path, default=PAPER_PLOTS_DIR)
    args = parser.parse_args()
    plot_reference_variability(pd.read_csv(SEED_PAIR_JSD_FILE), args.plots_dir)


if __name__ == "__main__":
    main()
