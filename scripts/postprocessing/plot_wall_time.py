#!/usr/bin/env python3
"""
Absolute wall-time comparison: Bilby--dynesty (24-core CPU) versus each
GPU sampler, for the primary XPHM benchmark.

All of the paper's main results are *ratios* (speedups, evaluation-count
ratios). This plot instead shows the raw sampling-time distributions
themselves, on a shared log-time axis, so the reader sees directly how many
hours a real analysis actually takes on each hardware/sampler combination
-- not just the factor by which it changed.

Saved to plots/wall_time/wall-time-distributions.pdf

Usage:
    python plot_wall_time.py
"""

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from common import (
    SAMPLER_RUN_IDS,
    BASE_DIR,
    COLORS,
    SAMPLER_NAMES,
    COLUMN_WIDTH_IN,
    FIGSIZE_SCALE,
    apply_prd_style,
    load_sampler_data,
    load_bilby_data,
    get_common_events,
    get_pass_events,
    get_pass_events_per_sampler,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DPI = 150
apply_prd_style()

WAVEFORM = "IMRPhenomXPHM"

# Row order, top to bottom: reference first, then the four samplers in the
# same order used everywhere else in the paper (Table 1, the Samplers
# section): NS AW, NSS, flowMC, SMC.
ROW_ORDER = ("bilby", "blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")

# In-plot row labels -- SAMPLER_NAMES['bilby'] is the short "dynesty" form
# used elsewhere (e.g. axis labels), but this figure's row needs the fuller
# "Bilby--dynesty" identification.
ROW_LABELS = dict(SAMPLER_NAMES)
ROW_LABELS["bilby"] = r"\textsc{Bilby}--\textsc{dynesty}"

# This plot is much taller than the paper's other single-panel figures (5
# stacked rows instead of 1), so it gets its own figsize rather than
# common.FIGSIZE -- same width convention (COLUMN_WIDTH_IN * FIGSIZE_SCALE),
# taller aspect ratio.
_WIDTH_IN = COLUMN_WIDTH_IN * FIGSIZE_SCALE
FIGSIZE = (_WIDTH_IN, _WIDTH_IN * 1.05)

_BASE_HIGHLIGHT_LINEWIDTH = 0.8
_BASE_ANNOTATION_FONTSIZE = 7
HIGHLIGHT_LINEWIDTH = _BASE_HIGHLIGHT_LINEWIDTH * FIGSIZE_SCALE
ANNOTATION_FONTSIZE = _BASE_ANNOTATION_FONTSIZE * FIGSIZE_SCALE


def find_highlight_event(base_dir: Path) -> str:
    """The event that passes validation for every sampler and has the
    slowest Bilby--dynesty (dynesty) run among that shared subset."""
    bilby_data = load_bilby_data(WAVEFORM, base_dir)
    sampler_data = {}
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        sampler_data[sampler] = load_sampler_data(sampler, run_id, WAVEFORM, base_dir)
    common_events = get_common_events(sampler_data, bilby_data)
    all_pass_events = get_pass_events(sampler_data, common_events)
    return max(all_pass_events, key=lambda e: bilby_data.runtime_minutes[e])


def collect_hours(base_dir: Path, highlight_event: str) -> tuple[dict, dict]:
    """Return {'bilby': array, 'flowmc': array, ...} of wall times in hours.

    Bilby's array spans every event common to all samplers (it has no
    pass/fail designation of its own -- it is the reference). Each sampler's
    array is restricted to its own validation-passing events, matching the
    convention used throughout the paper's tables.
    """
    bilby_data = load_bilby_data(WAVEFORM, base_dir)
    sampler_data = {}
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        sampler_data[sampler] = load_sampler_data(sampler, run_id, WAVEFORM, base_dir)

    common_events = get_common_events(sampler_data, bilby_data)
    pass_per_sampler = get_pass_events_per_sampler(sampler_data, common_events)

    hours = {
        "bilby": np.array([bilby_data.runtime_minutes[e] for e in common_events]) / 60.0
    }
    for sampler, data in sampler_data.items():
        pass_events = sorted(pass_per_sampler[sampler])
        hours[sampler] = np.array(
            [data.runtime_minutes[e] for e in pass_events if e in data.runtime_minutes]
        ) / 60.0

    highlight = {"bilby": bilby_data.runtime_minutes[highlight_event] / 60.0}
    for sampler, data in sampler_data.items():
        highlight[sampler] = data.runtime_minutes[highlight_event] / 60.0
    return hours, highlight


def plot_wall_time(hours: dict, highlight: dict, plots_dir: Path) -> None:
    all_vals = np.concatenate(list(hours.values()))
    lo, hi = all_vals.min(), all_vals.max()
    bins = np.geomspace(lo / 1.15, hi * 1.15, 26)

    # Shared y-limit across all rows (so bar heights are directly
    # comparable), sized to the tallest bin over *any* row -- computed
    # explicitly rather than left to sharey's autoscaling, which only fits
    # the first-drawn Axes' own data and clips the rest.
    max_count = max(np.histogram(v, bins=bins)[0].max() for v in hours.values())

    fig, axes = plt.subplots(
        len(ROW_ORDER), 1, figsize=FIGSIZE, sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.25},
    )

    for ax, key in zip(axes, ROW_ORDER):
        vals = hours[key]
        color = COLORS[key]
        ax.hist(vals, bins=bins, color=color, alpha=0.85, edgecolor="white", linewidth=0.4 * FIGSIZE_SCALE)

        ax.axvline(
            highlight[key], color="0.35", lw=HIGHLIGHT_LINEWIDTH,
            linestyle=":", alpha=0.95, zorder=6,
        )

        ax.text(
            0.02, 0.88, ROW_LABELS[key], transform=ax.transAxes,
            ha="left", va="top", fontsize=ANNOTATION_FONTSIZE,
        )
        if key != "bilby":
            ax.text(
                0.98, 0.88, rf"$N_\mathrm{{pass}}={len(vals)}$", transform=ax.transAxes,
                ha="right", va="top", fontsize=ANNOTATION_FONTSIZE,
            )

        ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)

    axes[0].set_ylim(0, max_count * 1.15)
    axes[0].yaxis.set_major_locator(plt.MaxNLocator(nbins=3, integer=True))
    axes[2].set_ylabel("Count")
    axes[-1].set_xlabel(r"Sampling wall time [hours]")

    fig.align_ylabels(axes)
    # fig.tight_layout() silently no-ops here (it warns that these Axes
    # aren't compatible with it, most likely because of text.usetex=True
    # text-extent measurement) and leaves matplotlib's generic defaults in
    # place -- fine for a single-panel figure, but a 12% top margin is a lot
    # of absolute white space on a tall 5-row figure. Set the margins
    # explicitly instead; there's no title/legend above axes[0] any more, so
    # very little top margin is actually needed.
    fig.subplots_adjust(top=0.97, bottom=0.11, left=0.14, right=0.97)
    out = plots_dir / "wall-time-distributions.pdf"
    plt.savefig(out, dpi=DPI)
    plt.close()
    print(f"Saved {out}")


def main() -> None:
    plots_dir = BASE_DIR / "plots" / "wall_time"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    highlight_event = find_highlight_event(BASE_DIR)
    print(f"  highlight event: {highlight_event}")
    hours, highlight = collect_hours(BASE_DIR, highlight_event)
    for key in ROW_ORDER:
        v = hours[key]
        print(f"  {key}: n={len(v)}, median={np.median(v):.2f} h, "
              f"min={v.min():.2f} h, max={v.max():.2f} h, "
              f"highlight={highlight[key]:.2f} h")

    plot_wall_time(hours, highlight, plots_dir)


if __name__ == "__main__":
    main()
