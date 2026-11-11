#!/usr/bin/env python3
"""Plot the catalogue sampling-time distributions."""

from pathlib import Path

import matplotlib
import numpy as np

from scripts.shared.paths import BASE_DIR
from scripts.shared.plot_style import (
    COLORS,
    COLUMN_WIDTH_IN,
    FIGSIZE_SCALE,
    SAMPLER_NAMES,
    apply_prd_style,
)
from scripts.shared.results import get_common_events, load_bilby_data, load_sampler_data
from scripts.shared.settings import SAMPLER_RUN_IDS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DPI = 150
apply_prd_style()

WAVEFORM = "IMRPhenomXPHM"

# Row order, top to bottom: reference first, then the four samplers in the same order used
# everywhere else in the paper (Table 1, the Samplers section): NS AW, NSS, flowMC, SMC.
ROW_ORDER = ("bilby", "blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")
# Per-ESS version: only the samplers whose ESS uses the same Kish estimator as Bilby.
ESS_ROW_ORDER = ("bilby", "blackjax-ns-aw", "blackjax-nss")

# Use the full reference name in this figure.
ROW_LABELS = dict(SAMPLER_NAMES)
ROW_LABELS["bilby"] = r"\textsc{Bilby}--\textsc{dynesty}"

# This plot is much taller than the paper's other single-panel figures (5
_WIDTH_IN = COLUMN_WIDTH_IN * FIGSIZE_SCALE
FIGSIZE = (_WIDTH_IN, _WIDTH_IN * 1.05)

_BASE_HIGHLIGHT_LINEWIDTH = 0.8
_BASE_ANNOTATION_FONTSIZE = 7
HIGHLIGHT_LINEWIDTH = _BASE_HIGHLIGHT_LINEWIDTH * FIGSIZE_SCALE
ANNOTATION_FONTSIZE = _BASE_ANNOTATION_FONTSIZE * FIGSIZE_SCALE


def find_highlight_event(base_dir: Path) -> str:
    """The event with the slowest Bilby--dynesty run among the events common to all samplers."""
    bilby_data = load_bilby_data(WAVEFORM, base_dir)
    sampler_data = {}
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        sampler_data[sampler] = load_sampler_data(sampler, run_id, WAVEFORM, base_dir)
    common_events = get_common_events(sampler_data, bilby_data)
    return max(common_events, key=lambda e: bilby_data.runtime_minutes[e])


def collect_hours(base_dir: Path, highlight_event: str) -> tuple[dict, dict]:
    """Return {'bilby': array, 'flowmc': array, ...} of wall times in hours."""
    bilby_data = load_bilby_data(WAVEFORM, base_dir)
    sampler_data = {}
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        sampler_data[sampler] = load_sampler_data(sampler, run_id, WAVEFORM, base_dir)

    common_events = get_common_events(sampler_data, bilby_data)

    hours = {"bilby": np.array([bilby_data.runtime_minutes[e] for e in common_events]) / 60.0}
    for sampler, data in sampler_data.items():
        hours[sampler] = (
            np.array([data.runtime_minutes[e] for e in common_events if e in data.runtime_minutes])
            / 60.0
        )

    highlight = {"bilby": bilby_data.runtime_minutes[highlight_event] / 60.0}
    for sampler, data in sampler_data.items():
        highlight[sampler] = data.runtime_minutes[highlight_event] / 60.0
    return hours, highlight


def collect_seconds_per_ess(base_dir: Path, highlight_event: str) -> tuple[dict, dict]:
    """Sampling time per effective sample in seconds, for the rows of ESS_ROW_ORDER."""
    bilby_data = load_bilby_data(WAVEFORM, base_dir)
    sampler_data = {
        sampler: load_sampler_data(sampler, run_id, WAVEFORM, base_dir)
        for sampler, run_id in SAMPLER_RUN_IDS.items()
    }
    common_events = get_common_events(sampler_data, bilby_data)
    data = {"bilby": bilby_data, **{s: sampler_data[s] for s in ESS_ROW_ORDER[1:]}}

    def per_ess(d, event):
        return d.runtime_minutes[event] * 60.0 / d.ess[event]

    seconds = {k: np.array([per_ess(d, e) for e in common_events]) for k, d in data.items()}
    highlight = {k: per_ess(d, highlight_event) for k, d in data.items()}
    return seconds, highlight


def plot_wall_time(
    hours: dict,
    highlight: dict,
    plots_dir: Path,
    rows: tuple = ROW_ORDER,
    xlabel: str = "Sampling time [hours]",
    filename: str = "wall-time-distributions.pdf",
) -> None:
    all_vals = np.concatenate([hours[key] for key in rows])
    lo, hi = all_vals.min(), all_vals.max()
    bins = np.geomspace(lo / 1.15, hi * 1.15, 26)

    # Shared y-limit across all rows (so bar heights are directly
    max_count = max(np.histogram(hours[key], bins=bins)[0].max() for key in rows)

    height = FIGSIZE[1] * max(len(rows), 4) / len(ROW_ORDER)
    fig, axes = plt.subplots(
        len(rows),
        1,
        figsize=(FIGSIZE[0], height),
        sharex=True,
        sharey=True,
        gridspec_kw={"hspace": 0.25},
    )

    for ax, key in zip(axes, rows):
        vals = hours[key]
        color = COLORS[key]
        ax.hist(
            vals,
            bins=bins,
            color=color,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.4 * FIGSIZE_SCALE,
        )

        ax.axvline(
            highlight[key],
            color="0.35",
            lw=HIGHLIGHT_LINEWIDTH,
            linestyle=":",
            alpha=0.95,
            zorder=6,
        )

        ax.text(
            0.02,
            0.88,
            ROW_LABELS[key],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=ANNOTATION_FONTSIZE,
        )

        ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)

    # End the x-range at the last bin edge, so log-axis autoscaling adds no empty margin beyond
    # the slowest run; start it at the decade below the first bin so that decade's tick label
    # stays visible.
    axes[0].set_xlim(10 ** np.floor(np.log10(bins[0])), bins[-1])
    axes[0].set_ylim(0, max_count * 1.15)
    axes[0].yaxis.set_major_locator(plt.MaxNLocator(nbins=3, integer=True))
    axes[len(axes) // 2].set_ylabel("Count")
    axes[-1].set_xlabel(xlabel)

    fig.align_ylabels(axes)
    # fig.tight_layout() silently no-ops here (it warns that these Axes
    # Fixed top and bottom margins in inches, so shorter versions keep room for the x-label.
    scale = FIGSIZE[1] / height
    fig.subplots_adjust(top=1 - 0.03 * scale, bottom=0.11 * scale, left=0.12, right=0.97)
    out = plots_dir / filename
    plt.savefig(out, dpi=DPI)
    plt.close()
    print(f"Saved {out}")


def main() -> None:
    import argparse

    from scripts.shared.paths import PAPER_PLOTS_DIR

    parser = argparse.ArgumentParser(description="Plot the catalogue sampling-time distributions.")
    parser.add_argument("--plots-dir", type=Path, default=PAPER_PLOTS_DIR)
    args = parser.parse_args()
    plots_dir = args.plots_dir
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    highlight_event = find_highlight_event(BASE_DIR)
    print(f"  highlight event: {highlight_event}")
    hours, highlight = collect_hours(BASE_DIR, highlight_event)
    for key in ROW_ORDER:
        v = hours[key]
        print(
            f"  {key}: n={len(v)}, median={np.median(v):.2f} h, "
            f"min={v.min():.2f} h, max={v.max():.2f} h, "
            f"highlight={highlight[key]:.2f} h"
        )

    plot_wall_time(hours, highlight, plots_dir)

    seconds, highlight = collect_seconds_per_ess(BASE_DIR, highlight_event)
    plot_wall_time(
        seconds,
        highlight,
        plots_dir,
        rows=ESS_ROW_ORDER,
        xlabel="Sampling time per effective sample [s]",
        filename="wall-time-distributions-per-ess.pdf",
    )


if __name__ == "__main__":
    main()
