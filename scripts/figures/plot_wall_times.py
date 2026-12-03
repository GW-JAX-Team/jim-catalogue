"""Plot the catalogue sampling-time distributions."""

from pathlib import Path

import matplotlib
import numpy as np

from scripts.shared.paths import BASE_DIR
from scripts.shared.plot_style import (
    COLORS,
    COLUMN_WIDTH_PT,
    FIGSIZE_SCALE,
    SAMPLER_NAMES,
    apply_prd_style,
    fit_to_page,
    page_size,
)
from scripts.shared.results import get_common_events, load_bilby_data, load_sampler_data
from scripts.shared.settings import SAMPLER_RUN_IDS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DPI = 150
apply_prd_style()

WAVEFORM = "IMRPhenomXPHM"

# Rows top to bottom: Bilby, then the samplers in paper order
ROW_ORDER = ("bilby", "blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")

# Use the full reference name in this figure
ROW_LABELS = dict(SAMPLER_NAMES)
ROW_LABELS["bilby"] = r"\textsc{Bilby}--\textsc{dynesty}"

# Five stacked rows: taller than the paper's other single-panel figures; printed height in TeX points
FIGSIZE = page_size(COLUMN_WIDTH_PT, 256)

_BASE_HIGHLIGHT_LINEWIDTH = 0.8
_BASE_ANNOTATION_FONTSIZE = 9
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


def plot_wall_time(hours: dict, highlight: dict, plots_dir: Path) -> None:
    rows = ROW_ORDER
    all_vals = np.concatenate([hours[key] for key in rows])
    lo, hi = all_vals.min(), all_vals.max()
    bins = np.geomspace(lo / 1.15, hi * 1.15, 26)

    # Shared y-limit across all rows, so bar heights are directly comparable
    max_count = max(np.histogram(hours[key], bins=bins)[0].max() for key in rows)

    fig, axes = plt.subplots(
        len(rows),
        1,
        figsize=FIGSIZE,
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
            linewidth=0.5 * FIGSIZE_SCALE,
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
        ax.grid(True, which="both")
        ax.set_axisbelow(True)

    # From the decade below the first bin, so its tick label shows, to the last bin edge
    axes[0].set_xlim(10 ** np.floor(np.log10(bins[0])), bins[-1])
    axes[0].set_ylim(0, max_count * 1.15)
    axes[0].yaxis.set_major_locator(plt.MaxNLocator(nbins=3, integer=True))
    axes[len(axes) // 2].set_ylabel("Count")
    axes[-1].set_xlabel("Sampling time (hours)")

    fig.align_ylabels(axes)
    # Explicit margins: fig.tight_layout() does not handle these shared axes
    fig.subplots_adjust(top=1 - 0.03, bottom=0.11, left=0.12, right=0.97)
    fit_to_page(fig)
    out = plots_dir / "wall-time-distributions.pdf"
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


if __name__ == "__main__":
    main()
