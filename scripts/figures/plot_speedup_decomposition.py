"""Plot evaluation-count and per-evaluation contributions to the speedup."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from curved_text import curved_text
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from matplotlib.transforms import offset_copy

from scripts.shared.paths import BASE_DIR
from scripts.shared.plot_style import (
    COLORS,
    COLUMN_WIDTH_PT,
    FIGSIZE_SCALE,
    SAMPLER_NAMES,
    WF_LABELS,
    apply_prd_style,
    fit_to_page,
    page_size,
)
from scripts.shared.results import (
    get_common_events,
    load_bilby_data,
    load_bilby_single_eval_times,
    load_sampler_data,
)
from scripts.shared.settings import SAMPLER_RUN_IDS, WAVEFORMS

# Printed height in TeX points
_DECOMP_FIGSIZE = page_size(COLUMN_WIDTH_PT, 202)

# Sizes for FIGSIZE_SCALE == 1, scaled like the fonts in apply_prd_style
_LEGEND_MARKERSIZE_CUSTOM = 5.5 * FIGSIZE_SCALE
_OPEN_MARKER_LINEWIDTH = 0.8 * FIGSIZE_SCALE
_REF_LINE_WIDTH = 0.6 * FIGSIZE_SCALE
_CONTOUR_LINE_WIDTH = 0.6 * FIGSIZE_SCALE
# As the tick labels; a smaller size would leave the numerals under 2 mm tall in print
_CONTOUR_LABEL_FONTSIZE = 9 * FIGSIZE_SCALE


matplotlib.use("Agg")

DPI = 150
apply_prd_style()

_DECOMP_XLABEL = r"Likelihood evaluation count ratio"
_DECOMP_YLABEL = r"Per-evaluation speedup"


# Data collection


def collect_data(base_dir: Path, waveforms: list, sampler_run_ids: dict) -> pd.DataFrame:
    """Load all runs and compute M and speedup decomposition per record."""
    records = []
    for waveform in waveforms:
        bilby_data = load_bilby_data(waveform, base_dir)
        bilby_data.single_eval_time = load_bilby_single_eval_times(waveform, base_dir)
        tau = bilby_data.single_eval_time

        sampler_data = {}
        for sampler, run_id in sampler_run_ids.items():
            sd = load_sampler_data(sampler, run_id, waveform, base_dir)
            if sd is not None:
                sampler_data[sampler] = sd

        common_events = get_common_events(sampler_data, bilby_data)

        for sampler, data in sampler_data.items():
            for event in common_events:
                if event not in data.runtime_minutes or event not in data.n_likelihood_evals:
                    continue
                if event not in tau or tau[event] <= 0:
                    continue

                t_sec = data.runtime_minutes[event] * 60.0
                n_evals = data.n_likelihood_evals[event]
                if t_sec <= 0 or n_evals <= 0:
                    continue

                M = t_sec / n_evals / tau[event]
                rec = {
                    "waveform": waveform,
                    "wf_label": WF_LABELS.get(waveform, waveform),
                    "sampler": sampler,
                    "event": event,
                    "M": M,
                }

                if event in bilby_data.runtime_minutes and event in bilby_data.n_likelihood_evals:
                    t_bilby = bilby_data.runtime_minutes[event] * 60.0
                    n_bilby = bilby_data.n_likelihood_evals[event]
                    if t_bilby > 0 and n_bilby > 0:
                        M_bilby = t_bilby / n_bilby / tau[event]
                        rec.update(
                            {
                                "M_bilby": M_bilby,
                                "speedup": t_bilby / t_sec,
                                "eval_ratio": n_bilby / n_evals,
                                "per_eval_ratio": M_bilby / M,
                            }
                        )

                records.append(rec)

    return pd.DataFrame(records)


# Gap between each diagonal speedup line and its label, in points
_LABEL_GAP = 3.0
# Shift of each label towards its end, in em; the x sign is lighter than the digits, so a label
# centred on its outline looks shifted towards the digits
_LABEL_SHIFT_EM = 0.2
# Shortest visible speedup line, in decades of x, that is drawn with its label
_MIN_LINE_DECADES = 0.1
# Lift of the legend off the bottom corner, in points, which balances the space above it and on
# its left
_LEGEND_RAISE = 6.5 * FIGSIZE_SCALE
# Factor between the outermost medians and the axis limits
_LIMIT_PAD = 1.4


def _tight_log_limits(*value_arrays, pad_factor):
    """(lo, hi) axis limits spanning all values in value_arrays, padded by pad_factor."""
    combined = np.concatenate([np.asarray(v) for v in value_arrays])
    return combined.min() / pad_factor, combined.max() * pad_factor


# Waveforms and marker shapes for the medians plot (the paper figure)
MEDIANS_WAVEFORMS = ["IMRPhenomXAS", "IMRPhenomPv2", "IMRPhenomXPHM"]
_MEDIANS_WF_MARKERS = {"IMRPhenomXAS": "x", "IMRPhenomPv2": "s", "IMRPhenomXPHM": "o"}
# Factors that make the three marker shapes look equally large
_MEDIANS_MARKER_SCALE = {"o": 1.0, "s": 0.9, "x": 1.1}
_MEDIANS_MARKERSIZE = 4 * FIGSIZE_SCALE
_MEDIANS_ERRORBAR_WIDTH = 0.7 * FIGSIZE_SCALE
# Sampler order of the paper's tables
_MEDIANS_SAMPLER_ORDER = ("blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")


def _draw_reference_lines(ax):
    """Draw reference lines at x=1 and y=1."""
    ax.axvline(1, color="k", lw=_REF_LINE_WIDTH, linestyle="--", alpha=0.4)
    ax.axhline(1, color="k", lw=_REF_LINE_WIDTH, linestyle="--", alpha=0.4)


def _decomp_ax_style(ax, xlim, ylim):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(_DECOMP_XLABEL)
    ax.set_ylabel(_DECOMP_YLABEL)
    ax.grid(True, which="both")


def _draw_speedup_lines(ax, xlim, ylim):
    """Draw diagonal lines of constant total speedup T_dynesty / T_JAX."""
    x_lo, x_hi = xlim
    y_lo, y_hi = ylim
    n_lo = y_lo / x_hi
    n_hi = y_hi / x_lo
    log_lo = np.floor(np.log10(n_lo))
    log_hi = np.ceil(np.log10(n_hi))
    n_values = 10 ** np.arange(log_lo, log_hi + 1e-9, 1.0)

    for n in n_values:
        # Part of y = n*x inside the axes box
        x_start = max(x_lo, y_lo / n)
        x_end = min(x_hi, y_hi / n)
        # Skip lines that only cut a corner, where the label cannot fit
        if x_start >= x_end or np.log10(x_end / x_start) < _MIN_LINE_DECADES:
            continue
        x_seg = np.geomspace(x_start, x_end, 20)
        y_seg = n * x_seg
        ends = ax.transData.transform([(x_start, n * x_start), (x_end, n * x_end)])
        length = np.hypot(*(ends[1] - ends[0])) * 72 / ax.figure.dpi
        # Above the markers, so the line stays visible
        ax.plot(
            x_seg, y_seg, color="gray", lw=_CONTOUR_LINE_WIDTH, linestyle=":", alpha=0.6, zorder=2.5
        )
        # Label below the middle of the visible part
        curved_text(
            ax,
            x_seg,
            y_seg,
            f"{n:g}" + r"$\times$",
            pos=0.5 + _LABEL_SHIFT_EM * _CONTOUR_LABEL_FONTSIZE / length,
            anchor="center",
            offset=-_LABEL_GAP,
            valign="ascender",
            color="gray",
            fontsize=_CONTOUR_LABEL_FONTSIZE,
            zorder=3,
        )


def plot_speedup_medians(df: pd.DataFrame, plots_dir: Path) -> None:
    """Decomposition plot of per-(waveform, sampler) medians — the paper figure."""
    df_dec = df.dropna(subset=["eval_ratio", "per_eval_ratio"]).copy()
    df_dec = df_dec[df_dec["waveform"].isin(MEDIANS_WAVEFORMS)]
    # x of the decomposition axes is N_JAX / N_dynesty = 1 / eval_ratio
    df_dec["x"] = 1.0 / df_dec["eval_ratio"]
    df_dec["y"] = df_dec["per_eval_ratio"]
    summ = df_dec.groupby(["waveform", "sampler"])[["x", "y"]].quantile([0.25, 0.5, 0.75]).unstack()

    smp_present = [s for s in _MEDIANS_SAMPLER_ORDER if s in df_dec["sampler"].values]
    wf_present = [w for w in MEDIANS_WAVEFORMS if w in df_dec["waveform"].values]

    fig, ax = plt.subplots(figsize=_DECOMP_FIGSIZE)
    for (waveform, sampler), r in summ.iterrows():
        colour = COLORS[sampler]
        x25, x50, x75 = r[("x", 0.25)], r[("x", 0.5)], r[("x", 0.75)]
        y25, y50, y75 = r[("y", 0.25)], r[("y", 0.5)], r[("y", 0.75)]
        ax.errorbar(
            x50,
            y50,
            xerr=[[x50 - x25], [x75 - x50]],
            yerr=[[y50 - y25], [y75 - y50]],
            marker="none",
            ecolor=colour,
            elinewidth=_MEDIANS_ERRORBAR_WIDTH,
            alpha=0.7,
            capsize=0,
            linestyle="none",
            zorder=3,
        )
        marker = _MEDIANS_WF_MARKERS[waveform]
        ax.plot(
            x50,
            y50,
            marker=marker,
            markersize=_MEDIANS_MARKERSIZE * _MEDIANS_MARKER_SCALE[marker],
            markerfacecolor="none",
            markeredgecolor=colour,
            markeredgewidth=_OPEN_MARKER_LINEWIDTH,
            linestyle="none",
            zorder=4,
        )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=COLORS[s],
            markeredgewidth=0,
            markersize=_LEGEND_MARKERSIZE_CUSTOM,
            label=SAMPLER_NAMES[s],
        )
        for s in smp_present
    ]
    legend_handles += [
        Line2D(
            [0],
            [0],
            marker=_MEDIANS_WF_MARKERS[w],
            color="black",
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor="black",
            markeredgewidth=_OPEN_MARKER_LINEWIDTH,
            markersize=_LEGEND_MARKERSIZE_CUSTOM * _MEDIANS_MARKER_SCALE[_MEDIANS_WF_MARKERS[w]],
            label=WF_LABELS[w],
        )
        for w in wf_present
    ]

    # Limits follow the median markers; the bars, lines, labels, and legend fit within them
    xlim = _tight_log_limits(summ[("x", 0.5)], pad_factor=_LIMIT_PAD)
    ylim = _tight_log_limits(summ[("y", 0.5)], pad_factor=_LIMIT_PAD)
    _draw_reference_lines(ax)
    _decomp_ax_style(ax, xlim, ylim)
    # Label 1-2-5 ticks as plain numbers, since each axis spans about one decade
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.set_minor_formatter(NullFormatter())
    # Final axes size, which places the labels along the lines
    fit_to_page(fig)
    _draw_speedup_lines(ax, xlim, ylim)
    # Samplers in the first legend column and waveforms in the second; no frame, so the 1x line
    # shows in the empty cell under the waveforms
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(1, 0),
        bbox_transform=offset_copy(ax.transAxes, fig=fig, y=_LEGEND_RAISE, units="points"),
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handlelength=0.8,
        handletextpad=0.3,
    )

    out = plots_dir / "speedup-decomposition-medians.pdf"
    plt.savefig(out, dpi=DPI)
    plt.close()
    print(f"Saved {out}")


# Entry point


def main():
    import argparse

    from scripts.shared.paths import PAPER_PLOTS_DIR

    parser = argparse.ArgumentParser(
        description="Plot the speedup decomposition over all catalogue events."
    )
    parser.add_argument("--plots-dir", type=Path, default=PAPER_PLOTS_DIR)
    args = parser.parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    df = collect_data(BASE_DIR, WAVEFORMS, SAMPLER_RUN_IDS)
    plot_speedup_medians(df, args.plots_dir)


if __name__ == "__main__":
    main()
