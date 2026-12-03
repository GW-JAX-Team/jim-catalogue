"""Plot likelihood speedup and the effect of nearby batch sizes."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import LogLocator

from scripts.shared.paths import BASE_DIR
from scripts.shared.plot_style import (
    COLUMN_WIDTH_PT,
    FIGSIZE_SCALE,
    WF_LABELS,
    apply_prd_style,
    fit_to_page,
    page_size,
)
from scripts.shared.results import load_bilby_single_eval_times

# Sizes for FIGSIZE_SCALE == 1, scaled like the fonts in apply_prd_style
X_MAX = 2**15
X_LABEL = "Batch size"
_BATCH_VLINE_WIDTH = 0.7 * FIGSIZE_SCALE

# Waveform colours: colorblind-palette indices not used by plot_style.COLORS
WF_COLOR_IDX = {
    "IMRPhenomPv2": 9,
    "IMRPhenomXPHM": 3,
    "IMRPhenomXAS": 6,
    "IMRPhenomPv2_PM": 5,
}
LH_WF_ORDER = ["IMRPhenomXAS", "IMRPhenomPv2", "IMRPhenomXPHM"]
CONDITION_ORDER = ("cheap", "median", "expensive")
SAMPLER_BATCH_LINES = (
    ("NS", 500, ":"),
    ("SMC", 5000, "-."),
)


def _setup_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.lines import Line2D

    apply_prd_style()
    palette = sns.color_palette("colorblind")
    return plt, sns, Line2D, palette


def _base_ax(ax) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="both")
    ax.set_xlabel(X_LABEL)
    ax.set_xlim(right=X_MAX)


def _norm(arr: np.ndarray) -> np.ndarray:
    return arr / arr[0]


def _metric_values(series: dict, metric: str, normalize: bool) -> np.ndarray:
    y = series[metric]
    if not normalize:
        return y
    if metric == "throughput" and "cpu_s" in series:
        # Speedup over one CPU core running the Bilby likelihood of the same event
        return y * series["cpu_s"]
    return _norm(y)


def _add_sampler_batch_lines(ax) -> None:
    for _label, batch_size, linestyle in SAMPLER_BATCH_LINES:
        ax.axvline(
            batch_size,
            color="0.25",
            linestyle=linestyle,
            linewidth=_BATCH_VLINE_WIDTH,
            alpha=0.65,
            zorder=0.5,
        )


def _format_count(value: int) -> str:
    """Match the paper's siunitx grouping: thin spaces from five digits onward."""
    return f"{int(value):,}".replace(",", r"\,") if abs(value) >= 10000 else str(int(value))


# Waveform


# Likelihood


def _best_of_grid(res: list) -> list:
    """The highest-throughput result at each grid step k, among the batch sizes 2^k - 1 and 2^k
    (step k = ceil(log2 N_batch)); other batch sizes are dropped.
    """
    best = {}
    for r in res:
        bs = int(r["batch_size"])
        if bs & (bs - 1) and (bs + 1) & bs:  # neither 2^k nor 2^k - 1
            continue
        k = (bs - 1).bit_length()
        if k not in best or r["throughput_evals_per_s"] > best[k]["throughput_evals_per_s"]:
            best[k] = r
    return [best[k] for k in sorted(best)]


def _likelihood_metrics(res: list) -> dict:
    res = _best_of_grid(res)
    return {
        "bs": np.array([r["batch_size"] for r in res]),
        "throughput": np.array([r["throughput_evals_per_s"] for r in res]),
        "tpe_ms": np.array([r["median_time_s"] * 1000 / r["batch_size"] for r in res]),
        "time_s": np.array([r["median_time_s"] for r in res]),
    }


def _collect_likelihood(results_dir: Path):
    series, n_freq_labels, event_name_labels, present_wfs_set = [], {}, {}, set()
    for json_path in sorted(results_dir.glob("likelihood_*.json")):
        with open(json_path) as f:
            data = json.load(f)
        res = data.get("results", [])
        if not res:
            continue
        event_key = data["event_key"]
        wf_name = data["waveform_name"]
        lh_type = data.get("likelihood_type", 0)
        display_wf = f"{wf_name}_PM" if lh_type == 1 else wf_name
        event_prefix = event_key.split("_")[0]
        n_freq_labels[event_prefix] = res[0]["n_freq"]
        event_name_labels[event_prefix] = data["event_name"]
        present_wfs_set.add(display_wf)
        series.append(
            {
                "display_wf": display_wf,
                "event_prefix": event_prefix,
                **_likelihood_metrics(res),
                "grid": res,
                "cpu_s": load_bilby_single_eval_times(wf_name, BASE_DIR)[data["event_name"]],
            }
        )
    return series, n_freq_labels, event_name_labels, present_wfs_set


# Printed height in TeX points
_PANEL_FIGSIZE = page_size(COLUMN_WIDTH_PT, 265)
_PANEL_MARKERSIZE = 2.9 * FIGSIZE_SCALE
_PANEL_LINEWIDTH = 0.9 * FIGSIZE_SCALE
_PANEL_ANNOTATION_FONTSIZE = 9 * FIGSIZE_SCALE
# Factor on the shared upper y limit, so the curves stay clear of the panel labels
_PANEL_HEADROOM = 2.5


def _plot_likelihood_speedup_panels(
    series, n_freq_labels, event_name_labels, present_wfs_set, plots_dir
):
    """Speedup over one CPU core against batch size, one panel per representative event (rows,
    lowest to highest N_freq), one line per waveform.
    """
    plt, sns, Line2D, palette = _setup_plot()
    wf_colors = {wf: palette[WF_COLOR_IDX[wf]] for wf in WF_COLOR_IDX}
    present_wfs = [wf for wf in LH_WF_ORDER if wf in present_wfs_set]
    by_key = {(s["display_wf"], s["event_prefix"]): s for s in series}
    events = [e for e in CONDITION_ORDER if e in n_freq_labels]

    fig, axes = plt.subplots(
        len(events),
        1,
        figsize=_PANEL_FIGSIZE,
        sharex=True,
        sharey=True,
        gridspec_kw={"hspace": 0.12},
    )
    for ax, event in zip(axes, events):
        for wf in present_wfs:
            s = by_key.get((wf, event))
            if s is None:
                continue
            ax.plot(
                s["bs"],
                _metric_values(s, "throughput", True),
                color=wf_colors[wf],
                marker="o",
                markersize=_PANEL_MARKERSIZE,
                linewidth=_PANEL_LINEWIDTH,
            )
        _base_ax(ax)
        ax.set_xlabel("")
        _add_sampler_batch_lines(ax)
        name = event_name_labels[event].split("_")[0]
        ax.text(
            0.02,
            0.92,
            rf"{name} ($N_{{\mathrm{{freq}}}} = {_format_count(n_freq_labels[event])}$)",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=_PANEL_ANNOTATION_FONTSIZE,
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=wf_colors[wf],
            marker="o",
            markersize=_PANEL_MARKERSIZE,
            linewidth=_PANEL_LINEWIDTH,
            label=WF_LABELS[wf],
        )
        for wf in present_wfs
    ]
    # Waveform legend in one row in the empty band under the curves of the bottom panel
    axes[-1].legend(
        handles=handles, loc="lower center", ncol=3, handlelength=1.8, columnspacing=1.2
    )
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(low, high * _PANEL_HEADROOM)
    axes[0].yaxis.set_major_locator(LogLocator(base=10, numticks=10))
    axes[len(axes) // 2].set_ylabel(r"Speedup over one CPU core")
    axes[-1].set_xlabel(X_LABEL)
    fig.align_ylabels(axes)
    fig.subplots_adjust(top=0.98, bottom=0.09, left=0.13, right=0.97)
    fit_to_page(fig)
    out = plots_dir / "batch-scaling-likelihood-speedup.pdf"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


def _grid_branch(res: list, odd: bool) -> tuple[np.ndarray, np.ndarray]:
    """Batch sizes and times per evaluation of one branch of the grid: the odd sizes 2^k - 1 (k >=
    1) or the powers of two 2^k (k >= 1).
    """
    rows = sorted(
        (int(r["batch_size"]), r["median_time_s"] / r["batch_size"])
        for r in res
        if (int(r["batch_size"]) & (int(r["batch_size"]) + 1) == 0) == odd
        and int(r["batch_size"]) > 1 - odd
    )
    return np.array([b for b, _ in rows]), np.array([t for _, t in rows])


def _plot_likelihood_parity_panels(
    series, n_freq_labels, event_name_labels, present_wfs_set, plots_dir
):
    """Speedup over one CPU core against batch size for the two branches of the grid, the powers
    of two (dashed, open markers) and the odd size just below each (solid, filled markers): one
    panel per representative event, one colour per waveform, as in batch-scaling-likelihood-
    speedup.pdf.
    """
    plt, sns, Line2D, palette = _setup_plot()
    wf_colors = {wf: palette[WF_COLOR_IDX[wf]] for wf in WF_COLOR_IDX}
    present_wfs = [wf for wf in LH_WF_ORDER if wf in present_wfs_set]
    by_key = {(s["display_wf"], s["event_prefix"]): s for s in series}
    events = [e for e in CONDITION_ORDER if e in n_freq_labels]
    styles = {True: {"linestyle": "-"}, False: {"linestyle": "--", "markerfacecolor": "white"}}

    fig, axes = plt.subplots(
        len(events),
        1,
        figsize=_PANEL_FIGSIZE,
        sharex=True,
        sharey=True,
        gridspec_kw={"hspace": 0.12},
    )
    for ax, event in zip(axes, events):
        for wf in present_wfs:
            s = by_key.get((wf, event))
            if s is None:
                continue
            for odd in (True, False):
                bs, tpe = _grid_branch(s["grid"], odd)
                ax.plot(
                    bs,
                    s["cpu_s"] / tpe,
                    color=wf_colors[wf],
                    marker="o",
                    markersize=_PANEL_MARKERSIZE,
                    linewidth=_PANEL_LINEWIDTH,
                    **styles[odd],
                )
        _base_ax(ax)
        ax.set_xlabel("")
        name = event_name_labels[event].split("_")[0]
        ax.text(
            0.02,
            0.92,
            rf"{name} ($N_{{\mathrm{{freq}}}} = {_format_count(n_freq_labels[event])}$)",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=_PANEL_ANNOTATION_FONTSIZE,
        )

    wf_handles = [
        Line2D(
            [0],
            [0],
            color=wf_colors[wf],
            marker="o",
            markersize=_PANEL_MARKERSIZE,
            linewidth=_PANEL_LINEWIDTH,
            label=WF_LABELS[wf],
        )
        for wf in present_wfs
    ]
    branch_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            marker="o",
            markersize=_PANEL_MARKERSIZE,
            linewidth=_PANEL_LINEWIDTH,
            label=label,
            **styles[odd],
        )
        for odd, label in ((True, r"$2^k - 1$"), (False, r"$2^k$"))
    ]
    axes[0].legend(handles=branch_handles, loc="lower right")
    # Waveform legend in one row in the empty band under the curves of the bottom panel
    axes[-1].legend(
        handles=wf_handles, loc="lower center", ncol=3, handlelength=1.8, columnspacing=1.2
    )
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(low, high * _PANEL_HEADROOM)
    axes[0].yaxis.set_major_locator(LogLocator(base=10, numticks=10))
    axes[len(axes) // 2].set_ylabel(r"Speedup over one CPU core")
    axes[-1].set_xlabel(X_LABEL)
    fig.align_ylabels(axes)
    fig.subplots_adjust(top=0.98, bottom=0.09, left=0.13, right=0.97)
    fit_to_page(fig)
    out = plots_dir / "batch-scaling-likelihood-parity.pdf"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


# Entry point


def main():
    from scripts.shared.paths import PAPER_PLOTS_DIR

    parser = argparse.ArgumentParser(description="Plot likelihood speedup and batch-size tuning.")
    parser.add_argument(
        "--results-dir", type=Path, default=BASE_DIR / "outdir/benchmarks/likelihood"
    )
    parser.add_argument("--plots-dir", type=Path, default=PAPER_PLOTS_DIR)
    args = parser.parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    series, n_freq, event_names, present = _collect_likelihood(args.results_dir)
    _plot_likelihood_speedup_panels(series, n_freq, event_names, present, args.plots_dir)
    _plot_likelihood_parity_panels(series, n_freq, event_names, present, args.plots_dir)


if __name__ == "__main__":
    main()
