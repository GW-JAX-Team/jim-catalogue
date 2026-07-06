#!/usr/bin/env python3
"""
Plot batch-scaling benchmark results.

Reads all waveform_*.json and likelihood_*.json from the results directory
and saves throughput, cost, and wall-time PDFs to the plots directory.
The cheapest and most expensive event runs are shown as a shaded band; the
median-cost event run is shown as a line.

Usage:
    python plot_benchmarks.py
    python plot_benchmarks.py --results-dir outdir/benchmarks --plots-dir plots/benchmarks
"""

import json
import argparse
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Consistent color indices across all plots; skip palette index 3.
WF_COLOR_IDX = {
    "IMRPhenomPv2":    0,
    "IMRPhenomXPHM":   1,
    "IMRPhenomXAS":    2,
    "IMRPhenomPv2_PM": 4,
}
WF_LABELS = {
    "IMRPhenomPv2":    "Pv2",
    "IMRPhenomXPHM":   "XPHM",
    "IMRPhenomXAS":    "XAS",
    "IMRPhenomPv2_PM": "Pv2 (PM)",
}
WF_ORDER    = ["IMRPhenomXAS", "IMRPhenomPv2", "IMRPhenomXPHM"]
LH_WF_ORDER = ["IMRPhenomXAS", "IMRPhenomPv2_PM", "IMRPhenomPv2", "IMRPhenomXPHM"]
CONDITION_ORDER = ("cheap", "median", "expensive")
CONDITION_LS = {"cheap": ":", "median": "-", "expensive": "--"}
SAMPLER_BATCH_LINES = (
    ("NS-AW/NSS", 500, ":"),
    ("SMC", 5000, "-."),
)


def _setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.lines import Line2D

    palette = sns.color_palette("colorblind")
    return plt, sns, Line2D, palette


def _save_fig(plt, path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def _base_ax(ax) -> None:
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlabel("Batch size", fontsize=12)


def _norm(arr: np.ndarray) -> np.ndarray:
    return arr / arr[0]


def _metric_values(series: dict, metric: str, normalize: bool) -> np.ndarray:
    y = series[metric]
    return _norm(y) if normalize else y


def _aligned_pair(left: dict, right: dict, metric: str, normalize: bool):
    common_bs = np.intersect1d(left["bs"], right["bs"])
    if common_bs.size == 0:
        return None

    left_values = _metric_values(left, metric, normalize)
    right_values = _metric_values(right, metric, normalize)
    left_by_bs = {int(bs): y for bs, y in zip(left["bs"], left_values)}
    right_by_bs = {int(bs): y for bs, y in zip(right["bs"], right_values)}
    y_left = np.array([left_by_bs[int(bs)] for bs in common_bs])
    y_right = np.array([right_by_bs[int(bs)] for bs in common_bs])
    return common_bs, y_left, y_right


def _plot_condition_bands(
    ax,
    series: list[dict],
    group_key: str,
    condition_key: str,
    group_order: list[str],
    colors: dict,
    metric: str,
    normalize: bool,
) -> None:
    grouped: dict[str, dict[str, dict]] = {}
    for s in series:
        grouped.setdefault(s[group_key], {})[s[condition_key]] = s

    for group in group_order:
        by_condition = grouped.get(group)
        if not by_condition:
            continue

        color = colors.get(group, "gray")
        cheap = by_condition.get("cheap")
        expensive = by_condition.get("expensive")
        median = by_condition.get("median")
        band_plotted = False

        if cheap is not None and expensive is not None:
            aligned = _aligned_pair(cheap, expensive, metric, normalize)
            if aligned is not None:
                bs, y_cheap, y_expensive = aligned
                ax.fill_between(
                    bs,
                    np.minimum(y_cheap, y_expensive),
                    np.maximum(y_cheap, y_expensive),
                    color=color,
                    alpha=0.18,
                    linewidth=0,
                )
                band_plotted = True

        if median is not None:
            ax.plot(
                median["bs"],
                _metric_values(median, metric, normalize),
                CONDITION_LS["median"],
                color=color,
                linewidth=1.8,
            )
        elif not band_plotted:
            for condition in CONDITION_ORDER:
                s = by_condition.get(condition)
                if s is None:
                    continue
                ax.plot(
                    s["bs"],
                    _metric_values(s, metric, normalize),
                    CONDITION_LS[condition],
                    color=color,
                    linewidth=1.2,
                    alpha=0.7,
                )


def _add_sampler_batch_lines(ax) -> None:
    for _label, batch_size, linestyle in SAMPLER_BATCH_LINES:
        ax.axvline(
            batch_size,
            color="0.25",
            linestyle=linestyle,
            linewidth=1.0,
            alpha=0.65,
            zorder=0.5,
        )


def _condition_handles(Line2D, n_freq_labels: dict) -> list:
    handles = []
    if "cheap" in n_freq_labels and "expensive" in n_freq_labels:
        handles.append(
            Line2D(
                [0], [0], color="gray", linewidth=8, alpha=0.18,
                label=(
                    "cheap-expensive band "
                    f"({n_freq_labels['cheap']:,}-{n_freq_labels['expensive']:,} freq)"
                ),
            )
        )
    if "median" in n_freq_labels:
        handles.append(
            Line2D(
                [0], [0], color="gray", linestyle=CONDITION_LS["median"],
                linewidth=2, label=f"median ({n_freq_labels['median']:,} freq)"
            )
        )
    return handles


def _sampler_handles(Line2D) -> list:
    return [
        Line2D(
            [0], [0], color="0.25", linestyle=linestyle, linewidth=1.0,
            label=f"{label} batch={batch_size}"
        )
        for label, batch_size, linestyle in SAMPLER_BATCH_LINES
    ]


def _add_legends(ax, color_handles: list, style_handles: list) -> None:
    if color_handles:
        leg1 = ax.legend(handles=color_handles, loc="upper left", fontsize=8)
        ax.add_artist(leg1)
    if style_handles:
        ax.legend(handles=style_handles, loc="lower right", fontsize=8)


# ---------------------------------------------------------------------------
# Waveform
# ---------------------------------------------------------------------------

def _collect_waveform(results_dir: Path):
    series, n_freq_labels, present_wfs_set = [], {}, set()
    for json_path in sorted(results_dir.glob("waveform_*.json")):
        with open(json_path) as f:
            data = json.load(f)
        res = data.get("results", [])
        if not res:
            continue
        wf_name = data["waveform"]
        freq_key = data["freq_key"]
        n_freq_labels[freq_key] = res[0]["n_freq"]
        present_wfs_set.add(wf_name)
        series.append({
            "wf_name":    wf_name,
            "freq_key":   freq_key,
            "bs":         np.array([r["batch_size"] for r in res]),
            "throughput": np.array([r["throughput_wf_per_s"] for r in res]),
            "tpe_ms":     np.array([r["mean_time_s"] * 1000 / r["batch_size"] for r in res]),
            "time_s":     np.array([r["mean_time_s"] for r in res]),
        })
    return series, n_freq_labels, present_wfs_set


def _plot_waveform_panels(series, n_freq_labels, present_wfs_set, plots_dir, normalize=False):
    plt, sns, Line2D, palette = _setup_plot()

    wf_colors = {wf: palette[WF_COLOR_IDX[wf]] for wf in WF_COLOR_IDX}
    suffix = "_norm" if normalize else ""

    present_wfs = [wf for wf in WF_ORDER if wf in present_wfs_set]
    color_handles = [
        Line2D([0], [0], color=wf_colors[wf], linewidth=2, label=WF_LABELS[wf])
        for wf in present_wfs
    ]
    style_handles = _condition_handles(Line2D, n_freq_labels) + _sampler_handles(Line2D)

    # Throughput
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "wf_name", "freq_key", present_wfs, wf_colors, "throughput", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = "Normalised throughput" if normalize else "Throughput (waveforms/s)"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, style_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_waveform_throughput{suffix}.pdf")

    # Cost
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "wf_name", "freq_key", present_wfs, wf_colors, "tpe_ms", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = "Normalised cost per waveform" if normalize else "Time per waveform (ms)"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, style_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_waveform_cost{suffix}.pdf")

    # Wall time
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "wf_name", "freq_key", present_wfs, wf_colors, "time_s", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = "Wall time / batch-1 wall time" if normalize else "Wall time per batch (s)"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, style_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_waveform_time{suffix}.pdf")


def plot_waveform(results_dir: Path, plots_dir: Path) -> None:
    series, n_freq_labels, present_wfs_set = _collect_waveform(results_dir)
    if not series:
        print("No waveform results found, skipping waveform plot.")
        return
    _plot_waveform_panels(series, n_freq_labels, present_wfs_set, plots_dir, normalize=False)
    _plot_waveform_panels(series, n_freq_labels, present_wfs_set, plots_dir, normalize=True)


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------

def _collect_likelihood(results_dir: Path):
    series, n_freq_labels, present_wfs_set = [], {}, set()
    for json_path in sorted(results_dir.glob("likelihood_*.json")):
        with open(json_path) as f:
            data = json.load(f)
        res = data.get("results", [])
        if not res:
            continue
        event_key  = data["event_key"]
        wf_name    = data["waveform_name"]
        lh_type    = data.get("likelihood_type", 0)
        display_wf = f"{wf_name}_PM" if lh_type == 1 else wf_name
        event_prefix = event_key.split("_")[0]
        n_freq_labels[event_prefix] = res[0]["n_freq"]
        present_wfs_set.add(display_wf)
        series.append({
            "display_wf":   display_wf,
            "event_prefix": event_prefix,
            "bs":           np.array([r["batch_size"] for r in res]),
            "throughput":   np.array([r["throughput_evals_per_s"] for r in res]),
            "tpe_ms":       np.array([r["mean_time_s"] * 1000 / r["batch_size"] for r in res]),
            "time_s":       np.array([r["mean_time_s"] for r in res]),
        })
    return series, n_freq_labels, present_wfs_set


def _plot_likelihood_panels(series, n_freq_labels, present_wfs_set, plots_dir, normalize=False):
    plt, sns, Line2D, palette = _setup_plot()

    wf_colors = {wf: palette[WF_COLOR_IDX[wf]] for wf in WF_COLOR_IDX}
    suffix = "_norm" if normalize else ""

    present_wfs = [wf for wf in LH_WF_ORDER if wf in present_wfs_set]
    color_handles = [
        Line2D([0], [0], color=wf_colors[wf], linewidth=2, label=WF_LABELS[wf])
        for wf in present_wfs
        if wf in wf_colors
    ]
    style_handles = _condition_handles(Line2D, n_freq_labels) + _sampler_handles(Line2D)

    # Throughput
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "display_wf", "event_prefix", present_wfs, wf_colors, "throughput", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = "Normalised throughput" if normalize else "Throughput (evaluations/s)"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, style_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_likelihood_throughput{suffix}.pdf")

    # Cost
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "display_wf", "event_prefix", present_wfs, wf_colors, "tpe_ms", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = "Normalised cost per evaluation" if normalize else "Time per likelihood evaluation (ms)"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, style_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_likelihood_cost{suffix}.pdf")

    # Wall time
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "display_wf", "event_prefix", present_wfs, wf_colors, "time_s", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = "Wall time / batch-1 wall time" if normalize else "Wall time per batch (s)"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, style_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_likelihood_time{suffix}.pdf")


def plot_likelihood(results_dir: Path, plots_dir: Path) -> None:
    series, n_freq_labels, present_wfs_set = _collect_likelihood(results_dir)
    if not series:
        print("No likelihood results found, skipping likelihood plot.")
        return
    _plot_likelihood_panels(series, n_freq_labels, present_wfs_set, plots_dir, normalize=False)
    _plot_likelihood_panels(series, n_freq_labels, present_wfs_set, plots_dir, normalize=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Plot batch-scaling benchmark results")
    parser.add_argument(
        "--results-dir",
        default=str(_REPO_ROOT / "outdir" / "benchmarks"),
        help="Directory containing waveform_*.json and likelihood_*.json",
    )
    parser.add_argument(
        "--plots-dir",
        default=str(_REPO_ROOT / "plots" / "benchmarks"),
        help="Directory to save PDF plots",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(exist_ok=True, parents=True)

    plot_waveform(results_dir, plots_dir)
    plot_likelihood(results_dir, plots_dir)


if __name__ == "__main__":
    main()
