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
CONDITION_MS    = {"cheap": 5, "median": 3, "expensive": 5}
CONDITION_ALPHA = {"cheap": 0.65, "median": 1.0, "expensive": 0.65}
SAMPLER_BATCH_LINES = (
    ("NS",  500,  ":"),
    ("SMC", 5000, "-."),
)


def _get_condition_markers(metric: str) -> dict:
    """Triangle tips always point toward the median.
    Throughput is higher-is-better: cheap sits above the median (tip down),
    expensive sits below (tip up).  Time/cost are lower-is-better: reversed.
    """
    if metric == "throughput":
        return {"cheap": "v", "median": "o", "expensive": "^"}
    return {"cheap": "^", "median": "o", "expensive": "v"}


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
    ax.set_xlabel(r"$N_{\mathrm{batch}}$", fontsize=12)
    ax.set_xlim(1, 2**13)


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

        markers = _get_condition_markers(metric)
        for condition in CONDITION_ORDER:
            s = by_condition.get(condition)
            if s is None:
                continue
            vals = _metric_values(s, metric, normalize)
            if condition == "median":
                ax.plot(
                    s["bs"], vals,
                    linestyle="-", color=color,
                    linewidth=0.8, alpha=0.6, zorder=0.9,
                )
            ax.plot(
                s["bs"], vals,
                linestyle="none",
                marker=markers[condition],
                markersize=CONDITION_MS[condition],
                color=color,
                alpha=CONDITION_ALPHA[condition],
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


def _condition_handles(Line2D, n_freq_labels: dict, event_name_labels: dict, markers: dict) -> list:
    handles = []
    for condition in CONDITION_ORDER:
        if condition not in n_freq_labels:
            continue
        event = event_name_labels.get(condition, condition)
        short_name = event.split("_")[0]
        n_freq = n_freq_labels[condition]
        handles.append(
            Line2D(
                [0], [0],
                linestyle="none",
                marker=markers[condition],
                markersize=CONDITION_MS[condition] + 1,
                color="gray",
                alpha=CONDITION_ALPHA[condition],
                label=fr"$N_{{\mathrm{{freq}}}} = {n_freq:,}$",
            )
        )
    return handles


def _sampler_handles(Line2D) -> list:
    return [
        Line2D(
            [0], [0], color="0.25", linestyle=linestyle, linewidth=1.0,
            label=fr"Optimal $N_{{\mathrm{{batch}}}}$ ({label})",
        )
        for label, batch_size, linestyle in SAMPLER_BATCH_LINES
    ]


def _add_legends(ax, color_handles: list, condition_handles: list, sampler_handles: list) -> None:
    import matplotlib.lines as _mlines
    blank = _mlines.Line2D([], [], alpha=0, label=" ")
    all_handles = color_handles + [blank] + condition_handles + [blank] + sampler_handles
    ax.legend(handles=all_handles, loc="best", fontsize=8)


# ---------------------------------------------------------------------------
# Waveform
# ---------------------------------------------------------------------------

def _collect_waveform(results_dir: Path):
    series, n_freq_labels, event_name_labels, present_wfs_set = [], {}, {}, set()
    for json_path in sorted(results_dir.glob("waveform_*.json")):
        with open(json_path) as f:
            data = json.load(f)
        res = data.get("results", [])
        if not res:
            continue
        wf_name = data["waveform"]
        freq_key = data["freq_key"]
        n_freq_labels[freq_key] = res[0]["n_freq"]
        event_name_labels[freq_key] = data["freq_config"]["event"]
        present_wfs_set.add(wf_name)
        series.append({
            "wf_name":    wf_name,
            "freq_key":   freq_key,
            "bs":         np.array([r["batch_size"] for r in res]),
            "throughput": np.array([r["throughput_wf_per_s"] for r in res]),
            "tpe_ms":     np.array([r["mean_time_s"] * 1000 / r["batch_size"] for r in res]),
            "time_s":     np.array([r["mean_time_s"] for r in res]),
        })
    return series, n_freq_labels, event_name_labels, present_wfs_set


def _plot_waveform_panels(series, n_freq_labels, event_name_labels, present_wfs_set, plots_dir, normalize=False):
    plt, sns, Line2D, palette = _setup_plot()

    wf_colors = {wf: palette[WF_COLOR_IDX[wf]] for wf in WF_COLOR_IDX}
    suffix = "_norm" if normalize else ""

    present_wfs = [wf for wf in WF_ORDER if wf in present_wfs_set]
    color_handles = [
        Line2D([0], [0], color=wf_colors[wf], linestyle="none",
               marker="o", markersize=6, label=WF_LABELS[wf])
        for wf in present_wfs
    ]
    sampler_handles = _sampler_handles(Line2D)

    # Throughput
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "wf_name", "freq_key", present_wfs, wf_colors, "throughput", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = r"Normalised throughput" if normalize else r"Throughput [$\mathrm{wf\,s^{-1}}$]"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, _condition_handles(Line2D, n_freq_labels, event_name_labels, _get_condition_markers("throughput")), sampler_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_waveform_throughput{suffix}.pdf")

    # Cost
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "wf_name", "freq_key", present_wfs, wf_colors, "tpe_ms", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = r"Normalised time per waveform" if normalize else r"Time per waveform [$\mathrm{ms}$]"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, _condition_handles(Line2D, n_freq_labels, event_name_labels, _get_condition_markers("tpe_ms")), sampler_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_waveform_cost{suffix}.pdf")

    # Wall time
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "wf_name", "freq_key", present_wfs, wf_colors, "time_s", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = r"$T_{\mathrm{batch}} \;/\; T_{\mathrm{single}}$" if normalize else r"Wall-clock time [$\mathrm{s}$]"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, _condition_handles(Line2D, n_freq_labels, event_name_labels, _get_condition_markers("time_s")), sampler_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_waveform_time{suffix}.pdf")


def plot_waveform(results_dir: Path, plots_dir: Path) -> None:
    series, n_freq_labels, event_name_labels, present_wfs_set = _collect_waveform(results_dir)
    if not series:
        print("No waveform results found, skipping waveform plot.")
        return
    _plot_waveform_panels(series, n_freq_labels, event_name_labels, present_wfs_set, plots_dir, normalize=False)
    _plot_waveform_panels(series, n_freq_labels, event_name_labels, present_wfs_set, plots_dir, normalize=True)


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------

def _collect_likelihood(results_dir: Path):
    series, n_freq_labels, event_name_labels, present_wfs_set = [], {}, {}, set()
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
        event_name_labels[event_prefix] = data["event_name"]
        present_wfs_set.add(display_wf)
        series.append({
            "display_wf":   display_wf,
            "event_prefix": event_prefix,
            "bs":           np.array([r["batch_size"] for r in res]),
            "throughput":   np.array([r["throughput_evals_per_s"] for r in res]),
            "tpe_ms":       np.array([r["mean_time_s"] * 1000 / r["batch_size"] for r in res]),
            "time_s":       np.array([r["mean_time_s"] for r in res]),
        })
    return series, n_freq_labels, event_name_labels, present_wfs_set


def _plot_likelihood_panels(series, n_freq_labels, event_name_labels, present_wfs_set, plots_dir, normalize=False):
    plt, sns, Line2D, palette = _setup_plot()

    wf_colors = {wf: palette[WF_COLOR_IDX[wf]] for wf in WF_COLOR_IDX}
    suffix = "_norm" if normalize else ""

    present_wfs = [wf for wf in LH_WF_ORDER if wf in present_wfs_set]
    color_handles = [
        Line2D([0], [0], color=wf_colors[wf], linestyle="none",
               marker="o", markersize=6, label=WF_LABELS[wf])
        for wf in present_wfs
        if wf in wf_colors
    ]
    sampler_handles = _sampler_handles(Line2D)

    # Throughput
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "display_wf", "event_prefix", present_wfs, wf_colors, "throughput", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = r"Normalised throughput" if normalize else r"Throughput [$\mathrm{eval\,s^{-1}}$]"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, _condition_handles(Line2D, n_freq_labels, event_name_labels, _get_condition_markers("throughput")), sampler_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_likelihood_throughput{suffix}.pdf")

    # Cost
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "display_wf", "event_prefix", present_wfs, wf_colors, "tpe_ms", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = r"Normalised time per evaluation" if normalize else r"Time per evaluation [$\mathrm{ms}$]"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, _condition_handles(Line2D, n_freq_labels, event_name_labels, _get_condition_markers("tpe_ms")), sampler_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_likelihood_cost{suffix}.pdf")

    # Wall time
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_condition_bands(
        ax, series, "display_wf", "event_prefix", present_wfs, wf_colors, "time_s", normalize
    )
    _base_ax(ax)
    _add_sampler_batch_lines(ax)
    ylabel = r"$T_{\mathrm{batch}} \;/\; T_{\mathrm{single}}$" if normalize else r"Wall-clock time [$\mathrm{s}$]"
    ax.set_ylabel(ylabel, fontsize=12)
    _add_legends(ax, color_handles, _condition_handles(Line2D, n_freq_labels, event_name_labels, _get_condition_markers("time_s")), sampler_handles)
    _save_fig(plt, plots_dir / f"batch_scaling_likelihood_time{suffix}.pdf")


def plot_likelihood(results_dir: Path, plots_dir: Path) -> None:
    series, n_freq_labels, event_name_labels, present_wfs_set = _collect_likelihood(results_dir)
    if not series:
        print("No likelihood results found, skipping likelihood plot.")
        return
    _plot_likelihood_panels(series, n_freq_labels, event_name_labels, present_wfs_set, plots_dir, normalize=False)
    _plot_likelihood_panels(series, n_freq_labels, event_name_labels, present_wfs_set, plots_dir, normalize=True)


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
