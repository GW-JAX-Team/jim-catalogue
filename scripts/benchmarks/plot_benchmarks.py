#!/usr/bin/env python3
"""
Plot batch-scaling benchmark results.

Reads all waveform_*.json and likelihood_*.json from the results directory
and saves PDFs to the plots directory.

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
        })
    return series, n_freq_labels, present_wfs_set


def _plot_waveform_panels(series, n_freq_labels, present_wfs_set, plots_dir, normalize=False):
    plt, sns, Line2D, palette = _setup_plot()

    wf_colors = {wf: palette[WF_COLOR_IDX[wf]] for wf in WF_COLOR_IDX}
    freq_ls = {"cheap": "-", "expensive": "--"}
    suffix = "_norm" if normalize else ""

    present_wfs = [wf for wf in WF_ORDER if wf in present_wfs_set]
    color_handles = [
        Line2D([0], [0], color=wf_colors[wf], linewidth=2, label=WF_LABELS[wf])
        for wf in present_wfs
    ]
    ls_handles = [
        Line2D([0], [0], color="gray", linestyle=freq_ls[fk], linewidth=2,
               label=f"$n_{{\\rm freq}}$ = {n_freq_labels[fk]:,}")
        for fk in ("cheap", "expensive")
        if fk in n_freq_labels
    ]

    # Throughput
    fig, ax = plt.subplots(figsize=(6, 5))
    for s in series:
        y = _norm(s["throughput"]) if normalize else s["throughput"]
        ax.plot(s["bs"], y, freq_ls.get(s["freq_key"], "-"),
                color=wf_colors.get(s["wf_name"], "gray"), linewidth=1.5)
    _base_ax(ax)
    ylabel = "Normalised throughput" if normalize else "Throughput (waveforms/s)"
    ax.set_ylabel(ylabel, fontsize=12)
    leg1 = ax.legend(handles=color_handles, loc="upper left", fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=ls_handles, loc="lower right", fontsize=8)
    _save_fig(plt, plots_dir / f"batch_scaling_waveform_throughput{suffix}.pdf")

    # Cost
    fig, ax = plt.subplots(figsize=(6, 5))
    for s in series:
        y = _norm(s["tpe_ms"]) if normalize else s["tpe_ms"]
        ax.plot(s["bs"], y, freq_ls.get(s["freq_key"], "-"),
                color=wf_colors.get(s["wf_name"], "gray"), linewidth=1.5)
    _base_ax(ax)
    ylabel = "Normalised cost per waveform" if normalize else "Time per waveform (ms)"
    ax.set_ylabel(ylabel, fontsize=12)
    leg1 = ax.legend(handles=color_handles, loc="upper right", fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=ls_handles, loc="lower right", fontsize=8)
    _save_fig(plt, plots_dir / f"batch_scaling_waveform_cost{suffix}.pdf")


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
        })
    return series, n_freq_labels, present_wfs_set


def _plot_likelihood_panels(series, n_freq_labels, present_wfs_set, plots_dir, normalize=False):
    plt, sns, Line2D, palette = _setup_plot()

    wf_colors = {wf: palette[WF_COLOR_IDX[wf]] for wf in WF_COLOR_IDX}
    event_ls = {"cheap": "-", "expensive": "--"}
    suffix = "_norm" if normalize else ""

    present_wfs = [wf for wf in LH_WF_ORDER if wf in present_wfs_set]
    color_handles = [
        Line2D([0], [0], color=wf_colors[wf], linewidth=2, label=WF_LABELS[wf])
        for wf in present_wfs
        if wf in wf_colors
    ]
    ls_handles = [
        Line2D([0], [0], color="gray", linestyle=event_ls[ep], linewidth=2,
               label=f"$n_{{\\rm freq}}$ = {n_freq_labels[ep]:,}")
        for ep in ("cheap", "expensive")
        if ep in n_freq_labels
    ]

    # Throughput
    fig, ax = plt.subplots(figsize=(6, 5))
    for s in series:
        y = _norm(s["throughput"]) if normalize else s["throughput"]
        ax.plot(s["bs"], y, event_ls.get(s["event_prefix"], "-"),
                color=wf_colors.get(s["display_wf"], "gray"), linewidth=1.5)
    _base_ax(ax)
    ylabel = "Normalised throughput" if normalize else "Throughput (evaluations/s)"
    ax.set_ylabel(ylabel, fontsize=12)
    leg1 = ax.legend(handles=color_handles, loc="upper left", fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=ls_handles, loc="lower right", fontsize=8)
    _save_fig(plt, plots_dir / f"batch_scaling_likelihood_throughput{suffix}.pdf")

    # Cost
    fig, ax = plt.subplots(figsize=(6, 5))
    for s in series:
        y = _norm(s["tpe_ms"]) if normalize else s["tpe_ms"]
        ax.plot(s["bs"], y, event_ls.get(s["event_prefix"], "-"),
                color=wf_colors.get(s["display_wf"], "gray"), linewidth=1.5)
    _base_ax(ax)
    ylabel = "Normalised cost per evaluation" if normalize else "Time per likelihood evaluation (ms)"
    ax.set_ylabel(ylabel, fontsize=12)
    leg1 = ax.legend(handles=color_handles, loc="upper right", fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=ls_handles, loc="lower right", fontsize=8)
    _save_fig(plt, plots_dir / f"batch_scaling_likelihood_cost{suffix}.pdf")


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
