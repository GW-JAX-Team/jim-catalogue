#!/usr/bin/env python3
"""
Parallelism analysis: effective GPU parallelism across waveforms and samplers.

Plots saved to plots/parallelism/:

  M_by_waveform.pdf
      Violin of T_GPU / N_evals / tau_CPU per (waveform, sampler).

  speedup_decomposition_wf_{WF}.pdf  (4 plots, one per waveform)
      2D scatter: X = evaluation count ratio N_dynesty / N_JAX,
                  Y = per-evaluation efficiency (T/N)_dynesty / (T/N)_JAX.
      All samplers shown with different colours.

  speedup_decomposition_smp_{SMP}.pdf  (4 plots, one per sampler)
      Same axes; all waveforms shown with different colours.

Usage:
    python plot_parallelism.py
"""

import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from common import (
    WAVEFORMS,
    SAMPLER_RUN_IDS,
    BASE_DIR,
    COLORS,
    SAMPLER_NAMES,
    load_sampler_data,
    load_bilby_data,
    load_bilby_single_eval_times,
    get_common_events,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

DPI = 150

WF_LABELS = {
    "IMRPhenomXAS":    "XAS",
    "IMRPhenomPv2":    "Pv2",
    "IMRPhenomPv2_PM": "Pv2 (PM)",
    "IMRPhenomXPHM":   "XPHM",
}
WF_ORDER = ["IMRPhenomXAS", "IMRPhenomPv2_PM", "IMRPhenomPv2", "IMRPhenomXPHM"]
WF_FNAME = {
    "IMRPhenomXAS":    "XAS",
    "IMRPhenomPv2":    "Pv2",
    "IMRPhenomPv2_PM": "Pv2PM",
    "IMRPhenomXPHM":   "XPHM",
}
SAMPLER_ORDER = list(SAMPLER_RUN_IDS.keys())
SAMPLER_FNAME = {
    "flowmc":         "flowmc",
    "blackjax-ns-aw": "ns-aw",
    "blackjax-smc":   "smc",
    "blackjax-nss":   "nss",
}

_sns_palette = sns.color_palette("colorblind")
WF_COLORS = {
    "IMRPhenomXAS":    _sns_palette[2],
    "IMRPhenomPv2":    _sns_palette[0],
    "IMRPhenomPv2_PM": _sns_palette[4],
    "IMRPhenomXPHM":   _sns_palette[1],
}

_DECOMP_XLABEL = r"Evaluation count ratio $\;N_\mathrm{JAX} / N_\mathrm{dynesty}$"
_DECOMP_YLABEL = r"Per-evaluation cost ratio $\;(T/N)_\mathrm{JAX} / (T/N)_\mathrm{dynesty}$"


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def _load_smc_batch_size(base_dir: Path, waveform: str, run_id: str, event: str) -> int:
    """Return the actual SMC batch size used for one event.

    Stored as 'batch_size' in metadata; 0 means OOM was not triggered and
    the full n_particles was used.
    """
    meta_path = base_dir / "outdir" / waveform / "blackjax-smc" / run_id / event / "metadata.json"
    if not meta_path.exists():
        return 0
    with open(meta_path) as f:
        meta = json.load(f)
    bs = meta.get("batch_size", 0)
    n_particles = meta.get("n_particles", 5000)
    return n_particles if bs == 0 else bs


def collect_data(base_dir: Path, waveforms: list, sampler_run_ids: dict) -> pd.DataFrame:
    """Load all runs and compute M and speedup decomposition per record.

    Columns:
      waveform, wf_label, sampler, event
      M             T_GPU / N_evals / tau_CPU
      M_bilby       same quantity for dynesty on CPU
      speedup       T_bilby / T_JAX
      eval_ratio    N_bilby / N_JAX
      per_eval_ratio M_bilby / M  (= speedup / eval_ratio, exact)
      smc_batch_size actual SMC batch used (NaN for other samplers)
    """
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
            run_id = sampler_run_ids[sampler]
            for event in common_events:
                if not data.passed.get(event, True):
                    continue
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
                    "waveform":       waveform,
                    "wf_label":       WF_LABELS.get(waveform, waveform),
                    "sampler":        sampler,
                    "event":          event,
                    "M":              M,
                    "smc_batch_size": np.nan,
                }

                if sampler == "blackjax-smc":
                    rec["smc_batch_size"] = float(
                        _load_smc_batch_size(base_dir, waveform, run_id, event)
                    )

                if event in bilby_data.runtime_minutes and event in bilby_data.n_likelihood_evals:
                    t_bilby = bilby_data.runtime_minutes[event] * 60.0
                    n_bilby = bilby_data.n_likelihood_evals[event]
                    if t_bilby > 0 and n_bilby > 0:
                        M_bilby = t_bilby / n_bilby / tau[event]
                        rec.update({
                            "M_bilby":        M_bilby,
                            "speedup":        t_bilby / t_sec,
                            "eval_ratio":     n_bilby / n_evals,
                            "per_eval_ratio": M_bilby / M,
                        })

                records.append(rec)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Plot 1: violin by waveform
# ---------------------------------------------------------------------------

def plot_M_violin(df: pd.DataFrame, plots_dir: Path) -> None:
    """Violin plot of T_GPU / N_evals / tau_CPU grouped by waveform, coloured by sampler."""
    from scipy.stats import gaussian_kde

    wf_order  = [WF_LABELS[w] for w in WF_ORDER if w in df["waveform"].values]
    smp_order = [s for s in SAMPLER_ORDER if s in df["sampler"].values]
    n_smp = len(smp_order)

    group_width = 0.72
    slot = group_width / n_smp

    fig, ax = plt.subplots(figsize=(max(6, len(wf_order) * 2.0), 5))

    for i, wf_label in enumerate(wf_order):
        for j, sampler in enumerate(smp_order):
            mask = (df["wf_label"] == wf_label) & (df["sampler"] == sampler)
            vals_raw = df.loc[mask, "M"].dropna().values
            if len(vals_raw) == 0:
                continue
            vals_log = np.log10(vals_raw)  # KDE in log space for symmetric density

            x_ctr = i + (j - (n_smp - 1) / 2.0) * slot

            if len(vals_log) >= 5:
                kde = gaussian_kde(vals_log, bw_method="scott")
                y_grid_log = np.linspace(vals_log.min() - 0.05, vals_log.max() + 0.05, 300)
                density = kde(y_grid_log)
                density = density / density.max() * slot * 0.44
                ax.fill_betweenx(10 ** y_grid_log, x_ctr - density, x_ctr + density,
                                 alpha=0.35, color=COLORS[sampler])

            med = 10 ** np.median(vals_log)
            ax.hlines(med, x_ctr - slot * 0.28, x_ctr + slot * 0.28,
                      colors=COLORS[sampler], linewidth=2.2, zorder=4)

    ax.set_yscale("log")
    ax.set_xticks(range(len(wf_order)))
    ax.set_xticklabels(wf_order, fontsize=12)
    ax.set_xlabel("Waveform", fontsize=12)
    ax.set_ylabel(
        r"$T_\mathrm{GPU} \;/\; N_\mathrm{evals} \;/\; \tau_\mathrm{CPU}$",
        fontsize=12,
    )
    ax.grid(True, alpha=0.25, axis="y", linestyle="--")

    n_per_sampler = df.groupby("sampler").size().to_dict()
    legend_handles = [
        Line2D([0], [0], color=COLORS[s], linewidth=2.5,
               label=f"{SAMPLER_NAMES[s]} (N={n_per_sampler.get(s, 0)})")
        for s in smp_order
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9)

    fig.tight_layout()
    out = plots_dir / "parallelism_by_waveform.pdf"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Plots 2a / 2b: speedup decomposition
# ---------------------------------------------------------------------------

def _draw_reference_lines(ax, all_x: pd.Series, all_y: pd.Series):
    """Draw reference lines at x=1 and y=1 and return axis limits."""
    x_lo = 10 ** (np.log10(all_x.min()) - 0.4)
    x_hi = 10 ** (np.log10(all_x.max()) + 0.4)
    y_lo = 10 ** (np.log10(all_y.min()) - 0.4)
    y_hi = 10 ** (np.log10(all_y.max()) + 0.4)
    ax.axvline(1, color="k", lw=0.8, linestyle="--", alpha=0.4)
    ax.axhline(1, color="k", lw=0.8, linestyle="--", alpha=0.4)
    return x_lo, x_hi, y_lo, y_hi


def _decomp_ax_style(ax, x_lo, x_hi, y_lo, y_hi):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel(_DECOMP_XLABEL, fontsize=11)
    ax.set_ylabel(_DECOMP_YLABEL, fontsize=11)
    ax.grid(True, alpha=0.25, which="both", linestyle="--")


def plot_speedup_by_waveform(df: pd.DataFrame, plots_dir: Path) -> None:
    """One decomposition scatter per waveform; points coloured by sampler."""
    df_dec = df.dropna(subset=["eval_ratio", "per_eval_ratio"])
    all_x = 1.0 / df_dec["eval_ratio"]
    all_y = 1.0 / df_dec["per_eval_ratio"]
    smp_present = [s for s in SAMPLER_ORDER if s in df_dec["sampler"].values]

    for waveform in WF_ORDER:
        sub_wf = df_dec[df_dec["waveform"] == waveform]
        if sub_wf.empty:
            continue

        n_per_sampler = sub_wf.groupby("sampler").size().to_dict()
        legend_handles = [
            Line2D([0], [0], color=COLORS[s], marker="o", linewidth=0,
                   markersize=7, markeredgewidth=0,
                   label=f"{SAMPLER_NAMES[s]} (N={n_per_sampler.get(s, 0)})")
            for s in smp_present
        ]

        fig, ax = plt.subplots(figsize=(7, 6))
        for sampler in smp_present:
            sub = sub_wf[sub_wf["sampler"] == sampler]
            if sub.empty:
                continue
            ax.scatter(1.0 / sub["eval_ratio"], 1.0 / sub["per_eval_ratio"],
                       color=COLORS[sampler], s=35, alpha=0.6, linewidths=0)

        x_lo, x_hi, y_lo, y_hi = _draw_reference_lines(ax, all_x, all_y)
        _decomp_ax_style(ax, x_lo, x_hi, y_lo, y_hi)
        ax.set_title(WF_LABELS[waveform], fontsize=12)
        ax.legend(handles=legend_handles, loc="upper left", fontsize=9)

        fig.tight_layout()
        out = plots_dir / f"speedup_decomposition_wf_{WF_FNAME[waveform]}.pdf"
        plt.savefig(out, dpi=DPI, bbox_inches="tight")
        plt.close()
        print(f"Saved {out}")


def plot_speedup_by_sampler(df: pd.DataFrame, plots_dir: Path) -> None:
    """One decomposition scatter per sampler; points coloured by waveform."""
    df_dec = df.dropna(subset=["eval_ratio", "per_eval_ratio"])
    all_x = 1.0 / df_dec["eval_ratio"]
    all_y = 1.0 / df_dec["per_eval_ratio"]
    wf_present = [w for w in WF_ORDER if w in df_dec["waveform"].values]

    for sampler in SAMPLER_ORDER:
        sub_smp = df_dec[df_dec["sampler"] == sampler]
        if sub_smp.empty:
            continue

        n_per_waveform = sub_smp.groupby("waveform").size().to_dict()
        legend_handles = [
            Line2D([0], [0], color=WF_COLORS[w], marker="o", linewidth=0,
                   markersize=7, markeredgewidth=0,
                   label=f"{WF_LABELS[w]} (N={n_per_waveform.get(w, 0)})")
            for w in wf_present
        ]

        fig, ax = plt.subplots(figsize=(7, 6))
        for waveform in wf_present:
            sub = sub_smp[sub_smp["waveform"] == waveform]
            if sub.empty:
                continue
            ax.scatter(1.0 / sub["eval_ratio"], 1.0 / sub["per_eval_ratio"],
                       color=WF_COLORS[waveform], s=35, alpha=0.6, linewidths=0)

        x_lo, x_hi, y_lo, y_hi = _draw_reference_lines(ax, all_x, all_y)
        _decomp_ax_style(ax, x_lo, x_hi, y_lo, y_hi)
        ax.set_title(SAMPLER_NAMES[sampler], fontsize=12)
        ax.legend(handles=legend_handles, loc="upper left", fontsize=9)

        fig.tight_layout()
        out = plots_dir / f"speedup_decomposition_smp_{SAMPLER_FNAME[sampler]}.pdf"
        plt.savefig(out, dpi=DPI, bbox_inches="tight")
        plt.close()
        print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    base_dir  = BASE_DIR
    plots_dir = base_dir / "plots" / "parallelism"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = collect_data(base_dir, WAVEFORMS, SAMPLER_RUN_IDS)
    if df.empty:
        print("No data found — check that outdir has sampler runs and bilby τ logs.")
        return
    print(f"  {len(df)} records: "
          f"{df['waveform'].nunique()} waveforms × "
          f"{df['sampler'].nunique()} samplers × "
          f"~{df['event'].nunique()} events")

    print("\nGenerating violin plot...")
    plot_M_violin(df, plots_dir)

    print("\nGenerating speedup decomposition — by waveform (4 plots)...")
    plot_speedup_by_waveform(df, plots_dir)

    print("\nGenerating speedup decomposition — by sampler (4 plots)...")
    plot_speedup_by_sampler(df, plots_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
