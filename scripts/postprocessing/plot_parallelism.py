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
from curved_text import curved_text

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

# Fixed axis limits shared across every speedup-decomposition plot (by
# waveform and by sampler alike — both groupings are drawn from the same
# pooled dataset, so one shared range applies to all 8 plots). Computed once
# from the full dataset's min/max eval_ratio and per_eval_ratio, with 0.4 dex
# of padding on each side, then hardcoded: the underlying run data is final
# and won't change, and a fixed range keeps all plots directly comparable.
_DECOMP_XLIM = (0.1282, 57.62)
_DECOMP_YLIM = (0.0036862941589315703, 1.152679871788715)


def _draw_reference_lines(ax):
    """Draw reference lines at x=1 and y=1."""
    ax.axvline(1, color="k", lw=0.8, linestyle="--", alpha=0.4)
    ax.axhline(1, color="k", lw=0.8, linestyle="--", alpha=0.4)


def _decomp_ax_style(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*_DECOMP_XLIM)
    ax.set_ylim(*_DECOMP_YLIM)
    ax.set_xlabel(_DECOMP_XLABEL, fontsize=11)
    ax.set_ylabel(_DECOMP_YLABEL, fontsize=11)
    ax.grid(True, alpha=0.25, which="both", linestyle="--")


def _draw_speedup_lines(ax):
    """Draw diagonal lines of constant total runtime ratio T_JAX / T_dynesty.

    x = N_JAX / N_dynesty and y = (T/N)_JAX / (T/N)_dynesty (see module
    docstring), so their *product* is exactly the total runtime ratio:
        x * y = (N_JAX/N_dynesty) * (T_JAX/N_JAX) / (T_dynesty/N_dynesty)
              = T_JAX / T_dynesty
    A line of constant x*y = n therefore marks "Jim took n times as long as
    dynesty" (n < 1 is a speedup); on log-log axes it's a straight line of
    slope -1. One line is drawn per decade spanning the visible x*y range.
    Each segment's endpoints are the exact analytic intersection of y = n/x
    with the axes box, so every line reaches all the way to the plot edge.
    Labels are anchored at the highest-x point still in view (curved-text),
    following the line's actual on-screen angle under log-log scaling.
    """
    x_lo, x_hi = _DECOMP_XLIM
    y_lo, y_hi = _DECOMP_YLIM
    n_lo = x_lo * y_lo
    n_hi = x_hi * y_hi
    log_lo = np.floor(np.log10(n_lo))
    log_hi = np.ceil(np.log10(n_hi))
    n_values = 10 ** np.arange(log_lo, log_hi + 1e-9, 1.0)

    for n in n_values:
        # y = n/x is monotonically decreasing, so it enters the box through
        # its left edge (x_lo) or top edge (n/y_hi), whichever is reached
        # first, and exits through its right edge (x_hi) or bottom edge
        # (n/y_lo), whichever is reached first.
        x_start = max(x_lo, n / y_hi)
        x_end = min(x_hi, n / y_lo)
        if x_start >= x_end:
            continue
        x_seg = np.geomspace(x_start, x_end, 20)
        y_seg = n / x_seg
        ax.plot(x_seg, y_seg, color="gray", lw=0.8, linestyle=":",
                 alpha=0.6, zorder=1)
        # Anchor the label's end near the highest-x point still in view
        # (x_seg is ordered low-to-high), rather than the segment midpoint,
        # which tends to land on top of the scatter points. pos=0.90 (not
        # 1.0) leaves a small margin so the label sits inside the axes
        # instead of exactly on its edge: clip_on=False avoids clipping there
        # but makes savefig(bbox_inches="tight") hang trying to size the
        # figure around an effectively unbounded text extent.
        curved_text(ax, x_seg, y_seg, f"{n:g}" + r"$\times$",
                    pos=0.90, anchor="end", offset=5.0,
                    color="gray", fontsize=6.5, zorder=3)


def plot_speedup_by_waveform(df: pd.DataFrame, plots_dir: Path) -> None:
    """One decomposition scatter per waveform; points coloured by sampler."""
    df_dec = df.dropna(subset=["eval_ratio", "per_eval_ratio"])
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

        _draw_reference_lines(ax)
        _decomp_ax_style(ax)
        _draw_speedup_lines(ax)
        ax.set_title(WF_LABELS[waveform], fontsize=12)
        ax.legend(handles=legend_handles, loc="upper right", fontsize=9)

        fig.tight_layout()
        out = plots_dir / f"speedup_decomposition_wf_{WF_FNAME[waveform]}.pdf"
        plt.savefig(out, dpi=DPI, bbox_inches="tight")
        plt.close()
        print(f"Saved {out}")


def plot_speedup_by_sampler(df: pd.DataFrame, plots_dir: Path) -> None:
    """One decomposition scatter per sampler; points coloured by waveform."""
    df_dec = df.dropna(subset=["eval_ratio", "per_eval_ratio"])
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

        _draw_reference_lines(ax)
        _decomp_ax_style(ax)
        _draw_speedup_lines(ax)
        ax.set_title(SAMPLER_NAMES[sampler], fontsize=12)
        ax.legend(handles=legend_handles, loc="upper right", fontsize=9)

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
