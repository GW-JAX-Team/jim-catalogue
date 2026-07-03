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
    apply_prd_style,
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
apply_prd_style()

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

_DECOMP_XLABEL = r"$N_\mathrm{eval}^\textsc{Jim} / N_\mathrm{eval}^\textsc{dynesty}$"
_DECOMP_YLABEL = r"$(T_\mathrm{total}/N_\mathrm{eval})^\textsc{Jim} / (T_\mathrm{total}/N_\mathrm{eval})^\textsc{dynesty}$"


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

    legend_handles = [
        Line2D([0], [0], color=COLORS[s], linewidth=2.5, label=SAMPLER_NAMES[s])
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

# Per-plot tuning knobs: x/y axis limits and diagonal speedup-line label
# placement, one set per scatter plot (4 "by waveform" + 4 "by sampler").
# Each plot's data spread is different, so these are hand-tuned rather than
# derived automatically — edit the numbers below directly.
#
#   xlim, ylim:   axes limits, passed straight to ax.set_xlim/set_ylim.
#   label_pos:    curved_text's `pos` — where along each diagonal line
#                 (0=start, 1=end) its label is anchored.
#   label_offset: curved_text's `offset` — perpendicular distance (points)
#                 from the line to the label.
_DEFAULT_DECOMP_PARAMS = dict(
    xlim=(0.1282, 57.62),
    ylim=(0.0036862941589315703, 1.152679871788715),
    label_pos=0.90,
    label_offset=5.0,
)
_DECOMP_PARAMS = {
    # Each entry is its own dict (not a shared reference to
    # _DEFAULT_DECOMP_PARAMS) — mutating one via `dict.update()` would
    # otherwise silently mutate every other entry too, since they'd all be
    # the *same* object. To override a value for one plot, merge on top of
    # the defaults, e.g.:
    #   "wf_XPHM": {**_DEFAULT_DECOMP_PARAMS, "xlim": (0.3, 10), "ylim": (0.02, 0.5)},
    "wf_XAS":     dict(_DEFAULT_DECOMP_PARAMS),
    "wf_Pv2PM":   dict(_DEFAULT_DECOMP_PARAMS),
    "wf_Pv2":     dict(_DEFAULT_DECOMP_PARAMS),
    "wf_XPHM":    {**_DEFAULT_DECOMP_PARAMS, "xlim": (0.3, 10), "ylim": (0.008, 1.1), "label_pos": 0.5},
    "smp_flowmc": dict(_DEFAULT_DECOMP_PARAMS),
    "smp_ns-aw":  dict(_DEFAULT_DECOMP_PARAMS),
    "smp_smc":    dict(_DEFAULT_DECOMP_PARAMS),
    "smp_nss":    dict(_DEFAULT_DECOMP_PARAMS),
    "custom":     {**_DEFAULT_DECOMP_PARAMS, "xlim": (0.3, 10), "ylim": (0.008, 1.1), "label_pos": 0.5},
}

# Hand-picked (waveform, sampler) pairs to overlay on the custom
# decomposition plot — edit this list to choose the combination. Colour
# encodes sampler (same COLORS mapping as every other plot); marker shape
# encodes waveform, assigned from _CUSTOM_WF_MARKERS below in WF_ORDER.
CUSTOM_COMBOS = [
    ("IMRPhenomXAS",    "blackjax-ns-aw"),
    ("IMRPhenomXAS",    "blackjax-smc"),
    ("IMRPhenomPv2",    "blackjax-ns-aw"),
    ("IMRPhenomPv2",    "blackjax-smc"),
    ("IMRPhenomXPHM",   "blackjax-ns-aw"),
    ("IMRPhenomXPHM",    "blackjax-smc"),
]

# Unfilled marker shapes for the custom plot's waveforms, in priority
# order: open circle and open triangle first (most legible), then cross,
# then open diamond. Assigned positionally by each waveform's place in
# WF_ORDER among those actually present in CUSTOM_COMBOS — not a fixed
# per-waveform identity, since this plot only ever shows a few at once.
_CUSTOM_WF_MARKERS = ["x", "D", "o", "^"]
# Markers with no interior region to fill (drawn as pure strokes), which
# need colouring via `color=`/`facecolors=` rather than `edgecolors=`.
_LINE_ONLY_MARKERS = {"x", "+", "1", "2", "3", "4", "|", "_"}


def _draw_reference_lines(ax):
    """Draw reference lines at x=1 and y=1."""
    ax.axvline(1, color="k", lw=0.8, linestyle="--", alpha=0.4)
    ax.axhline(1, color="k", lw=0.8, linestyle="--", alpha=0.4)


def _decomp_ax_style(ax, params):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*params["xlim"])
    ax.set_ylim(*params["ylim"])
    ax.set_xlabel(_DECOMP_XLABEL, fontsize=11)
    ax.set_ylabel(_DECOMP_YLABEL, fontsize=11)
    ax.grid(True, alpha=0.25, which="both", linestyle="--")


def _draw_speedup_lines(ax, params):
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
    Labels are anchored via curved-text at `params["label_pos"]` along each
    line, offset by `params["label_offset"]` points.
    """
    x_lo, x_hi = params["xlim"]
    y_lo, y_hi = params["ylim"]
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
        curved_text(ax, x_seg, y_seg, f"{n:g}" + r"$\times$",
                    pos=params["label_pos"], anchor="end",
                    offset=params["label_offset"],
                    color="gray", fontsize=6.5, zorder=3)


def plot_speedup_by_waveform(df: pd.DataFrame, plots_dir: Path) -> None:
    """One decomposition scatter per waveform; points coloured by sampler."""
    df_dec = df.dropna(subset=["eval_ratio", "per_eval_ratio"])
    smp_present = [s for s in SAMPLER_ORDER if s in df_dec["sampler"].values]

    for waveform in WF_ORDER:
        sub_wf = df_dec[df_dec["waveform"] == waveform]
        if sub_wf.empty:
            continue

        legend_handles = [
            Line2D([0], [0], color=COLORS[s], marker="o", linewidth=0,
                   markersize=7, markeredgewidth=0, label=SAMPLER_NAMES[s])
            for s in smp_present
        ]

        fig, ax = plt.subplots(figsize=(7, 6))
        for sampler in smp_present:
            sub = sub_wf[sub_wf["sampler"] == sampler]
            if sub.empty:
                continue
            ax.scatter(1.0 / sub["eval_ratio"], 1.0 / sub["per_eval_ratio"],
                       color=COLORS[sampler], s=35, alpha=0.6, linewidths=0)

        params = _DECOMP_PARAMS[f"wf_{WF_FNAME[waveform]}"]
        _draw_reference_lines(ax)
        _decomp_ax_style(ax, params)
        _draw_speedup_lines(ax, params)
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

        legend_handles = [
            Line2D([0], [0], color=WF_COLORS[w], marker="o", linewidth=0,
                   markersize=7, markeredgewidth=0, label=WF_LABELS[w])
            for w in wf_present
        ]

        fig, ax = plt.subplots(figsize=(7, 6))
        for waveform in wf_present:
            sub = sub_smp[sub_smp["waveform"] == waveform]
            if sub.empty:
                continue
            ax.scatter(1.0 / sub["eval_ratio"], 1.0 / sub["per_eval_ratio"],
                       color=WF_COLORS[waveform], s=35, alpha=0.6, linewidths=0)

        params = _DECOMP_PARAMS[f"smp_{SAMPLER_FNAME[sampler]}"]
        _draw_reference_lines(ax)
        _decomp_ax_style(ax, params)
        _draw_speedup_lines(ax, params)
        ax.legend(handles=legend_handles, loc="upper right", fontsize=9)

        fig.tight_layout()
        out = plots_dir / f"speedup_decomposition_smp_{SAMPLER_FNAME[sampler]}.pdf"
        plt.savefig(out, dpi=DPI, bbox_inches="tight")
        plt.close()
        print(f"Saved {out}")


def plot_speedup_custom(df: pd.DataFrame, plots_dir: Path, combos: list) -> None:
    """One decomposition scatter overlaying hand-picked (waveform, sampler)
    pairs — see CUSTOM_COMBOS.

    Colour encodes sampler (COLORS, same mapping as every other plot);
    marker shape encodes waveform (open circle/triangle/cross/diamond,
    assigned in WF_ORDER — see _CUSTOM_WF_MARKERS). The legend has two
    groups: sampler colour swatches, then waveform marker shapes, each in
    their usual global ordering (SAMPLER_ORDER / WF_ORDER) regardless of
    the order `combos` happens to list them in.

    combos: list of (waveform, sampler) tuples, e.g.
        [("IMRPhenomXPHM", "flowmc"), ("IMRPhenomXAS", "blackjax-smc")]
    """
    df_dec = df.dropna(subset=["eval_ratio", "per_eval_ratio"])

    wf_present = [w for w in WF_ORDER if w in {w for w, _ in combos}]
    wf_marker = dict(zip(wf_present, _CUSTOM_WF_MARKERS))
    smp_present = [s for s in SAMPLER_ORDER if s in {s for _, s in combos}]

    fig, ax = plt.subplots(figsize=(7, 6))
    for waveform, sampler in combos:
        sub = df_dec[(df_dec["waveform"] == waveform) & (df_dec["sampler"] == sampler)]
        if sub.empty:
            print(f"  Warning: no data for {waveform} / {sampler} — skipping")
            continue
        marker = wf_marker[waveform]
        if marker in _LINE_ONLY_MARKERS:
            # Markers like 'x' have no interior to fill — they're drawn
            # from facecolor, not edgecolor, so scatter() silently ignores
            # edgecolors for them (and drops the colour entirely if
            # facecolors="none" is also set, as for the other markers).
            ax.scatter(1.0 / sub["eval_ratio"], 1.0 / sub["per_eval_ratio"],
                       marker=marker, color=COLORS[sampler],
                       linewidths=1.2, s=35, alpha=0.7)
        else:
            ax.scatter(1.0 / sub["eval_ratio"], 1.0 / sub["per_eval_ratio"],
                       marker=marker, facecolors="none",
                       edgecolors=COLORS[sampler], linewidths=1.2, s=35, alpha=0.7)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS[s],
               markeredgewidth=0, markersize=8, label=SAMPLER_NAMES[s])
        for s in smp_present
    ]
    legend_handles.append(Line2D([0], [0], marker="", color="w", label=""))
    legend_handles += [
        Line2D([0], [0], marker=wf_marker[w], color="w", markerfacecolor="none",
               markeredgecolor="black", markeredgewidth=1.2, markersize=8,
               label=WF_LABELS[w])
        for w in wf_present
    ]

    params = _DECOMP_PARAMS["custom"]
    _draw_reference_lines(ax)
    _decomp_ax_style(ax, params)
    _draw_speedup_lines(ax, params)
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9)

    fig.tight_layout()
    out = plots_dir / "speedup_decomposition_custom.pdf"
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

    # print("\nGenerating violin plot...")
    # plot_M_violin(df, plots_dir)

    print("\nGenerating speedup decomposition — by waveform (4 plots)...")
    plot_speedup_by_waveform(df, plots_dir)

    print("\nGenerating speedup decomposition — by sampler (4 plots)...")
    plot_speedup_by_sampler(df, plots_dir)

    print("\nGenerating speedup decomposition — custom combination...")
    plot_speedup_custom(df, plots_dir, CUSTOM_COMBOS)

    print("\nDone.")


if __name__ == "__main__":
    main()
