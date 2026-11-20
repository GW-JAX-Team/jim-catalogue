#!/usr/bin/env python3
"""Plot evaluation-count and per-evaluation contributions to the speedup."""

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from curved_text import curved_text
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

from scripts.shared.paths import BASE_DIR
from scripts.shared.performance import ESS_SPEEDUP_SAMPLERS
from scripts.shared.plot_style import COLORS, FIGSIZE, FIGSIZE_SCALE, SAMPLER_NAMES, apply_prd_style
from scripts.shared.results import (
    get_common_events,
    load_bilby_data,
    load_bilby_single_eval_times,
    load_sampler_data,
)
from scripts.shared.settings import (
    SAMPLER_RUN_IDS,
    SEED_PAIR_JSD_FILE,
    SEED_VALIDATION_WAVEFORM,
    WAVEFORMS,
)
from scripts.shared.validation import seed_validation_passed

_DECOMP_FIGSIZE = FIGSIZE

# Marker/line sizes below are tuned for FIGSIZE_SCALE==1 and multiplied by FIGSIZE_SCALE (area-
# like sizes — scatter's `s=` — by FIGSIZE_SCALE**2), the same convention apply_prd_style uses for
# fonts — see common.py.
_MARKER_AREA = 12 * FIGSIZE_SCALE**2
_LEGEND_MARKERSIZE = 5 * FIGSIZE_SCALE
_LEGEND_MARKERSIZE_CUSTOM = 5.5 * FIGSIZE_SCALE
_OPEN_MARKER_LINEWIDTH = 0.8 * FIGSIZE_SCALE
_REF_LINE_WIDTH = 0.6 * FIGSIZE_SCALE
_CONTOUR_LINE_WIDTH = 0.6 * FIGSIZE_SCALE
_CONTOUR_LABEL_FONTSIZE = 5 * FIGSIZE_SCALE


matplotlib.use("Agg")

DPI = 150
apply_prd_style()

WF_LABELS = {
    "IMRPhenomXAS": "XAS",
    "IMRPhenomPv2": "Pv2",
    "IMRPhenomPv2_PM": "Pv2 (PM)",
    "IMRPhenomXPHM": "XPHM",
}
WF_ORDER = ["IMRPhenomXAS", "IMRPhenomPv2_PM", "IMRPhenomPv2", "IMRPhenomXPHM"]
WF_FNAME = {
    "IMRPhenomXAS": "XAS",
    "IMRPhenomPv2": "Pv2",
    "IMRPhenomPv2_PM": "Pv2PM",
    "IMRPhenomXPHM": "XPHM",
}
SAMPLER_ORDER = list(SAMPLER_RUN_IDS.keys())
SAMPLER_FNAME = {
    "flowmc": "flowmc",
    "blackjax-ns-aw": "ns-aw",
    "blackjax-smc": "smc",
    "blackjax-nss": "nss",
}

_sns_palette = sns.color_palette("colorblind")
WF_COLORS = {
    "IMRPhenomXAS": _sns_palette[2],
    "IMRPhenomPv2": _sns_palette[0],
    "IMRPhenomPv2_PM": _sns_palette[4],
    "IMRPhenomXPHM": _sns_palette[1],
}

_DECOMP_XLABEL = r"Likelihood evaluation count ratio"
_DECOMP_ESS_XLABEL = r"Likelihood evaluations per ESS ratio"
_DECOMP_YLABEL = r"Per-evaluation speedup"


# Data collection


def _load_smc_batch_size(base_dir: Path, waveform: str, run_id: str, event: str) -> int:
    """Return the actual SMC batch size used for one event."""
    meta_path = base_dir / "outdir" / waveform / "blackjax-smc" / run_id / event / "metadata.json"
    if not meta_path.exists():
        return 0
    with open(meta_path) as f:
        meta = json.load(f)
    bs = meta.get("batch_size", 0)
    n_particles = meta.get("n_particles", 5000)
    return n_particles if bs == 0 else bs


def collect_data(
    base_dir: Path, waveforms: list, sampler_run_ids: dict, pass_only: bool = True
) -> pd.DataFrame:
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
        if pass_only and waveform == SEED_VALIDATION_WAVEFORM:
            pairs = pd.read_csv(SEED_PAIR_JSD_FILE)
            for sampler, data in sampler_data.items():
                # The saved five-reference comparisons are for the configured runs.
                if sampler_run_ids[sampler] == SAMPLER_RUN_IDS[sampler]:
                    data.passed.update(seed_validation_passed(sampler, pairs))

        for sampler, data in sampler_data.items():
            run_id = sampler_run_ids[sampler]
            for event in common_events:
                if pass_only and not data.passed.get(event, True):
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
                    "waveform": waveform,
                    "wf_label": WF_LABELS.get(waveform, waveform),
                    "sampler": sampler,
                    "event": event,
                    "M": M,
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
                        rec.update(
                            {
                                "M_bilby": M_bilby,
                                "speedup": t_bilby / t_sec,
                                "eval_ratio": n_bilby / n_evals,
                                "per_eval_ratio": M_bilby / M,
                            }
                        )
                    if event in data.ess and event in bilby_data.ess:
                        rec["ess_ratio"] = data.ess[event] / bilby_data.ess[event]

                records.append(rec)

    return pd.DataFrame(records)


# Plot 1: violin by waveform


# Plots 2a / 2b: speedup decomposition

# Per-plot tuning knobs for the diagonal speedup-line labels, one set per scatter plot (4 "by
# waveform" + 4 "by sampler" + "medians").
_DEFAULT_DECOMP_PARAMS = dict(
    label_pos=0.90,
    label_offset=5.0,
    label_anchor="end",
)
_DECOMP_PARAMS = {
    # Each entry is its own dict (not a shared reference to _DEFAULT_DECOMP_PARAMS) — mutating one
    # via `dict.update()` would otherwise silently mutate every other entry too, since they'd all
    # be the *same* object.
    "wf_XAS": dict(_DEFAULT_DECOMP_PARAMS),
    "wf_Pv2PM": dict(_DEFAULT_DECOMP_PARAMS),
    "wf_Pv2": dict(_DEFAULT_DECOMP_PARAMS),
    "wf_XPHM": {**_DEFAULT_DECOMP_PARAMS, "label_pos": 0.5},
    "smp_flowmc": dict(_DEFAULT_DECOMP_PARAMS),
    "smp_ns-aw": dict(_DEFAULT_DECOMP_PARAMS),
    "smp_smc": dict(_DEFAULT_DECOMP_PARAMS),
    "smp_nss": dict(_DEFAULT_DECOMP_PARAMS),
    # Centred labels: with "end" anchoring, labels on the short corner segments of this plot sit
    # visibly off-centre.
    "medians": {
        **_DEFAULT_DECOMP_PARAMS,
        "label_pos": 0.5,
        "label_anchor": "center",
        "label_pos_by_n": {1.0: 0.50, 10.0: 0.425, 100.0: 0.46},
        "label_alpha_by_n": {1.0: 0.7},
    },
}

# Multiplicative padding applied to the tight [min, max] of each plot's own data to get its axis
# limits — just enough that marker edges and the 1x reference lines aren't flush against the
# frame.
_DECOMP_PAD_FACTOR = 1.1


def _tight_log_limits(*value_arrays, pad_factor=_DECOMP_PAD_FACTOR):
    """Tight (lo, hi) axis limits spanning all values in value_arrays."""
    combined = np.concatenate([np.asarray(v) for v in value_arrays])
    return combined.min() / pad_factor, combined.max() * pad_factor


# Waveforms and marker shapes for the medians plot (the paper figure).
MEDIANS_WAVEFORMS = ["IMRPhenomXAS", "IMRPhenomPv2", "IMRPhenomXPHM"]
_MEDIANS_WF_MARKERS = {"IMRPhenomXAS": "x", "IMRPhenomPv2": "s", "IMRPhenomXPHM": "o"}
# At equal markersize the three shapes do not look equally large; these factors make them appear
# the same size.
_MEDIANS_MARKER_SCALE = {"o": 1.0, "s": 0.9, "x": 1.1}
_MEDIANS_MARKERSIZE = 4 * FIGSIZE_SCALE
_MEDIANS_ERRORBAR_WIDTH = 0.7 * FIGSIZE_SCALE
# Sampler order of the paper's tables (as in plot_per_wf_summary.py).
_MEDIANS_SAMPLER_ORDER = ("blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")


def _draw_reference_lines(ax):
    """Draw reference lines at x=1 and y=1."""
    ax.axvline(1, color="k", lw=_REF_LINE_WIDTH, linestyle="--", alpha=0.4)
    ax.axhline(1, color="k", lw=_REF_LINE_WIDTH, linestyle="--", alpha=0.4)


def _decomp_ax_style(ax, xlim, ylim, xlabel=_DECOMP_XLABEL):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(_DECOMP_YLABEL)
    ax.grid(True, alpha=0.25, which="both", linestyle="--")


def _draw_speedup_lines(ax, xlim, ylim, params):
    """Draw diagonal lines of constant total speedup T_dynesty / T_JAX."""
    x_lo, x_hi = xlim
    y_lo, y_hi = ylim
    n_lo = y_lo / x_hi
    n_hi = y_hi / x_lo
    log_lo = np.floor(np.log10(n_lo))
    log_hi = np.ceil(np.log10(n_hi))
    n_values = 10 ** np.arange(log_lo, log_hi + 1e-9, 1.0)

    for n in n_values:
        # y = n*x is monotonically increasing, so it enters the box through its left edge (x_lo)
        # or bottom edge (y_lo/n), whichever is reached last, and exits through its right edge
        # (x_hi) or top edge (y_hi/n), whichever is reached first.
        x_start = max(x_lo, y_lo / n)
        x_end = min(x_hi, y_hi / n)
        if x_start >= x_end:
            continue
        x_seg = np.geomspace(x_start, x_end, 20)
        y_seg = n * x_seg
        # zorder above the scatter markers (default ~2), so a contour line stays visible even
        # where a marker sits on top of it.
        ax.plot(
            x_seg, y_seg, color="gray", lw=_CONTOUR_LINE_WIDTH, linestyle=":", alpha=0.6, zorder=2.5
        )
        curved_text(
            ax,
            x_seg,
            y_seg,
            f"{n:g}" + r"$\times$",
            pos=params.get("label_pos_by_n", {}).get(float(n), params["label_pos"]),
            anchor=params["label_anchor"],
            offset=params["label_offset"],
            color="gray",
            fontsize=_CONTOUR_LABEL_FONTSIZE,
            alpha=params.get("label_alpha_by_n", {}).get(float(n), 1.0),
            zorder=3,
        )


def plot_speedup_medians(df: pd.DataFrame, plots_dir: Path, per_ess: bool = False) -> None:
    """Decomposition plot of per-(waveform, sampler) medians — the paper figure.

    With per_ess, the horizontal axis counts likelihood evaluations per effective sample, so the
    diagonals mark constant speedup per ESS; only samplers with Bilby's Kish ESS are shown.
    """
    df_dec = df.dropna(subset=["eval_ratio", "per_eval_ratio"]).copy()
    df_dec = df_dec[df_dec["waveform"].isin(MEDIANS_WAVEFORMS)]
    # x of the decomposition axes is N_JAX / N_dynesty = 1 / eval_ratio.
    df_dec["x"] = 1.0 / df_dec["eval_ratio"]
    if per_ess:
        df_dec = df_dec[df_dec["sampler"].isin(ESS_SPEEDUP_SAMPLERS)].dropna(subset=["ess_ratio"])
        df_dec["x"] /= df_dec["ess_ratio"]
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

    # More padding than the per-waveform plots so the interquartile bars on the 100x/1x lines are
    # not flush against the frame.
    xlim = _tight_log_limits(summ[("x", 0.25)], summ[("x", 0.75)], pad_factor=1.3)
    ylim = _tight_log_limits(summ[("y", 0.25)], summ[("y", 0.75)], pad_factor=1.3)
    params = _DECOMP_PARAMS["medians"]
    _draw_reference_lines(ax)
    _decomp_ax_style(ax, xlim, ylim, _DECOMP_ESS_XLABEL if per_ess else _DECOMP_XLABEL)
    if per_ess:
        # The narrow x-range gives only minor ticks; label them as plain numbers.
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.xaxis.set_minor_formatter(StrMethodFormatter("{x:g}"))
    _draw_speedup_lines(ax, xlim, ylim, params)
    ax.legend(handles=legend_handles, loc="lower right", bbox_to_anchor=(0.75, 0))

    fig.tight_layout()
    suffix = "-per-ess" if per_ess else ""
    out = plots_dir / f"speedup-decomposition-medians{suffix}.pdf"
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
    df = collect_data(BASE_DIR, WAVEFORMS, SAMPLER_RUN_IDS, pass_only=False)
    plot_speedup_medians(df, args.plots_dir)
    plot_speedup_medians(df, args.plots_dir, per_ess=True)


if __name__ == "__main__":
    main()
