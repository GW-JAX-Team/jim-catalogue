#!/usr/bin/env python3
"""Plot evidence offsets against the reference ensemble and the SMC first-step dependence."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

from scripts.shared.paths import BASE_DIR
from scripts.shared.plot_style import (
    COLORS,
    DPI,
    FIGSIZE,
    FIGSIZE_SCALE,
    SAMPLER_NAMES,
    apply_prd_style,
)
from scripts.shared.results import (
    SamplerData,
)

apply_prd_style()

# The criterion varies by waveform; this label applies to every marked event.
_OUTSIDE_CRITERION_LABEL = "Outside validation criterion"


def plot_evidence_histograms(
    sampler_data: dict,
    bilby_data: SamplerData,
    common_events: list,
    output_dir: Path,
    n_events: int = None,
    pass_per_sampler: dict = None,
    five_runs: bool = False,
):
    """Histogram comparison of log-evidence estimates vs Bilby (dynesty)."""
    print("\nPlotting evidence histograms...")

    evidence_samplers = {
        s: d for s, d in sampler_data.items() if s != "flowmc" and d is not None and d.log_evidence
    }

    if not evidence_samplers or not bilby_data.log_evidence:
        print("  No evidence data available — skipping plot")
        return

    bilby_ev = bilby_data.log_evidence
    bilby_err = bilby_data.log_evidence_err

    ns_keys = [s for s in evidence_samplers if "smc" not in s]
    smc_keys = [s for s in evidence_samplers if "smc" in s]

    for suffix, sampler_keys in [("ns", ns_keys), ("smc", smc_keys)]:
        if not sampler_keys:
            continue

        # Collect per-sampler arrays
        sampler_vals: dict = {}
        for sampler in sampler_keys:
            d = evidence_samplers[sampler]
            delta_logz = []
            rel_delta_logz = []
            delta_err = []

            sampler_events = (
                [e for e in common_events if e in pass_per_sampler[sampler]]
                if (pass_per_sampler and sampler in pass_per_sampler)
                else common_events
            )
            for event in sampler_events:
                if event not in d.log_evidence or event not in bilby_ev:
                    continue
                bv = bilby_ev[event]
                sv = d.log_evidence[event]
                be = bilby_err.get(event)
                se = d.log_evidence_err.get(event)

                delta_logz.append(sv - bv)
                if five_runs:
                    rel_delta_logz.append((sv - bv) / be)
                    if se is not None:
                        delta_err.append(se / be)
                    continue
                if abs(bv) > 1e-10:
                    rel_delta_logz.append((sv - bv) / abs(bv))
                if be is not None and se is not None:
                    delta_err.append(se - be)

            if not delta_logz:
                continue

            sampler_vals[sampler] = {
                "delta_logz": np.array(delta_logz),
                "rel_delta_logz": np.array(rel_delta_logz) if rel_delta_logz else None,
                "delta_err": np.array(delta_err) if delta_err else None,
            }
            print(f"  {sampler}: {len(delta_logz)} events")

        if not sampler_vals:
            continue

        fig, (ax_top, ax_mid, ax_bot) = plt.subplots(3, 1, figsize=(7, 9))

        # One set of bin edges per panel, shared by all samplers, so that their histograms are
        # directly comparable
        def _edges(key):
            arrays = [v[key] for v in sampler_vals.values() if v[key] is not None and len(v[key])]
            if not arrays:
                return None
            n_bins = max(5, min(30, max(len(a) for a in arrays) // 2))
            return np.histogram_bin_edges(np.concatenate(arrays), bins=n_bins)

        panels = [(ax_top, "delta_logz"), (ax_mid, "rel_delta_logz"), (ax_bot, "delta_err")]
        edges = {key: _edges(key) for _, key in panels}
        for sampler, vals in sampler_vals.items():
            color = COLORS[sampler]
            label = SAMPLER_NAMES[sampler]
            for ax, key in panels:
                arr = vals[key]
                if arr is None or len(arr) == 0:
                    continue
                ax.hist(
                    arr,
                    bins=edges[key],
                    color=color,
                    alpha=0.4,
                    histtype="stepfilled",
                    edgecolor=color,
                    linewidth=1.2,
                    label=label if ax is ax_top else None,
                )

        # No explicit fontsize= here: this figure ends up shrunk to roughly a
        for ax in (ax_top, ax_mid, ax_bot):
            # The uncertainty ratio is compared with 1, everything else with 0
            reference = 1 if (ax is ax_bot and five_runs) else 0
            ax.axvline(reference, color="k", lw=1.0, linestyle="--", alpha=0.6)
            ax.set_ylabel("Counts")
            ax.grid(True, alpha=0.3, linestyle="--", axis="x")

        ax_top.set_xlabel(r"$\ln \mathcal{Z}_\mathrm{GPU} - \ln \mathcal{Z}_\mathrm{ref}$")
        if five_runs:
            ax_mid.set_xlabel(r"$\Delta\ln \mathcal{Z}\;/\;\sigma_\mathrm{ref}$")
            ax_bot.set_xlabel(r"$\sigma_\mathrm{GPU}\;/\;\sigma_\mathrm{ref}$")
        else:
            ax_mid.set_xlabel(r"$\Delta\ln \mathcal{Z}\;/\;|\ln \mathcal{Z}_\textsc{Bilby}|$")
            ax_bot.set_xlabel(r"$\Delta\sigma[\ln \mathcal{Z}]$")

        ax_top.legend(loc="best")

        if n_events is not None:
            ax_top.text(
                0.99,
                0.99,
                f"N = {n_events} events",
                transform=ax_top.transAxes,
                ha="right",
                va="top",
                style="italic",
                color="gray",
            )

        fig.tight_layout()
        out = output_dir / f"evidence-hist-{suffix}-xphm-all.pdf"
        fig.savefig(out, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out.name}")


def plot_smc_first_step(steps: pd.DataFrame, output_dir: Path) -> Path:
    """SMC evidence deficit against the first tempering step (smc_first_step_table)."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.scatter(
        steps.first_step,
        -steps.offset,
        s=(2.2 * FIGSIZE_SCALE) ** 2,
        color=COLORS["blackjax-smc"],
        alpha=0.85,
        edgecolor="none",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$\beta_1 \langle\ln\mathcal{L}\rangle$")
    ax.set_ylabel(r"$\ln\mathcal{Z}_\mathrm{ref} - \ln\mathcal{Z}_\mathrm{SMC}$")
    ax.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    path = output_dir / "smc-evidence-first-step.pdf"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path.name}")
    return path


def main():
    from scripts.shared.accuracy import smc_first_step_table
    from scripts.shared.figure_data import prepare_waveform
    from scripts.shared.paths import PAPER_PLOTS_DIR

    parser = argparse.ArgumentParser(description="Plot evidence for the catalogue.")
    parser.add_argument("--plots-dir", type=Path, default=PAPER_PLOTS_DIR)
    args = parser.parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    prep = prepare_waveform("IMRPhenomXPHM", BASE_DIR, set())
    if prep is None:
        raise RuntimeError("No common events for the paper figure")
    plot_evidence_histograms(
        prep["sampler_data"],
        prep["bilby_data"],
        prep["common_events"],
        args.plots_dir,
        pass_per_sampler=None,
        five_runs=True,
    )
    plot_smc_first_step(smc_first_step_table(prep["common_events"]), args.plots_dir)


if __name__ == "__main__":
    main()
