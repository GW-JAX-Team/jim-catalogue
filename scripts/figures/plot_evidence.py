"""Plot evidence offsets against the selected reference and the SMC first-step dependence."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, LogLocator, NullFormatter

from scripts.shared.paths import BASE_DIR
from scripts.shared.plot_style import (
    COLORS,
    COLUMN_WIDTH_PT,
    DPI,
    FIGSIZE_SCALE,
    SAMPLER_NAMES,
    apply_prd_style,
    fit_to_page,
    page_size,
)
from scripts.shared.results import (
    SamplerData,
)

apply_prd_style()


def plot_evidence_histograms(
    sampler_data: dict,
    bilby_data: SamplerData,
    common_events: list,
    output_dir: Path,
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

            for event in common_events:
                if event not in d.log_evidence or event not in bilby_ev:
                    continue
                bv = bilby_ev[event]
                sv = d.log_evidence[event]
                be = bilby_err.get(event)
                se = d.log_evidence_err.get(event)

                delta_logz.append(sv - bv)
                if be is not None and be > 0:
                    rel_delta_logz.append((sv - bv) / be)
                if be is not None and se is not None:
                    delta_err.append(se / be)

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

        # One column wide; printed height in TeX points
        fig, (ax_top, ax_mid, ax_bot) = plt.subplots(3, 1, figsize=page_size(COLUMN_WIDTH_PT, 320))

        # Bin edges per panel, shared by all samplers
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

        for ax in (ax_top, ax_mid, ax_bot):
            # The uncertainty ratio is compared with 1, everything else with 0
            reference = 1 if ax is ax_bot else 0
            ax.axvline(reference, color="k", lw=1.0, linestyle="--", alpha=0.6)
            ax.set_ylabel("Count")
            ax.grid(True, axis="x")

        ax_top.set_xlabel(r"$\ln \mathcal{Z}_\mathrm{GPU} - \ln \mathcal{Z}_\mathrm{ref}$")
        ax_mid.set_xlabel(r"$\Delta\ln \mathcal{Z}\;/\;\sigma_\mathrm{ref}$")
        ax_bot.set_xlabel(r"$\sigma_\mathrm{GPU}\;/\;\sigma_\mathrm{ref}$")
        # A ratio of uncertainties is never negative, so the axis stops at 0 if the margin reaches it
        ax_bot.set_xlim(left=max(0, ax_bot.get_xlim()[0]))

        ax_top.legend(loc="best")

        fig.tight_layout()
        fit_to_page(fig)
        out = output_dir / f"evidence-hist-{suffix}-xphm-all.pdf"
        fig.savefig(out, dpi=DPI)
        plt.close(fig)
        print(f"  Saved: {out.name}")


def plot_smc_first_step(steps: pd.DataFrame, output_dir: Path) -> Path:
    """Absolute SMC evidence offset against beta_1 <ln L> for every passing event."""
    # Printed height in TeX points
    fig, ax = plt.subplots(figsize=page_size(COLUMN_WIDTH_PT, 202))
    ax.scatter(
        steps.first_step,
        steps.offset.abs(),
        s=(2.9 * FIGSIZE_SCALE) ** 2,
        color=COLORS["blackjax-smc"],
        alpha=0.85,
        edgecolor="none",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Limits follow the data; x spans about one decade, so its 1-2-5 ticks are plain numbers
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1,)))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$\beta_1 \langle\ln\mathcal{L}\rangle$")
    ax.set_ylabel(r"$|\ln\mathcal{Z}_\mathrm{SMC} - \ln\mathcal{Z}_\mathrm{ref}|$")
    ax.grid(True, which="both")
    ax.set_axisbelow(True)
    fit_to_page(fig)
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
    prep = prepare_waveform("IMRPhenomXPHM", BASE_DIR)
    if prep is None:
        raise RuntimeError("No common events for the paper figure")
    plot_evidence_histograms(
        prep["sampler_data"],
        prep["bilby_data"],
        prep["common_events"],
        args.plots_dir,
    )
    plot_smc_first_step(smc_first_step_table(prep["common_events"]), args.plots_dir)


if __name__ == "__main__":
    main()
