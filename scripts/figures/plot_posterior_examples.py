#!/usr/bin/env python3
"""Plot the example posteriors of the failing events and the flowMC coalescence-time comparison."""

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from scripts.shared.accuracy import distant_time_samples
from scripts.shared.comparison import load_jim
from scripts.shared.paths import PAPER_PLOTS_DIR, run_directory
from scripts.shared.plot_style import COLORS, DPI, FIGSIZE_SCALE, SAMPLER_NAMES, apply_prd_style
from scripts.shared.reference_runs import SEEDS, load_runs, result_file
from scripts.shared.settings import SAMPLER_RUN_IDS, SEED_VALIDATION_WAVEFORM
from scripts.shared.vendor.gw_smc_kde import fit_kde

ORDER = ("blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")
# Rows of the example figure: event, plotted parameters, their ranges, the samplers discussed for
# the event, and whether the distance-marginalised reference runs are discussed. The rest is dimmed.
EXAMPLES = (
    (
        "GW231123_135430",
        ("M_c", "d_L", "logL"),
        ((80, 165), (0, 8000), (175, 220)),
        ("blackjax-nss", "blackjax-smc"),
        True,
    ),
    (
        "GW200202_154313",
        ("M_c", "d_L", "logL"),
        ((6.5, 10), (0, 10000), (-5, 65)),
        ("flowmc", "blackjax-smc"),
        False,
    ),
    (
        "GW190630_185205",
        ("theta_jn", "d_L", "logL"),
        ((0, np.pi), (200, 2000), (100, 125)),
        ("blackjax-nss",),
        False,
    ),
)
# Opacity of the lines that are not discussed for an event.
DIMMED_ALPHA = 0.2
LABELS = {
    "M_c": r"$\mathcal{M}$ [$M_\odot$]",
    "theta_jn": r"$\theta_{JN}$ [rad]",
    "d_L": r"$d_L$ [Mpc]",
    "logL": r"$\ln\mathcal{L}$",
}
TIME_EVENT = "GW230630_234532"
REFERENCE_COLOR = "0.4"
MARGINALISED_COLOR = "0.1"

logging.getLogger("bilby").setLevel(logging.ERROR)


def candidates(event: str) -> dict:
    return {
        sampler: load_jim(
            run_directory(SEED_VALIDATION_WAVEFORM, sampler, SAMPLER_RUN_IDS[sampler])
            / event
            / "samples.csv"
        )
        for sampler in ORDER
    }


def marginalised_runs(event: str) -> dict:
    """The distance-marginalised reference runs, if all five have finished."""
    if not all(result_file(event, seed, reference="distmarg") for seed in SEEDS):
        return {}
    return load_runs(event, reference="distmarg")[0]


def draw_hist(ax, values, edges, **kwargs):
    counts, _ = np.histogram(values, edges)
    ax.stairs(counts / (len(values) * np.diff(edges)), edges, **kwargs)


def plot_posterior_examples(output_dir: Path) -> Path:
    apply_prd_style()
    s = FIGSIZE_SCALE
    fig, axes = plt.subplots(3, 3, figsize=(7 * s, 4.6 * s))
    any_marginalised = False
    for row, (event, keys, limits, focus, focus_marginalised) in zip(axes, EXAMPLES):
        print(f"Loading {event}", flush=True)
        runs, _, mapping = load_runs(event)
        marginalised = marginalised_runs(event)
        any_marginalised |= bool(marginalised)
        samples = candidates(event)
        for ax, key, (lo, hi) in zip(row, keys, limits):
            edges = np.linspace(lo, hi, 51)
            for sampler in ORDER:
                draw_hist(
                    ax,
                    samples[sampler][key],
                    edges,
                    color=COLORS[sampler],
                    lw=(0.8 if sampler in focus else 0.6) * s,
                    zorder=3 if sampler in focus else 1,
                    alpha=0.9 if sampler in focus else DIMMED_ALPHA,
                )
            reference_key = "logL" if key == "logL" else mapping[key]
            for run in runs.values():
                draw_hist(
                    ax,
                    run[reference_key],
                    edges,
                    color=REFERENCE_COLOR,
                    lw=0.5 * s,
                    alpha=0.6,
                    zorder=2,
                )
            # The marginalised runs store the distance-marginalised likelihood, which is not comparable.
            if key != "logL":
                for run in marginalised.values():
                    draw_hist(
                        ax,
                        run[reference_key],
                        edges,
                        color=MARGINALISED_COLOR,
                        lw=0.5 * s,
                        ls="--",
                        alpha=0.7 if focus_marginalised else DIMMED_ALPHA,
                        zorder=2,
                    )
            ax.set_xlim(lo, hi)
            ax.set_ylim(bottom=0)
            ax.set_yticks([])
            ax.set_xlabel(LABELS[key], fontsize=8 * s)
            ax.tick_params(axis="x", labelsize=7 * s)
            ax.grid(axis="x", alpha=0.2, ls="--")
        row[0].set_ylabel(event.split("_")[0], fontsize=8 * s)
    handles = [Line2D([], [], color=REFERENCE_COLOR, lw=0.6 * s, label=r"\textsc{Bilby}")]
    if any_marginalised:
        handles.append(
            Line2D(
                [],
                [],
                color=MARGINALISED_COLOR,
                lw=0.6 * s,
                ls="--",
                label=r"\textsc{Bilby}, $d_L$ marg.",
            )
        )
    handles += [Line2D([], [], color=COLORS[x], lw=0.9 * s, label=SAMPLER_NAMES[x]) for x in ORDER]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.53, 1),
    )
    fig.subplots_adjust(left=0.025, right=0.99, bottom=0.075, top=0.925, hspace=0.5, wspace=0.17)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "posterior-examples.pdf"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {path}")
    return path


def plot_flowmc_time_samples(output_dir: Path) -> Path:
    apply_prd_style()
    s = FIGSIZE_SCALE
    runs, priors, mapping = load_runs(TIME_EVENT)
    sample = candidates(TIME_EVENT)["flowmc"]
    key, out, _, _ = distant_time_samples(TIME_EVENT, runs, mapping, sample)
    reference_key = mapping[key]
    # Times relative to the trigger, in ms.
    time, logl = sample[key] * 1000, sample["logL"]
    ref_time = np.concatenate([r[reference_key] for r in runs.values()]) * 1000

    fig, (core, density) = plt.subplots(1, 2, figsize=(3.4 * s, 2.0 * s))
    core.scatter(
        time[~out],
        logl[~out],
        s=1.5 * s * s,
        alpha=0.4,
        color=COLORS["flowmc"],
        rasterized=True,
        edgecolors="none",
    )
    extent = np.concatenate((time[~out], ref_time))
    pad = np.ptp(extent) * 0.04
    core.set_xlim(extent.min() - pad, extent.max() + pad)
    low, high = logl.min(), logl.max()
    core.set_ylim(low - 0.04 * (high - low), high + 0.04 * (high - low))
    core.set_ylabel(r"$\ln\mathcal{L}$", fontsize=8 * s)
    core.xaxis.set_major_locator(MaxNLocator(3))

    inset = core.inset_axes([0.22, 0.13, 0.72, 0.39])
    inset.scatter(
        time[out], logl[out], s=2.2 * s * s, facecolors="none", edgecolors="0.15", lw=0.3 * s
    )
    pad = np.ptp(time[out]) * 0.15
    inset.set_xlim(time[out].min() - pad, time[out].max() + pad)
    pad = 0.1 * max(np.ptp(logl[out]), 1.0)
    inset.set_ylim(logl[out].min() - pad, logl[out].max() + pad)
    inset.xaxis.set_major_locator(MaxNLocator(2))
    inset.yaxis.set_major_locator(MaxNLocator(3, integer=True))
    inset.ticklabel_format(axis="x", useOffset=False)
    inset.tick_params(labelsize=5.1 * s, pad=1, length=2 * s)
    inset.text(
        0.04,
        0.96,
        f"{int(out.sum())} samples",
        transform=inset.transAxes,
        ha="left",
        va="top",
        fontsize=5.7 * s,
    )
    inset.grid(alpha=0.15, ls="--")

    lo, hi = np.quantile(ref_time, [0.0005, 0.9995])
    grid = np.linspace(lo - 1.2, hi + 0.2, 450)
    bounds = {
        "boundary_type": None,
        "lower_bound": priors[reference_key].minimum * 1000,
        "upper_bound": priors[reference_key].maximum * 1000,
    }
    for run in runs.values():
        density.plot(
            grid,
            fit_kde(run[reference_key] * 1000, **bounds)(grid),
            color=REFERENCE_COLOR,
            lw=0.55 * s,
            alpha=0.65,
        )
    density.plot(grid, fit_kde(time, **bounds)(grid), color=COLORS["flowmc"], lw=0.9 * s)
    density.plot(
        grid, fit_kde(time[~out], **bounds)(grid), color=COLORS["flowmc"], lw=0.9 * s, ls="--"
    )
    density.set_xlim(grid[0], grid[-1])
    density.set_ylabel(r"Density [ms$^{-1}$]", fontsize=7 * s, labelpad=3)
    density.set_ylim(bottom=0)
    density.legend(
        handles=[
            Line2D([], [], color=REFERENCE_COLOR, label=r"\textsc{Bilby}"),
            Line2D([], [], color=COLORS["flowmc"], label=r"\textsc{flowMC}"),
            Line2D([], [], color=COLORS["flowmc"], ls="--", label="Distant samples\nremoved"),
        ],
        frameon=False,
        fontsize=5.3 * s,
        loc="upper left",
        handlelength=1.25,
        handletextpad=0.4,
        borderaxespad=0.4,
        labelspacing=0.35,
    )
    detector = reference_key.split("_")[0] if reference_key.endswith("_time") else "c"
    for ax in (core, density):
        ax.tick_params(labelsize=6 * s)
        ax.grid(alpha=0.2, ls="--")
        ax.set_xlabel(rf"$t_\mathrm{{{detector}}}-t_\mathrm{{trigger}}$ [ms]", fontsize=7 * s)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.15, top=0.97, wspace=0.40)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "flowmc-time-samples.pdf"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-dir", type=Path, default=PAPER_PLOTS_DIR)
    args = parser.parse_args()
    plot_posterior_examples(args.plots_dir)
    plot_flowmc_time_samples(args.plots_dir)


if __name__ == "__main__":
    main()
