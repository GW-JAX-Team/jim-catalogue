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
from scripts.shared.plot_style import (
    COLORS,
    COLUMN_WIDTH_PT,
    DPI,
    FIGSIZE_SCALE,
    SAMPLER_NAMES,
    TEXT_WIDTH_PT,
    apply_prd_style,
    fit_to_page,
    page_size,
)
from scripts.shared.reference_runs import SEEDS, load_runs, result_file
from scripts.shared.settings import SAMPLER_RUN_IDS, SEED_VALIDATION_WAVEFORM
from scripts.shared.vendor.gw_smc_kde import fit_kde

ORDER = ("blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")
# Per row: event, parameters, ranges, highlighted samplers, show distance-marginalised runs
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
# Opacity of the lines that are not discussed for an event
DIMMED_ALPHA = 0.2
LABELS = {
    "M_c": r"$\mathcal{M}$ ($M_\odot$)",
    "theta_jn": r"$\theta_{JN}$ (rad)",
    "d_L": r"$d_L$ (Mpc)",
    "logL": r"$\ln\mathcal{L}$",
}
TIME_EVENT = "GW230630_234532"
REFERENCE_COLOR = "0.4"
MARGINALISED_COLOR = "0.1"
# Factor on the density panel's upper limit that leaves room for its legend
_DENSITY_HEADROOM = 1.7
# Inset bounds and the height span of the kept samples, in axes fractions, which leave about the
# same blank margin between the panel frame and the inset or the samples on every side
_INSET_BOUNDS = (0.114, 0.111, 0.805, 0.39)
_CLOUD_SPAN = (0.555, 0.964)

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
    # Full text width; printed height in TeX points
    fig, axes = plt.subplots(3, 3, figsize=page_size(TEXT_WIDTH_PT, 270))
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
            # The marginalised runs store the distance-marginalised likelihood, which is not comparable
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
            ax.set_xlabel(LABELS[key], fontsize=9 * s)
            ax.tick_params(axis="x", labelsize=9 * s)
            ax.grid(True, axis="x")
        row[0].set_ylabel(event.split("_")[0], fontsize=9 * s)
    reference_handles = [Line2D([], [], color=REFERENCE_COLOR, lw=0.6 * s, label=r"\textsc{Bilby}")]
    if any_marginalised:
        reference_handles.append(
            Line2D(
                [],
                [],
                color=MARGINALISED_COLOR,
                lw=0.6 * s,
                ls="--",
                label=r"\textsc{Bilby} ($d_L$ marg.)",
            )
        )
    sampler_handles = [
        Line2D([], [], color=COLORS[x], lw=0.9 * s, label=SAMPLER_NAMES[x]) for x in ORDER
    ]
    fig.subplots_adjust(left=0.025, right=0.98, bottom=0.075, top=0.94, hspace=0.58, wspace=0.17)
    legend = fig.legend(
        handles=reference_handles + sampler_handles,
        loc="lower center",
        ncol=len(reference_handles) + len(sampler_handles),
        borderaxespad=0.4,
        handlelength=1.4,
    )

    def place_legend():
        # One row above the panels, centred over the panel columns
        params = fig.subplotpars
        legend.set_bbox_to_anchor(((params.left + params.right) / 2, params.top))

    place_legend()
    fit_to_page(fig, relayout=place_legend)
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
    # Times relative to the trigger, in ms
    time, logl = sample[key] * 1000, sample["logL"]
    ref_time = np.concatenate([r[reference_key] for r in runs.values()]) * 1000

    # Printed height in TeX points
    fig, (core, density) = plt.subplots(1, 2, figsize=page_size(COLUMN_WIDTH_PT, 165))
    core.scatter(
        time[~out],
        logl[~out],
        s=1.5 * s * s,
        alpha=0.4,
        color=COLORS["flowmc"],
        rasterized=True,
        edgecolors="none",
    )
    # Density range centred on the reference and covering every kept sample; samples set the left
    centre = np.median(ref_time)
    spread = np.abs(time[~out] - centre).max()
    pad = 0.08 * spread
    time_range = (centre - spread - pad, centre + spread + pad)
    core.set_xlim(time[~out].min() - pad, time_range[1])
    # Place the kept samples in the upper part of the panel, above the inset
    low, high = logl[~out].min(), logl[~out].max()
    span = (high - low) / (_CLOUD_SPAN[1] - _CLOUD_SPAN[0])
    core.set_ylim(low - _CLOUD_SPAN[0] * span, high + (1 - _CLOUD_SPAN[1]) * span)
    core.set_ylabel(r"$\ln\mathcal{L}$", fontsize=9 * s)
    core.xaxis.set_major_locator(MaxNLocator(3))

    inset = core.inset_axes(_INSET_BOUNDS)
    inset.scatter(
        time[out],
        logl[out],
        s=(2.9 * s) ** 2,
        alpha=0.8,
        color=COLORS["flowmc"],
        edgecolors="none",
    )
    pad = np.ptp(time[out]) * 0.15
    inset.set_xlim(time[out].min() - pad, time[out].max() + pad)
    pad = 0.1 * max(np.ptp(logl[out]), 1.0)
    inset.set_ylim(logl[out].min() - pad, logl[out].max() + pad)
    inset.xaxis.set_major_locator(MaxNLocator(2))
    inset.yaxis.set_major_locator(MaxNLocator(3, integer=True))
    inset.ticklabel_format(axis="x", useOffset=False)
    inset.tick_params(labelsize=9 * s, pad=1, length=2 * s)
    inset.text(
        0.96,
        0.04,
        f"{int(out.sum())} samples",
        transform=inset.transAxes,
        ha="right",
        va="bottom",
        fontsize=9 * s,
    )
    inset.grid(True)

    grid = np.linspace(*time_range, 450)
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
    density.set_xlim(*time_range)
    # Only the shapes are compared, so the density scale is not shown
    density.set_yticks([])
    density.set_ylabel("Density", fontsize=9 * s, labelpad=3)
    # Headroom above the density peak for the legend
    density.set_ylim(0, density.get_ylim()[1] * _DENSITY_HEADROOM)
    density.legend(
        handles=[
            Line2D([], [], color=REFERENCE_COLOR, label=r"\textsc{Bilby}"),
            Line2D([], [], color=COLORS["flowmc"], label=r"\textsc{flowMC}"),
            Line2D([], [], color=COLORS["flowmc"], ls="--", label="Distant samples\nremoved"),
        ],
        loc="upper left",
        handlelength=1.4,
        handletextpad=0.4,
    )
    detector = reference_key.split("_")[0] if reference_key.endswith("_time") else "c"
    for ax in (core, density):
        ax.tick_params(labelsize=9 * s)
        ax.grid(True)
        ax.set_xlabel(rf"$t_\mathrm{{{detector}}}-t_\mathrm{{trigger}}$ (ms)", fontsize=9 * s)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.14, top=0.98, wspace=0.15)
    fit_to_page(fig)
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
