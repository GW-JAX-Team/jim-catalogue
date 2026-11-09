#!/usr/bin/env python3
"""Plot sampler efficiency and likelihood share for three representative events."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scripts.shared.likelihood_benchmarks import (
    BENCH_WAVEFORMS,
    EVENT_KEYS,
    _load_benchmark,
    compute_headroom,
)
from scripts.shared.paths import BASE_DIR
from scripts.shared.plot_style import COLORS, SAMPLER_NAMES, apply_prd_style

SAMPLER_MARKERS = {
    "blackjax-ns-aw": "o",
    "blackjax-nss": "s",
    "flowmc": "^",
    "blackjax-smc": "x",
}
WAVEFORMS = ("IMRPhenomXAS", "IMRPhenomPv2", "IMRPhenomXPHM")
WAVEFORM_LABELS = ("XAS", "Pv2", "XPHM")


def make_figure(efficiencies, n_freq, metric="efficiency", ylabel=r"Efficiency (\%)"):
    """Return the figure and axes, with all samplers at the same waveform x."""
    apply_prd_style()
    # Figure dimensions and drawing sizes are specified at the final printed scale.
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
        }
    ):
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(3.0, 3.35))
        values = efficiencies.set_index(["event_key", "sampler", "waveform"])[metric]
        x = np.arange(len(WAVEFORMS))
        for event_key, ax in zip(EVENT_KEYS, axes):
            for sampler, marker in SAMPLER_MARKERS.items():
                y = [float(values.loc[event_key, sampler, waveform]) for waveform in WAVEFORMS]
                ax.plot(
                    x,
                    y,
                    linestyle="none",
                    marker=marker,
                    color=COLORS[sampler],
                    markersize=3.6,
                    markerfacecolor="none",
                    markeredgewidth=0.65,
                    zorder=3,
                )
            count = n_freq[event_key]
            label = f"{count:,}".replace(",", r"\,") if count >= 10000 else str(count)
            ax.set_title(r"$N_\mathrm{freq}$" + "\n" + rf"${label}$", pad=5)
            ax.set_xticks(x, WAVEFORM_LABELS, rotation=45, ha="right", rotation_mode="anchor")
            ax.tick_params(axis="x", pad=3)
            ax.set_xlim(-0.32, 2.32)
            ax.set_ylim(-2, max(102, float(values.max()) + 3))
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis="y", alpha=0.2, linewidth=0.4)
            ax.set_axisbelow(True)
        axes[0].set_ylabel(ylabel, labelpad=3)
        handles = [
            Line2D(
                [],
                [],
                linestyle="none",
                marker=marker,
                color=COLORS[sampler],
                markerfacecolor="none",
                markersize=3.6,
                markeredgewidth=0.65,
                label=SAMPLER_NAMES[sampler],
            )
            for sampler, marker in SAMPLER_MARKERS.items()
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=4,
            frameon=False,
            bbox_to_anchor=(0.56, 0.995),
            columnspacing=0.7,
            handletextpad=0.25,
            handlelength=0.8,
            borderaxespad=0,
        )
        fig.subplots_adjust(left=0.18, right=0.97, bottom=0.14, top=0.84, wspace=0.16)
    return fig, axes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base-dir", type=Path, default=BASE_DIR, help="Repository root holding outdir/"
    )
    parser.add_argument(
        "--bench-dir",
        type=Path,
        help="Saved likelihood JSONs (default: <base-dir>/outdir/benchmarks/likelihood)",
    )
    parser.add_argument(
        "--plots-dir", type=Path, help="Output directory (default: <base-dir>/plots/paper)"
    )
    args = parser.parse_args()
    bench_dir = args.bench_dir or args.base_dir / "outdir" / "benchmarks" / "likelihood"
    plots_dir = args.plots_dir or args.base_dir / "plots" / "paper"
    benches = {
        (waveform, event): _load_benchmark(bench_dir, event, waveform)
        for waveform in BENCH_WAVEFORMS
        for event in EVENT_KEYS
    }
    efficiencies = compute_headroom(args.base_dir, benches)
    n_freq = {event: int(benches["xphm", event][1]["n_freq"].iloc[0]) for event in EVENT_KEYS}
    plots_dir.mkdir(parents=True, exist_ok=True)
    for metric, ylabel, filename in (
        ("efficiency", r"Efficiency (\%)", "sampler-efficiency.pdf"),
        ("likelihood_share", r"Likelihood share (\%)", "likelihood-share.pdf"),
    ):
        fig, _ = make_figure(efficiencies, n_freq, metric, ylabel)
        path = plots_dir / filename
        fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
