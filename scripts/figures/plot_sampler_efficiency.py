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
from scripts.shared.plot_style import (
    COLORS,
    COLUMN_WIDTH_PT,
    FIGSIZE_SCALE,
    SAMPLER_NAMES,
    apply_prd_style,
    fit_to_page,
    page_size,
)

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
    s = FIGSIZE_SCALE
    with plt.rc_context({"xtick.major.size": 2.8 * s, "ytick.major.size": 2.8 * s}):
        # Printed height in TeX points
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=page_size(COLUMN_WIDTH_PT, 252))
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
                    markersize=4.1 * s,
                    markerfacecolor="none",
                    markeredgewidth=0.75 * s,
                    zorder=3,
                )
            count = n_freq[event_key]
            label = f"{count:,}".replace(",", r"\,") if count >= 10000 else str(count)
            ax.set_title(
                r"$N_\mathrm{freq}$" + "\n" + rf"${label}$",
                pad=5 * s,
                fontsize=plt.rcParams["ytick.labelsize"],
            )
            ax.set_xticks(x, WAVEFORM_LABELS, rotation=45, ha="right", rotation_mode="anchor")
            ax.tick_params(axis="x", pad=3 * s)
            ax.set_xlim(-0.32, 2.32)
            # Percentages start at zero; the top is 100 % unless a point needs more room
            ax.set_ylim(0, max(100, float(values.max()) + 3))
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(True, axis="y")
            ax.set_axisbelow(True)
        axes[0].set_ylabel(ylabel, labelpad=3 * s)
        handles = [
            Line2D(
                [],
                [],
                linestyle="none",
                marker=marker,
                color=COLORS[sampler],
                markerfacecolor="none",
                markersize=4.1 * s,
                markeredgewidth=0.75 * s,
                label=SAMPLER_NAMES[sampler],
            )
            for sampler, marker in SAMPLER_MARKERS.items()
        ]
        # The first panel has no points above 60 %, which leaves room for the legend
        axes[0].legend(
            handles=handles,
            loc="upper center",
            frameon=False,
            borderpad=0,
            handletextpad=0.3,
            handlelength=0.8,
        )
        fig.subplots_adjust(left=0.15, right=0.97, bottom=0.14, top=0.88, wspace=0.16)
        fit_to_page(fig)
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
