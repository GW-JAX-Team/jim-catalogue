"""Plot one event's sampler and Bilby posteriors without writing validation tables."""

import argparse
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np

from scripts.shared.comparison import (
    ALIGNED_SPIN_WAVEFORMS,
    get_common_params,
    get_param_mapping,
    load_bilby,
    load_jim,
)
from scripts.shared.paths import BASE_DIR, run_directory
from scripts.shared.plot_style import COLORS, PARAM_LABELS, SAMPLER_NAMES, apply_prd_style
from scripts.shared.results import normalize_param_name
from scripts.shared.settings import BILBY_TIMING_RUN, SAMPLER_RUN_IDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampler", choices=SAMPLER_RUN_IDS)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reference-run", default=BILBY_TIMING_RUN)
    parser.add_argument("--waveform", default="IMRPhenomXPHM")
    parser.add_argument("--events", nargs="+")
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--plots-dir", type=Path, default=BASE_DIR / "plots/corners")
    args = parser.parse_args()
    apply_prd_style()
    candidate_run = run_directory(args.waveform, args.sampler, args.run_id)
    reference_run = run_directory(args.waveform, "bilby", args.reference_run)
    events = args.events or sorted(
        p.name for p in candidate_run.glob("GW*") if (p / "samples.csv").exists()
    )
    for event in events:
        candidate = load_jim(candidate_run / event / "samples.csv")
        files = list((reference_run / event / "result").glob("*_result.hdf5"))
        if len(files) != 1:
            raise RuntimeError(f"{event}: expected one Bilby result")
        reference, time_frame, sky_frame, _ = load_bilby(files[0])
        aligned = args.waveform.removesuffix("_PM") in ALIGNED_SPIN_WAVEFORMS
        mapping = get_param_mapping(time_frame, sky_frame, aligned_spin=aligned)
        params = get_common_params(candidate, reference, mapping, aligned_spin=aligned)
        inverse = {v: k for k, v in mapping.items()}
        samples = [
            np.column_stack([reference[p] for p in params]),
            np.column_stack([candidate[inverse[p]] for p in params]),
        ]
        rng = np.random.default_rng(1234)
        for i, array in enumerate(samples):
            if len(array) > args.max_samples:
                samples[i] = array[rng.choice(len(array), args.max_samples, replace=False)]
        labels = [PARAM_LABELS[normalize_param_name(p)] for p in params]
        # Same axis ranges for both sets, and unit total weight per set, so the 1D histograms
        # compare densities even when the two sample sets differ in size.
        both = np.vstack(samples)
        ranges = list(zip(both.min(axis=0), both.max(axis=0)))
        common = dict(labels=labels, range=ranges, plot_datapoints=False)
        fig = corner.corner(
            samples[0],
            weights=np.full(len(samples[0]), 1 / len(samples[0])),
            color=COLORS["bilby"],
            **common,
        )
        corner.corner(
            samples[1],
            fig=fig,
            weights=np.full(len(samples[1]), 1 / len(samples[1])),
            color=COLORS[args.sampler],
            **common,
        )
        fig.suptitle(f"{event}: {SAMPLER_NAMES[args.sampler]} / Bilby")
        output = (
            args.plots_dir
            / args.waveform
            / args.sampler
            / args.run_id
            / args.reference_run
            / f"{event}.pdf"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output)
        plt.close(fig)
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
