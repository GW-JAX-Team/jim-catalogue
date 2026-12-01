"""Regenerate the current paper figures and TeX files from saved analysis inputs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from scripts.shared.paths import BASE_DIR, PAPER_PLOTS_DIR, TABLES_DIR

FIGURES = (
    "wall-time-distributions.pdf",
    "speedup-decomposition-medians.pdf",
    "batch-scaling-likelihood-speedup.pdf",
    "batch-scaling-likelihood-parity.pdf",
    "sampler-efficiency.pdf",
    "likelihood-share.pdf",
    "js-divergence-violins-xphm-all.pdf",
    "evidence-hist-ns-xphm-all.pdf",
    "evidence-hist-smc-xphm-all.pdf",
    "bilby-pair-jsd.pdf",
    "criterion-calibration.pdf",
    "smc-evidence-first-step.pdf",
    "posterior-examples.pdf",
    "flowmc-time-samples.pdf",
)
TABLE_COMMANDS = (
    "generate_performance_macros",
    "generate_likelihood_macros",
    "generate_validation_macros",
    "generate_walltime_macros",
    "generate_evidence_macros",
    "generate_analysis_macros",
)
FIGURE_COMMANDS = (
    "plot_wall_times",
    "plot_speedup_decomposition",
    "plot_likelihood_throughput",
    "plot_sampler_efficiency",
    "plot_posterior_agreement",
    "plot_evidence",
    "plot_reference_variability",
    "plot_posterior_examples",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="Output directory containing data/ and plots/"
    )
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    tables = args.output_dir.resolve() / "data" if args.output_dir else TABLES_DIR
    plots = args.output_dir.resolve() / "plots" if args.output_dir else PAPER_PLOTS_DIR
    environment = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    for command in TABLE_COMMANDS:
        subprocess.run(
            [sys.executable, "-B", "-m", f"scripts.tables.{command}", "--tex-dir", str(tables)],
            cwd=BASE_DIR,
            env=environment,
            check=True,
        )
    if args.tables_only:
        return
    for command in FIGURE_COMMANDS:
        subprocess.run(
            [sys.executable, "-B", "-m", f"scripts.figures.{command}", "--plots-dir", str(plots)],
            cwd=BASE_DIR,
            env=environment,
            check=True,
        )
    missing = [name for name in FIGURES if not (plots / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing paper figures: {missing}")
    print(
        f"Generated six TeX files and {len(FIGURES)} paper figures. Supporting diagnostics: {tables}."
    )


if __name__ == "__main__":
    main()
