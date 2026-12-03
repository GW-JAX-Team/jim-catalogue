"""Regenerate the current paper figures and TeX files from saved analysis inputs."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from scripts.shared.paths import BASE_DIR, PAPER_PLOTS_DIR, TABLES_DIR

FIGURES = (
    "wall-time-distributions.pdf",
    "speedup-decomposition-medians.pdf",
    "batch-scaling-likelihood-speedup.pdf",
    "batch-scaling-likelihood-parity.pdf",
    "sampler-efficiency.pdf",
    "likelihood-share.pdf",
    "jsd-boxes-xphm-all.pdf",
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


def extract_archive(
    path: Path, staging: Path, expected_files: int, expected_bytes: int, expected_sha256: str
) -> None:
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != expected_bytes:
            raise ValueError(f"{path.name}: archive size differs from MANIFEST.txt")
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError(f"{path.name}: SHA-256 differs from MANIFEST.txt")
        stream.seek(0)

        count = 0
        with tarfile.open(fileobj=stream, mode="r:*") as archive:
            for member in archive:
                relative = PurePosixPath(member.name)
                if (
                    not relative.parts
                    or relative.parts[0] != "outdir"
                    or ".." in relative.parts
                    or "\\" in member.name
                ):
                    raise ValueError(f"{path.name}: invalid release path {member.name!r}")
                if member.isdir():
                    continue
                if not member.isfile() or len(relative.parts) < 2:
                    raise ValueError(f"{path.name}: expected a regular file at {member.name!r}")
                if (staging / relative).exists():
                    raise ValueError(f"{path.name}: duplicate release path {member.name!r}")
                archive.extract(member, staging, filter="data")
                count += 1
        if count != expected_files:
            raise ValueError(f"{path.name}: file count differs from MANIFEST.txt")


def extract_release(archives_dir: Path) -> None:
    destination = BASE_DIR / "outdir"
    if os.path.lexists(destination):
        raise FileExistsError(f"{destination} already exists. Omit --archives-dir to use it.")

    with (archives_dir / "MANIFEST.txt").open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        if next(rows, []) != ["archive", "files", "bytes", "sha256", "contents"]:
            raise ValueError("Invalid archive header in MANIFEST.txt")
        archives = list(rows)
    if not archives:
        raise ValueError("No archives listed in MANIFEST.txt")

    with tempfile.TemporaryDirectory(prefix=".paper-release-", dir=BASE_DIR) as temporary:
        staging = Path(temporary)
        for name, count, size, checksum, _ in archives:
            if name != Path(name).name or "\\" in name or not name.endswith((".tar", ".tar.gz")):
                raise ValueError(f"Invalid archive filename in MANIFEST.txt: {name!r}")
            print(f"Verifying and extracting {name}", flush=True)
            extract_archive(archives_dir / name, staging, int(count), int(size), checksum)
        if os.path.lexists(destination):
            raise FileExistsError(f"{destination} already exists. Omit --archives-dir to use it.")
        (staging / "outdir").rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="Output directory containing data/ and plots/"
    )
    parser.add_argument(
        "--archives-dir",
        type=Path,
        help="Directory containing the data release archives and MANIFEST.txt",
    )
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    if args.archives_dir is not None:
        try:
            extract_release(args.archives_dir)
        except (OSError, ValueError, tarfile.TarError, csv.Error) as error:
            parser.error(str(error))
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
