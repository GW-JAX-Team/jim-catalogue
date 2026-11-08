"""Prepare likelihood benchmark jobs; submit only with --submit."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from scripts.shared.likelihood_benchmarks import (
    BENCH_EVENTS,
    BENCH_WAVEFORMS,
    MIN_TIMED_FRACTION,
    _sampler_batch_mix,
    _sampler_metadata,
)
from scripts.shared.paths import BASE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event-keys",
        nargs="+",
        default=[
            f"{e}_{w}" for e in ("cheap", "median", "expensive") for w in ("xas", "pv2", "xphm")
        ],
    )
    parser.add_argument("--partition")
    parser.add_argument("--time", default="01:00:00")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--outdir", type=Path, default=BASE_DIR / "outdir/benchmarks/likelihood")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for key in args.event_keys:
        event_key, waveform_key = key.rsplit("_", 1)
        waveforms = BENCH_WAVEFORMS | {"pv2pm": "IMRPhenomPv2_PM"}
        batches = sorted(
            {
                batch
                for sampler, metadata in _sampler_metadata(
                    BASE_DIR, waveforms[waveform_key], BENCH_EVENTS[event_key]
                )
                for batch, fraction in _sampler_batch_mix(sampler, metadata).items()
                if fraction >= MIN_TIMED_FRACTION
            }
        )
        command = [
            args.python,
            "-m",
            "scripts.benchmarks.measure_likelihood_throughput",
            "--event-key",
            key,
            "--outdir",
            str(args.outdir),
            "--extra-batches",
            *map(str, batches),
        ]
        print(shlex.join(command))
        if args.dry_run:
            continue
        jobs = args.outdir / "jobs"
        jobs.mkdir(parents=True, exist_ok=True)
        directives = {
            "job-name": f"likelihood_{key}",
            "time": args.time,
            "gpus": "1",
            "output": str(jobs / f"{key}-%j.out"),
            "error": str(jobs / f"{key}-%j.err"),
        }
        if args.partition:
            directives["partition"] = args.partition
        text = "#!/bin/bash\n" + "\n".join(f"#SBATCH --{k}={v}" for k, v in directives.items())
        text += (
            "\nset -euo pipefail\n"
            + f"cd {shlex.quote(str(BASE_DIR))}\n"
            + "export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async\nexport XLA_PYTHON_CLIENT_PREALLOCATE=false\n"
            + shlex.join(command)
            + "\n"
        )
        path = jobs / f"{key}.sbatch"
        path.write_text(text)
        if args.submit:
            subprocess.run(["sbatch", str(path)], check=True)


if __name__ == "__main__":
    main()
