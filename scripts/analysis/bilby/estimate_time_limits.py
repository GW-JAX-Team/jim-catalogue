"""Estimate Bilby job limits from an explicitly selected completed run."""

import argparse
import re
from pathlib import Path

import h5py

LIMIT_STEPS = [30, 60, 90, 120, 180, 240, 360, 480, 720, 960, 1440, 2160, 2880, 4320, 5760, 7200]


def estimate_limit(
    event: str, config: str, reference: Path, factor: float = 2.0, overhead: float = 10.0
) -> str:
    hours, minutes, seconds = re.search(
        r"^scheduler-analysis-time\s*=\s*(\d+):(\d+):(\d+)", config, re.M
    ).groups()
    cap = 60 * int(hours) + int(minutes) + int(seconds) / 60
    files = list((reference / event / "result").glob("*_result.hdf5"))
    limit = cap
    if len(files) == 1:
        with h5py.File(files[0]) as stream:
            required = overhead + factor * float(stream["sampling_time"][()]) / 60
        rounded = next((step for step in LIMIT_STEPS if step >= required), LIMIT_STEPS[-1])
        limit = min(cap, rounded)
    return f"{int(limit // 60):02d}:{int(limit % 60):02d}:00"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", nargs="+")
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--factor", type=float, default=2.0)
    args = parser.parse_args()
    for event in args.events:
        config = (args.config_dir / f"{event}_config.ini").read_text()
        print(event, estimate_limit(event, config, args.reference_dir, args.factor))


if __name__ == "__main__":
    main()
