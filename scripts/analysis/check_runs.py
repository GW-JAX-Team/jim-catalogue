"""Report completed and missing events for an explicitly selected analysis run."""

import argparse
from pathlib import Path

from scripts.shared.paths import BASE_DIR, run_directory


def is_complete(directory: Path, sampler: str) -> bool:
    if sampler == "bilby":
        return bool(list((directory / "final_result").glob("*.hdf5")))
    return (directory / "metadata.json").is_file() and any(
        (directory / name).is_file() for name in ("samples.csv", "samples.npz")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampler")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--waveform", default="IMRPhenomXPHM")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    args = parser.parse_args()
    events = (args.base_dir / "configs/event_list.txt").read_text().split()
    run = run_directory(args.waveform, args.sampler, args.run_id, args.base_dir)
    missing = [event for event in events if not is_complete(run / event, args.sampler)]
    print(f"{len(events) - len(missing)}/{len(events)} complete: {run}")
    if missing:
        print("Missing:", " ".join(missing))


if __name__ == "__main__":
    main()
