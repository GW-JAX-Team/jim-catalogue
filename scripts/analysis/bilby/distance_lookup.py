"""Build the distance-marginalisation lookup tables of Bilby runs before they are launched.

bilby_pipe only uses a lookup table that already exists. Otherwise each data-generation job builds
one in its working directory, which all runs launched together share. The table depends only on
the luminosity-distance prior, so it is built once per distinct prior and copied to the
distance-marginalization-lookup-table path of every run that uses that prior.

Run with the Python of the Bilby environment used by the jobs.
"""

import argparse
import hashlib
import re
import shutil
from multiprocessing import Pool
from pathlib import Path

import bilby
from bilby_pipe.utils import convert_prior_string_input


def read_run(config: Path) -> tuple[bilby.gw.prior.BBHPriorDict, bool, Path]:
    """The priors, phase-marginalisation flag and lookup-table path of a bilby_pipe config."""
    text = config.read_text()
    block = re.search(r"^prior-dict\s*=\s*(\{.*?^\})", text, re.M | re.S).group(1)
    priors = bilby.gw.prior.BBHPriorDict(
        dictionary=convert_prior_string_input(block.replace("\n", ""))
    )
    phase = re.search(r"^phase-marginalization\s*=\s*(\S+)", text, re.M).group(1) == "True"
    table = re.search(r"^distance-marginalization-lookup-table\s*=\s*(\S+)", text, re.M).group(1)
    return priors, phase, Path(table)


def build(task: tuple[bilby.gw.prior.BBHPriorDict, bool, Path]) -> Path:
    """Build a table with Bilby; the detector data do not enter the table."""
    priors, phase, path = task
    interferometers = bilby.gw.detector.InterferometerList(["H1", "L1"])
    interferometers.set_strain_data_from_zero_noise(
        sampling_frequency=256, duration=4, start_time=0
    )
    waveform_generator = bilby.gw.WaveformGenerator(
        duration=4,
        sampling_frequency=256,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
    )
    bilby.gw.likelihood.GravitationalWaveTransient(
        interferometers,
        waveform_generator,
        priors=priors,
        distance_marginalization=True,
        phase_marginalization=phase,
        distance_marginalization_lookup_table=str(path),
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()

    runs = {}
    for config in args.configs:
        priors, phase, table = read_run(config)
        prior = repr(priors["luminosity_distance"]) + f" phase={phase}"
        key = hashlib.sha256(prior.encode()).hexdigest()[:16]
        # Shared by all run IDs under the same waveform directory.
        cache = table.parents[2] / ".distance_lookup" / f"{key}.npz"
        if not table.exists():
            runs.setdefault(cache, (priors, phase, []))[2].append(table)

    todo = [(priors, phase, path) for path, (priors, phase, _) in runs.items() if not path.exists()]
    print(f"{len(args.configs)} runs, {len(runs)} priors without a table, {len(todo)} to build")
    if todo:
        todo[0][2].parent.mkdir(parents=True, exist_ok=True)
        with Pool(min(args.processes, len(todo))) as pool:
            for path in pool.imap_unordered(build, todo):
                print(f"  built {path}")
    for cache, (_, _, tables) in runs.items():
        for table in tables:
            table.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cache, table)


if __name__ == "__main__":
    main()
