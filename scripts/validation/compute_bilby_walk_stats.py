"""Cache the acceptance-walk statistics of the Bilby reference runs.

The Bilby runs use dynesty's acceptance walk: each new live point is found by a random walk whose
length adapts towards a target number of accepted steps, up to a maximum number of steps
(sampler-kwargs maxmcmc, Bilby default 5000). The per-iteration accepted and rejected step counts
are stored only in the dynesty resume file, so this command reads those files and writes one row
per event. With --per-walk it also writes each event's per-iteration counts.

Run with the Bilby environment, which provides dynesty 3:
    python -B -m scripts.validation.compute_bilby_walk_stats --waveform IMRPhenomXPHM --run-id seed_42
Output: outdir/postprocessing/<waveform>/bilby/<run_id>/walk_stats.csv
        and, with --per-walk, outdir/postprocessing/<waveform>/bilby/<run_id>/walk_steps/<event>.csv
"""

import argparse
import csv
import glob
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import dill
import h5py
import numpy as np

from scripts.shared.paths import BASE_DIR, comparison_directory, run_directory

# Bilby's default walk-length cap (dynesty maxmcmc), used when a run's sampler-kwargs do not set it
DEFAULT_MAX_WALK = 5000


def max_walk(event_dir: Path) -> int:
    """Walk-length cap of one run, from the sampler-kwargs of its complete configuration."""
    from bilby_pipe.utils import convert_string_to_dict

    ini = Path(glob.glob(str(event_dir / "*_config_complete.ini"))[0]).read_text()
    for line in ini.splitlines():
        if line.startswith("sampler-kwargs="):
            kwargs = convert_string_to_dict(line.split("=", 1)[1].strip())
            return int(kwargs.get("maxmcmc", DEFAULT_MAX_WALK))
    return DEFAULT_MAX_WALK


def log_bayes_factor(event_dir: Path) -> tuple[float, float]:
    """Log Bayes factor and its reported uncertainty: the final result, or the result file when
    the run has none (as in scripts.shared.reference_runs.evidence_file)."""
    files = glob.glob(str(event_dir / "final_result" / "*.hdf5")) or glob.glob(
        str(event_dir / "result" / "*_result.hdf5")
    )
    if not files:
        return float("nan"), float("nan")
    with h5py.File(files[0], "r") as h:
        return float(h["log_bayes_factor"][()]), float(h["log_evidence_err"][()])


def walk_stats(event_dir: str, per_walk_dir: Path | None = None) -> dict:
    """Walk statistics over all iterations of one run, optionally saving the per-iteration counts."""
    event_dir = Path(event_dir)
    row = {"event": event_dir.name}
    row["ln_bf"], row["ln_bf_err"] = log_bayes_factor(event_dir)
    resume = glob.glob(str(event_dir / "result" / "*_resume.pickle"))
    if not resume:
        raise FileNotFoundError(f"No resume file in {event_dir / 'result'}")
    with open(resume[0], "rb") as fh:
        sampler = dill.load(fh)[0]
    run = sampler.saved_run.D if hasattr(sampler.saved_run, "D") else sampler.saved_run
    stats = run["proposal_stats"]
    accept = np.array(
        [s["accept"] if isinstance(s, dict) and "accept" in s else np.nan for s in stats]
    )
    reject = np.array(
        [s["reject"] if isinstance(s, dict) and "reject" in s else np.nan for s in stats]
    )
    # The initial live points are drawn from the prior and carry no walk statistics
    walked = np.isfinite(accept) & np.isfinite(reject)
    if per_walk_dir is not None:
        with open(per_walk_dir / f"{event_dir.name}.csv", "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["iteration", "accepted", "rejected"])
            for i in np.flatnonzero(walked):
                writer.writerow([i + 1, int(accept[i]), int(reject[i])])
    accept, steps = accept[walked], (accept + reject)[walked]
    row.update(
        {
            "n_sampled": int(sampler.ndim),
            "n_walks": int(walked.sum()),
            "frac_capped": float(np.mean(steps >= max_walk(event_dir))),
            "accepted_per_point": float(np.mean(accept)),
        }
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--waveform", required=True)
    parser.add_argument("--run-id", default="seed_42")
    parser.add_argument("--procs", type=int, default=4)
    parser.add_argument(
        "--per-walk", action="store_true", help="Also save each event's per-iteration step counts"
    )
    args = parser.parse_args()
    run_dir = run_directory(args.waveform, "bilby", args.run_id, BASE_DIR)
    events = sorted(d for d in run_dir.glob("GW*") if d.is_dir())
    # Finished runs: a final result or a non-empty result file
    finished = [
        d
        for d in events
        if glob.glob(str(d / "final_result" / "*.hdf5"))
        or any(Path(f).stat().st_size > 0 for f in glob.glob(str(d / "result" / "*_result.hdf5")))
    ]
    if len(finished) < len(events):
        print(f"Skipping {len(events) - len(finished)} unfinished runs")
    events = finished
    out = comparison_directory(args.waveform, "bilby", args.run_id, BASE_DIR) / "walk_stats.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    per_walk_dir = out.parent / "walk_steps" if args.per_walk else None
    if per_walk_dir is not None:
        per_walk_dir.mkdir(exist_ok=True)
    with Pool(args.procs) as pool:
        rows = pool.map(partial(walk_stats, per_walk_dir=per_walk_dir), [str(d) for d in events])
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{args.waveform} {args.run_id}: {len(rows)} events -> {out}")


if __name__ == "__main__":
    main()
