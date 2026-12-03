"""Prepare a Jim catalogue job array; submit only with --submit."""

import argparse
import os
import shlex
import subprocess
import sys
from datetime import datetime

from scripts.shared.paths import BASE_DIR, run_directory
from scripts.shared.settings import BILBY_TIMING_RUN, SAMPLER_RUN_IDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampler", choices=SAMPLER_RUN_IDS)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--waveform", default="IMRPhenomXPHM")
    parser.add_argument("--likelihood-type", type=int, choices=(0, 1), default=0)
    parser.add_argument("--transform-mode", type=int, default=0)
    parser.add_argument("--n-live", type=int, help="BlackJAX NS AW: number of live points")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bilby-run-id", default=BILBY_TIMING_RUN)
    parser.add_argument("--events", nargs="+")
    parser.add_argument("--partition")
    parser.add_argument("--time", default="24:00:00")
    parser.add_argument("--memory")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print pending events without writing"
    )
    args = parser.parse_args()
    waveform = args.waveform + ("_PM" if args.likelihood_type else "")
    run = run_directory(waveform, args.sampler, args.run_id)
    events = args.events or (BASE_DIR / "configs/event_list.txt").read_text().split()
    pending = [
        event
        for event in events
        if not ((run / event / "samples.csv").exists() and (run / event / "metadata.json").exists())
    ]
    print(f"{len(pending)} pending of {len(events)} events: {run}")
    if args.dry_run or not pending:
        return
    jobs = run / "jobs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    jobs.mkdir(parents=True)
    events_file = jobs / "events.txt"
    events_file.write_text("\n".join(pending) + "\n")
    directives = {
        "job-name": f"{args.sampler}_{args.run_id}",
        "time": args.time,
        "array": f"1-{len(pending)}",
        "gpus": "1",
        "output": str(jobs / "%A_%a.out"),
        "error": str(jobs / "%A_%a.err"),
    }
    if args.partition:
        directives["partition"] = args.partition
    if args.memory:
        directives["mem"] = args.memory
    command = [
        args.python,
        "-m",
        "scripts.analysis.jim.run_event",
        args.sampler,
        "--run-id",
        args.run_id,
        "--waveform",
        args.waveform,
        "--likelihood-type",
        str(args.likelihood_type),
        "--transform-mode",
        str(args.transform_mode),
        "--seed",
        str(args.seed),
        "--bilby-run-id",
        args.bilby_run_id,
    ]
    if args.n_live:
        command += ["--n-live", str(args.n_live)]
    script = "#!/bin/bash\n" + "\n".join(f"#SBATCH --{k}={v}" for k, v in directives.items())
    script += "\nset -euo pipefail\n" + f"cd {shlex.quote(str(BASE_DIR))}\n"
    script += f'event=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {shlex.quote(str(events_file))})\n'
    script += "export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async\nexport XLA_PYTHON_CLIENT_PREALLOCATE=false\n"
    # SMC checkpoint location (see blackjax_smc.CHECKPOINT_ROOT_VARIABLE), fixed when preparing
    if os.environ.get("JIM_CATALOGUE_CHECKPOINT_ROOT"):
        root = os.environ["JIM_CATALOGUE_CHECKPOINT_ROOT"]
        script += f"export JIM_CATALOGUE_CHECKPOINT_ROOT={shlex.quote(root)}\n"
    script += shlex.join(command) + ' --event "$event"\n'
    path = jobs / "array.sbatch"
    path.write_text(script)
    print(f"Prepared {path}")
    if args.submit:
        subprocess.run(["sbatch", str(path)], check=True)


if __name__ == "__main__":
    main()
