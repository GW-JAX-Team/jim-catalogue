"""Prepare Bilby runs with explicit seeds and optional bilby_pipe submission."""

import argparse
import ast
import re
import shlex
import shutil
import subprocess
from pathlib import Path

from scripts.shared.paths import BASE_DIR, run_directory


def update_setting(text: str, name: str, value: object) -> str:
    line = f"{name} = {value}"
    pattern = rf"^{re.escape(name)}\s*=.*$"
    if re.search(pattern, text, flags=re.M):
        return re.sub(pattern, lambda _: line, text, flags=re.M)
    return text.rstrip() + "\n" + line + "\n"


def prepare_config(
    event: str,
    seed: int,
    run_id: str,
    waveform: str,
    phase_marginalization: bool,
    config_dir: Path,
    base_dir: Path,
    environment: str | None = None,
    partition: str | None = None,
    distance_marginalization: bool = False,
    max_mcmc: int | None = None,
) -> tuple[Path, str]:
    waveform_dir = waveform + ("_PM" if phase_marginalization else "")
    run = run_directory(waveform_dir, "bilby", run_id, base_dir)
    text = (config_dir / f"{event}_config.ini").read_text()
    # Resolve portable paths in the committed templates for bilby_pipe's working directory.
    text = text.replace("${REPO_ROOT}", str(base_dir.resolve()))
    settings = {
        "outdir": run / event,
        "sampling-seed": seed,
        "waveform-approximant": waveform,
        "phase-marginalization": str(phase_marginalization),
    }
    if distance_marginalization:
        settings["distance-marginalization"] = "True"
        # Built before launch by distance_lookup.py, so runs launched together do not share one.
        settings["distance-marginalization-lookup-table"] = (
            run / event / "distance_marginalization_lookup.npz"
        )
    if max_mcmc is not None:
        # Cap on the attempted steps of each acceptance walk (dynesty default 5000).
        kwargs = ast.literal_eval(
            re.search(r"^sampler-kwargs\s*=\s*(.*)$", text, flags=re.M).group(1)
        )
        settings["sampler-kwargs"] = {**kwargs, "maxmcmc": max_mcmc}
    for key, value in settings.items():
        text = update_setting(text, key, value)
    text = re.sub(r"^scheduler-env\s*=.*\n?", "", text, flags=re.M)
    scheduler = re.search(r"^scheduler-args\s*=\s*(.*)$", text, flags=re.M)
    arguments = scheduler.group(1).split() if scheduler else []
    arguments = [x for x in arguments if not x.startswith(("mail-", "partition="))]
    if partition:
        arguments.append(f"partition={partition}")
    text = update_setting(text, "scheduler-args", " ".join(arguments))
    if environment:
        text = update_setting(text, "scheduler-env", environment)
    if waveform in {"IMRPhenomXAS", "IMRPhenomXHM"}:
        for index in (1, 2):
            text = re.sub(
                rf"^  a_{index} = .*",
                lambda _, i=index: (
                    f"  chi_{i} = Uniform(minimum=-0.99, maximum=0.99, name='chi_{i}', "
                    f"latex_label='$\\chi_{i}$', unit=None),"
                ),
                text,
                flags=re.M,
            )
        text = re.sub(r"^  (tilt_1|tilt_2|phi_12|phi_jl) = .*\n?", "", text, flags=re.M)
    return run / "configs" / f"{event}_config.ini", text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-id", help="Default: seed_<seed>")
    parser.add_argument("--waveform", default="IMRPhenomXPHM")
    parser.add_argument("--phase-marginalization", action="store_true")
    parser.add_argument("--distance-marginalization", action="store_true")
    parser.add_argument(
        "--max-mcmc", type=int, help="Cap on attempted steps per acceptance walk (default 5000)"
    )
    parser.add_argument("--events", nargs="+")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--environment", help="Activation script for scheduled jobs")
    parser.add_argument("--partition")
    parser.add_argument("--reference-run", help="Bilby run used to estimate event time limits")
    parser.add_argument("--time-factor", type=float, default=2.0)
    parser.add_argument(
        "--bilby-pipe", default="bilby_pipe", help="Executable from the Bilby environment"
    )
    parser.add_argument(
        "--prepare-jobs", action="store_true", help="Run bilby_pipe to prepare job scripts"
    )
    parser.add_argument(
        "--submit", action="store_true", help="Prepare and submit through bilby_pipe"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without writing or running"
    )
    args = parser.parse_args()
    config_dir = args.config_dir or args.base_dir / "configs/bilby"
    events = args.events or (args.base_dir / "configs/event_list.txt").read_text().split()
    run_id = args.run_id or f"seed_{args.seed}"
    waveform_dir = args.waveform + ("_PM" if args.phase_marginalization else "")
    commands = []
    for event in events:
        path, text = prepare_config(
            event,
            args.seed,
            run_id,
            args.waveform,
            args.phase_marginalization,
            config_dir,
            args.base_dir,
            args.environment,
            args.partition,
            args.distance_marginalization,
            args.max_mcmc,
        )
        if args.reference_run:
            from scripts.analysis.bilby.estimate_time_limits import estimate_limit

            reference = run_directory(waveform_dir, "bilby", args.reference_run, args.base_dir)
            text = update_setting(
                text,
                "scheduler-analysis-time",
                estimate_limit(event, text, reference, args.time_factor),
            )
        command = [args.bilby_pipe, str(path)] + (["--submit"] if args.submit else [])
        print(shlex.join(command))
        if args.dry_run:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        commands.append(command)
    if not (args.prepare_jobs or args.submit):
        return
    if args.distance_marginalization:
        python = Path(shutil.which(args.bilby_pipe)).with_name("python")
        configs = [command[1] for command in commands]
        subprocess.run(
            [str(python), "-m", "scripts.analysis.bilby.distance_lookup", *configs],
            cwd=args.base_dir,
            check=True,
        )
    for command in commands:
        subprocess.run(command, cwd=args.base_dir, check=True)


if __name__ == "__main__":
    main()
