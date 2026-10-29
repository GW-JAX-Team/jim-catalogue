#!/usr/bin/env python3
"""
Per-event SLURM time limits for Bilby runs from the reference (seed 42) run.

A running job holds its whole time limit against the CPU budget, so each event gets
``overhead + factor * (reference sampling time)``, rounded up to one of a few fixed
limits and capped at the ``scheduler-analysis-time`` of the event's config. Events
without a reference result get the config's limit.

Usage: python time_limits.py EVENT [EVENT ...] [--factor 2.0]
Prints "<event> <HH:MM:SS>" for every event.
"""

import argparse
import glob
import os
import re

import h5py

PROJECT_ROOT = "/home/cng/projects/jim-catalogue"
REFERENCE_DIR = os.path.join(PROJECT_ROOT, "outdir/IMRPhenomXPHM/bilby")
CONFIG_DIR = os.path.join(PROJECT_ROOT, "bilby_configs")

# Allowed limits in minutes (as for the jim runs, extended to 120 h).
LIMIT_STEPS = [30, 60, 90, 120, 180, 240, 360, 480, 720, 960, 1440, 2160, 2880, 4320, 5760, 7200]


def round_up(minutes):
    """The smallest allowed limit that is at least ``minutes`` (the largest if none is)."""
    return next((step for step in LIMIT_STEPS if step >= minutes), LIMIT_STEPS[-1])


def config_minutes(event):
    """``scheduler-analysis-time`` of the event's config, in minutes."""
    with open(os.path.join(CONFIG_DIR, f"{event}_config.ini")) as f:
        hours, minutes, _ = re.search(
            r"^scheduler-analysis-time = (\d+):(\d+):(\d+)", f.read(), re.M
        ).groups()
    return 60 * int(hours) + int(minutes)


def reference_minutes(event):
    """Sampling time of ``event`` in the reference run, or None if it has none."""
    paths = glob.glob(os.path.join(REFERENCE_DIR, event, "result", "*_result.hdf5"))
    if len(paths) != 1:
        return None
    with h5py.File(paths[0], "r") as f:
        return float(f["sampling_time"][()]) / 60


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("events", nargs="+")
    parser.add_argument(
        "--factor", type=float, default=2.0, help="limit per reference minute"
    )
    parser.add_argument(
        "--overhead", type=float, default=10.0, help="minutes for set-up and output"
    )
    args = parser.parse_args()

    for event in args.events:
        cap = config_minutes(event)
        minutes = reference_minutes(event)
        if minutes is None:
            limit = cap
        else:
            limit = min(round_up(args.overhead + args.factor * minutes), cap)
        print(f"{event} {limit // 60:02d}:{limit % 60:02d}:00")


if __name__ == "__main__":
    main()
