#!/usr/bin/env python3
"""
Per-event SLURM time limits from a reference run of the same events.

A running job holds its whole time limit against the GPU budget, so each event gets
``overhead + factor * (reference sampling time)``, rounded up to one of a few fixed
limits (one array job is submitted per limit). Every earlier attempt of the event (a
log of it left in the log directory, i.e. a task that did not finish) doubles the
limit, so a task cut off before its first checkpoint is not resubmitted with the same
limit. Events without a reference time get the maximum.

Usage: python time_limits.py EVENTS_FILE REFERENCE_DIR LOG_DIR [--factor 2.0]
Prints "<event> <HH:MM:SS>" for every event in EVENTS_FILE.
"""

import argparse
import glob
import json
import os

# Allowed limits in minutes; the last one is the cap.
LIMIT_STEPS = [30, 60, 90, 120, 180, 240, 360, 480, 720, 960, 1440, 2160, 2880]


def round_up(minutes):
    """The smallest allowed limit that is at least ``minutes`` (the cap if none is)."""
    return next((step for step in LIMIT_STEPS if step >= minutes), LIMIT_STEPS[-1])


def reference_minutes(reference_dir, event):
    """Sampling time of ``event`` in the reference run, or None if it has none."""
    path = os.path.join(reference_dir, event, "metadata.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f).get("sampling_time_minutes")


def n_attempts(log_dir, event):
    """Earlier tasks of ``event`` whose log is still in ``log_dir`` (finished tasks move theirs)."""
    count = 0
    for log in glob.glob(os.path.join(log_dir, "*.out")):
        with open(log) as f:
            if f.readline().rstrip().endswith(f": {event}"):
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("events_file")
    parser.add_argument(
        "reference_dir", help="run directory with <event>/metadata.json"
    )
    parser.add_argument("log_dir", help="the array jobs' log directory")
    parser.add_argument(
        "--factor", type=float, default=2.0, help="limit per reference minute"
    )
    parser.add_argument(
        "--overhead", type=float, default=10.0, help="minutes for set-up and output"
    )
    args = parser.parse_args()

    with open(args.events_file) as f:
        events = f.read().split()
    for event in events:
        minutes = reference_minutes(args.reference_dir, event)
        if minutes is None:
            limit = LIMIT_STEPS[-1]
        else:
            limit = round_up(args.overhead + args.factor * minutes)
            limit = round_up(limit * 2 ** n_attempts(args.log_dir, event))
        print(f"{event} {limit // 60:02d}:{limit % 60:02d}:00")


if __name__ == "__main__":
    main()
