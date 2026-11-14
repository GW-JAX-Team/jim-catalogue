"""Catalogue wall time for a given number of parallel runs.

Each event is one run: a Bilby run uses a fixed number of CPU cores and a GPU-sampler
run uses one GPU. With n runs at once, the catalogue wall time is the time until the
last run finishes. Runs are assigned longest first to whichever slot frees up first
(longest processing time first), a standard heuristic for this scheduling problem.
The lower bound max(total / n, longest run) shows how close it is to the optimum.
"""

from __future__ import annotations

import heapq

import numpy as np

# Relative tolerance when testing whether a wall time meets a target.
_TOLERANCE = 1e-9


def catalogue_wall_time(run_hours: np.ndarray, n_slots: int) -> float:
    """Wall time in hours to finish all runs with n_slots runs at once."""
    if n_slots < 1:
        raise ValueError("n_slots must be at least 1")
    loads = [0.0] * min(n_slots, len(run_hours))
    heapq.heapify(loads)
    for hours in sorted(run_hours, reverse=True):
        heapq.heappush(loads, heapq.heappop(loads) + hours)
    return max(loads)


def wall_time_lower_bound(run_hours: np.ndarray, n_slots: int) -> float:
    """No schedule can finish before max(total / n_slots, longest run)."""
    return max(float(np.sum(run_hours)) / n_slots, float(np.max(run_hours)))


def slots_needed(run_hours: np.ndarray, target_hours: float) -> int | None:
    """Smallest number of runs at once that finishes within target_hours, or None."""
    if np.max(run_hours) > target_hours * (1 + _TOLERANCE):
        return None
    for n_slots in range(1, len(run_hours) + 1):
        if catalogue_wall_time(run_hours, n_slots) <= target_hours * (1 + _TOLERANCE):
            return n_slots
    return len(run_hours)
