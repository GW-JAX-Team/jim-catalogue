"""Posterior agreement criteria and saved marginal comparisons (millibits)."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.shared.paths import comparison_directory
from scripts.shared.settings import (
    BILBY_SEEDS,
    JSD_FLOOR_MAX_FALSE_REJECTIONS,
    JSD_NOISE_FACTOR,
    SAMPLER_RUN_IDS,
    SEED_PAIR_JSD_FILES,
    SEED_VALIDATION_WAVEFORM,
)


def seed_noise_thresholds(pairs: pd.DataFrame, sampler: str) -> dict:
    """Bilby seed-to-seed noise per event and parameter, for one sampler."""
    n_label = sampler if sampler in set(pairs.n_label) else "default"
    noise = pairs[pairs.n_label == n_label].groupby(["event", "parameter"]).jsd_mbits.max()
    return {event: values.droplevel(0).to_dict() for event, values in noise.groupby(level=0)}


def held_out_required_floors(
    pairs: pd.DataFrame, n_label: str, k: float = JSD_NOISE_FACTOR
) -> pd.Series:
    """Held-out test of the criterion with Bilby runs in place of a sampler.

    Each Bilby run is held out in turn and judged against the other four runs of the same event,
    with D^max taken from the six pairs among those four. For each held-out run and event, this
    returns the smallest floor at which the run passes (zero if D^max alone suffices), indexed by
    (held-out seed, event).
    """
    p = pairs[pairs.n_label == n_label]
    parts = {}
    for seed in BILBY_SEEDS:
        involved = (p.seed_a == seed) | (p.seed_b == seed)
        d_max = k * p[~involved].groupby(["event", "parameter"]).jsd_mbits.max()
        held = p[involved].join(d_max.rename("d_max"), on=["event", "parameter"])
        held = held.assign(
            other=np.where(held.seed_a == seed, held.seed_b, held.seed_a),
            excess=held.jsd_mbits.where(held.jsd_mbits > held.d_max, 0.0),
        )
        # Pass against one other run needs every exceeding parameter within the floor.
        parts[seed] = held.groupby(["event", "other"]).excess.max().groupby(level=0).min()
    return pd.concat(parts, names=["seed", "event"])


def expected_false_rejections(required: pd.Series, floor: float) -> float:
    """Expected number of held-out runs rejected in a catalogue of the same size."""
    n_events = required.index.get_level_values("event").nunique()
    return float((required > floor).mean() * n_events)


def floor_for_sample_size(
    pairs: pd.DataFrame, n_label: str, target: float = JSD_FLOOR_MAX_FALSE_REJECTIONS
) -> float:
    """Smallest floor with at most `target` expected held-out false rejections at one sample size."""
    required = held_out_required_floors(pairs, n_label)
    n_events = required.index.get_level_values("event").nunique()
    allowed = int(np.floor(target * len(required) / n_events + 1e-9))
    ordered = np.sort(required.to_numpy())[::-1]
    return float(ordered[allowed]) if allowed < len(ordered) else 0.0


def validation_floor(pairs: pd.DataFrame, target: float = JSD_FLOOR_MAX_FALSE_REJECTIONS) -> float:
    """D_floor, in mbits: the smallest floor with at most `target` expected false rejections of a
    held-out Bilby run at every sample size in the pair table. One value for all samplers."""
    return max(floor_for_sample_size(pairs, n_label, target) for n_label in set(pairs.n_label))


def union_pass(js_divergences: dict, noise: dict, x: float, k: float) -> dict:
    """Validation of a sampler against one Bilby run."""
    results = {}
    for event, jsds in js_divergences.items():
        if event not in noise:
            continue
        ratios = {}
        for param, value in jsds.items():
            threshold = max(x, k * noise[event][param])
            ratios[param] = value / threshold if threshold > 0 else (0.0 if value == 0 else np.inf)
        worst = max(ratios, key=ratios.get)
        results[event] = (ratios[worst] <= 1, worst, ratios[worst])
    return results


def any_seed_pass(seed_jsds: dict, noise: dict, x: float, k: float) -> dict:
    """Validation of a sampler against every Bilby run (union_pass per run)."""
    per_seed = {seed: union_pass(jsds, noise, x, k) for seed, jsds in seed_jsds.items()}
    results = {}
    for event in sorted(set.intersection(*(set(r) for r in per_seed.values()))):
        seed = min(per_seed, key=lambda s: per_seed[s][event][2])
        passed, worst, ratio = per_seed[seed][event]
        results[event] = (passed, seed, worst, ratio)
    return results


def sampler_seed_jsd_file(sampler: str, reference: str = "full") -> Path:
    """A sampler's JSDs against each Bilby run of a reference ensemble
    (compute_sampler_reference_jsds.py)."""
    name = (
        "js_divergences_seeds.csv"
        if reference == "full"
        else f"js_divergences_{reference}_seeds.csv"
    )
    return comparison_directory(SEED_VALIDATION_WAVEFORM, sampler, SAMPLER_RUN_IDS[sampler]) / name


def load_seed_jsds(sampler: str, reference: str = "full") -> dict:
    """{seed: {event: {param: mbits}}} from sampler_seed_jsd_file, normalized names."""
    table = pd.read_csv(sampler_seed_jsd_file(sampler, reference))
    return {
        seed: {
            event: dict(zip(rows.parameter, rows.jsd_mbits))
            for event, rows in by_seed.groupby("event")
        }
        for seed, by_seed in table.groupby("seed")
    }


def seed_validation(
    sampler: str, pairs: pd.DataFrame, reference: str = "full", floor: float | None = None
) -> dict:
    """any_seed_pass for one sampler against a reference ensemble.

    `pairs` are the main reference pairs, which set the floor; D^max comes from the pairs of the
    chosen ensemble, at the sampler's sample size.
    """
    reference_pairs = pairs if reference == "full" else pd.read_csv(SEED_PAIR_JSD_FILES[reference])
    return any_seed_pass(
        load_seed_jsds(sampler, reference),
        seed_noise_thresholds(reference_pairs, sampler),
        validation_floor(pairs) if floor is None else floor,
        JSD_NOISE_FACTOR,
    )


def seed_validation_passed(sampler: str, pairs: pd.DataFrame) -> dict:
    """{event: passed} under seed_validation."""
    return {event: result[0] for event, result in seed_validation(sampler, pairs).items()}
