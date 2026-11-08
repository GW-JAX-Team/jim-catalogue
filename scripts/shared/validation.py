"""Posterior agreement criteria and saved marginal comparisons (millibits)."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.shared.paths import comparison_directory
from scripts.shared.settings import (
    JSD_FIXED_PERCENTILE,
    JSD_NOISE_FACTOR,
    SAMPLER_RUN_IDS,
    SEED_VALIDATION_WAVEFORM,
)


def seed_noise_thresholds(pairs: pd.DataFrame, sampler: str) -> dict:
    """Bilby seed-to-seed noise per event and parameter, for one sampler."""
    n_label = sampler if sampler in set(pairs.n_label) else "default"
    noise = pairs[pairs.n_label == n_label].groupby(["event", "parameter"]).jsd_mbits.max()
    return {event: values.droplevel(0).to_dict() for event, values in noise.groupby(level=0)}


def seed_fixed_threshold(
    pairs: pd.DataFrame, sampler: str, percentile: float = JSD_FIXED_PERCENTILE
) -> float:
    """The fixed term X of union_pass, in mbits: a percentile of all Bilby-vs-Bilby pair JSDs
    (every event, parameter and pair) at the sampler's sample size, as in
    seed_noise_thresholds.
    """
    n_label = sampler if sampler in set(pairs.n_label) else "default"
    return float(np.percentile(pairs[pairs.n_label == n_label].jsd_mbits, percentile))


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


def sampler_seed_jsd_file(sampler: str) -> Path:
    """A sampler's JSDs against each Bilby run (sampler_seed_jsd.py)."""
    return (
        comparison_directory(SEED_VALIDATION_WAVEFORM, sampler, SAMPLER_RUN_IDS[sampler])
        / "js_divergences_seeds.csv"
    )


def load_seed_jsds(sampler: str) -> dict:
    """{seed: {event: {param: mbits}}} from sampler_seed_jsd_file, normalized names."""
    table = pd.read_csv(sampler_seed_jsd_file(sampler))
    return {
        seed: {
            event: dict(zip(rows.parameter, rows.jsd_mbits))
            for event, rows in by_seed.groupby("event")
        }
        for seed, by_seed in table.groupby("seed")
    }


def seed_validation(sampler: str, pairs: pd.DataFrame) -> dict:
    """any_seed_pass for one sampler with the locked JSD_FIXED_PERCENTILE and JSD_NOISE_FACTOR."""
    return any_seed_pass(
        load_seed_jsds(sampler),
        seed_noise_thresholds(pairs, sampler),
        seed_fixed_threshold(pairs, sampler),
        JSD_NOISE_FACTOR,
    )


def seed_validation_passed(sampler: str, pairs: pd.DataFrame) -> dict:
    """{event: passed} under seed_validation."""
    return {event: result[0] for event, result in seed_validation(sampler, pairs).items()}
