"""Adapt the SMC-GW marginal JSD estimator to Bilby priors; results are millibits."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from scripts.shared.vendor.gw_smc_js import calc_median_error, calculate_js

# Treat these Sine/Cosine-prior parameters as unbounded, as in Williams et al. (2025).
DEFAULT_UNBOUNDED_OVERRIDE = ("theta_jn", "tilt_1", "tilt_2", "dec")


JSD_UNIT = "mbits"
_MBITS_PER_BIT = 1000  # display/storage rescale only -- see JSDResult docstring


class JSDResult(NamedTuple):
    """Per-parameter JSD summary."""

    median: float
    upper: float
    lower: float
    values: tuple
    n_samples_used: int


def jsd_1d(
    samples1,
    samples2,
    param_name: str,
    prior,
    rng: np.random.Generator,
    *,
    n_tests: int = 10,
    n_samples: int = 5000,
    xsteps: int = 100,
    base: float = 2,
    unbounded_override: Sequence[str] = DEFAULT_UNBOUNDED_OVERRIDE,
) -> JSDResult:
    """Return marginal JSD repeats and their median/error offsets in millibits."""
    if param_name in unbounded_override or (prior.minimum is None and prior.maximum is None):
        # Preserve SMC-GW's unbounded treatment for vanishing-prior boundaries.
        boundary_type = "none"
    else:
        boundary_type = prior.boundary
    js_values = calculate_js(
        np.asarray(samples1),
        np.asarray(samples2),
        n_tests=n_tests,
        n_samples=n_samples,
        xsteps=xsteps,
        base=base,
        rng=rng,
        boundary_type=boundary_type,
        lower_bound=prior.minimum,
        upper_bound=prior.maximum,
    )
    # Convert the estimator's bits to the CSV and plotting unit once.
    js_values_mbits = [v * _MBITS_PER_BIT for v in js_values]
    median, upper, lower = calc_median_error(js_values_mbits)
    n_samples_used = min(n_samples, len(samples1), len(samples2))
    return JSDResult(
        median=float(median),
        upper=float(upper),
        lower=float(lower),
        values=tuple(float(v) for v in js_values_mbits),
        n_samples_used=n_samples_used,
    )
