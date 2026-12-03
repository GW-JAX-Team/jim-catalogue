"""Marginal JSDs with Bilby priors; results are millibits.

Non-periodic parameters use the estimator of Williams et al. (2025). Circular KDE bandwidths
follow Taylor (2008), Eqs. (7)-(8), using the first three integer moments as in
``circular::bw.nrd.circular(kappa.est="trigmoments", P=3)``.
https://doi.org/10.1016/j.csda.2007.11.003
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, ive, rel_entr

from scripts.shared.vendor.gw_smc_js import calc_median_error, calculate_js

# Treat these Sine/Cosine-prior parameters as unbounded, as in Williams et al. (2025); zenith as dec.
DEFAULT_UNBOUNDED_OVERRIDE = ("theta_jn", "tilt_1", "tilt_2", "dec", "zenith")


JSD_UNIT = "mbits"
_MBITS_PER_BIT = 1000  # The estimator returns bits; results are stored in mbits
# The base-2 JSD is at most 1 bit
JSD_MAX = float(_MBITS_PER_BIT)


class JSDResult(NamedTuple):
    """Per-parameter JSD summary."""

    median: float
    upper: float
    lower: float
    values: tuple
    n_samples_used: int


def _circular_concentration(angles):
    concentrations = []
    for order in (1, 2, 3):
        resultant = abs(np.mean(np.exp(1j * order * angles)))
        if resultant >= 1:
            raise ValueError("Circular KDE needs nonzero angular spread")
        upper = 1.0
        while ive(order, upper) / i0e(upper) < resultant:
            upper *= 2
        concentrations.append(brentq(lambda k: ive(order, k) / i0e(k) - resultant, 0, upper))
    return max(concentrations)


def _circular_pdf(angles, grid):
    kappa = _circular_concentration(angles)
    # Scaled Bessel functions cancel the exponential factors in Taylor's rule
    nu = (
        3 * len(angles) * kappa**2 * ive(2, 2 * kappa) / (4 * np.sqrt(np.pi) * i0e(kappa) ** 2)
    ) ** 0.4
    density = np.empty(len(grid))
    # Bound memory use when evaluating the grid against all samples
    for start in range(0, len(grid), 128):
        delta = grid[start : start + 128, None] - angles
        density[start : start + 128] = np.exp(nu * (np.cos(delta) - 1)).mean(axis=1)
    density /= 2 * np.pi * i0e(nu)
    return density


def _periodic_js_values(samples1, samples2, prior, rng, n_tests, n_samples, xsteps, base):
    period = prior.maximum - prior.minimum
    if not np.isfinite(period) or period <= 0:
        raise ValueError("Periodic JSD needs finite, increasing prior bounds")
    # Match upstream RNG consumption: all reference draws, then all candidate draws
    draws1 = [rng.choice(samples1, n_samples, replace=False) for _ in range(n_tests)]
    draws2 = [rng.choice(samples2, n_samples, replace=False) for _ in range(n_tests)]
    grid = np.linspace(0, 2 * np.pi, xsteps, endpoint=False)
    values = []
    for samples_a, samples_b in zip(draws1, draws2):
        angles_a = (samples_a - prior.minimum) * (2 * np.pi / period)
        angles_b = (samples_b - prior.minimum) * (2 * np.pi / period)
        p, q = _circular_pdf(angles_a, grid), _circular_pdf(angles_b, grid)
        if not np.isfinite(p).all() or not np.isfinite(q).all() or min(p.sum(), q.sum()) <= 0:
            raise ValueError("Periodic JSD grid did not resolve both densities")
        p, q = p / p.sum(), q / q.sum()
        mixture = (p + q) / 2
        # A subnormal probability can halve to machine zero in negligible tails
        support = mixture > 0
        divergence = (
            rel_entr(p[support], mixture[support]).sum()
            + rel_entr(q[support], mixture[support]).sum()
        ) / (2 * np.log(base))
        values.append(max(0.0, float(divergence)))
    return values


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
    periodic_xsteps: int = 512,
    base: float = 2,
    unbounded_override: Sequence[str] = DEFAULT_UNBOUNDED_OVERRIDE,
) -> JSDResult:
    """Return marginal JSD repeats and their median/error offsets in millibits.

    ``xsteps`` sets the non-periodic grid; ``periodic_xsteps`` sets the circular grid.
    """
    if param_name in unbounded_override or (prior.minimum is None and prior.maximum is None):
        # Preserve the upstream treatment of vanishing-prior boundaries
        boundary_type = "none"
    else:
        boundary_type = prior.boundary
    n_samples_used = min(n_samples, len(samples1), len(samples2))
    if boundary_type == "periodic":
        js_values = _periodic_js_values(
            np.asarray(samples1),
            np.asarray(samples2),
            prior,
            rng,
            n_tests,
            n_samples_used,
            periodic_xsteps,
            base,
        )
    else:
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
    # Convert the estimator's bits to the CSV and plotting unit once
    js_values_mbits = [v * _MBITS_PER_BIT for v in js_values]
    median, upper, lower = calc_median_error(js_values_mbits)
    return JSDResult(
        median=float(median),
        upper=float(upper),
        lower=float(lower),
        values=tuple(float(v) for v in js_values_mbits),
        n_samples_used=n_samples_used,
    )
