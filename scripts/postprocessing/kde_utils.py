"""Jensen-Shannon divergence (JSD) between two sets of posterior samples
(bilby vs. jim) for the same GW event, used to validate GPU-sampler
posteriors against the Bilby--dynesty reference.

This module is a thin adapter, not itself vendored code: it translates this
project's bilby ``Prior`` objects into the ``boundary_type``/``lower_bound``/
``upper_bound`` arguments the vendored JSD machinery expects, and applies
the "these parameters are effectively unbounded" override used in the
reference method. The actual JSD/KDE computation lives in
``vendor/gw_smc_js.py`` and ``vendor/gw_smc_kde.py``, ported from
https://github.com/mj-will/gw-smc (GPL-3.0; see ``vendor/NOTICE``) so that
this benchmark's posterior-agreement validation follows the same JSD
methodology used to validate `pocoMC` against `dynesty` in Williams et al.
2025, "Validating Sequential Monte Carlo for Gravitational-wave Inference",
arXiv:2506.18977 ("SMC-GW") -- specifically the settings and parameter
treatment in the actual script that produced that paper's real BBH JSD
figure:
https://github.com/mj-will/gw-smc/blob/main/experiments/simulated_data/pp_tests/compute_js.py

We deliberately do *not* maintain a hand-written per-parameter bounds table
(the previous version of this file did, and several entries were wrong --
e.g. `a_1`/`a_2` reflecting at 1.0 instead of each event's real 0.99 prior
maximum, `mass_ratio` reflecting at 0 instead of each event's real,
event-specific minimum, `geocent_time` getting no boundary treatment at
all). Reading bounds from the actual per-event bilby prior, as SMC-GW's own
script does, fixes all of these for free and can't silently drift out of
sync with the priors actually used.

Units: JSDResult reports millibits (mbits), not the vendored code's native
bits -- see JSDResult's own docstring for why.
"""

from typing import NamedTuple, Sequence

import numpy as np

from vendor.gw_smc_js import calculate_js, calc_median_error

# Parameters SMC-GW's own real-BBH-analysis script explicitly treats as
# fully unbounded (boundary_type="none", i.e. no reflection at all), even
# though each has a hard numerical prior minimum/maximum, because the
# *prior probability* vanishes at that boundary (Sine/Cosine-type priors).
# Quoting their own code comment verbatim: "These parameters are bounded
# but have zero prior probability at the boundary, so we can treat them as
# unbounded." Note `zenith` -- the detector-frame analogue of `dec` -- is
# conspicuously absent from their list; we default to matching them exactly
# and revisit this only with real evidence (see the Stage 3 sanity check in
# the implementation plan) rather than guessing either way.
DEFAULT_UNBOUNDED_OVERRIDE = ("theta_jn", "tilt_1", "tilt_2", "dec")


JSD_UNIT = "mbits"
_MBITS_PER_BIT = 1000  # display/storage rescale only -- see JSDResult docstring


class JSDResult(NamedTuple):
    """Per-parameter JSD summary.

    ``median``/``upper``/``lower`` follow the vendored `calc_median_error`'s
    convention: the median of `n_tests` independent random-subsample
    repeats, plus the offsets to the 16th (`-lower`) and 84th (`+upper`)
    percentiles across those repeats.

    Units: millibits (mbits), i.e. bits * 1000 -- not itself a vendored-code
    convention (the vendored `calculate_js` returns plain bits, `base=2`).
    Rescaled here, once, so every downstream consumer (CSV columns, plot
    titles/labels, JSD_FLAGGING_THRESHOLD) shares one unit and human-scale
    numbers (single digits to tens of mbits, rather than 1e-3-1e-1 bits).
    """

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
    """Jensen-Shannon divergence (bits, by default) between two 1D sample
    arrays for one parameter.

    Computed via the vendored SMC-GW methodology: the median of `n_tests`
    independent random subsamples of size `n_samples` (or fewer, if either
    sample set is smaller), each pair evaluated only over the overlap of
    the two samples' empirical ranges with a boundary-appropriate KDE
    (reflective, periodic von Mises, or none).

    Parameters
    ----------
    samples1, samples2 : array-like
        1D sample arrays from the two distributions being compared.
    param_name : str
        Parameter name, used only to check against `unbounded_override`.
    prior : bilby.core.prior.Prior
        The parameter's actual prior *for this event*, supplying
        `.minimum`, `.maximum`, and `.boundary` -- exactly what SMC-GW's
        own `compute_js.py` reads (`priors[key].boundary/.minimum/.maximum`)
        rather than a hand-maintained bounds table.
    rng : numpy.random.Generator
        Shared RNG for the repeat-subsampling, so a run is reproducible
        given a fixed seed.
    unbounded_override : sequence of str
        Parameter names to force `boundary_type="none"` for, regardless of
        what `prior.boundary` says. Defaults to SMC-GW's own override list.

    Returns
    -------
    JSDResult
    """
    if param_name in unbounded_override or (prior.minimum is None and prior.maximum is None):
        # Every parameter in our real comparison has a bounded bilby prior
        # (confirmed for the whole set), so a fully-unbounded prior should
        # never actually occur here -- this is a defensive fallback, not a
        # real code path, since gw_smc_kde.fit_kde's own boundary-type
        # inference only defaults to "reflective" when *both* bounds are
        # present, and otherwise requires an explicit boundary_type.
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
    # calc_median_error operates on whatever unit it's given -- rescale the
    # raw bits to mbits before summarizing, not after, so median/upper/lower
    # stay mutually consistent (percentiles don't commute with taking a
    # median first and rescaling second, but they do commute with rescaling
    # first, since it's just a positive linear rescale).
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
