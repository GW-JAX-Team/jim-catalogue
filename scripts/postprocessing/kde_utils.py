"""KDE utilities for computing the Jensen-Shannon divergence (JSD) between two
sets of posterior samples (bilby vs. jim) for the same GW event, correctly
accounting for parameters with a hard physical boundary (e.g. spin magnitudes
in [0,1]) or a periodic one (e.g. an angle that wraps at a full rotation).

Three KDE constructions are used, all built by mirroring/rotating samples
before handing them to a plain `scipy.stats.gaussian_kde`, so the boundary
is respected both when the bandwidth is chosen and when the KDE is evaluated:
  - `_make_bounded_kde`: reflection method for hard-boundary parameters
  - `_make_periodic_kde`: for parameters where xlow and xhigh are the same
    physical point (e.g. phase, sky angles), samples are rotated so a
    data-dependent point opposite the bulk of the data lands at the domain
    edge, then a reflection KDE is fit on the rotated samples.
  - `_make_unbounded_kde`: plain KDE for parameters with no known domain.

We don't use pesummary's own `PeriodicBoundedKDE` for the periodic case — it
has a couple of correctness bugs that a from-scratch construction on top of
pesummary's `ReflectionBoundedKDE` avoids.

All three floor their output density (see `_DENSITY_FLOOR`) so a deep-tail
float64 underflow in one distribution but not the other can't be read by
pesummary's entropy calculation as an infinite divergence.
"""

import numpy as np
import scipy.stats as ss
from pesummary.utils.utils import jensen_shannon_divergence_from_samples
from pesummary.utils.bounded_1d_kde import ReflectionBoundedKDE

# Floor applied to every KDE's output density before it reaches pesummary's
# entropy calculation. Deep in the tail of two KDEs being compared, both
# densities are astronomically small but float64 rounding can push one to an
# exact 0.0 and the other to a subnormal (e.g. 1e-322) instead — and
# scipy.special.rel_entr(p, q), which pesummary's JSD is built on, returns
# +inf for any p>0, q==0, turning that rounding noise into a computed
# infinity. 1e-12 is far below any real density in this application (which
# range roughly 1e-3 to 10) but comfortably above float64's underflow regime
# (~1e-308), so flooring here is a no-op for every real density difference.
_DENSITY_FLOOR = 1e-12

# Bilby parameter name → (xlow, xhigh). None means that side is unbounded.
PARAM_BOUNDS = {
    'chirp_mass':          (0, None),
    'mass_ratio':          (0, 1),
    'a_1':                 (0, 1),
    'a_2':                 (0, 1),
    'tilt_1':              (0, np.pi),
    'tilt_2':              (0, np.pi),
    'phi_jl':              (0, 2 * np.pi),
    'phi_12':              (0, 2 * np.pi),
    'theta_jn':            (0, np.pi),
    'luminosity_distance': (0, None),
    'ra':                  (0, 2 * np.pi),
    'dec':                 (-np.pi / 2, np.pi / 2),
    'azimuth':             (0, 2 * np.pi),
    'zenith':              (0, np.pi),
    'phase':               (0, 2 * np.pi),
    'psi':                 (0, np.pi),
}

# Parameters where the domain boundary is a full-rotation identification
# (x=xlow and x=xhigh are the same physical configuration) rather than a hard
# wall, so the KDE should wrap around instead of reflect. Confirmed against
# this project's own bilby prior files (boundary='periodic' in
# bilby_configs/*.ini) and jim's _PERIODIC_DICT in
# scripts/analysis/jim/common_config.py.
PARAM_PERIODIC = {'phi_jl', 'phi_12', 'phase', 'ra', 'azimuth', 'psi'}

# tilt_1, tilt_2, theta_jn, dec, and zenith use priors (Sine/Cosine) that
# vanish at the domain edge, but real posteriors for these can still pile up
# there (e.g. theta_jn's face-on/face-off degeneracy) — so they get the same
# reflection treatment as every other bounded parameter, with no exemption.


def _make_bounded_kde(xlow, xhigh):
    """Return a KDE factory for pesummary's ``kde=`` argument.

    pesummary calls ``kde(samples)`` and expects a callable ``k`` such that
    ``k(x)`` returns PDF values.  The returned factory implements the
    reflection method: mirrors samples at each boundary so that probability
    mass is not lost outside the domain.
    """
    def kde_factory(samples, **kwargs):
        samples = np.atleast_1d(samples)
        base = ss.gaussian_kde(samples.T, **kwargs)

        def evaluate(pts):
            pts = np.atleast_1d(pts)
            x = pts.T
            pdf = base.evaluate(x)
            if xlow is not None:
                pdf += base.evaluate(2 * xlow - x)
            if xhigh is not None:
                pdf += base.evaluate(2 * xhigh - x)
            pdf = np.maximum(pdf, _DENSITY_FLOOR)
            if xlow is not None:
                pdf[pts < xlow] = 0.0
            if xhigh is not None:
                pdf[pts > xhigh] = 0.0
            return pdf

        return evaluate

    return kde_factory


def _make_unbounded_kde():
    """Return a KDE factory for pesummary's ``kde=`` argument, for parameters
    with no known domain (e.g. logL, geocent_time). Applies the same density
    floor as the bounded/periodic factories, since the float64 underflow
    pathology they guard against isn't specific to bounded parameters.
    """
    def kde_factory(samples, **kwargs):
        samples = np.atleast_1d(samples)
        base = ss.gaussian_kde(samples.T, **kwargs)

        def evaluate(pts):
            pts = np.atleast_1d(pts)
            return np.maximum(base.evaluate(pts.T), _DENSITY_FLOOR)

        return evaluate

    return kde_factory


def _circular_mean(samples, xlow, xhigh):
    """Circular mean of ``samples`` on the periodic domain ``[xlow, xhigh)``."""
    period = xhigh - xlow
    theta = 2 * np.pi * (np.asarray(samples) - xlow) / period
    mean_theta = np.arctan2(np.mean(np.sin(theta)), np.mean(np.cos(theta))) % (2 * np.pi)
    return xlow + mean_theta * period / (2 * np.pi)


def _make_periodic_kde(xlow, xhigh, shift):
    """Return a KDE factory for pesummary's ``kde=`` argument.

    Fits a periodic KDE on ``[xlow, xhigh)`` (the two ends are the same
    physical point) by rotating samples so ``shift`` lands on the domain edge,
    then fitting a reflection KDE on the rotated samples. ``jsd_1d`` passes a
    ``shift`` antipodal to the data (see its docstring), so the rotation never
    splits a real mode across the domain edge. The same rotation is applied to
    query points before evaluating; points outside ``[xlow, xhigh]`` are then
    zeroed, since the rotation (a modulo operation) would otherwise fold them
    back into range.
    """
    period = xhigh - xlow

    def recentre(pts):
        return xlow + np.mod(pts - shift, period)

    def kde_factory(samples, **kwargs):
        samples = np.atleast_1d(samples)
        kde = ReflectionBoundedKDE(recentre(samples), xlow=xlow, xhigh=xhigh, **kwargs)

        def evaluate(pts):
            pts = np.atleast_1d(pts)
            out_of_bounds = (pts < xlow) | (pts > xhigh)
            result = np.maximum(kde(recentre(pts)), _DENSITY_FLOOR)
            result[out_of_bounds] = 0.0
            return result

        return evaluate

    return kde_factory


def jsd_1d(samples1, samples2, param_name):
    """Jensen-Shannon divergence (bits) between two 1D sample arrays.

    Automatically uses a periodic KDE for parameters in PARAM_PERIODIC, a
    reflective bounded KDE for other parameters listed in PARAM_BOUNDS, and
    otherwise falls back to the default unbounded Gaussian KDE. For the
    periodic case, the rotation point handed to `_make_periodic_kde` is the
    circular mean of both sample sets pooled together, plus half the domain
    — i.e. antipodal to wherever the actual data sits, rather than a fixed
    convention like 0 or pi.

    Parameters
    ----------
    samples1, samples2 : array-like
        1D sample arrays from the two distributions.
    param_name : str
        Bilby parameter name used to look up physical bounds.

    Returns
    -------
    float
        JSD in bits (base 2).
    """
    bounds = PARAM_BOUNDS.get(param_name)
    if bounds is None:
        kwargs = {'kde': _make_unbounded_kde()}
    elif param_name in PARAM_PERIODIC:
        xlow, xhigh = bounds
        pooled = np.concatenate([np.asarray(samples1), np.asarray(samples2)])
        shift = _circular_mean(pooled, xlow, xhigh) + (xhigh - xlow) / 2.0
        kwargs = {'kde': _make_periodic_kde(xlow, xhigh, shift)}
    else:
        kwargs = {'kde': _make_bounded_kde(*bounds)}
    return float(jensen_shannon_divergence_from_samples(
        [np.asarray(samples1), np.asarray(samples2)], base=2, **kwargs
    ))
