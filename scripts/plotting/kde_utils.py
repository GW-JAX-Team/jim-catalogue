"""KDE utilities for JSD calculations with bounded parameter support.

Uses the reflection method (Ben Farr, LIGO) to handle parameters with hard
physical boundaries (e.g. spin magnitudes in [0,1], angles in [0, π]).
"""

import numpy as np
import scipy.stats as ss
from pesummary.utils.utils import jensen_shannon_divergence_from_samples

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
            if xlow is not None:
                pdf[pts < xlow] = 0.0
            if xhigh is not None:
                pdf[pts > xhigh] = 0.0
            return pdf

        return evaluate

    return kde_factory


def jsd_1d(samples1, samples2, param_name):
    """Jensen-Shannon divergence (bits) between two 1D sample arrays.

    Automatically uses a bounded KDE for parameters listed in PARAM_BOUNDS,
    otherwise falls back to the default unbounded Gaussian KDE.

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
    kwargs = {'kde': _make_bounded_kde(*bounds)} if bounds is not None else {}
    return float(jensen_shannon_divergence_from_samples(
        [np.asarray(samples1), np.asarray(samples2)], base=2, **kwargs
    ))
