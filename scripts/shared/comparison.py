"""Posterior loading, parameter mapping, and reproducible marginal JSDs."""

from types import SimpleNamespace

import pandas as pd
from bilby.gw.result import CBCResult

from scripts.shared.kde import jsd_1d

JSD_N_TESTS = 10

JSD_N_SAMPLES = 5000

JSD_XSTEPS = 100

JSD_SEED = 1234  # matches gw-smc's own compute_js.py CLI default

LOGL_PRIOR = SimpleNamespace(minimum=None, maximum=None, boundary=None)

ALIGNED_SPIN_WAVEFORMS = {"IMRPhenomXHM", "IMRPhenomXAS"}

PARAMS_JIM_BASE = [
    "M_c",
    "q",
    "a_1",
    "a_2",
    "tilt_1",
    "tilt_2",
    "phi_jl",
    "phi_12",
    "theta_jn",
    "d_L",
    "phase_c",
    "psi",
]

PARAMS_BILBY_BASE = [
    "chirp_mass",
    "mass_ratio",
    "a_1",
    "a_2",
    "tilt_1",
    "tilt_2",
    "phi_jl",
    "phi_12",
    "theta_jn",
    "luminosity_distance",
    "phase",
    "psi",
]

JIM_TO_BILBY_BASE = dict(zip(PARAMS_JIM_BASE, PARAMS_BILBY_BASE))

PARAMS_JIM_BASE_ALIGNED = ["M_c", "q", "s1_z", "s2_z", "iota", "d_L", "phase_c", "psi"]

PARAMS_BILBY_BASE_ALIGNED = [
    "chirp_mass",
    "mass_ratio",
    "chi_1",
    "chi_2",
    "theta_jn",
    "luminosity_distance",
    "phase",
    "psi",
]

JIM_TO_BILBY_BASE_ALIGNED = dict(zip(PARAMS_JIM_BASE_ALIGNED, PARAMS_BILBY_BASE_ALIGNED))


def load_jim(path):
    """Load Jim samples."""
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c not in ["logL_birth", "nlive"]]
    return {col: df[col].values for col in cols}


def load_bilby(path):
    """Load Bilby result and adjust for reference frames."""
    res = CBCResult.from_hdf5(str(path))
    df = res.posterior.copy()

    # Rename log_likelihood to logL for consistency
    if "log_likelihood" in df.columns:
        df["logL"] = df["log_likelihood"]

    # Get reference frames from metadata
    time_reference = res.meta_data["command_line_args"].get("time_reference", "geocent")
    reference_frame = res.meta_data["command_line_args"].get("reference_frame", "sky")
    trigger_time = float(res.meta_data["command_line_args"]["trigger_time"])

    # Adjust time parameter by subtracting trigger time
    time_col = "geocent_time" if time_reference == "geocent" else f"{time_reference}_time"
    if time_col in df.columns:
        df[time_col] -= trigger_time
        # The prior's bounds are still in absolute GPS time; shift them to
        if time_col in res.priors:
            res.priors[time_col].minimum -= trigger_time
            res.priors[time_col].maximum -= trigger_time

    return df, time_reference, reference_frame, res.priors


def get_param_mapping(time_reference, reference_frame, aligned_spin=False):
    """Get parameter mapping based on reference frames."""
    # Start with base parameters
    if aligned_spin:
        jim_to_bilby = JIM_TO_BILBY_BASE_ALIGNED.copy()
    else:
        jim_to_bilby = JIM_TO_BILBY_BASE.copy()

    # Add time parameter
    if time_reference == "geocent":
        jim_to_bilby["t_c"] = "geocent_time"
    else:
        jim_to_bilby["t_det"] = f"{time_reference}_time"

    # Add sky parameters
    if reference_frame == "sky":
        jim_to_bilby["ra"] = "ra"
        jim_to_bilby["dec"] = "dec"
    else:
        jim_to_bilby["azimuth"] = "azimuth"
        jim_to_bilby["zenith"] = "zenith"

    # Note: log-likelihood is deliberately not included in this mapping.

    return jim_to_bilby


def get_common_params(jim_samples, bilby_samples, jim_to_bilby, aligned_spin=False):
    """Get common parameters in preferred order."""
    # Build ordered list - start with base params, then add time and sky
    ordered_jim = list(PARAMS_JIM_BASE_ALIGNED if aligned_spin else PARAMS_JIM_BASE)

    # Add time param (t_c or t_det)
    if "t_c" in jim_to_bilby:
        ordered_jim.append("t_c")
    elif "t_det" in jim_to_bilby:
        ordered_jim.append("t_det")

    # Add sky params (ra/dec or azimuth/zenith)
    if "ra" in jim_to_bilby:
        ordered_jim.extend(["ra", "dec"])
    elif "azimuth" in jim_to_bilby:
        ordered_jim.extend(["azimuth", "zenith"])

    # Check which params are available and return corresponding Bilby names
    common_bilby = []
    for jim_p in ordered_jim:
        bilby_p = jim_to_bilby.get(jim_p)
        if bilby_p and jim_p in jim_samples and bilby_p in bilby_samples:
            common_bilby.append(bilby_p)

    return common_bilby


def calculate_js_divergence(
    bilby_samples,
    jim_samples,
    params,
    jim_to_bilby,
    priors,
    rng,
    *,
    n_tests,
    n_samples,
    xsteps,
    unbounded_override,
):
    """Calculate Jensen-Shannon divergence for each parameter's 1D marginal."""
    bilby_to_jim = {v: k for k, v in jim_to_bilby.items()}
    return {
        bilby_p: jsd_1d(
            bilby_samples[bilby_p],
            jim_samples[jim_p],
            bilby_p,
            priors[bilby_p],
            rng,
            n_tests=n_tests,
            n_samples=n_samples,
            xsteps=xsteps,
            unbounded_override=unbounded_override,
        )
        for bilby_p in params
        if (jim_p := bilby_to_jim.get(bilby_p)) and jim_p in jim_samples and bilby_p in priors
    }
