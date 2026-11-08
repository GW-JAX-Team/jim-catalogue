#!/usr/bin/env python3
"""Build a Jim analysis from an explicitly selected Bilby data dump."""

import glob
import os
import pickle

import jax
import jax.numpy as jnp

from scripts.shared.paths import BASE_DIR
from scripts.shared.settings import BILBY_TIMING_RUN

jax.config.update("jax_enable_x64", True)

from jimgw.core.prior import (
    CombinePrior,
    CosinePrior,
    PowerLawPrior,
    SinePrior,
    UniformPrior,
)
from jimgw.core.single_event.data import Data, PowerSpectrum
from jimgw.core.single_event.detector import get_detector_preset
from jimgw.core.single_event.helpers import get_default_periodic, get_default_sample_transforms
from jimgw.core.single_event.likelihood import TransientLikelihoodFD
from jimgw.core.single_event.transforms import (
    GeocentricArrivalTimeToDetectorArrivalTimeTransform,
    MassRatioToSymmetricMassRatioTransform,
    SkyFrameToDetectorFrameSkyPositionTransform,
    SpinAnglesToCartesianSpinTransform,
)
from jimgw.core.single_event.waveform import (
    RippleIMRPhenomPv2,
    RippleIMRPhenomXAS,
    RippleIMRPhenomXHM,
    RippleIMRPhenomXP,
    RippleIMRPhenomXPHM,
)
from jimgw.core.transforms import (
    BoundToBound,
    BoundToUnbound,
    CosineTransform,
    NtoNTransform,
    PowerLawTransform,
    SineTransform,
    reverse_bijective_transform,
)

# Path configurations

# Use relative path from this script to find repo root
DEFAULT_OUTPUT_DIR = str(BASE_DIR / "outdir")
DEFAULT_WAVEFORM = "IMRPhenomXPHM"

# Waveforms whose forward pass is memory-heavy enough to require per-step batching (reduced flowMC
# chain_batch_size / NS n_delete) to avoid GPU OOM on H100.
WAVEFORMS_NEEDING_BATCHING = frozenset({"IMRPhenomXPHM"})

# Unit cube bounds for nested sampling
UNIT_CUBE_MIN, UNIT_CUBE_MAX = 0.0, 1.0

# Setup functions


def setup_waveform(waveform_name, f_ref):
    """Create waveform model."""
    if waveform_name == "IMRPhenomPv2":
        return RippleIMRPhenomPv2(f_ref=f_ref), False
    elif waveform_name == "IMRPhenomXHM":
        return RippleIMRPhenomXHM(f_ref=f_ref), True
    elif waveform_name == "IMRPhenomXAS":
        return RippleIMRPhenomXAS(f_ref=f_ref), True
    elif waveform_name == "IMRPhenomXPHM":
        return RippleIMRPhenomXPHM(f_ref=f_ref), False
    elif waveform_name == "IMRPhenomXP":
        return RippleIMRPhenomXP(f_ref=f_ref), False
    else:
        raise ValueError(f"Unsupported waveform model: {waveform_name}")


def setup_detectors(data_dump):
    """Setup detector objects with strain and PSD data from bilby dump."""
    jim_ifos = [get_detector_preset()[ifo.name] for ifo in data_dump.interferometers]

    print(f"Setting up detectors: {[ifo.name for ifo in jim_ifos]}")

    for ifo_jim, ifo_bilby in zip(jim_ifos, data_dump.interferometers):
        # Setup PSD from bilby data
        ifo_name = ifo_jim.name

        # Trigger the freq_domain_strain calculation which computes window factors
        _ = ifo_bilby.frequency_domain_strain

        print(f"Using PSD from bilby data dump for {ifo_name}")

        jim_psd = PowerSpectrum(
            values=ifo_bilby.power_spectral_density_array,
            frequencies=ifo_bilby.frequency_array,
            name=ifo_name + "_psd",
        )
        ifo_jim.set_psd(jim_psd)

        # Setup strain data from bilby data
        print(f"Using strain data from bilby data dump for {ifo_name}")

        jim_data = Data.from_fd(
            ifo_bilby.frequency_domain_strain,
            frequencies=ifo_bilby.frequency_array,
            start_time=ifo_bilby.start_time,
            name=ifo_name + "_fd_data",
            trigger_time=float(data_dump.trigger_time),
        )
        ifo_jim.set_data(jim_data)

    return jim_ifos


def setup_prior(data_dump, sampler_type, transform_mode=0, likelihood_type=0, aligned_spin=False):
    """Create prior distribution from bilby priors_dict."""
    priors = data_dump.priors_dict
    trigger_time = data_dump.trigger_time
    time_reference = data_dump.meta_data["command_line_args"]["time_reference"]
    time_key = "geocent_time" if time_reference == "geocent" else f"{time_reference}_time"

    # Extract prior bounds
    M_c_min = float(priors["chirp_mass"].minimum)
    M_c_max = float(priors["chirp_mass"].maximum)
    q_min = float(priors["mass_ratio"].minimum)
    q_max = float(priors["mass_ratio"].maximum)
    d_L_min = float(priors["luminosity_distance"].minimum)
    d_L_max = float(priors["luminosity_distance"].maximum)
    a_1_max = float(priors["chi_1"].maximum) if aligned_spin else float(priors["a_1"].maximum)
    a_2_max = float(priors["chi_2"].maximum) if aligned_spin else float(priors["a_2"].maximum)
    t_min = float(priors[time_key].minimum - trigger_time)
    t_max = float(priors[time_key].maximum - trigger_time)

    prior_list = []

    # Mass parameters
    Mc_prior = UniformPrior(M_c_min, M_c_max, parameter_names=["M_c"])
    q_prior = UniformPrior(q_min, q_max, parameter_names=["q"])
    prior_list.extend([Mc_prior, q_prior])

    # Spin parameters
    if aligned_spin:
        s1_z_prior = UniformPrior(-a_1_max, a_1_max, parameter_names=["s1_z"])
        s2_z_prior = UniformPrior(-a_2_max, a_2_max, parameter_names=["s2_z"])
        iota_prior = SinePrior(parameter_names=["iota"])
        prior_list.extend([s1_z_prior, s2_z_prior, iota_prior])
    else:
        a_1_prior = UniformPrior(0.0, a_1_max, parameter_names=["a_1"])
        a_2_prior = UniformPrior(0.0, a_2_max, parameter_names=["a_2"])
        tilt_1_prior = SinePrior(parameter_names=["tilt_1"])
        tilt_2_prior = SinePrior(parameter_names=["tilt_2"])
        phi_jl_prior = UniformPrior(0.0, 2 * jnp.pi, parameter_names=["phi_jl"])
        phi_12_prior = UniformPrior(0.0, 2 * jnp.pi, parameter_names=["phi_12"])
        theta_jn_prior = SinePrior(parameter_names=["theta_jn"])
        prior_list.extend(
            [
                a_1_prior,
                a_2_prior,
                tilt_1_prior,
                tilt_2_prior,
                phi_jl_prior,
                phi_12_prior,
                theta_jn_prior,
            ]
        )

    # Extrinsic parameters
    dL_prior = PowerLawPrior(d_L_min, d_L_max, 2.0, parameter_names=["d_L"])
    t_prior = UniformPrior(
        t_min, t_max, parameter_names=["t_c" if time_reference == "geocent" else "t_det"]
    )
    psi_prior = UniformPrior(0.0, jnp.pi, parameter_names=["psi"])
    prior_list.extend([dL_prior, t_prior, psi_prior])

    # Add phase_c prior only when using base likelihood (not phase marginalized)
    if likelihood_type == 0:
        phase_c_prior = UniformPrior(0.0, 2 * jnp.pi, parameter_names=["phase_c"])
        prior_list.append(phase_c_prior)

    if data_dump.meta_data["command_line_args"]["reference_frame"] == "sky":
        ra_prior = UniformPrior(0.0, 2 * jnp.pi, parameter_names=["ra"])
        dec_prior = CosinePrior(parameter_names=["dec"])
        prior_list.extend([ra_prior, dec_prior])
    else:
        azimuth_prior = UniformPrior(0.0, 2 * jnp.pi, parameter_names=["azimuth"])
        zenith_prior = SinePrior(parameter_names=["zenith"])
        prior_list.extend([azimuth_prior, zenith_prior])

    return CombinePrior(prior_list)


def setup_sample_transforms(
    data_dump, sampler_type, ifos, transform_mode=0, likelihood_type=0, aligned_spin=False
):
    """Create transforms from prior to sampling space."""
    priors = data_dump.priors_dict
    trigger_time = data_dump.trigger_time
    time_reference = data_dump.meta_data["command_line_args"]["time_reference"]
    time_key = "geocent_time" if time_reference == "geocent" else f"{time_reference}_time"

    # Extract prior bounds
    M_c_min = float(priors["chirp_mass"].minimum)
    M_c_max = float(priors["chirp_mass"].maximum)
    q_min = float(priors["mass_ratio"].minimum)
    q_max = float(priors["mass_ratio"].maximum)
    d_L_min = float(priors["luminosity_distance"].minimum)
    d_L_max = float(priors["luminosity_distance"].maximum)
    a_1_max = float(priors["chi_1"].maximum) if aligned_spin else float(priors["a_1"].maximum)
    a_2_max = float(priors["chi_2"].maximum) if aligned_spin else float(priors["a_2"].maximum)
    t_min = float(priors[time_key].minimum - trigger_time)
    t_max = float(priors[time_key].maximum - trigger_time)

    t_param = "t_c" if time_reference == "geocent" else "t_det"
    reference_frame = data_dump.meta_data["command_line_args"]["reference_frame"]
    periodic_sky_param = "ra" if reference_frame == "sky" else "azimuth"

    sample_transforms = []

    if sampler_type == "blackjax-ns-aw":
        # For BlackJAX NS-AW, we need to transform to unit cube
        sample_transforms = [
            BoundToBound(
                name_mapping=(["M_c"], ["M_c_unit_cube"]),
                original_lower_bound=M_c_min,
                original_upper_bound=M_c_max,
                target_lower_bound=UNIT_CUBE_MIN,
                target_upper_bound=UNIT_CUBE_MAX,
            ),
            BoundToBound(
                name_mapping=(["q"], ["q_unit_cube"]),
                original_lower_bound=q_min,
                original_upper_bound=q_max,
                target_lower_bound=UNIT_CUBE_MIN,
                target_upper_bound=UNIT_CUBE_MAX,
            ),
            reverse_bijective_transform(
                PowerLawTransform(
                    name_mapping=(["d_L_unit_cube"], ["d_L"]), xmin=d_L_min, xmax=d_L_max, alpha=2.0
                )
            ),
            BoundToBound(
                name_mapping=(["psi"], ["psi_unit_cube"]),
                original_lower_bound=0.0,
                original_upper_bound=jnp.pi,
                target_lower_bound=UNIT_CUBE_MIN,
                target_upper_bound=UNIT_CUBE_MAX,
            ),
            BoundToBound(
                name_mapping=([f"{t_param}"], [f"{t_param}_unit_cube"]),
                original_lower_bound=t_min,
                original_upper_bound=t_max,
                target_lower_bound=UNIT_CUBE_MIN,
                target_upper_bound=UNIT_CUBE_MAX,
            ),
        ]

        if aligned_spin:
            sample_transforms.extend(
                [
                    BoundToBound(
                        name_mapping=(["s1_z"], ["s1_z_unit_cube"]),
                        original_lower_bound=-a_1_max,
                        original_upper_bound=a_1_max,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                    BoundToBound(
                        name_mapping=(["s2_z"], ["s2_z_unit_cube"]),
                        original_lower_bound=-a_2_max,
                        original_upper_bound=a_2_max,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                    CosineTransform(name_mapping=(["iota"], ["cos_iota"])),
                    BoundToBound(
                        name_mapping=(["cos_iota"], ["cos_iota_unit_cube"]),
                        original_lower_bound=-1.0,
                        original_upper_bound=1.0,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                ]
            )
        else:
            sample_transforms.extend(
                [
                    BoundToBound(
                        name_mapping=(["a_1"], ["a_1_unit_cube"]),
                        original_lower_bound=0.0,
                        original_upper_bound=a_1_max,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                    BoundToBound(
                        name_mapping=(["a_2"], ["a_2_unit_cube"]),
                        original_lower_bound=0.0,
                        original_upper_bound=a_2_max,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                    CosineTransform(name_mapping=(["tilt_1"], ["cos_tilt_1"])),
                    BoundToBound(
                        name_mapping=(["cos_tilt_1"], ["cos_tilt_1_unit_cube"]),
                        original_lower_bound=-1.0,
                        original_upper_bound=1.0,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                    CosineTransform(name_mapping=(["tilt_2"], ["cos_tilt_2"])),
                    BoundToBound(
                        name_mapping=(["cos_tilt_2"], ["cos_tilt_2_unit_cube"]),
                        original_lower_bound=-1.0,
                        original_upper_bound=1.0,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                    BoundToBound(
                        name_mapping=(["phi_jl"], ["phi_jl_unit_cube"]),
                        original_lower_bound=0.0,
                        original_upper_bound=2 * jnp.pi,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                    BoundToBound(
                        name_mapping=(["phi_12"], ["phi_12_unit_cube"]),
                        original_lower_bound=0.0,
                        original_upper_bound=2 * jnp.pi,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                    CosineTransform(name_mapping=(["theta_jn"], ["cos_theta_jn"])),
                    BoundToBound(
                        name_mapping=(["cos_theta_jn"], ["cos_theta_jn_unit_cube"]),
                        original_lower_bound=-1.0,
                        original_upper_bound=1.0,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                ]
            )

        # Add phase_c transform only when using base likelihood (not phase marginalized)
        if likelihood_type == 0:
            sample_transforms.append(
                BoundToBound(
                    name_mapping=(["phase_c"], ["phase_c_unit_cube"]),
                    original_lower_bound=0.0,
                    original_upper_bound=2 * jnp.pi,
                    target_lower_bound=UNIT_CUBE_MIN,
                    target_upper_bound=UNIT_CUBE_MAX,
                )
            )

        if reference_frame == "sky":
            sample_transforms.extend(
                [
                    BoundToBound(
                        name_mapping=(["ra"], ["ra_unit_cube"]),
                        original_lower_bound=0.0,
                        original_upper_bound=2 * jnp.pi,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                    SineTransform(name_mapping=(["dec"], ["sin_dec"])),
                    BoundToBound(
                        name_mapping=(["sin_dec"], ["sin_dec_unit_cube"]),
                        original_lower_bound=-1.0,
                        original_upper_bound=1.0,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                ]
            )
        else:
            sample_transforms.extend(
                [
                    BoundToBound(
                        name_mapping=(["azimuth"], ["azimuth_unit_cube"]),
                        original_lower_bound=0.0,
                        original_upper_bound=2 * jnp.pi,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                    CosineTransform(name_mapping=(["zenith"], ["cos_zenith"])),
                    BoundToBound(
                        name_mapping=(["cos_zenith"], ["cos_zenith_unit_cube"]),
                        original_lower_bound=-1.0,
                        original_upper_bound=1.0,
                        target_lower_bound=UNIT_CUBE_MIN,
                        target_upper_bound=UNIT_CUBE_MAX,
                    ),
                ]
            )

    elif sampler_type in ["flowmc", "blackjax-nss"]:
        if aligned_spin:
            if transform_mode > 0:
                raise ValueError(
                    f"Transform mode {transform_mode} is not implemented for aligned spin. Use transform_mode=0."
                )
        else:
            # For flowMC and BlackJAX NSS, we sample in different space with different transform
            # options when a non-aligned spin waveform is used.
            if transform_mode >= 5:
                sample_transforms.extend(
                    [
                        BoundToUnbound(
                            name_mapping=(["phi_jl"], ["phi_jl_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=2 * jnp.pi,
                        ),
                        BoundToUnbound(
                            name_mapping=(["phi_12"], ["phi_12_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=2 * jnp.pi,
                        ),
                        BoundToUnbound(
                            name_mapping=(["psi"], ["psi_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=jnp.pi,
                        ),
                        BoundToUnbound(
                            name_mapping=([periodic_sky_param], [f"{periodic_sky_param}_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=2 * jnp.pi,
                        ),
                    ]
                )
                # Add phase_c transform only when using base likelihood (not phase marginalized)
                if likelihood_type == 0:
                    sample_transforms.append(
                        BoundToUnbound(
                            name_mapping=(["phase_c"], ["phase_c_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=2 * jnp.pi,
                        )
                    )

            if transform_mode >= 11:
                sample_transforms.extend(
                    [
                        BoundToUnbound(
                            name_mapping=(["M_c"], ["M_c_unbound"]),
                            original_lower_bound=M_c_min,
                            original_upper_bound=M_c_max,
                        ),
                        BoundToUnbound(
                            name_mapping=(["tilt_1"], ["tilt_1_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=jnp.pi,
                        ),
                        BoundToUnbound(
                            name_mapping=(["tilt_2"], ["tilt_2_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=jnp.pi,
                        ),
                        BoundToUnbound(
                            name_mapping=(["theta_jn"], ["theta_jn_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=jnp.pi,
                        ),
                        BoundToUnbound(
                            name_mapping=(["d_L"], ["d_L_unbound"]),
                            original_lower_bound=d_L_min,
                            original_upper_bound=d_L_max,
                        ),
                    ]
                )
                if reference_frame == "sky":
                    sample_transforms.append(
                        BoundToUnbound(
                            name_mapping=(["dec"], ["dec_unbound"]),
                            original_lower_bound=-jnp.pi / 2,
                            original_upper_bound=jnp.pi / 2,
                        )
                    )
                else:
                    sample_transforms.append(
                        BoundToUnbound(
                            name_mapping=(["zenith"], ["zenith_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=jnp.pi,
                        )
                    )

            if transform_mode == 12 or transform_mode >= 14:
                if time_reference == "geocent":
                    sample_transforms.append(
                        BoundToUnbound(
                            name_mapping=(["t_c"], ["t_c_unbound"]),
                            original_lower_bound=t_min,
                            original_upper_bound=t_max,
                        )
                    )
                else:
                    sample_transforms.append(
                        BoundToUnbound(
                            name_mapping=(["t_det"], ["t_det_unbound"]),
                            original_lower_bound=t_min,
                            original_upper_bound=t_max,
                        )
                    )

            if transform_mode == 13 or transform_mode >= 14:
                sample_transforms.extend(
                    [
                        BoundToUnbound(
                            name_mapping=(["a_1"], ["a_1_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=a_1_max,
                        ),
                        BoundToUnbound(
                            name_mapping=(["a_2"], ["a_2_unbound"]),
                            original_lower_bound=0.0,
                            original_upper_bound=a_2_max,
                        ),
                    ]
                )

            if transform_mode == 15:
                sample_transforms.append(
                    BoundToUnbound(
                        name_mapping=(["q"], ["q_unbound"]),
                        original_lower_bound=q_min,
                        original_upper_bound=q_max,
                    ),
                )

    else:
        raise ValueError(f"Unknown sampler_type: {sampler_type}")

    return sample_transforms


def setup_likelihood_transforms(data_dump, f_ref, ifos, likelihood_type=0, aligned_spin=False):
    """Create transforms from sampling to likelihood space."""

    ifos_dict = {ifo.name: ifo for ifo in ifos}

    likelihood_transforms: list[NtoNTransform] = []

    # Spin transform
    if not aligned_spin:
        if likelihood_type == 0:
            likelihood_transforms.append(SpinAnglesToCartesianSpinTransform(freq_ref=f_ref))
        elif likelihood_type == 1:
            likelihood_transforms.append(
                SpinAnglesToCartesianSpinTransform(freq_ref=f_ref, fixed_phase=True)
            )
        else:
            raise ValueError(
                f"Unknown likelihood_type: {likelihood_type}. Use 0 for base or 1 for phase marginalized."
            )

    # Mass ratio transform
    likelihood_transforms.append(MassRatioToSymmetricMassRatioTransform)

    # Sky location transform
    reference_frame = data_dump.meta_data["command_line_args"]["reference_frame"]
    if reference_frame != "sky":
        if ifos[0].name != reference_frame[:2] or ifos[1].name != reference_frame[2:4]:
            # Reorder ifos to match the reference frame (first two detector codes)
            ifos = [ifos_dict[reference_frame[:2]], ifos_dict[reference_frame[2:4]]]
        likelihood_transforms.append(
            reverse_bijective_transform(SkyFrameToDetectorFrameSkyPositionTransform(ifos=ifos))
        )

    # Time transform
    time_reference = data_dump.meta_data["command_line_args"]["time_reference"]
    if time_reference != "geocent":
        likelihood_transforms.append(
            reverse_bijective_transform(
                GeocentricArrivalTimeToDetectorArrivalTimeTransform(ifo=ifos_dict[time_reference])
            )
        )

    return likelihood_transforms


def setup_likelihood(data_dump, ifos, waveform, likelihood_type=0):
    """Create likelihood function."""
    f_min = {ifo.name: ifo.minimum_frequency for ifo in data_dump.interferometers}
    f_max = {ifo.name: ifo.maximum_frequency for ifo in data_dump.interferometers}

    if likelihood_type not in (0, 1):
        raise ValueError(
            f"Unknown likelihood_type: {likelihood_type}. Use 0 for base or 1 for phase marginalized."
        )
    return TransientLikelihoodFD(
        ifos,
        waveform=waveform,
        f_min=f_min,
        f_max=f_max,
        phase_marginalization=(likelihood_type == 1),
    )


# Utility functions for sampling

# Canonical periodic parameters and their natural periods.
_PERIODIC_DICT: dict = {
    "s1_phi": 2.0 * jnp.pi,
    "s2_phi": 2.0 * jnp.pi,
    "phase_c": 2.0 * jnp.pi,
    "psi": jnp.pi,
    "ra": 2.0 * jnp.pi,
    "azimuth": 2.0 * jnp.pi,
    "phi_jl": 2.0 * jnp.pi,
    "phi_12": 2.0 * jnp.pi,
    "s1_phi_unit_cube": 1.0,
    "s2_phi_unit_cube": 1.0,
    "phase_c_unit_cube": 1.0,
    "psi_unit_cube": 1.0,
    "ra_unit_cube": 1.0,
    "azimuth_unit_cube": 1.0,
    "phi_jl_unit_cube": 1.0,
    "phi_12_unit_cube": 1.0,
}


def create_periodic_info(prior, sample_transforms, sampler_type):
    """Compute periodic parameters in the format expected by ``Jim(periodic=...)``."""
    sampling_param_names = list(prior.parameter_names)
    for transform in sample_transforms:
        sampling_param_names = list(transform.propagate_name(sampling_param_names))

    periods = {
        key: float(_PERIODIC_DICT[key]) for key in _PERIODIC_DICT if key in sampling_param_names
    }

    if sampler_type == "blackjax-ns-aw":
        return list(periods.keys()) or None
    else:
        return {p: (0.0, period) for p, period in periods.items()} or None


# Complete setup function


def setup_complete_configuration(
    event_name,
    sampler_type="blackjax-ns-aw",
    outdir=None,
    waveform=None,
    transform_mode=0,
    likelihood_type=0,
    bilby_run_id=BILBY_TIMING_RUN,
):
    """Load event configuration from bilby data dump and setup components."""
    print(f"Loading event configuration for {event_name}...")

    # Load bilby data dump
    if outdir is None:
        outdir = DEFAULT_OUTPUT_DIR
    if waveform is None:
        waveform = DEFAULT_WAVEFORM

    # Adjust waveform directory name for phase marginalization
    waveform_dir = waveform
    if likelihood_type == 1:
        waveform_dir = f"{waveform}_PM"

    # Find data dump file
    event_dir = os.path.join(outdir, waveform_dir, "bilby", bilby_run_id, event_name, "data")
    if not os.path.exists(event_dir):
        raise FileNotFoundError(f"Event data directory not found: {event_dir}")

    pattern = os.path.join(event_dir, f"{event_name}_data0_*_generation_data_dump.pickle")
    matches = glob.glob(pattern)

    if not matches:
        raise FileNotFoundError(f"Data dump file not found in {event_dir}")
    if len(matches) > 1:
        print(f"Warning: Found multiple data dumps for {event_name}, using first: {matches[0]}")

    filepath = matches[0]
    print(f"Loading data dump from: {filepath}")
    with open(filepath, "rb") as f:
        data_dump = pickle.load(f)

    print(f"Event: {event_name}")

    # Setup basic components
    f_ref = float(data_dump.meta_data["command_line_args"]["reference_frequency"])
    waveform_name = waveform  # preserve the string before it is replaced by the object
    waveform, aligned_spin = setup_waveform(waveform, f_ref)
    ifos = setup_detectors(data_dump)
    likelihood_transforms = setup_likelihood_transforms(
        data_dump, f_ref, ifos, likelihood_type=likelihood_type, aligned_spin=aligned_spin
    )
    prior = setup_prior(
        data_dump,
        sampler_type=sampler_type,
        transform_mode=transform_mode,
        likelihood_type=likelihood_type,
        aligned_spin=aligned_spin,
    )
    likelihood = setup_likelihood(data_dump, ifos, waveform, likelihood_type=likelihood_type)
    if sampler_type == "blackjax-smc":
        # Jim's unbounded space: every parameter on the real line except the periodic angles,
        # which the sampler re-centres itself.
        sample_transform_list = get_default_sample_transforms(
            prior, ifos, detector_frame_time=False, detector_frame_sky=False, space="unbounded"
        )
        periodic = get_default_periodic(prior, sample_transform_list)
    else:
        sample_transform_list = setup_sample_transforms(
            data_dump,
            sampler_type=sampler_type,
            ifos=ifos,
            transform_mode=transform_mode,
            likelihood_type=likelihood_type,
            aligned_spin=aligned_spin,
        )
        periodic = create_periodic_info(prior, sample_transform_list, sampler_type)

    return {
        "event_name": event_name,
        "data_dump": data_dump,
        "waveform": waveform,
        "waveform_name": waveform_name,
        "aligned_spin": aligned_spin,
        "ifos": ifos,
        "prior": prior,
        "likelihood": likelihood,
        "sample_transforms": sample_transform_list,
        "likelihood_transforms": likelihood_transforms,
        "periodic": periodic,
    }
