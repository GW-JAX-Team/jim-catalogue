#!/usr/bin/env python3
"""
Configuration loader for jim-catalogue.
"""
import os
import pickle
import jax
import jax.numpy as jnp
import logging

jax.config.update("jax_enable_x64", True)

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

from jimgw.core.single_event.detector import get_detector_preset
from jimgw.core.single_event.likelihood import BaseTransientLikelihoodFD, PhaseMarginalizedLikelihoodFD
from jimgw.core.single_event.waveform import RippleIMRPhenomPv2
from jimgw.core.single_event.data import Data, PowerSpectrum
from jimgw.core.prior import (
    CombinePrior,
    UniformPrior,
    CosinePrior,
    SinePrior,
    PowerLawPrior,
)
from jimgw.core.transforms import (
    BoundToBound,
    BoundToUnbound,
    SineTransform,
    CosineTransform,
    PowerLawTransform,
    reverse_bijective_transform,
)
from jimgw.core.single_event.transforms import (
    MassRatioToSymmetricMassRatioTransform,
    GeocentricArrivalTimeToDetectorArrivalTimeTransform,
    SkyFrameToDetectorFrameSkyPositionTransform,
    SpinAnglesToCartesianSpinTransform,
)

# =============================================================================
# Path configurations
# =============================================================================

import os
# Use relative path from this script to find repo root
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_SCRIPT_DIR)))
DEFAULT_OUTPUT_DIR = os.path.join(_REPO_ROOT, "outdir")
DEFAULT_WAVEFORM = "IMRPhenomPv2"

# Unit cube bounds for nested sampling
UNIT_CUBE_MIN, UNIT_CUBE_MAX = 0.0, 1.0

# =============================================================================
# Setup functions
# =============================================================================

def setup_waveform(waveform_name, f_ref):
    """Create waveform model."""
    if waveform_name == "IMRPhenomPv2":
        return RippleIMRPhenomPv2(f_ref=f_ref)
    else:
        raise ValueError(f"Unsupported waveform model: {waveform_name}")


def setup_detectors(data_dump):
    """Setup detector objects with strain and PSD data from bilby dump."""
    jim_ifos = [get_detector_preset()[ifo.name] for ifo in data_dump.interferometers]

    logger.info(f"Setting up detectors: {[ifo.name for ifo in jim_ifos]}")

    for ifo_jim, ifo_bilby in zip(jim_ifos, data_dump.interferometers):
        # Setup PSD from bilby data
        ifo_name = ifo_jim.name

        # Trigger the freq_domain_strain calculation which computes window factors
        _ = ifo_bilby.frequency_domain_strain

        logger.info(f"Using PSD from bilby data dump for {ifo_name}")

        jim_psd = PowerSpectrum(
            values=ifo_bilby.power_spectral_density_array,
            frequencies=ifo_bilby.frequency_array,
            name=ifo_name + "_psd",
        )
        ifo_jim.set_psd(jim_psd)

        # Setup strain data from bilby data
        logger.info(f"Using strain data from bilby data dump for {ifo_name}")
        
        jim_data = Data.from_fd(
            fd_strain=ifo_bilby.frequency_domain_strain,
            frequencies=ifo_bilby.frequency_array,
            epoch=ifo_bilby.start_time,
            name=ifo_name + "_fd_data",
        )
        ifo_jim.set_data(jim_data)
    
    return jim_ifos


def setup_prior(data_dump, sampler_type, transform_mode=0, likelihood_type=0):
    """Create prior distribution from bilby priors_dict.
    
    Parameters
    ----------
    transform_mode : int
        Transform mode for FlowMC and BlackJAX SMC:
        0 = BoundToUnbound transforms
        1 = Standard transform set with auxiliary variables
        2+ = Reserved for future transform sets
    likelihood_type : int
        Likelihood type:
        0 = Base likelihood (includes phase_c prior)
        1 = Phase marginalized likelihood (excludes phase_c prior)
    """
    priors = data_dump.priors_dict
    trigger_time = data_dump.trigger_time
    
    # Extract prior bounds
    M_c_min = float(priors["chirp_mass"].minimum)
    M_c_max = float(priors["chirp_mass"].maximum)
    q_min = float(priors["mass_ratio"].minimum)
    q_max = float(priors["mass_ratio"].maximum)
    d_L_min = float(priors["luminosity_distance"].minimum)
    d_L_max = float(priors["luminosity_distance"].maximum)
    a_1_max = float(priors["a_1"].maximum)
    a_2_max = float(priors["a_2"].maximum)
    t_c_min = float(priors["geocent_time"].minimum - trigger_time)
    t_c_max = float(priors["geocent_time"].maximum - trigger_time)
    
    prior_list = []
    
    # Mass parameters
    Mc_prior = UniformPrior(M_c_min, M_c_max, parameter_names=["M_c"])
    q_prior = UniformPrior(q_min, q_max, parameter_names=["q"])
    prior_list.extend([Mc_prior, q_prior])
    
    # Spin parameters
    a_1_prior = UniformPrior(0.0, a_1_max, parameter_names=["a_1"])
    a_2_prior = UniformPrior(0.0, a_2_max, parameter_names=["a_2"])
    tilt_1_prior = SinePrior(parameter_names=["tilt_1"])
    tilt_2_prior = SinePrior(parameter_names=["tilt_2"])
    phi_jl_prior = UniformPrior(0.0, 2 * jnp.pi, parameter_names=["phi_jl"])
    phi_12_prior = UniformPrior(0.0, 2 * jnp.pi, parameter_names=["phi_12"])
    theta_jn_prior = SinePrior(parameter_names=["theta_jn"])
    prior_list.extend([a_1_prior, a_2_prior, tilt_1_prior, tilt_2_prior, phi_jl_prior, phi_12_prior, theta_jn_prior])
    
    # Extrinsic parameters
    dL_prior = PowerLawPrior(d_L_min, d_L_max, 2.0, parameter_names=["d_L"])
    t_prior = UniformPrior(
        t_c_min, t_c_max,  # approximately the same for t_det
        parameter_names=["t_c" if data_dump.meta_data['command_line_args']['time_reference'] == 'geocent' else "t_det"]
    )
    psi_prior = UniformPrior(0.0, jnp.pi, parameter_names=["psi"])
    prior_list.extend([dL_prior, t_prior, psi_prior])
    
    # Add phase_c prior only when using base likelihood (not phase marginalized)
    if likelihood_type == 0:
        phase_c_prior = UniformPrior(0.0, 2 * jnp.pi, parameter_names=["phase_c"])
        prior_list.append(phase_c_prior)

    if data_dump.meta_data['command_line_args']['reference_frame'] == 'sky':
        ra_prior = UniformPrior(0.0, 2 * jnp.pi, parameter_names=["ra"])
        dec_prior = CosinePrior(parameter_names=["dec"])
        prior_list.extend([ra_prior, dec_prior])
    else:
        azimuth_prior = UniformPrior(0.0, 2 * jnp.pi, parameter_names=["azimuth"])
        zenith_prior = SinePrior(parameter_names=["zenith"])
        prior_list.extend([azimuth_prior, zenith_prior])

    return CombinePrior(prior_list)


def setup_sample_transforms(data_dump, sampler_type, ifos, transform_mode=0, likelihood_type=0):
    """Create transforms from prior to sampling space.
    
    Parameters
    ----------
    likelihood_type : int
        Likelihood type:
        0 = Base likelihood (includes phase_c transforms)
        1 = Phase marginalized likelihood (excludes phase_c transforms)
    """
    priors = data_dump.priors_dict
    trigger_time = data_dump.trigger_time
    
    # Extract prior bounds
    M_c_min = float(priors["chirp_mass"].minimum)
    M_c_max = float(priors["chirp_mass"].maximum)
    q_min = float(priors["mass_ratio"].minimum)
    q_max = float(priors["mass_ratio"].maximum)
    d_L_min = float(priors["luminosity_distance"].minimum)
    d_L_max = float(priors["luminosity_distance"].maximum)
    a_1_max = float(priors["a_1"].maximum)
    a_2_max = float(priors["a_2"].maximum)
    t_c_min = float(priors["geocent_time"].minimum - trigger_time)
    t_c_max = float(priors["geocent_time"].maximum - trigger_time)

    time_reference = data_dump.meta_data['command_line_args']['time_reference']
    t_param = "t_c" if time_reference == 'geocent' else "t_det"
    reference_frame = data_dump.meta_data['command_line_args']['reference_frame']
    periodic_sky_param = "ra" if reference_frame == 'sky' else "azimuth"

    sample_transforms = []

    if sampler_type == "blackjax-ns-aw":
        # For BlackJAX NS-AW, we need to transform to unit cube
        sample_transforms = [
            BoundToBound(
                name_mapping=(["M_c"], ["M_c_unit_cube"]),
                original_lower_bound=M_c_min, original_upper_bound=M_c_max,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
            BoundToBound(
                name_mapping=(["q"], ["q_unit_cube"]),
                original_lower_bound=q_min, original_upper_bound=q_max,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
            BoundToBound(
                name_mapping=(["a_1"], ["a_1_unit_cube"]),
                original_lower_bound=0.0, original_upper_bound=a_1_max,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
            BoundToBound(
                name_mapping=(["a_2"], ["a_2_unit_cube"]),
                original_lower_bound=0.0, original_upper_bound=a_2_max,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
            CosineTransform(
                name_mapping=(["tilt_1"], ["cos_tilt_1"]),
            ),
            BoundToBound(
                name_mapping=(["cos_tilt_1"], ["cos_tilt_1_unit_cube"]),
                original_lower_bound=-1.0, original_upper_bound=1.0,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
            CosineTransform(
                name_mapping=(["tilt_2"], ["cos_tilt_2"]),
            ),
            BoundToBound(
                name_mapping=(["cos_tilt_2"], ["cos_tilt_2_unit_cube"]),
                original_lower_bound=-1.0, original_upper_bound=1.0,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
            BoundToBound(
                name_mapping=(["phi_jl"], ["phi_jl_unit_cube"]),
                original_lower_bound=0.0, original_upper_bound=2 * jnp.pi,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
            BoundToBound(
                name_mapping=(["phi_12"], ["phi_12_unit_cube"]),
                original_lower_bound=0.0, original_upper_bound=2 * jnp.pi,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
            CosineTransform(
                name_mapping=(["theta_jn"], ["cos_theta_jn"]),
            ),
            BoundToBound(
                name_mapping=(["cos_theta_jn"], ["cos_theta_jn_unit_cube"]),
                original_lower_bound=-1.0, original_upper_bound=1.0,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
            reverse_bijective_transform(
                PowerLawTransform(
                    name_mapping=(["d_L_unit_cube"], ["d_L"]),
                    xmin=d_L_min,
                    xmax=d_L_max,
                    alpha=2.0
                )
            ),
            BoundToBound(
                name_mapping=(["psi"], ["psi_unit_cube"]),
                original_lower_bound=0.0, original_upper_bound=jnp.pi,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
            BoundToBound(
                name_mapping=([f"{t_param}"], [f"{t_param}_unit_cube"]),
                original_lower_bound=t_c_min, original_upper_bound=t_c_max,
                target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
            ),
        ]
        
        # Add phase_c transform only when using base likelihood (not phase marginalized)
        if likelihood_type == 0:
            sample_transforms.append(
                BoundToBound(
                    name_mapping=(["phase_c"], ["phase_c_unit_cube"]),
                    original_lower_bound=0.0, original_upper_bound=2 * jnp.pi,
                    target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
                )
            )

        if reference_frame == 'sky':
            sample_transforms.extend([
                BoundToBound(
                    name_mapping=(["ra"], ["ra_unit_cube"]),
                    original_lower_bound=0.0, original_upper_bound=2 * jnp.pi,
                    target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
                ),
                SineTransform(
                    name_mapping=(["dec"], ["sin_dec"]),
                ),
                BoundToBound(
                    name_mapping=(["sin_dec"], ["sin_dec_unit_cube"]),
                    original_lower_bound=-1.0, original_upper_bound=1.0,
                    target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
                ),
            ])
        else:
            sample_transforms.extend([
                BoundToBound(
                    name_mapping=(["azimuth"], ["azimuth_unit_cube"]),
                    original_lower_bound=0.0, original_upper_bound=2 * jnp.pi,
                    target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
                ),
                CosineTransform(
                    name_mapping=(["zenith"], ["cos_zenith"]),
                ),
                BoundToBound(
                    name_mapping=(["cos_zenith"], ["cos_zenith_unit_cube"]),
                    original_lower_bound=-1.0, original_upper_bound=1.0,
                    target_lower_bound=UNIT_CUBE_MIN, target_upper_bound=UNIT_CUBE_MAX
                ),
            ])
        
    elif sampler_type in ["flowmc", "blackjax-smc", "blackjax-nss"]:
        # For flowMC, BlackJAX SMC, and BlackJAX NSS, we sample in different space with different transform options
        if transform_mode >= 5:
            sample_transforms.extend([
                BoundToUnbound(name_mapping=(["phi_jl"], ["phi_jl_unbound"]), original_lower_bound=0.0, original_upper_bound=2 * jnp.pi),
                BoundToUnbound(name_mapping=(["phi_12"], ["phi_12_unbound"]), original_lower_bound=0.0, original_upper_bound=2 * jnp.pi),
                BoundToUnbound(name_mapping=(["psi"], ["psi_unbound"]), original_lower_bound=0.0, original_upper_bound=jnp.pi),
                BoundToUnbound(name_mapping=([periodic_sky_param], [f"{periodic_sky_param}_unbound"]), original_lower_bound=0.0, original_upper_bound=2 * jnp.pi),
            ])
            # Add phase_c transform only when using base likelihood (not phase marginalized)
            if likelihood_type == 0:
                sample_transforms.append(
                    BoundToUnbound(name_mapping=(["phase_c"], ["phase_c_unbound"]), original_lower_bound=0.0, original_upper_bound=2 * jnp.pi)
                )

        if transform_mode >= 11:
            sample_transforms.extend([
                BoundToUnbound(name_mapping=(["M_c"], ["M_c_unbound"]), original_lower_bound=M_c_min, original_upper_bound=M_c_max),
                BoundToUnbound(name_mapping=(["tilt_1"], ["tilt_1_unbound"]), original_lower_bound=0.0, original_upper_bound=jnp.pi),
                BoundToUnbound(name_mapping=(["tilt_2"], ["tilt_2_unbound"]), original_lower_bound=0.0, original_upper_bound=jnp.pi),
                BoundToUnbound(name_mapping=(["theta_jn"], ["theta_jn_unbound"]), original_lower_bound=0.0, original_upper_bound=jnp.pi),
                BoundToUnbound(name_mapping=(["d_L"], ["d_L_unbound"]), original_lower_bound=d_L_min, original_upper_bound=d_L_max),
            ])
            if reference_frame == 'sky':
                sample_transforms.append(BoundToUnbound(name_mapping=(["dec"], ["dec_unbound"]), original_lower_bound=-jnp.pi/2, original_upper_bound=jnp.pi/2))
            else:
                sample_transforms.append(BoundToUnbound(name_mapping=(["zenith"], ["zenith_unbound"]), original_lower_bound=0.0, original_upper_bound=jnp.pi))
    
        if transform_mode == 12 or transform_mode >= 14:
            if time_reference == 'geocent':
                sample_transforms.append(BoundToUnbound(name_mapping=(["t_c"], ["t_c_unbound"]), original_lower_bound=t_c_min, original_upper_bound=t_c_max))
            else:
                sample_transforms.append(BoundToUnbound(name_mapping=(["t_det"], ["t_det_unbound"]), original_lower_bound=t_c_min, original_upper_bound=t_c_max))

        if transform_mode == 13 or transform_mode >= 14:
            sample_transforms.extend([
                BoundToUnbound(name_mapping=(["a_1"], ["a_1_unbound"]), original_lower_bound=0.0, original_upper_bound=a_1_max),
                BoundToUnbound(name_mapping=(["a_2"], ["a_2_unbound"]), original_lower_bound=0.0, original_upper_bound=a_2_max),
            ])

        if transform_mode == 15:
            sample_transforms.append(
                BoundToUnbound(name_mapping=(["q"], ["q_unbound"]), original_lower_bound=q_min, original_upper_bound=q_max),
            )

    elif sampler_type == "sharpy":
        # Sharpy samples directly in prior space with no coordinate transforms
        # Periodic parameters are handled via boundary_conditions array, not transforms
        # Therefore, sample_transforms should remain empty
        pass
    
    else:
        raise ValueError(f"Unknown sampler_type: {sampler_type}")
    
    return sample_transforms


def setup_likelihood_transforms(data_dump, f_ref, ifos, likelihood_type=0):
    """Create transforms from sampling to likelihood space."""

    trigger_time = data_dump.trigger_time
    ifos_dict = {ifo.name: ifo for ifo in ifos}

    if likelihood_type == 0:
        likelihood_transforms = [
            SpinAnglesToCartesianSpinTransform(freq_ref=f_ref),
            MassRatioToSymmetricMassRatioTransform,
        ]
    elif likelihood_type == 1:
        likelihood_transforms = [
            SpinAnglesToCartesianSpinTransform(freq_ref=f_ref, fixed_phase=True),
            MassRatioToSymmetricMassRatioTransform,
        ]
    else:
        raise ValueError(f"Unknown likelihood_type: {likelihood_type}. Use 0 for base or 1 for phase marginalized.")

    reference_frame = data_dump.meta_data['command_line_args']['reference_frame']
    if reference_frame != 'sky':
        if ifos[0].name != reference_frame[:2] or ifos[1].name != reference_frame[2:4]:
            # Reorder ifos to match the reference frame (first two detector codes)
            ifos = [ifos_dict[reference_frame[:2]], ifos_dict[reference_frame[2:4]]]
        likelihood_transforms.append(
            reverse_bijective_transform(
                SkyFrameToDetectorFrameSkyPositionTransform(gps_time=trigger_time, ifos=ifos)
            )
        )

    time_reference = data_dump.meta_data['command_line_args']['time_reference']
    if time_reference != 'geocent':
        likelihood_transforms.append(
            reverse_bijective_transform(
                GeocentricArrivalTimeToDetectorArrivalTimeTransform(gps_time=trigger_time, ifo=ifos_dict[time_reference])
            )
        )

    return likelihood_transforms


def setup_likelihood(data_dump, ifos, waveform, likelihood_type=0):
    """Create likelihood function.
    
    Parameters
    ----------
    likelihood_type : int
        Likelihood type:
        0 = Base likelihood
        1 = Phase marginalized likelihood
    """
    trigger_time = data_dump.trigger_time
    f_min = {ifo.name: ifo.minimum_frequency for ifo in data_dump.interferometers}
    f_max = {ifo.name: ifo.maximum_frequency for ifo in data_dump.interferometers}
    
    if likelihood_type == 0:
        return BaseTransientLikelihoodFD(
            ifos,
            waveform=waveform,
            trigger_time=trigger_time,
            f_min=f_min,
            f_max=f_max,
        )
    elif likelihood_type == 1:
        return PhaseMarginalizedLikelihoodFD(
            ifos,
            waveform=waveform,
            trigger_time=trigger_time,
            f_min=f_min,
            f_max=f_max,
        )
    else:
        raise ValueError(f"Unknown likelihood_type: {likelihood_type}. Use 0 for base or 1 for phase marginalized.")


# =============================================================================
# Utility functions for sampling
# =============================================================================

def create_logprior_fn(prior, sample_transforms):
    """Create log prior function in sampling space."""
    def logprior_fn(u_pytree):
        transform_jacobian = 0.0
        for transform in reversed(sample_transforms):
            u_pytree, jacobian = transform.inverse(u_pytree)
            transform_jacobian += jacobian
        return prior.log_prob(u_pytree) + transform_jacobian
    return logprior_fn


def create_loglikelihood_fn(likelihood, sample_transforms, likelihood_transforms):
    """Create log likelihood function in sampling space."""
    def transform_sampling_to_likelihood(parameters):
        for transform in reversed(sample_transforms):
            parameters = transform.backward(parameters)
        for transform in likelihood_transforms:
            parameters = transform.forward(parameters)
        return parameters
    
    def loglikelihood_fn(u_pytree):
        x_pytree = transform_sampling_to_likelihood(u_pytree)
        return likelihood.evaluate(x_pytree, data={})
    
    return loglikelihood_fn


def create_sharpy_functions(prior, likelihood, sample_transforms, likelihood_transforms):
    """Create sharpy-compatible array-based wrapper functions."""
    param_names = prior.parameter_names
    
    def sharpy_prior_fn(params_array):
        params_dict = {name: params_array[i] for i, name in enumerate(param_names)}
        transform_jacobian = 0.0
        for transform in reversed(sample_transforms):
            params_dict, jacobian = transform.inverse(params_dict)
            transform_jacobian += jacobian
        return prior.log_prob(params_dict) + transform_jacobian
    
    def sharpy_likelihood_fn(params_array):
        params_dict = {name: params_array[i] for i, name in enumerate(param_names)}
        for transform in reversed(sample_transforms):
            params_dict = transform.backward(params_dict)
        for transform in likelihood_transforms:
            params_dict = transform.forward(params_dict)
        return likelihood.evaluate(params_dict, {})
    
    return sharpy_prior_fn, sharpy_likelihood_fn


def create_sharpy_boundary_conditions(prior, periodic_info):
    """Create boundary_conditions array for sharpy from periodic_info."""
    param_names = prior.parameter_names
    periodic_params = periodic_info.get('periodic_params', [])
    periodic_set = set(periodic_params)
    
    # Create boundary_conditions: 1 for periodic, 0 for non-periodic
    boundary_conditions = jnp.array([1 if name in periodic_set else 0 for name in param_names])
    
    return boundary_conditions


def create_periodic_handler(prior, sample_transforms, sampler_type):
    """Create periodic parameter handler based on sampler type.
    
    For blackjax-ns-aw: Returns stepper function (position, direction, step_size) -> new_position
                        Samples in UNIT CUBE [0,1) space with period=1.0
    For blackjax-nss: Returns stepper function (position, direction, step_size) -> (new_position, step_accepted)
                      Samples in PRIOR space with actual periods (2π, π, etc.) when BoundToUnbound transforms are not used
    For blackjax-smc: Returns wrapper function (proposal, current) -> wrapped_displacement
                      Samples in PRIOR space with actual periods (2π, π, etc.) when BoundToUnbound transforms are not used
    
    periodic_info dict contains:
        - 'periodic_params': list of parameter names with periodic handling
        - 'periods': dict mapping parameter names to their period values
    """
    # Determine sampling space parameter names
    sampling_param_names = prior.parameter_names
    for transform in sample_transforms:
        sampling_param_names = transform.propagate_name(sampling_param_names)
    
    # Create periodic mask and period dictionaries
    # When BoundToUnbound transforms are used, the sampling space parameters will be different 
    # (e.g., phi_jl_unbound instead of phi_jl) and we will not apply periodic wrapping in that case
    
    # Initialize dictionaries with all parameters (same structure as position pytree)
    periodic_mask = {key: False for key in sampling_param_names}
    period_values = {key: 1.0 for key in sampling_param_names}  # Default for non-periodic
    
    # Define periodic parameters and their periods
    periodic_dict = {
        # Prior space parameters (angles with natural periods)
        's1_phi': 2.0 * jnp.pi,
        's2_phi': 2.0 * jnp.pi,
        'phase_c': 2.0 * jnp.pi,
        'psi': jnp.pi,
        'ra': 2.0 * jnp.pi,
        'azimuth': 2.0 * jnp.pi,
        'phi_jl': 2.0 * jnp.pi,
        'phi_12': 2.0 * jnp.pi,
        # Unit cube parameters (all have period 1.0)
        's1_phi_unit_cube': 1.0,
        's2_phi_unit_cube': 1.0,
        'phase_c_unit_cube': 1.0,
        'psi_unit_cube': 1.0,
        'ra_unit_cube': 1.0,
        'azimuth_unit_cube': 1.0,
        'phi_jl_unit_cube': 1.0,
        'phi_12_unit_cube': 1.0,
    }
    
    # Update mask and period values for parameters that are actually periodic in this sampling space
    for key in periodic_dict.keys():
        if key in sampling_param_names:
            periodic_mask[key] = True
            period_values[key] = float(periodic_dict[key])
    
    if sampler_type == "blackjax-ns-aw":
        # NS-AW: Works in UNIT CUBE space, all periodic params have period=1.0
        def periodic_stepper(position, direction, step_size):
            proposed = jax.tree.map(lambda pos, d: pos + step_size * d, position, direction)
            return jax.tree.map(
                lambda prop, mask: jnp.where(mask, jnp.mod(prop, 1.0), prop),
                proposed, periodic_mask
            )
    elif sampler_type == "blackjax-nss":
        # NSS: Works in PRIOR space, periodic params have their natural periods (2π, π, etc.)
        def periodic_stepper(position, direction, step_size):
            proposed = jax.tree.map(lambda pos, d: pos + step_size * d, position, direction)
            wrapped = jax.tree.map(
                lambda prop, mask, period: jnp.where(mask, jnp.mod(prop, period), prop),
                proposed, periodic_mask, period_values
            )
            return wrapped, True
    elif sampler_type == "blackjax-smc":
        # SMC: Works in PRIOR space, periodic params have their natural periods (2π, π, etc.)
        # Returns displacement that when added to current position produces wrapped position
        def periodic_stepper(proposed, current):
            return jax.tree.map(
                lambda prop, curr, mask, period: jnp.where(
                    mask,
                    jnp.mod(prop + curr, period) - curr,  # Wrapped displacement
                    prop  # Non-periodic: return displacement as-is
                ),
                proposed, current, periodic_mask, period_values
            )
    else:
        raise ValueError(f"Unknown sampler_type: {sampler_type}. Expected 'blackjax-ns-aw', 'blackjax-nss', or 'blackjax-smc'.")
        
    # Create periodic info for metadata with actual period values
    periodic_params = [key for key, is_periodic in periodic_mask.items() if is_periodic]
    periods = {key: float(period_values[key]) for key in periodic_params}
    periodic_info = {
        'periodic_params': periodic_params,
        'periods': periods,
    }

    return periodic_stepper, periodic_info

# =============================================================================
# Complete setup function
# =============================================================================

def setup_complete_configuration(event_name, sampler_type="blackjax-ns-aw", 
                                   outdir=None, waveform=None,
                                   transform_mode=0, likelihood_type=0):
    """
    Load event configuration from bilby data dump and setup components.
    
    Parameters
    ----------
    event_name : str
        Event name (e.g., 'GW150914_095045')
    sampler_type : str
        Sampler type: "blackjax-ns-aw", "flowmc", or "blackjax-smc"
    outdir : str, optional
        Base output directory
    waveform : str, optional
        Waveform model (default: IMRPhenomPv2)
    transform_mode : int, optional
        FlowMC only: transform mode selection (default: 0)
        0 = BoundToUnbound transforms
        1 = Standard transform set with auxiliary variables
        2 = Alternative transform set (reserved)
    likelihood_type : int, optional
        Likelihood type (default: 0)
        0 = Base likelihood
        1 = Phase marginalized likelihood
    
    Returns
    -------
    dict
        Configuration dictionary with waveform, ifos, prior, likelihood, transforms, and functions
    """
    logger.info(f"Loading event configuration for {event_name}...")
    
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
    event_dir = os.path.join(outdir, waveform_dir, "bilby", event_name, "data")
    if not os.path.exists(event_dir):
        raise FileNotFoundError(f"Event data directory not found: {event_dir}")
    
    import glob
    pattern = os.path.join(event_dir, f"{event_name}_data0_*_generation_data_dump.pickle")
    matches = glob.glob(pattern)
    
    if not matches:
        raise FileNotFoundError(f"Data dump file not found in {event_dir}")
    if len(matches) > 1:
        logger.warning(f"Found multiple data dumps for {event_name}, using first: {matches[0]}")

    filepath = matches[0]
    logger.info(f"Loading data dump from: {filepath}")
    with open(filepath, 'rb') as f:
        data_dump = pickle.load(f)

    logger.info(f"Event: {event_name}")
    
    # Setup basic components
    f_ref = float(data_dump.meta_data['command_line_args']['reference_frequency'])
    waveform = setup_waveform(waveform, f_ref)
    ifos = setup_detectors(data_dump)
    sample_transform_list = setup_sample_transforms(data_dump, sampler_type=sampler_type, ifos=ifos, transform_mode=transform_mode, likelihood_type=likelihood_type)
    likelihood_transforms = setup_likelihood_transforms(data_dump, f_ref, ifos, likelihood_type=likelihood_type)
    prior = setup_prior(data_dump, sampler_type=sampler_type, transform_mode=transform_mode, likelihood_type=likelihood_type)
    likelihood = setup_likelihood(data_dump, ifos, waveform, likelihood_type=likelihood_type)
    
    

    # Create functions
    config = {
        'event_name': event_name,
        'data_dump': data_dump,
        'waveform': waveform,
        'ifos': ifos,
        'prior': prior,
        'likelihood': likelihood,
        'sample_transforms': sample_transform_list,
        'likelihood_transforms': likelihood_transforms,
    }
    
    if sampler_type in ["blackjax-smc", "blackjax-ns-aw", "blackjax-nss"]:
        config['logprior_fn'] = create_logprior_fn(prior, sample_transform_list)
        config['loglikelihood_fn'] = create_loglikelihood_fn(likelihood, sample_transform_list, likelihood_transforms)
        periodic_handler, periodic_info = create_periodic_handler(prior, sample_transform_list, sampler_type)
        config['periodic_handler'] = periodic_handler
        config['periodic_info'] = periodic_info
    elif sampler_type == "sharpy":
        sharpy_prior_fn, sharpy_likelihood_fn = create_sharpy_functions(
            prior, likelihood, sample_transform_list, likelihood_transforms
        )
        config['sharpy_prior_fn'] = sharpy_prior_fn
        config['sharpy_likelihood_fn'] = sharpy_likelihood_fn
        
        _, periodic_info = create_periodic_handler(prior, sample_transform_list, "blackjax-smc")
        config['periodic_info'] = periodic_info
        boundary_conditions = create_sharpy_boundary_conditions(prior, periodic_info)
        config['boundary_conditions'] = boundary_conditions
    
    return config
