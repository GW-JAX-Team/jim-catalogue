#!/usr/bin/env python3
"""
BlackJAX Nested Slice within Gibbs (SwiG) sampling.
"""
import os
import json
import shutil
import jax
import pandas as pd

jax.config.update("jax_enable_x64", True)

from blackjax.ns.utils import ess as ns_ess

from jimgw.core.jim import Jim
from jimgw.samplers.config import BlackJAXSwiGConfig

from common_config import WAVEFORMS_NEEDING_BATCHING


# Named parameter groups making up the 8 SwiG Gibbs blocks, keyed by the
# physical quantity each sampling-space parameter represents. "spin1"/"spin2"
# hold each spin's own magnitude/tilt; the two relative-azimuth angles from
# the precessing parametrization (phi_jl, phi_12) don't map to a single named
# block on their own, so phi_jl (which together with theta_jn sets the J-N
# line-of-sight geometry) joins "inclination", and phi_12 (spin2's azimuth
# relative to spin1) joins "spin2". This only affects which block a parameter
# is proposed in -- the waveform-cache rebuild decision is inferred
# automatically by Jim from the actual transform graph, not from this
# grouping.
_BLOCK_CATEGORIES = {
    "masses": ["M_c", "q"],
    "spin1": ["s1_z", "a_1", "tilt_1"],
    "spin2": ["s2_z", "a_2", "tilt_2", "phi_12"],
    "inclination": ["iota", "theta_jn", "phi_jl"],
    "time": ["t_c", "t_det"],
    "distance": ["d_L"],
    "sky": ["ra", "dec", "azimuth", "zenith"],
    "psi_phase": ["psi", "phase_c"],
}


def build_swig_blocks(parameter_names):
    """Partition sampling-space parameter names into the 8 named SwiG blocks.

    Parameters not appearing in ``parameter_names`` (e.g. the spin angles
    absent for an aligned-spin waveform, or ``phase_c`` when phase
    marginalized) are silently dropped from their block. Raises if any name
    in ``parameter_names`` doesn't belong to a known category, or if a block
    would end up empty, since ``BlackJAXSwiGConfig`` requires an exact,
    non-empty partition.
    """
    remaining = set(parameter_names)
    blocks = []
    for block_names in _BLOCK_CATEGORIES.values():
        block = [name for name in block_names if name in remaining]
        if block:
            blocks.append(block)
            remaining -= set(block)

    if remaining:
        raise ValueError(
            f"Don't know which SwiG block parameter(s) {sorted(remaining)} belong to. "
            "Add them to _BLOCK_CATEGORIES in blackjax_swig.py."
        )
    return blocks


def run_blackjax_swig(event_name, config, output_dir, seed=42):
    """Run BlackJAX Nested Slice within Gibbs (SwiG) sampling for a single event.

    SwiG combines nested sampling with a cache-aware, block-Gibbs slice
    sampling inner kernel: each iteration sweeps over the 8 named parameter
    blocks (masses, spin1, spin2, inclination, time, distance, sky location,
    psi & phase), reusing the cached waveform for blocks that don't affect it
    (time/distance/sky/psi/phase) and only rebuilding it for the intrinsic,
    waveform-affecting blocks (masses/spins/inclination). Like NSS, it works
    directly in the prior space, so it only supports ``transform_mode=0``:
    ``build_swig_blocks`` below will raise a clear error if a non-zero
    transform mode renamed a sampling parameter it doesn't recognize.
    """

    # Sampler configuration (edit these values directly to change settings)
    n_live = 500  # Number of live points
    num_gibbs_sweeps = 2  # Full sweeps over all blocks per nested-sampling step
    num_inner_steps_per_dim = 1  # Slice steps per dimension, per block, per sweep
    max_steps = 10  # Max stepping-out expansions per slice step
    max_shrinkage = 100  # Max shrinkage attempts per slice step
    termination_dlogz = 0.1  # Termination condition (same as NS-AW/NSS)
    checkpoint_interval = 3600.0  # Seconds between checkpoint writes (1 hour)

    print("=" * 70)
    print(f"RUNNING: BlackJAX Nested Slice within Gibbs (SwiG) - {event_name}")
    print("=" * 70)

    # Extract configuration
    prior = config['prior']
    likelihood = config['likelihood']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']
    periodic = config['periodic']

    parameter_names = list(prior.parameter_names)
    for transform in sample_transforms:
        parameter_names = list(transform.propagate_name(parameter_names))
    blocks = build_swig_blocks(parameter_names)

    n_dims = len(parameter_names)
    num_mcmc_steps = num_gibbs_sweeps * num_inner_steps_per_dim * n_dims

    # Set n_delete_frac to keep num_delete = n_live * n_delete_frac within BFC memory limit.
    # Same forward-pass calibration as NS-AW/NSS: N_EFF=6.5 (the OOM budget depends on the
    # waveform forward pass, not the sampling algorithm). Capped at SwiG's own default
    # n_delete_frac=0.125 (not NSS's 0.5): each SwiG iteration already does
    # num_gibbs_sweeps full sweeps over every block, so it needs a smaller live-point
    # turnover per nested-sampling step than NSS's single-sweep-per-step design.
    n_freq = len(likelihood.frequencies)
    needs_batching = config['waveform_name'] in WAVEFORMS_NEEDING_BATCHING
    if needs_batching:
        _N_EFF = 6.5
        _BFC_SAFE = 0.8 * 2.07e9  # 80% of observed-failure allocation
        n_delete_safe = max(1, int(_BFC_SAFE / (n_freq * 16 * _N_EFF)))
        n_delete_frac = min(0.125, n_delete_safe / n_live)
    else:
        n_delete_frac = 0.125
    n_delete = int(n_live * n_delete_frac)

    print(f"Configuration: {n_live} live points, n_delete_frac={n_delete_frac:.3f} ({n_delete} points/step)")
    print(f"Blocks ({len(blocks)}): {blocks}")
    print(f"Gibbs sweeps: {num_gibbs_sweeps}, inner steps: {num_mcmc_steps} total per live-point update")
    print(f"n_freq={n_freq}, needs_batching={needs_batching}")
    print(f"Termination condition: dlogZ < {termination_dlogz}")

    jim = Jim(
        likelihood,
        prior,
        sample_transforms=sample_transforms,
        likelihood_transforms=likelihood_transforms,
        sampler_config=BlackJAXSwiGConfig(
            blocks=blocks,
            n_live=n_live,
            n_delete_frac=n_delete_frac,
            num_gibbs_sweeps=num_gibbs_sweeps,
            num_inner_steps_per_dim=num_inner_steps_per_dim,
            max_steps=max_steps,
            max_shrinkage=max_shrinkage,
            termination_dlogz=termination_dlogz,
            checkpoint_dir=output_dir,
            checkpoint_interval=checkpoint_interval,
        ),
        periodic=periodic,
        seed=seed,
    )

    print("Starting nested sampling with block-Gibbs slice kernel...")
    jim.sample()

    diagnostics = jim.get_diagnostics()
    sampling_time = diagnostics['sampling_time']
    logZ = diagnostics['log_Z']
    logZ_err = diagnostics['log_Z_error']
    n_likelihood_evaluations = diagnostics['n_likelihood_evaluations']
    n_iterations = diagnostics['n_iterations']
    total_num_steps = diagnostics['n_likelihood_evaluations_stepping_out']
    total_num_shrink = diagnostics['n_likelihood_evaluations_shrinking']

    # ESS: Kish ESS from BlackJAX (beta=2) and entropy ESS from anesthetic (beta=1)
    kish_ess = float(ns_ess(jax.random.key(seed+1), jim.sampler._final_state))
    entropy_ess = float(jim.sampler._nested_samples.neff())

    n_dead_points = n_iterations * n_delete
    print(f"Nested sampling completed! {n_iterations} iterations, {n_dead_points} dead points.")
    print(f"Sampling time: {sampling_time // 60:.1f} minutes {sampling_time % 60:.1f} seconds")
    print(f"Likelihood evaluations: {n_likelihood_evaluations:,} (stepping-out: {total_num_steps:,}, shrinking: {total_num_shrink:,})")
    print(f"\nEvidence: log(Z) = {logZ:.2f} ± {logZ_err:.2f}")
    print(f"Kish ESS = {kish_ess:.1f}, Entropy ESS = {entropy_ess:.1f}")

    # Get posterior samples (already backward-transformed to prior space)
    print("\nExtracting posterior samples...")
    samples_dict = jim.get_samples()
    logL = samples_dict.pop('log_likelihood')

    df = pd.DataFrame(samples_dict)
    df['logL'] = logL

    # Save samples to CSV file
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "samples.csv")
    df.to_csv(output_file, index=False)

    # Save metadata to JSON file
    metadata = {
        'event_name': event_name,
        'sampler': 'blackjax_swig',
        'seed': seed,
        # Jim configuration
        'prior': prior.__repr__(),
        'sample_transforms': [transform.__repr__() for transform in sample_transforms],
        'likelihood_transforms': [transform.__repr__() for transform in likelihood_transforms],
        # Periodic parameter handling
        'periodic_params': list(periodic.keys()) if periodic else [],
        'periodic_periods': {p: upper for p, (_, upper) in periodic.items()} if periodic else {},
        # Sampler configuration
        'blocks': blocks,
        'n_live': n_live,
        'n_delete': n_delete,
        'n_delete_frac': n_delete_frac,
        'num_gibbs_sweeps': num_gibbs_sweeps,
        'num_inner_steps_per_dim': num_inner_steps_per_dim,
        'num_mcmc_steps': num_mcmc_steps,
        'max_steps': max_steps,
        'max_shrinkage': max_shrinkage,
        'termination_dlogz': termination_dlogz,
        # Sampling results
        'sampling_time_minutes': sampling_time / 60,
        'n_samples': len(df),
        'n_dead_points': n_dead_points,
        'logZ': logZ,
        'logZ_err': logZ_err,
        'kish_ess': kish_ess,
        'entropy_ess': entropy_ess,
        # Likelihood evaluation statistics
        'n_likelihood_evaluations': n_likelihood_evaluations,
        'slice_stepping_out_evals': total_num_steps,
        'slice_shrinking_evals': total_num_shrink,
    }

    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)

    print(f"\nSaved results to: {output_file}")
    print(f"Saved metadata to: {metadata_file}")

    shutil.rmtree(os.path.join(output_dir, "jax_cache"), ignore_errors=True)

    return
