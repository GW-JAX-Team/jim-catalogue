#!/usr/bin/env python3
"""
BlackJAX Nested Slice Sampling (NSS).
"""
import os
import json
import shutil
import jax
import pandas as pd

jax.config.update("jax_enable_x64", True)

from blackjax.ns.base import NSInfo
from blackjax.ns.utils import ess as ns_ess

from jimgw.core.jim import Jim
from jimgw.samplers.config import BlackJAXNSSConfig

from common_config import WAVEFORMS_NEEDING_BATCHING


def run_blackjax_nss(event_name, config, output_dir, seed=42):
    """Run BlackJAX Nested Slice Sampling (NSS) for a single event.

    NSS combines nested sampling with an adaptive slice sampling inner kernel.
    Unlike the acceptance walk kernel, NSS doesn't require unit cube transforms
    - it works directly in the prior space (or with BoundToUnbound transforms).
    """

    # Sampler configuration (edit these values directly to change settings)
    n_live = 1000  # Number of live points
    num_inner_steps_per_dim = 20  # Number of inner MCMC steps per dimension
    termination_dlogz = 0.1  # Termination condition (same as NS-AW)
    checkpoint_interval = 3600.0  # Seconds between checkpoint writes (1 hour)

    print("=" * 70)
    print(f"RUNNING: BlackJAX Nested Slice Sampling (NSS) - {event_name}")
    print("=" * 70)

    # Extract configuration
    prior = config['prior']
    likelihood = config['likelihood']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']
    periodic = config['periodic']

    n_dims = len(prior.parameter_names)
    num_mcmc_steps = num_inner_steps_per_dim * n_dims

    # Set n_delete_frac to keep num_delete = n_live * n_delete_frac within BFC memory limit.
    # Same calibration as NS-AW: N_EFF=6.5 for XPHM forward pass (slice sampling is also forward-pass).
    # Only the memory-heavy XPHM forward pass needs this reduction; lighter waveforms
    # (XHM, XAS, XP, Pv2) use the full n_delete_frac=0.5.
    n_freq = len(likelihood.frequencies)
    needs_batching = config['waveform_name'] in WAVEFORMS_NEEDING_BATCHING
    if needs_batching:
        _N_EFF = 6.5
        _BFC_SAFE = 0.8 * 2.07e9  # 80% of observed-failure allocation
        n_delete_safe = max(1, int(_BFC_SAFE / (n_freq * 16 * _N_EFF)))
        n_delete_frac = min(0.5, n_delete_safe / n_live)
    else:
        n_delete_frac = 0.5
    n_delete = int(n_live * n_delete_frac)

    print(f"Configuration: {n_live} live points, n_delete_frac={n_delete_frac:.3f} ({n_delete} points/step)")
    print(f"Inner MCMC steps: {num_mcmc_steps} ({num_inner_steps_per_dim} × {n_dims} dimensions)")
    print(f"n_freq={n_freq}, needs_batching={needs_batching}")
    print(f"Termination condition: dlogZ < {termination_dlogz}")

    jim = Jim(
        likelihood,
        prior,
        sample_transforms=sample_transforms,
        likelihood_transforms=likelihood_transforms,
        sampler_config=BlackJAXNSSConfig(
            n_live=n_live,
            n_delete_frac=n_delete_frac,
            num_inner_steps_per_dim=num_inner_steps_per_dim,
            termination_dlogz=termination_dlogz,
            checkpoint_dir=output_dir,
            checkpoint_interval=checkpoint_interval,
        ),
        periodic=periodic,
        seed=seed,
    )

    print("Starting nested sampling with slice sampling kernel...")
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
    final_state_for_ess = NSInfo(particles=jim.sampler._final_state.particles, update_info=None)
    kish_ess = float(ns_ess(jax.random.key(seed+1), final_state_for_ess))
    entropy_ess = float(jim.sampler._nested_samples.neff())

    n_dead_points = n_iterations * int(n_live * n_delete_frac)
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
        'sampler': 'blackjax_nss',
        'seed': seed,
        # Jim configuration
        'prior': prior.__repr__(),
        'sample_transforms': [transform.__repr__() for transform in sample_transforms],
        'likelihood_transforms': [transform.__repr__() for transform in likelihood_transforms],
        # Periodic parameter handling
        'periodic_params': list(periodic.keys()) if periodic else [],
        'periodic_periods': {p: upper for p, (_, upper) in periodic.items()} if periodic else {},
        # Sampler configuration
        'n_live': n_live,
        'n_delete': int(n_live * n_delete_frac),
        'n_delete_frac': n_delete_frac,
        'num_inner_steps_per_dim': num_inner_steps_per_dim,
        'num_mcmc_steps': num_mcmc_steps,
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
