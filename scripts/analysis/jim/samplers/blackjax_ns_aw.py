#!/usr/bin/env python3
"""
BlackJAX nested sampling with acceptance walk kernel.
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
from jimgw.samplers.config import BlackJAXNSAWConfig

from common_config import WAVEFORMS_NEEDING_BATCHING


def run_blackjax_ns_aw(event_name, config, output_dir, seed=42):
    """Run BlackJAX nested sampling with acceptance walk for a single event."""

    # Sampler configuration (edit these values directly to change settings)
    n_live = 1000
    n_target = 60  # Target accepted steps per chain
    max_mcmc = 5000  # Maximum MCMC steps per chain
    max_proposals = 1000  # Max attempts to generate valid unit cube sample
    termination_dlogz = 0.1  # Termination condition
    checkpoint_interval = 3600.0  # Seconds between checkpoint writes (1 hour)

    print("=" * 70)
    print(f"RUNNING: BlackJAX Nested Sampling (Acceptance Walk) - {event_name}")
    print("=" * 70)

    # Extract configuration
    prior = config['prior']
    likelihood = config['likelihood']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']
    periodic = config['periodic']

    # Set n_delete_frac to keep num_delete = n_live * n_delete_frac within BFC memory limit.
    # Only the memory-heavy XPHM forward pass needs this reduction; lighter waveforms
    # (XHM, XAS, XP, Pv2) use the full n_delete_frac=0.5.
    # Calibrated from: n_delete=350 at n_freq=56705 uses ~2.07 GiB (borderline OOM).
    # N_EFF=6.5 matches flowMC NF-step empirical calibration for XPHM forward pass.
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
    print(f"n_freq={n_freq}, needs_batching={needs_batching}")
    print(f"Termination condition: dlogZ < {termination_dlogz}")

    jim = Jim(
        likelihood,
        prior,
        sample_transforms=sample_transforms,
        likelihood_transforms=likelihood_transforms,
        sampler_config=BlackJAXNSAWConfig(
            n_live=n_live,
            n_delete_frac=n_delete_frac,
            n_target=n_target,
            max_mcmc=max_mcmc,
            max_proposals=max_proposals,
            termination_dlogz=termination_dlogz,
            checkpoint_dir=output_dir,
            checkpoint_interval=checkpoint_interval,
        ),
        periodic=periodic,
        seed=seed,
    )

    print("Starting nested sampling...")
    jim.sample()

    diagnostics = jim.get_diagnostics()
    sampling_time = diagnostics['sampling_time']
    logZ = diagnostics['log_Z']
    logZ_err = diagnostics['log_Z_error']
    n_likelihood_evaluations = diagnostics['n_likelihood_evaluations']
    n_iterations = diagnostics['n_iterations']

    # ESS: Kish ESS from BlackJAX (beta=2) and entropy ESS from anesthetic (beta=1)
    final_state_for_ess = NSInfo(particles=jim.sampler._final_state.particles, update_info=None)
    kish_ess = float(ns_ess(jax.random.key(seed+1), final_state_for_ess))
    entropy_ess = float(jim.sampler._nested_samples.neff())

    print(f"Nested sampling completed! {n_iterations} iterations.")
    print(f"Sampling time: {sampling_time // 60:.1f} minutes {sampling_time % 60:.1f} seconds")
    print(f"\nEvidence: log(Z) = {logZ:.2f} ± {logZ_err:.2f}")
    print(f"Kish ESS = {kish_ess:.1f}, Entropy ESS = {entropy_ess:.1f}")
    print(f"Likelihood evaluations: {n_likelihood_evaluations:,}")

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
        'sampler': 'blackjax_ns_aw',
        'seed': seed,
        # Jim configuration
        'prior': prior.__repr__(),
        'sample_transforms': [transform.__repr__() for transform in sample_transforms],
        'likelihood_transforms': [transform.__repr__() for transform in likelihood_transforms],
        # Periodic parameter handling (unit cube: all periods = 1.0)
        'periodic_params': periodic or [],
        'periodic_periods': {p: 1.0 for p in periodic} if periodic else {},
        # Sampler configuration
        'n_live': n_live,
        'n_delete': int(n_live * n_delete_frac),
        'n_delete_frac': n_delete_frac,
        'n_target': n_target,
        'max_mcmc': max_mcmc,
        'max_proposals': max_proposals,
        'termination_dlogz': termination_dlogz,
        # Sampling results
        'sampling_time_minutes': sampling_time / 60,
        'n_samples': len(df),
        'logZ': logZ,
        'logZ_err': logZ_err,
        'kish_ess': kish_ess,
        'entropy_ess': entropy_ess,
        'n_likelihood_evaluations': n_likelihood_evaluations,
    }

    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)

    print(f"Saved results to: {output_file}")

    shutil.rmtree(os.path.join(output_dir, "jax_cache"), ignore_errors=True)

    return
