#!/usr/bin/env python3
"""
BlackJAX nested sampling with acceptance walk kernel.
"""
import os
import json
import jax
import pandas as pd

jax.config.update("jax_enable_x64", True)

from blackjax.ns.utils import ess as ns_ess

from jimgw.core.jim import Jim
from jimgw.samplers.config import BlackJAXNSAWConfig


def run_blackjax_ns_aw(event_name, config, output_dir, seed=42):
    """Run BlackJAX nested sampling with acceptance walk for a single event."""

    # Sampler configuration (edit these values directly to change settings)
    n_live = 700
    n_delete_frac = 0.5
    n_target = 60  # Target accepted steps per chain
    max_mcmc = 5000  # Maximum MCMC steps per chain
    max_proposals = 1000  # Max attempts to generate valid unit cube sample
    termination_dlogz = 0.1  # Termination condition
    checkpoint_interval = 600.0  # Seconds between checkpoint writes (10 min)

    print("=" * 70)
    print(f"RUNNING: BlackJAX Nested Sampling (Acceptance Walk) - {event_name}")
    print("=" * 70)

    # Extract configuration
    prior = config['prior']
    likelihood = config['likelihood']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']
    periodic = config['periodic']

    print(f"Configuration: {n_live} live points, batch size {int(n_live * n_delete_frac)}")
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
    kish_ess = float(ns_ess(jax.random.key(seed+1), jim.sampler._final_state))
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

    return
