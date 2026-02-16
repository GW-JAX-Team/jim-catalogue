#!/usr/bin/env python3
"""
BlackJAX nested sampling with acceptance walk kernel.
"""
import os
import json
import time
import jax
import jax.random
import jax.numpy as jnp
import tqdm
from blackjax.ns.utils import finalise, ess as ns_ess
from anesthetic.samples import NestedSamples
import logging

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

jax.config.update("jax_enable_x64", True)

from samplers.acceptance_walk_kernel import bilby_adaptive_de_sampler_unit_cube as acceptance_walk_sampler


def run_blackjax_ns_aw(event_name, config, output_dir, seed=42):
    """Run BlackJAX nested sampling with acceptance walk for a single event."""
    
    # Sampler configuration (edit these values directly to change settings)
    n_live = 1000
    n_delete_frac = 0.5
    n_target = 60  # Target accepted steps per chain
    max_mcmc = 5000  # Maximum MCMC steps per chain
    max_proposals = 1000  # Max attempts to generate valid unit cube sample
    termination_dlogz = 0.1  # Termination condition
    
    logger.info("=" * 70)
    logger.info(f"RUNNING: BlackJAX Nested Sampling (Acceptance Walk) - {event_name}")
    logger.info("=" * 70)

    # Extract configuration
    prior = config['prior']
    sample_transforms = config['sample_transforms']
    logprior_fn = config['logprior_fn']
    loglikelihood_fn = config['loglikelihood_fn']
    periodic_handler = config['periodic_handler']

    # Configure nested sampler
    n_delete = int(n_live * n_delete_frac)

    logger.info(f"Configuration: {n_live} live points, batch size {n_delete}")
    logger.info(f"Termination condition: dlogZ < {termination_dlogz}")
    
    rng_key = jax.random.PRNGKey(seed)
    rng_key, subkey = jax.random.split(rng_key)
    
    initial_position = prior.sample(subkey, n_live)
    for transform in sample_transforms:
        initial_position = jax.vmap(transform.forward)(initial_position)
    
    # Initialize nested sampler
    nested_sampler = acceptance_walk_sampler(
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        nlive=n_live,
        n_target=n_target,
        max_mcmc=max_mcmc,
        num_delete=n_delete,
        stepper_fn=periodic_handler,
        max_proposals=max_proposals
    )
    
    state = nested_sampler.init(initial_position)
    
    def terminate(state):
        """Termination condition: stop when remaining evidence is small."""
        dlogz = jnp.logaddexp(0, state.logZ_live - state.logZ)
        return jnp.isfinite(dlogz) and dlogz < termination_dlogz
    
    step_fn = jax.jit(nested_sampler.step)

    # Run nested sampling
    logger.info("Starting nested sampling...")
    sampling_start_time = time.time()
    dead = []
    with tqdm.tqdm(desc="Dead points", unit=" dead points") as pbar:
        while not terminate(state):
            rng_key, subkey = jax.random.split(rng_key, 2)
            state, dead_info = step_fn(subkey, state)
            dead.append(dead_info)
            pbar.update(n_delete)
    
    sampling_end_time = time.time()
    sampling_time = sampling_end_time - sampling_start_time
    logger.info(f"Nested sampling completed! Generated {len(dead) * n_delete} dead points.")
    logger.info(f"Sampling time: {(sampling_time)//60:.1f} minutes {(sampling_time)%60:.1f} seconds")

    # Finalize results
    logger.info("\nFinalizing nested sampling results...")
    final_state = finalise(state, dead)

    # Compute ESS using BlackJAX (Kish ESS, beta=2)
    rng_key, ess_key = jax.random.split(rng_key)
    kish_ess = float(ns_ess(ess_key, final_state))
    logger.info(f"Kish ESS = {kish_ess:.1f}")

    # Transform all particles back to prior space
    logger.info("\nTransforming samples back to prior space...")
    physical_particles = final_state.particles
    for transform in reversed(sample_transforms):
        physical_particles = jax.vmap(transform.backward)(physical_particles)

    logL_birth = final_state.loglikelihood_birth.copy()
    logL_birth = jnp.where(jnp.isnan(logL_birth), -jnp.inf, logL_birth)

    df = NestedSamples(
        physical_particles,
        logL=final_state.loglikelihood,
        logL_birth=logL_birth,
        logzero=jnp.nan,
        dtype=jnp.float64,
    )
    
    # Compute log evidence from anesthetic with bootstrap error
    logZ_samples = df.logZ(nsamples=1000)
    logZ = float(logZ_samples.mean())
    logZ_err = float(logZ_samples.std())
    logger.info(f"\nEvidence: log(Z) = {logZ:.2f} ± {logZ_err:.2f}")
    
    # Save samples to CSV file
    samples = df.posterior_points()
    
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "samples.csv")
    
    samples.to_csv(output_file, index=False)

    # Save metadata to JSON file
    metadata = {
        'event_name': event_name,
        'sampler': 'blackjax_ns_aw',
        'seed': seed,
        # Jim configuration
        'prior': prior.__repr__(),
        'sample_transforms': [transform.__repr__() for transform in sample_transforms],
        'likelihood_transforms': [transform.__repr__() for transform in config['likelihood_transforms']],
        # Periodic parameter handling
        'periodic_params': config.get('periodic_info', {}).get('periodic_params', []),
        'periodic_periods': config.get('periodic_info', {}).get('periods', {}),
        # Sampler configuration
        'n_live': n_live,
        'n_delete': n_delete,
        'n_delete_frac': n_delete_frac,
        'n_target': n_target,
        'max_mcmc': max_mcmc,
        'max_proposals': max_proposals,
        'termination_dlogz': termination_dlogz,
        # Sampling results
        'sampling_time_minutes': sampling_time / 60,
        'n_samples': len(samples),
        'logZ': logZ,
        'logZ_err': logZ_err,
        'kish_ess': kish_ess,  # ESS metrics (Kish ESS from BlackJAX, beta=2 formula)
        'entropy_ess': df.neff(),  # Entropy ESS from anesthetic (beta=1, channel capacity)
        'n_likelihood_evaluations': int(sum(final_state.inner_kernel_info.n_likelihood_evals))
    }
    
    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)

    logger.info(f"Saved results to: {output_file}")

    return
