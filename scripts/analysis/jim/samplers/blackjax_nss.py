#!/usr/bin/env python3
"""
BlackJAX Nested Slice Sampling(NSS).
"""
import os
import json
import time
import jax
import jax.random
import jax.numpy as jnp
import tqdm
import blackjax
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


def run_blackjax_nss(event_name, config, output_dir, seed=42):
    """Run BlackJAX Nested Slice Sampling (NSS) for a single event.
    
    NSS combines nested sampling with an adaptive slice sampling inner kernel.
    Unlike the acceptance walk kernel, NSS doesn't require unit cube transforms 
    - it works directly in the prior space (or with BoundToUnbound transforms).
    """
    
    # Sampler configuration (edit these values directly to change settings)
    n_live = 1000  # Number of live points
    n_delete_frac = 0.5  # Fraction of live points to delete per iteration
    num_inner_steps = 10  # Number of inner MCMC steps (multiplied by n_dims)
    termination_dlogz = 0.1  # Termination condition (same as NS-AW)
    
    logger.info("=" * 70)
    logger.info(f"RUNNING: BlackJAX Nested Slice Sampling (NSS) - {event_name}")
    logger.info("=" * 70)

    # Extract configuration
    prior = config['prior']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']
    logprior_fn = config['logprior_fn']
    loglikelihood_fn = config['loglikelihood_fn']
    periodic_handler = config['periodic_handler']

    n_delete = int(n_live * n_delete_frac)
    n_dims = len(prior.parameter_names)
    num_mcmc_steps = num_inner_steps * n_dims

    logger.info(f"Configuration: {n_live} live points, batch size {n_delete}")
    logger.info(f"Inner MCMC steps: {num_mcmc_steps} ({num_inner_steps} × {n_dims} dimensions)")
    logger.info(f"Termination condition: dlogZ < {termination_dlogz}")
    
    rng_key = jax.random.PRNGKey(seed)
    rng_key, subkey = jax.random.split(rng_key)
    
    # Sample initial particles from prior and transform to sampling space
    initial_position = prior.sample(subkey, n_live)
    for transform in sample_transforms:
        initial_position = jax.vmap(transform.forward)(initial_position)
    
    # Initialize NSS sampler with stepper from config
    nested_sampler = blackjax.nss(
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        num_delete=n_delete,
        num_inner_steps=num_mcmc_steps,
        stepper_fn=periodic_handler,
    )
    
    state = nested_sampler.init(initial_position)
    
    @jax.jit
    def one_step(carry, xs):
        state, k = carry
        k, subk = jax.random.split(k, 2)
        state, dead_point = nested_sampler.step(subk, state)
        return (state, k), dead_point
    
    # Run nested sampling
    logger.info("Starting nested sampling with slice sampling kernel...")
    sampling_start_time = time.time()
    dead = []
    
    def terminate(state):
        """Termination condition: stop when remaining evidence contribution is small.
        
        Uses the same condition as NS-AW: dlogz = log(1 + exp(logZ_live - logZ))
        This represents the log of (1 + remaining fractional evidence).
        """
        dlogz = jnp.logaddexp(0, state.integrator.logZ_live - state.integrator.logZ)
        return jnp.isfinite(dlogz) and dlogz < termination_dlogz
    
    with tqdm.tqdm(desc="NSS Dead points", unit=" dead points") as pbar:
        while not terminate(state):
            (state, rng_key), dead_info = one_step((state, rng_key), None)
            dead.append(dead_info)
            pbar.update(n_delete)
    
    sampling_end_time = time.time()
    sampling_time = sampling_end_time - sampling_start_time
    logger.info(f"Nested sampling completed! Generated {len(dead) * n_delete} dead points.")
    logger.info(f"Sampling time: {(sampling_time)//60:.1f} minutes {(sampling_time)%60:.1f} seconds")

    # Finalize results - combines dead points with final live points
    logger.info("\nFinalizing nested sampling results...")
    final_info = finalise(state, dead)

    # Compute ESS using BlackJAX (Kish ESS, beta=2)
    rng_key, ess_key = jax.random.split(rng_key)
    kish_ess = float(ns_ess(ess_key, final_info))
    logger.info(f"Kish ESS = {kish_ess:.1f}")

    # Extract slice sampling statistics and compute likelihood evaluations
    # Each slice step calls the constraint function (likelihood) during:
    # - Stepping-out phase: num_steps evaluations to expand the interval
    # - Shrinking phase: num_shrink evaluations to find valid point
    total_num_steps = int(jnp.sum(final_info.update_info.num_steps))  # type: ignore
    total_num_shrink = int(jnp.sum(final_info.update_info.num_shrink))  # type: ignore
    n_likelihood_evaluations = total_num_steps + total_num_shrink
    logger.info(f"Likelihood evaluations: {n_likelihood_evaluations:,} (stepping-out: {total_num_steps:,}, shrinking: {total_num_shrink:,})")

    # Transform all particles back to prior space
    logger.info("\nTransforming samples back to prior space...")
    physical_particles = final_info.particles.position
    for transform in reversed(sample_transforms):
        physical_particles = jax.vmap(transform.backward)(physical_particles)
    
    # Handle logL_birth NaN values
    logL_birth = final_info.particles.loglikelihood_birth.copy()
    logL_birth = jnp.where(jnp.isnan(logL_birth), -jnp.inf, logL_birth)
    
    # Create NestedSamples object for proper nested sampling analysis
    df = NestedSamples(
        physical_particles,
        logL=final_info.particles.loglikelihood,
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
        'sampler': 'blackjax_nss',
        'seed': seed,
        # Jim configuration
        'prior': prior.__repr__(),
        'sample_transforms': [transform.__repr__() for transform in sample_transforms],
        'likelihood_transforms': [transform.__repr__() for transform in likelihood_transforms],
        # Periodic parameter handling
        'periodic_params': config.get('periodic_info', {}).get('periodic_params', []),
        'periodic_periods': config.get('periodic_info', {}).get('periods', {}),
        # Sampler configuration
        'n_live': n_live,
        'n_delete': n_delete,
        'n_delete_frac': n_delete_frac,
        'num_inner_steps': num_inner_steps,
        'num_mcmc_steps': num_mcmc_steps,
        'termination_dlogz': termination_dlogz,
        # Sampling results
        'sampling_time_minutes': sampling_time / 60,
        'n_samples': len(samples),
        'n_dead_points': len(dead) * n_delete,
        'logZ': logZ,
        'logZ_err': logZ_err,
        'kish_ess': kish_ess,  # ESS metrics (Kish ESS from BlackJAX, beta=2 formula)
        'entropy_ess': df.neff(),  # Entropy ESS from anesthetic (beta=1, channel capacity)
        # Likelihood evaluation statistics
        'n_likelihood_evaluations': n_likelihood_evaluations,
        'slice_stepping_out_evals': total_num_steps,
        'slice_shrinking_evals': total_num_shrink,
    }
    
    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)

    logger.info(f"\nSaved results to: {output_file}")
    logger.info(f"Saved metadata to: {metadata_file}")

    return
