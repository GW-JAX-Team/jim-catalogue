#!/usr/bin/env python3
"""
BlackJAX Sequential Monte Carlo (SMC) with adaptive tempering.
"""
import os
import json
import time
import jax
from jax.flatten_util import ravel_pytree
from jax.tree_util import tree_map
import jax.random
import jax.numpy as jnp
from blackjax import inner_kernel_tuning, adaptive_tempered_smc
from blackjax.smc import extend_params
from blackjax.smc.tuning.from_particles import particles_covariance_matrix
from blackjax.smc.resampling import systematic
from blackjax.mcmc.random_walk import build_additive_step
from blackjax import rmh
import pandas as pd

jax.config.update("jax_enable_x64", True)


def run_blackjax_smc(event_name, config, output_dir, seed=42):
    """Run BlackJAX Sequential Monte Carlo with adaptive tempering for a single event."""
    
    # Sampler configuration (edit these values directly to change settings)
    n_particles = 20000
    # n_mcmc_steps_factor = 50  # Factor to multiply by number of dimensions to get n_mcmc_steps
    n_mcmc_steps = 500
    target_ess = 0.9  # Target effective sample size (as fraction)
    
    print("=" * 70)
    print(f"RUNNING: BlackJAX Sequential Monte Carlo (Adaptive Tempering) - {event_name}")
    print("=" * 70)
    
    # Extract configuration
    prior = config['prior']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']
    logprior_fn_dict = config['logprior_fn']
    loglikelihood_fn_dict = config['loglikelihood_fn']

    # Configure SMC sampler
    # n_mcmc_steps = prior.n_dims * n_mcmc_steps_factor
    
    print(f"Configuration: {n_particles} particles, {n_mcmc_steps} MCMC steps per tempering stage")
    print(f"Target ESS: {target_ess}")
    
    rng_key = jax.random.PRNGKey(seed)
    rng_key, subkey = jax.random.split(rng_key)
    
    # Sample initial particles from prior
    initial_position = prior.sample(subkey, n_particles)
    for transform in sample_transforms:
        initial_position = jax.vmap(transform.forward)(initial_position)
    
    # Flatten particles to arrays for BlackJAX SMC
    # NOTE: ravel_pytree uses alphabetical key ordering (deterministic)
    # We create unflatten_fn ONCE here and reuse it throughout to ensure
    # consistent parameter mapping between flat arrays and dict structures
    single_sample_dict = tree_map(lambda x: x[0], initial_position)
    single_sample_flat, unflatten_fn = ravel_pytree(single_sample_dict)
    
    # Flatten all particles
    initial_position_flat = jax.vmap(lambda x: ravel_pytree(x)[0])(initial_position)
    
    # Create logprior and loglikelihood functions that work with flat arrays
    def logprior_fn(x_flat):
        x_dict = unflatten_fn(x_flat)
        return logprior_fn_dict(x_dict)
    
    def loglikelihood_fn(x_flat):
        x_dict = unflatten_fn(x_flat)
        return loglikelihood_fn_dict(x_dict)
    
    # Define MCMC step function (Random Walk with normal proposal)
    def step(key, state, logdensity, cov):
        kernel = build_additive_step()
        
        def proposal_distribution(key, position):
            return jax.random.multivariate_normal(key, jnp.zeros_like(position), cov)
        
        return kernel(
            key,
            state,
            logdensity,
            proposal_distribution
        )
    
    # Compute initial covariance from particles
    init_params = {"cov": particles_covariance_matrix(initial_position_flat)}
    
    # Define parameter update function to adapt covariance during tempering
    def mcmc_parameter_update_fn(key, state, info):
        cov = particles_covariance_matrix(state.particles)
        dimension = cov.shape[0]
        scale = 2.38 / jnp.sqrt(dimension)
        cov *= scale**2
        return extend_params({"cov": cov})
    
    # Initialize SMC algorithm
    smc_alg = inner_kernel_tuning(
        smc_algorithm=adaptive_tempered_smc,
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        mcmc_step_fn=step,
        mcmc_init_fn=rmh.init,
        resampling_fn=systematic,
        mcmc_parameter_update_fn=mcmc_parameter_update_fn,
        initial_parameter_value=extend_params(init_params),
        target_ess=target_ess,
        num_mcmc_steps=n_mcmc_steps,
    )
    
    state = smc_alg.init(initial_position_flat)
    
    def cond_fn(carry):
        state, _, _ = carry
        return state[0].lmbda < 1
    
    def body_fn(carry):
        state, key, step_count = carry
        key, subkey = jax.random.split(key, 2)
        state, info = smc_alg.step(subkey, state)
        return (state, key, step_count + 1)
    
    # Run SMC with JAX while_loop
    print("Starting SMC sampling...")
    sampling_start_time = time.time()
    
    init_carry = (state, rng_key, 0)
    state, rng_key, steps = jax.lax.while_loop(cond_fn, body_fn, init_carry)
    steps = int(steps)
    
    sampling_end_time = time.time()
    sampling_time = sampling_end_time - sampling_start_time
    print(f"SMC sampling completed! Performed {steps} annealing steps.")
    print(f"Sampling time: {(sampling_time)//60:.1f} minutes {(sampling_time)%60:.1f} seconds")
    
    # Extract final particles and weights
    final_particles_flat = state[0].particles
    final_weights = state[0].weights
    
    # Compute and ESS
    ess = jnp.sum(final_weights) ** 2 / jnp.sum(final_weights**2)
    
    print(f"Effective sample size: {ess:.1f} ({ess/n_particles*100:.1f}%)")
    
    # Transform particles back to structured format and prior space
    print("\nTransforming samples back to prior space...")
    final_particles = jax.vmap(unflatten_fn)(final_particles_flat)
    
    physical_particles = final_particles
    for transform in reversed(sample_transforms):
        physical_particles = jax.vmap(transform.backward)(physical_particles)
    
    # Compute log-likelihoods for final particles
    print("Computing log-likelihoods for final particles...")
    
    samples_logL = physical_particles.copy()
    for likelihood_transform in likelihood_transforms:
        samples_logL = jax.vmap(likelihood_transform.forward)(samples_logL)
    
    likelihood = config['likelihood']
    logL = jax.vmap(likelihood.evaluate)(samples_logL, {})
    
    # Create DataFrame with samples and metadata
    samples_dict = physical_particles.copy()
    samples_dict['logL'] = logL
    samples_dict['weight'] = final_weights
    
    df = pd.DataFrame(samples_dict)
    
    # Save samples to CSV file
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "samples.csv")
    
    df.to_csv(output_file, index=False)
    
    # Save metadata to JSON file
    metadata = {
        'event_name': event_name,
        'sampler': 'blackjax_smc',
        'seed': seed,
        # Jim configuration
        'prior': prior.__repr__(),
        'sample_transforms': [transform.__repr__() for transform in sample_transforms],
        'likelihood_transforms': [transform.__repr__() for transform in likelihood_transforms],
        # Sampler configuration
        'n_particles': n_particles,
        'n_mcmc_steps': n_mcmc_steps,
        'target_ess': target_ess,
        # Sampling results
        'sampling_time_minutes': sampling_time / 60,
        'n_samples': len(df),
        'n_annealing_steps': steps,
        'effective_sample_size': float(ess),
        'n_likelihood_evaluations': n_mcmc_steps * steps * n_particles,
    }
    
    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"Saved results to: {output_file}")
    
    return
