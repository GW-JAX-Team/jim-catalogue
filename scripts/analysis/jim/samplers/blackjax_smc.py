#!/usr/bin/env python3
"""
BlackJAX Adaptive Persistent Sampling SMC with adaptive temperature ladder.
"""
import os
import json
import time
import jax
from jax.flatten_util import ravel_pytree
import jax.random
import jax.numpy as jnp
from blackjax import inner_kernel_tuning, rmh, adaptive_persistent_sampling_smc
from blackjax.smc import extend_params
from blackjax.smc.persistent_sampling import compute_persistent_ess, compute_log_persistent_weights
from blackjax.smc.resampling import systematic
from blackjax.smc.tuning.from_particles import particles_covariance_matrix
from blackjax.mcmc import random_walk
import pandas as pd

jax.config.update("jax_enable_x64", True)


def run_blackjax_smc(event_name, config, output_dir, seed=42):
    """Run BlackJAX Adaptive Persistent Sampling SMC with adaptive temperature ladder for a single event."""

    # Sampler configuration (edit these values directly to change settings)
    n_particles = 2_000
    n_mcmc_steps_per_dim = 100
    target_ess = 3.0  # Target ESS for adaptive tempering
    cov_scale = 0.01  # Covariance scaling for RW proposals

    print("=" * 70)
    print(f"RUNNING: BlackJAX Adaptive Persistent Sampling SMC - {event_name}")
    print("=" * 70)
    
    # Extract configuration
    prior = config['prior']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']
    logprior_fn = config['logprior_fn']
    loglikelihood_fn = config['loglikelihood_fn']
    periodic_handler = config['periodic_handler']

    n_dims = len(prior.parameter_names)
    n_mcmc_steps = n_mcmc_steps_per_dim * n_dims

    print(f"Configuration: {n_particles} particles, {n_mcmc_steps} MCMC steps per tempering stage")
    print(f"Adaptive temperature ladder with target ESS: {target_ess}")
    print("MCMC Kernel: Gaussian Random Walk with adaptive covariance")
    
    rng_key = jax.random.PRNGKey(seed)
    rng_key, subkey = jax.random.split(rng_key)
    
    # Sample initial particles from prior
    initial_position = prior.sample(subkey, n_particles)
    for transform in sample_transforms:
        initial_position = jax.vmap(transform.forward)(initial_position)
    
    # Build random walk kernel
    kernel = random_walk.build_additive_step()

    # Define MCMC step function with periodic wrapping
    def step(key, state, logdensity, cov):
        """Random walk Metropolis-Hastings step with Gaussian proposal and periodic wrapping."""
        def proposal_distribution(key, position):
            x, ravel_fn = ravel_pytree(position)
            raw_proposal = ravel_fn(jax.random.multivariate_normal(key, jnp.zeros_like(x), cov))
            # Apply periodic wrapping using the wrapper from config
            proposal = periodic_handler(raw_proposal, position)
            return proposal
        
        return kernel(
            key,
            state,
            logdensity,
            proposal_distribution,
        )
    
    # Compute initial covariance matrix from particles
    cov = particles_covariance_matrix(initial_position)
    init_params = {"cov": cov * cov_scale}
    
    # Define function to update MCMC parameters (covariance) based on current particles
    def mcmc_parameter_update_fn(key, state, info):
        """Update covariance matrix based on current particles."""
        cov = particles_covariance_matrix(state.particles)
        return extend_params({"cov": cov * cov_scale})

    # Maximum number of iterations for adaptive persistent sampling
    # (arrays are pre-allocated to this size)
    max_iterations = 1000

    # Initialize adaptive persistent sampling SMC with inner kernel tuning
    smc_alg = inner_kernel_tuning(
        smc_algorithm=adaptive_persistent_sampling_smc,
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        max_iterations=max_iterations,
        mcmc_step_fn=step,
        mcmc_init_fn=rmh.init,
        resampling_fn=systematic,
        mcmc_parameter_update_fn=mcmc_parameter_update_fn,
        initial_parameter_value=extend_params(init_params),
        num_mcmc_steps=n_mcmc_steps,
        target_ess=target_ess,
    )
    
    state = smc_alg.init(initial_position)  # type: ignore

    # Run SMC with adaptive temperature schedule
    print("Starting SMC sampling with adaptive temperature ladder...")
    sampling_start_time = time.time()

    # Run until convergence (tempering_param = 1.0)
    def cond_fn(carry):
        state, _, _, _, _, _ = carry
        persistent_state = state.sampler_state
        # Continue while tempering parameter < 1.0
        return persistent_state.tempering_param < 1.0

    def body_fn(carry):
        state, key, step_count, lmbda_history, ess_history, acceptance_history = carry
        key, subkey = jax.random.split(key)

        # Step the SMC algorithm
        state, info = smc_alg.step(subkey, state)  # type: ignore

        # Get persistent state
        persistent_state = state.sampler_state

        # Compute ESS for full persistent ensemble (Eq. 17 in Karamanis et al. 2025)
        log_weights, _ = compute_log_persistent_weights(
            persistent_state.persistent_log_likelihoods,
            persistent_state.persistent_log_Z,
            persistent_state.tempering_schedule,
            persistent_state.iteration,
            include_current=True,
        )
        ess_value = compute_persistent_ess(log_weights, normalize_weights=True)

        # Extract acceptance rate from info
        acceptance_rate = info.update_info.acceptance_rate.mean()  # type: ignore

        # Update histories using JAX functional updates
        lmbda_history = lmbda_history.at[step_count].set(persistent_state.tempering_param)
        ess_history = ess_history.at[step_count].set(ess_value)
        acceptance_history = acceptance_history.at[step_count].set(acceptance_rate)

        return (state, key, step_count + 1, lmbda_history, ess_history, acceptance_history)

    # Pre-allocate arrays for tracking (must match max_iterations)
    lmbda_history = jnp.zeros(max_iterations)
    ess_history = jnp.zeros(max_iterations)
    acceptance_history = jnp.zeros(max_iterations)
    
    init_carry = (state, rng_key, 0, lmbda_history, ess_history, acceptance_history)
    state, rng_key, steps, lmbda_history, ess_history, acceptance_history = jax.lax.while_loop(cond_fn, body_fn, init_carry)
    steps = int(steps)

    # Trim histories to actual number of steps
    tempering_param_history = lmbda_history[:steps]
    ess_history = ess_history[:steps]
    acceptance_history = acceptance_history[:steps]

    # Extract persistent state from wrapper
    persistent_state = state.sampler_state

    # Log evidence from persistent state (Eq. 16 in Karamanis et al. 2025)
    logZ = float(persistent_state.log_Z)
    
    sampling_end_time = time.time()
    sampling_time = sampling_end_time - sampling_start_time
    print(f"SMC sampling completed! Performed {steps} annealing steps.")
    print(f"Sampling time: {(sampling_time)//60:.1f} minutes {(sampling_time)%60:.1f} seconds")
    
    # Extract final particles and weights from persistent ensemble
    final_particles = persistent_state.particles

    # Compute weights and ESS for the full persistent ensemble
    log_weights, _ = compute_log_persistent_weights(
        persistent_state.persistent_log_likelihoods,
        persistent_state.persistent_log_Z,
        persistent_state.tempering_schedule,
        persistent_state.iteration,
        include_current=True,
    )
    ess = compute_persistent_ess(log_weights, normalize_weights=True)

    # For output: use the final iteration's particle weights, normalized to sum to 1
    final_log_w = log_weights[persistent_state.iteration]
    final_weights = jnp.exp(final_log_w - jax.scipy.special.logsumexp(final_log_w))
    
    print(f"\nEvidence: log(Z) = {logZ:.2f}")
    print(f"Effective sample size: {ess:.1f} ({ess/n_particles*100:.1f}%)")
    
    # Transform particles back to prior space
    print("\nTransforming samples back to prior space...")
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
        # Periodic parameter handling
        'periodic_params': config.get('periodic_info', {}).get('periodic_params', []),
        'periodic_periods': config.get('periodic_info', {}).get('periods', {}),
        # Sampler configuration
        'n_particles': n_particles,
        'n_mcmc_steps': n_mcmc_steps,
        'target_ess': target_ess,
        'cov_scale': cov_scale,
        # Sampling results
        'sampling_time_minutes': sampling_time / 60,
        'n_samples': len(df),
        'n_annealing_steps': steps,
        'logZ': logZ,
        'effective_sample_size': float(ess),
        'n_likelihood_evaluations': n_mcmc_steps * steps * n_particles,
    }
    
    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"Saved results to: {output_file}")
    
    # Generate diagnostic plots
    print("\nGenerating diagnostic plots...")
    try:
        import matplotlib.pyplot as plt
        from seaborn import color_palette
        import numpy as np
        
        # Setup colorblind-friendly colors
        palette = color_palette("colorblind", n_colors=7)
        
        # Convert JAX arrays to numpy for plotting
        tempering_param_np = np.array(tempering_param_history)
        ess_np = np.array(ess_history)
        acceptance_np = np.array(acceptance_history)
        steps_arr = np.arange(steps)
        
        # Create a 3-panel figure
        fig, axes = plt.subplots(3, 1, figsize=(10, 12))
        
        # Panel 1: Tempering parameter vs step
        axes[0].plot(steps_arr, tempering_param_np, color=palette[1], linewidth=2, marker='o', markersize=4)
        axes[0].set_xlabel('Annealing Step', fontsize=11)
        axes[0].set_ylabel('Inverse Temperature', fontsize=11)
        axes[0].set_title('SMC Tempering Schedule', fontsize=12)
        axes[0].grid(alpha=0.3)
        axes[0].set_ylim([0, 1.05])
        
        # Panel 2: ESS (as fraction) vs step
        axes[1].plot(steps_arr, ess_np, color=palette[2], linewidth=2, marker='s', markersize=4)
        axes[1].set_xlabel('Annealing Step', fontsize=11)
        axes[1].set_ylabel('ESS', fontsize=11)
        axes[1].set_title('Effective Sample Size Evolution', fontsize=12)
        axes[1].grid(alpha=0.3)
        
        # Panel 3: Acceptance rate vs step
        axes[2].plot(steps_arr, acceptance_np, color=palette[0], linewidth=2, marker='^', markersize=4)
        axes[2].set_xlabel('Annealing Step', fontsize=11)
        axes[2].set_ylabel('Mean Acceptance Rate', fontsize=11)
        axes[2].set_title('RW Acceptance Rate per Annealing Step', fontsize=12)
        axes[2].grid(alpha=0.3)
        axes[2].set_ylim([0, 1.05])
        
        plt.tight_layout()
        plot_file = os.path.join(output_dir, "smc_diagnostics.jpg")
        plt.savefig(plot_file, dpi=150)
        plt.close()
        print(f"Saved diagnostic plot to: {plot_file}")
        
        # Save diagnostic data to CSV for later analysis
        diagnostics_df = pd.DataFrame({
            'step': steps_arr.flatten(),
            'temperature': tempering_param_np.flatten(),
            'ess': ess_np.flatten(),
            'acceptance_rate': acceptance_np.flatten(),
        })
        diagnostics_file = os.path.join(output_dir, "smc_diagnostics.csv")
        diagnostics_df.to_csv(diagnostics_file, index=False)
        print(f"Saved diagnostic data to: {diagnostics_file}")
        
    except Exception as e:
        print(f"Warning: Could not generate diagnostic plots: {e}")
    
    return
