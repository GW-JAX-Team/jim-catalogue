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
from blackjax.smc.inner_kernel_tuning import StateWithParameterOverride
from blackjax.smc.tuning.from_particles import particles_covariance_matrix
from blackjax.mcmc import random_walk
import pandas as pd

jax.config.update("jax_enable_x64", True)


def run_blackjax_smc(event_name, config, output_dir, seed=42):
    """Run BlackJAX Adaptive Persistent Sampling SMC with adaptive temperature ladder for a single event."""

    # Sampler configuration (edit these values directly to change settings)
    n_particles = 2_000
    n_mcmc_steps_per_dim = 100
    absolute_target_ess = 10_000  # Absolute ESS target for convergence
    target_ess = absolute_target_ess / n_particles  # Convert to fraction for the SMC algorithm
    # final_target_ess = 1.0 * absolute_target_ess  # Target ESS to reach at final temperature
    initial_cov_scale = 0.5  # Initial covariance scaling for RW proposals
    target_acceptance_rate = 0.234  # Optimal acceptance rate
    scale_adaptation_gain = 3.0  # Gain for covariance scale adaptation (>1 for more aggressive)
    # max_delta_per_step = 1.0  # Max temperature increment per step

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
    print(f"MCMC Kernel: Gaussian Random Walk with adaptive covariance (target acceptance: {target_acceptance_rate})")
    print(f"Initial covariance scale: {initial_cov_scale}, adaptation gain: {scale_adaptation_gain}")
    # print(f"Max temperature increment per step: {max_delta_per_step}")
    
    rng_key = jax.random.key(seed)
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
    init_params = {"cov": cov * initial_cov_scale}
    
    # Define function to update MCMC parameters (covariance) based on current particles.
    # Note: the covariance scale will be adaptively overridden in the while_loop body,
    # so this uses the initial scale as a baseline. The body_fn applies the adapted scale.
    def mcmc_parameter_update_fn(key, state, info):
        """Update covariance matrix based on current particles (unscaled)."""
        cov = particles_covariance_matrix(state.particles)
        return extend_params({"cov": cov})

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
        # max_delta_per_step=max_delta_per_step,
    )
    
    state = smc_alg.init(initial_position)  # type: ignore

    # Run SMC with adaptive temperature schedule
    print("Starting SMC sampling with adaptive temperature ladder...")
    sampling_start_time = time.time()

    # Run until convergence (tempering_param = 1.0)
    def cond_fn(carry):
        state, _, _, _, _, _, _, _ = carry
        persistent_state = state.sampler_state
        # Continue while tempering parameter < 1.0
        return persistent_state.tempering_param < 1.0

    # Run until convergence (tempering_param = 1.0 AND target ESS reached)
    # def cond_fn(carry):
    #     state, _, step_count, _, _, ess_history, _, _ = carry
    #     persistent_state = state.sampler_state
    #     # Get ESS from previous iteration (0 if first iteration)
    #     prev_ess = jnp.where(step_count > 0, ess_history[step_count - 1], 0.0)
    #     # Continue while tempering parameter < 1.0 OR ESS below target
    #     return jnp.logical_or(persistent_state.tempering_param < 1.0, prev_ess < final_target_ess)

    def body_fn(carry):
        state, key, step_count, cov_scale, lmbda_history, ess_history, acceptance_history, scale_history = carry
        key, subkey = jax.random.split(key)

        # Step the SMC algorithm
        state, info = smc_alg.step(subkey, state)  # type: ignore

        # Get persistent state
        persistent_state = state.sampler_state

        # Compute ESS for full persistent ensemble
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

        # --- Adaptive covariance scaling ---
        # If acceptance rate > target: increase scale (proposals too small)
        # If acceptance rate < target: decrease scale (proposals too large)
        # Uses log-space update with gain: log(s_new) = log(s_old) + gain * (acceptance_rate - target)
        # Higher gain values make the adaptation more aggressive/responsive
        new_cov_scale = jnp.exp(
            jnp.log(cov_scale) + scale_adaptation_gain * (acceptance_rate - target_acceptance_rate)
        )

        # Override the parameter_override with the adaptively scaled covariance.
        # mcmc_parameter_update_fn already computed the unscaled particle covariance;
        # we apply the adapted scale on top.
        current_unscaled_cov = state.parameter_override["cov"]
        new_params = extend_params({"cov": current_unscaled_cov[0] * new_cov_scale})
        state = StateWithParameterOverride(state.sampler_state, new_params)

        # Update histories using JAX functional updates
        lmbda_history = lmbda_history.at[step_count].set(persistent_state.tempering_param)
        ess_history = ess_history.at[step_count].set(ess_value)
        acceptance_history = acceptance_history.at[step_count].set(acceptance_rate)
        scale_history = scale_history.at[step_count].set(new_cov_scale)

        return (state, key, step_count + 1, new_cov_scale, lmbda_history, ess_history, acceptance_history, scale_history)

    # Pre-allocate arrays for tracking (must match max_iterations)
    lmbda_history = jnp.zeros(max_iterations)
    ess_history = jnp.zeros(max_iterations)
    acceptance_history = jnp.zeros(max_iterations)
    scale_history = jnp.zeros(max_iterations)
    
    init_carry = (state, rng_key, 0, jnp.float64(initial_cov_scale), lmbda_history, ess_history, acceptance_history, scale_history)
    state, rng_key, steps, final_cov_scale, lmbda_history, ess_history, acceptance_history, scale_history = jax.lax.while_loop(cond_fn, body_fn, init_carry)
    steps = int(steps)
    final_cov_scale = float(final_cov_scale)

    sampling_end_time = time.time()
    sampling_time = sampling_end_time - sampling_start_time
    print(f"SMC sampling completed! Performed {steps} annealing steps.")
    print(f"Sampling time: {(sampling_time)//60:.1f} minutes {(sampling_time)%60:.1f} seconds")
    print(f"Final adaptive covariance scale: {final_cov_scale:.6f} (initial: {initial_cov_scale})")

    # Trim histories to actual number of steps
    tempering_param_history = lmbda_history[:steps]
    ess_history = ess_history[:steps]
    acceptance_history = acceptance_history[:steps]
    scale_history = scale_history[:steps]

    # Extract persistent state from wrapper
    persistent_state = state.sampler_state

    # Log evidence from persistent state (Eq. 16 in Karamanis et al. 2025)
    logZ = float(persistent_state.log_Z)
    
    # Extract final particles and weights from persistent ensemble
    final_particles = persistent_state.particles

    # Use final ESS and log weights from history (already computed in final iteration)
    ess = float(ess_history[-1])
    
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
        'initial_cov_scale': initial_cov_scale,
        'final_cov_scale': final_cov_scale,
        'target_acceptance_rate': target_acceptance_rate,
        'scale_adaptation_gain': scale_adaptation_gain,
        # 'max_delta_per_step': max_delta_per_step,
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
        scale_np = np.array(scale_history)
        steps_arr = np.arange(steps)
        
        # Create a 4-panel figure
        fig, axes = plt.subplots(4, 1, figsize=(10, 16))
        
        # Panel 1: Tempering parameter vs step
        axes[0].plot(steps_arr, tempering_param_np, color=palette[1], linewidth=2, marker='o', markersize=4)
        axes[0].set_xlabel('Annealing Step', fontsize=11)
        axes[0].set_ylabel('Inverse Temperature', fontsize=11)
        axes[0].set_title('SMC Tempering Schedule', fontsize=12)
        axes[0].grid(alpha=0.3)
        axes[0].set_ylim([0, 1])
        
        # Panel 2: ESS (as fraction) vs step
        axes[1].plot(steps_arr, ess_np, color=palette[2], linewidth=2, marker='s', markersize=4)
        axes[1].set_xlabel('Annealing Step', fontsize=11)
        axes[1].set_ylabel('ESS', fontsize=11)
        axes[1].set_title('Effective Sample Size Evolution', fontsize=12)
        axes[1].grid(alpha=0.3)
        
        # Panel 3: Acceptance rate vs step
        axes[2].plot(steps_arr, acceptance_np, color=palette[0], linewidth=2, marker='^', markersize=4)
        axes[2].axhline(y=target_acceptance_rate, color='gray', linestyle='--', linewidth=1.5, label=f'Target ({target_acceptance_rate})')
        axes[2].set_xlabel('Annealing Step', fontsize=11)
        axes[2].set_ylabel('Mean Acceptance Rate', fontsize=11)
        axes[2].set_title('RW Acceptance Rate per Annealing Step', fontsize=12)
        axes[2].legend(fontsize=10)
        axes[2].grid(alpha=0.3)
        axes[2].set_ylim([0, 1])
        
        # Panel 4: Covariance scale factor vs step
        axes[3].plot(steps_arr, scale_np, color=palette[3], linewidth=2, marker='D', markersize=4)
        axes[3].axhline(y=initial_cov_scale, color='gray', linestyle='--', linewidth=1.5, label=f'Initial ({initial_cov_scale})')
        axes[3].set_xlabel('Annealing Step', fontsize=11)
        axes[3].set_ylabel('Covariance Scale', fontsize=11)
        axes[3].set_title('Adaptive Covariance Scale Factor', fontsize=12)
        axes[3].set_yscale('log')
        axes[3].legend(fontsize=10)
        axes[3].grid(alpha=0.3)
        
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
            'cov_scale': scale_np.flatten(),
        })
        diagnostics_file = os.path.join(output_dir, "smc_diagnostics.csv")
        diagnostics_df.to_csv(diagnostics_file, index=False)
        print(f"Saved diagnostic data to: {diagnostics_file}")
        
    except Exception as e:
        print(f"Warning: Could not generate diagnostic plots: {e}")
    
    return
