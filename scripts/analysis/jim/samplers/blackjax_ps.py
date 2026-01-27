#!/usr/bin/env python3
"""
BlackJAX Persistent Sampling with fixed temperature ladder.

Persistent Sampling extends SMC by retaining and reusing particles from all prior
iterations, constructing a growing weighted ensemble. This can lead to reduced
particle correlation and lower variance estimates at the cost of higher memory usage.

Reference: Karamanis et al. (2025) - Persistent Sampling
"""
import os
import json
import time
import jax
from jax.flatten_util import ravel_pytree
import jax.random
import jax.numpy as jnp
from blackjax import persistent_sampling_smc
from blackjax.smc import extend_params, persistent_sampling
from blackjax.smc.resampling import systematic
from blackjax.smc.tuning.from_particles import particles_covariance_matrix
from blackjax import rmh
from blackjax.mcmc import random_walk
import pandas as pd

jax.config.update("jax_enable_x64", True)


def run_blackjax_ps(event_name, config, output_dir, seed=42):
    """Run BlackJAX Persistent Sampling with fixed temperature ladder for a single event."""

    # Sampler configuration (edit these values directly to change settings)
    n_particles = 2_000
    n_mcmc_steps_per_dim = 100
    n_temps = 30  # Number of temperature steps (fixed ladder)
    cov_scale = 0.01  # Covariance scaling for RW proposals

    print("=" * 70)
    print(f"RUNNING: BlackJAX Persistent Sampling (Fixed Temperature Ladder) - {event_name}")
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
    print(f"Fixed temperature ladder with {n_temps} steps")
    print(f"MCMC Kernel: Gaussian Random Walk with adaptive covariance")
    print("Note: Persistent Sampling retains all particles from all iterations")

    rng_key = jax.random.PRNGKey(seed)
    rng_key, subkey = jax.random.split(rng_key)

    # Sample initial particles from prior
    initial_position = prior.sample(subkey, n_particles)
    for transform in sample_transforms:
        initial_position = jax.vmap(transform.forward)(initial_position)

    # Build random walk kernel
    kernel = random_walk.build_additive_step()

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

    def mcmc_parameter_update_fn(key, state, info):
        """Update covariance matrix based on current iteration's particles."""
        # For persistent sampling, state.particles returns current iteration's particles
        cov = particles_covariance_matrix(state.particles)
        return extend_params({"cov": cov * cov_scale})

    # Initialize Persistent Sampling algorithm
    ps_alg = persistent_sampling_smc(
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        n_schedule=n_temps,  # Must match length of temperature ladder
        mcmc_step_fn=step,
        mcmc_init_fn=rmh.init,
        mcmc_parameters=extend_params(init_params),
        resampling_fn=systematic,
        num_mcmc_steps=n_mcmc_steps,
    )

    state = ps_alg.init(initial_position)

    # Create temperature ladder using logarithmic schedule
    # Slower increase in early stages, faster later on
    temperature_ladder = (jnp.exp(jnp.linspace(0, jnp.log(n_temps+1), n_temps)) - 1) / n_temps

    # Run Persistent Sampling with JAX scan
    print("Starting Persistent Sampling with fixed temperature ladder...")
    sampling_start_time = time.time()

    def scan_body(carry, lmbda):
        state, key, params = carry
        key, subkey = jax.random.split(key)

        # Update MCMC parameters
        params = mcmc_parameter_update_fn(key, state, None)

        # Step the Persistent Sampling algorithm
        state, info = ps_alg.step(subkey, state, lmbda)

        # Compute ESS for persistent ensemble
        log_weights = jnp.log(state.persistent_weights)
        ess_value = persistent_sampling.compute_persistent_ess(
            log_weights,
            normalize_weights=True
        ) / n_particles

        # Extract acceptance rate from info
        acceptance_rate = info.update_info.acceptance_rate.mean()

        # Store outputs
        outputs = {
            'lmbda': lmbda,
            'ess': ess_value,
            'acceptance_rate': acceptance_rate,
            'log_Z': state.log_Z,
        }

        return (state, key, params), outputs

    init_carry = (state, rng_key, extend_params(init_params))
    (state, rng_key, _), outputs = jax.lax.scan(scan_body, init_carry, temperature_ladder)

    # Remove padding from persistent arrays
    state = persistent_sampling.remove_padding(state)

    # Extract histories from outputs
    lmbda_history = outputs['lmbda']
    ess_history = outputs['ess']
    acceptance_history = outputs['acceptance_rate']
    logz_history = outputs['log_Z']
    steps = n_temps

    # Final log evidence
    logZ = float(state.log_Z)

    sampling_end_time = time.time()
    sampling_time = sampling_end_time - sampling_start_time
    print(f"Persistent Sampling completed! Performed {steps} annealing steps.")
    print(f"Sampling time: {(sampling_time)//60:.1f} minutes {(sampling_time)%60:.1f} seconds")

    # Extract final particles and weights from persistent ensemble
    # Note: persistent_particles has shape (n_iterations, n_particles, ...)
    # We flatten to get all particles from all iterations
    persistent_particles = state.persistent_particles
    persistent_weights = state.persistent_weights

    # Flatten persistent particles and weights
    # Reshape from (n_iterations, n_particles, ...) to (n_iterations * n_particles, ...)
    flat_particles = jax.tree.map(
        lambda x: x.reshape(-1, *x.shape[2:]),
        persistent_particles
    )
    flat_weights = persistent_weights.flatten()

    # Normalize weights to sum to 1
    flat_weights = flat_weights / jnp.sum(flat_weights)

    # Compute ESS for the full persistent ensemble
    ess = 1.0 / jnp.sum(flat_weights**2)

    print(f"\nEvidence: log(Z) = {logZ:.2f}")
    print(f"Total persistent particles: {len(flat_weights)} ({state.iteration + 1} iterations × {n_particles} particles)")
    print(f"Effective sample size: {ess:.1f} ({ess/len(flat_weights)*100:.1f}%)")

    # Transform particles back to prior space
    print("\nTransforming samples back to prior space...")
    physical_particles = flat_particles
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
    samples_dict['weight'] = flat_weights

    df = pd.DataFrame(samples_dict)

    # Save samples to CSV file
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "samples.csv")

    df.to_csv(output_file, index=False)

    # Save metadata to JSON file
    metadata = {
        'event_name': event_name,
        'sampler': 'blackjax_ps',
        'seed': seed,
        # Jim configuration
        'prior': prior.__repr__(),
        'sample_transforms': [transform.__repr__() for transform in sample_transforms],
        'likelihood_transforms': [transform.__repr__() for transform in likelihood_transforms],
        # Sampler configuration
        'n_particles_per_iteration': n_particles,
        'n_iterations': int(state.iteration + 1),
        'n_mcmc_steps': n_mcmc_steps,
        'n_temps': n_temps,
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
        lmbda_np = np.array(lmbda_history)
        ess_np = np.array(ess_history)
        acceptance_np = np.array(acceptance_history)
        logz_np = np.array(logz_history)
        steps_arr = np.arange(steps)

        # Create a 4-panel figure
        fig, axes = plt.subplots(4, 1, figsize=(10, 16))

        # Panel 1: Lambda (tempering parameter) vs step
        axes[0].plot(steps_arr, lmbda_np, color=palette[1], linewidth=2, marker='o', markersize=4)
        axes[0].set_xlabel('Annealing Step', fontsize=11)
        axes[0].set_ylabel(r'Inverse Temperature $\lambda$', fontsize=11)
        axes[0].set_title('Persistent Sampling Tempering Schedule', fontsize=12)
        axes[0].grid(alpha=0.3)
        axes[0].set_ylim([0, 1.05])

        # Panel 2: ESS (as fraction) vs step
        axes[1].plot(steps_arr, ess_np, color=palette[2], linewidth=2, marker='s', markersize=4)
        axes[1].set_xlabel('Annealing Step', fontsize=11)
        axes[1].set_ylabel('ESS (fraction of persistent ensemble)', fontsize=11)
        axes[1].set_title('Effective Sample Size Evolution', fontsize=12)
        axes[1].grid(alpha=0.3)
        axes[1].axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='ESS = N')
        axes[1].legend()

        # Panel 3: Acceptance rate vs step
        axes[2].plot(steps_arr, acceptance_np, color=palette[0], linewidth=2, marker='^', markersize=4)
        axes[2].set_xlabel('Annealing Step', fontsize=11)
        axes[2].set_ylabel('Mean Acceptance Rate', fontsize=11)
        axes[2].set_title('RW Acceptance Rate per Annealing Step', fontsize=12)
        axes[2].grid(alpha=0.3)
        axes[2].set_ylim([0, 1.05])

        # Panel 4: Log evidence evolution vs step
        axes[3].plot(steps_arr, logz_np, color=palette[3], linewidth=2, marker='D', markersize=4)
        axes[3].set_xlabel('Annealing Step', fontsize=11)
        axes[3].set_ylabel(r'$\log Z_t$', fontsize=11)
        axes[3].set_title('Log Evidence Evolution', fontsize=12)
        axes[3].grid(alpha=0.3)

        plt.tight_layout()
        plot_file = os.path.join(output_dir, "ps_diagnostics.jpg")
        plt.savefig(plot_file, dpi=150)
        plt.close()
        print(f"Saved diagnostic plot to: {plot_file}")

        # Save diagnostic data to CSV for later analysis
        diagnostics_df = pd.DataFrame({
            'step': steps_arr.flatten(),
            'temperature': lmbda_np.flatten(),
            'ess': ess_np.flatten(),
            'acceptance_rate': acceptance_np.flatten(),
            'log_Z': logz_np.flatten(),
        })
        diagnostics_file = os.path.join(output_dir, "ps_diagnostics.csv")
        diagnostics_df.to_csv(diagnostics_file, index=False)
        print(f"Saved diagnostic data to: {diagnostics_file}")

    except Exception as e:
        print(f"Warning: Could not generate diagnostic plots: {e}")

    return
