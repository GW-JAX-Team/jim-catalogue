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
from blackjax.smc.inner_kernel_tuning import StateWithParameterOverride
from blackjax.smc import extend_params
from blackjax.smc.resampling import systematic
from blackjax import nuts
import pandas as pd

jax.config.update("jax_enable_x64", True)


def run_blackjax_smc(event_name, config, output_dir, seed=42):
    """Run BlackJAX Sequential Monte Carlo with adaptive tempering for a single event."""
    
    # Sampler configuration (edit these values directly to change settings)
    n_particles = 1000
    n_mcmc_steps = 1
    target_ess = 0.9  # Target effective sample size (as fraction)
    init_step_size = 3e-2  # Initial step size for NUTS (will be adapted)

    # Initial mass matrix configuration (will be adapted)
    mass_matrix_base = 1
    # Per-parameter mass matrix scaling
    mass_matrix_param_scales = {
        'd_L': 1e2,
        't_c': 1e-3,
        't_det': 1e-3,
    }

    target_acceptance = 0.5  # Target acceptance rate for step size adaptation
    adaptation_rate = 0.3  # Adaptation rate for step size tuning
    
    print("=" * 70)
    print(f"RUNNING: BlackJAX Sequential Monte Carlo (Adaptive Tempering) - {event_name}")
    print("=" * 70)
    
    # Extract configuration
    prior = config['prior']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']
    logprior_fn_dict = config['logprior_fn']
    loglikelihood_fn_dict = config['loglikelihood_fn']

    print(f"Configuration: {n_particles} particles, {n_mcmc_steps} MCMC steps per tempering stage")
    print(f"Target ESS: {target_ess}")
    print(f"MCMC Kernel: NUTS with init_step_size={init_step_size}")
    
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

    logposterior_fn = lambda x: logprior_fn(x) + loglikelihood_fn(x)
    hessian_fn = jax.jit(jax.hessian(logposterior_fn))
    
    # Get parameter names after transforms
    parameter_names = prior.parameter_names
    for transform in sample_transforms:
        parameter_names = transform.propagate_name(parameter_names)
    
    # Build mass matrix scaling array
    mass_matrix_scale_array = jnp.ones(prior.n_dims)
    for k, v in mass_matrix_param_scales.items():
        try:
            idx = parameter_names.index(k)
            mass_matrix_scale_array = mass_matrix_scale_array.at[idx].set(v)
        except ValueError:
            pass  # Parameter not in list after transforms
    
    # Mass matrix diagonal = (mass_matrix_base * scale)^2
    mass_matrix_diag = (mass_matrix_base * mass_matrix_scale_array) ** 2
    init_inverse_mass_matrix = jnp.diag(mass_matrix_diag)
    initial_trace = jnp.trace(init_inverse_mass_matrix)
    
    # Initial parameters for NUTS
    init_params = {
        "step_size": init_step_size,
        "inverse_mass_matrix": init_inverse_mass_matrix
    }
    
    # Define parameter update function to adapt mass matrix and step size during tempering
    def mcmc_parameter_update_fn(key, state, info):
        # Extract log posteriors from both trajectory endpoints
        # leftmost and rightmost are the endpoints of the NUTS trajectory tree
        last_step_info = jax.tree.map(lambda x: x[-1], info.update_info)
        log_posteriors_left = last_step_info.trajectory_leftmost_state.logdensity
        log_posteriors_right = last_step_info.trajectory_rightmost_state.logdensity
        
        # Take the maximum logdensity between left and right endpoints for each particle
        log_posteriors = jnp.maximum(log_posteriors_left, log_posteriors_right)
        
        # Find particle with highest log posterior
        best_idx = jnp.argmax(log_posteriors)
        
        # Get the position from whichever endpoint had the max logdensity
        best_particle = jnp.where(
            log_posteriors_left[best_idx] > log_posteriors_right[best_idx],
            last_step_info.trajectory_leftmost_state.position[best_idx],
            last_step_info.trajectory_rightmost_state.position[best_idx]
        )
        
        # The following parts are adapted from https://github.com/gabrieledemasi/sharpy/blob/main/sharpy/utils.py#L9-L77
        # Compute Hessian at best particle using pre-compiled hessian_fn
        hessian = hessian_fn(best_particle)

        # Eigen decomposition of the Hessian
        lambdas, V = jnp.linalg.eigh(-hessian)  # H = V D V^T, where D is diagonal of eigenvalues

        # Apply SoftAbs function to eigenvalues
        soft_lambdas = lambdas / jnp.tanh(5e-3 * lambdas)

        # Reconstruct metric: g(q) = V Λ_soft V^T
        G = V @ jnp.diag(soft_lambdas) @ V.T
        
        adapted_inverse_mass_matrix = jnp.linalg.inv(G)
        
        # Normalize the adapted mass matrix to have the same trace as the initial one
        # This preserves the correlation structure while keeping the scale consistent
        # so that step size adaptation handles the overall scale
        adapted_trace = jnp.trace(adapted_inverse_mass_matrix)
        scale_factor = initial_trace / adapted_trace
        adapted_inverse_mass_matrix = scale_factor * adapted_inverse_mass_matrix
        
        return extend_params({
            "inverse_mass_matrix": adapted_inverse_mass_matrix
        })
        # return extend_params({
        #     "inverse_mass_matrix": init_inverse_mass_matrix
        # })
    
    # Initialize SMC algorithm
    smc_alg = inner_kernel_tuning(
        smc_algorithm=adaptive_tempered_smc,
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        mcmc_step_fn=nuts.build_kernel(),
        mcmc_init_fn=nuts.init,
        resampling_fn=systematic,
        mcmc_parameter_update_fn=mcmc_parameter_update_fn,
        initial_parameter_value=extend_params(init_params),
        target_ess=target_ess,
        num_mcmc_steps=n_mcmc_steps,
    )
    
    state = smc_alg.init(initial_position_flat)  # type: ignore
    
    def cond_fn(carry):
        state, _, _, _, _, _, _ = carry
        # state is StateWithParameterOverride, state[0] is the first element (sampler_state)
        # state.sampler_state is TemperedSMCState
        return state.sampler_state.lmbda < 1
    
    def body_fn(carry):
        state, key, step_count, lmbda_history, ess_history, acceptance_history, step_size_history = carry
        key, subkey = jax.random.split(key, 2)
        
        # Extract current step size from state
        current_step_size = state.parameter_override["step_size"]
        
        state, info = smc_alg.step(subkey, state)
        
        # Compute ESS for this step
        weights = state.sampler_state.weights
        ess_value = jnp.sum(weights) ** 2 / jnp.sum(weights**2) / n_particles
        
        # Extract acceptance rate from info
        acceptance_rate = info.update_info.acceptance_rate.mean()
        
        # Adapt step size based on acceptance rate (dual averaging)
        log_step_size = jnp.log(current_step_size)
        log_step_size += adaptation_rate * (acceptance_rate - target_acceptance)
        new_step_size = jnp.exp(log_step_size)
        
        # Update state with adapted step size for next iteration
        # Use dict update instead of copy for efficiency in JAX
        updated_params = {
            "step_size": new_step_size,
            "inverse_mass_matrix": state.parameter_override["inverse_mass_matrix"]
        }
        state = StateWithParameterOverride(state.sampler_state, updated_params)
        
        # Update histories
        lmbda_history = lmbda_history.at[step_count].set(state.sampler_state.lmbda)  # type: ignore
        ess_history = ess_history.at[step_count].set(ess_value)
        acceptance_history = acceptance_history.at[step_count].set(acceptance_rate)
        step_size_history = step_size_history.at[step_count].set(jnp.squeeze(current_step_size))
        
        return (state, key, step_count + 1, lmbda_history, ess_history, acceptance_history, step_size_history)
    
    # Run SMC with JAX while_loop
    print("Starting SMC sampling with adaptive tempering...")
    sampling_start_time = time.time()
    
    # Pre-allocate arrays for tracking (max 1000 steps should be more than enough)
    max_steps = 1000
    lmbda_history = jnp.zeros(max_steps)
    ess_history = jnp.zeros(max_steps)
    acceptance_history = jnp.zeros(max_steps)
    step_size_history = jnp.zeros(max_steps)
    
    init_carry = (state, rng_key, 0, lmbda_history, ess_history, acceptance_history, step_size_history)
    state, rng_key, steps, lmbda_history, ess_history, acceptance_history, step_size_history = jax.lax.while_loop(cond_fn, body_fn, init_carry)
    steps = int(steps)
    
    # Trim histories to actual number of steps
    lmbda_history = lmbda_history[:steps]
    ess_history = ess_history[:steps]
    acceptance_history = acceptance_history[:steps]
    step_size_history = step_size_history[:steps]
    
    sampling_end_time = time.time()
    sampling_time = sampling_end_time - sampling_start_time
    print(f"SMC sampling completed! Performed {steps} annealing steps.")
    print(f"Sampling time: {(sampling_time)//60:.1f} minutes {(sampling_time)%60:.1f} seconds")
    
    # Extract final particles and weights
    final_particles_flat = state.sampler_state.particles  # type: ignore
    final_weights = state.sampler_state.weights  # type: ignore
    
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
        'target_ess': float(target_ess),
        'init_step_size': float(init_step_size),
        'mass_matrix_base': float(mass_matrix_base),
        'mass_matrix_param_scales': mass_matrix_param_scales,
        'init_inverse_mass_matrix_diagonal': init_inverse_mass_matrix.diagonal().tolist(),
        'target_acceptance': float(target_acceptance),
        'adaptation_rate': float(adaptation_rate),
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
    
    # Generate diagnostic plots
    print("\nGenerating diagnostic plots...")
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Convert JAX arrays to numpy for plotting
        lmbda_np = np.array(lmbda_history)
        ess_np = np.array(ess_history)
        acceptance_np = np.array(acceptance_history)
        step_size_np = np.array(step_size_history)
        steps_arr = np.arange(steps)
        
        # Create a 4-panel figure
        fig, axes = plt.subplots(4, 1, figsize=(10, 14))
        
        # Panel 1: Lambda (tempering parameter) vs step
        axes[0].plot(steps_arr, lmbda_np, color='#d62728', linewidth=2, marker='o', markersize=4)
        axes[0].set_xlabel('Annealing Step', fontsize=11)
        axes[0].set_ylabel(r'Temperature $\lambda$', fontsize=11)
        axes[0].set_title('SMC Tempering Schedule', fontsize=12)
        axes[0].grid(alpha=0.3)
        axes[0].set_ylim([0, 1.05])
        
        # Panel 2: ESS (as fraction) vs step
        axes[1].plot(steps_arr, ess_np, color='#2ca02c', linewidth=2, marker='s', markersize=4)
        axes[1].axhline(y=target_ess, color='k', linestyle='--', alpha=0.5, label=f'Target ESS = {target_ess}')
        axes[1].set_xlabel('Annealing Step', fontsize=11)
        axes[1].set_ylabel('ESS (fraction)', fontsize=11)
        axes[1].set_title('Effective Sample Size Evolution', fontsize=12)
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        # Panel 3: NUTS acceptance rate vs step
        axes[2].plot(steps_arr, acceptance_np, color='#1f77b4', linewidth=2, marker='^', markersize=4)
        axes[2].set_xlabel('Annealing Step', fontsize=11)
        axes[2].set_ylabel('Mean Acceptance Rate', fontsize=11)
        axes[2].set_title('NUTS Acceptance Rate per Annealing Step', fontsize=12)
        axes[2].grid(alpha=0.3)
        axes[2].set_ylim([0, 1.05])
        
        # Panel 4: Step size evolution vs step
        axes[3].semilogy(steps_arr, step_size_np, color='#ff7f0e', linewidth=2, marker='D', markersize=4)
        axes[3].set_xlabel('Annealing Step', fontsize=11)
        axes[3].set_ylabel('NUTS Step Size', fontsize=11)
        axes[3].set_title('Step Size Evolution', fontsize=12)
        axes[3].grid(alpha=0.3, which='both')
        
        plt.tight_layout()
        plot_file = os.path.join(output_dir, "smc_diagnostics.jpg")
        plt.savefig(plot_file, dpi=150)
        plt.close()
        print(f"Saved diagnostic plot to: {plot_file}")
        
        # Save diagnostic data to CSV for later analysis
        diagnostics_df = pd.DataFrame({
            'step': steps_arr.flatten(),
            'temperature': lmbda_np.flatten(),
            'ess': ess_np.flatten(),
            'acceptance_rate': acceptance_np.flatten(),
            'step_size': step_size_np.flatten(),
        })
        diagnostics_file = os.path.join(output_dir, "smc_diagnostics.csv")
        diagnostics_df.to_csv(diagnostics_file, index=False)
        print(f"Saved diagnostic data to: {diagnostics_file}")
        print(f"  Target acceptance: {target_acceptance}, Adaptation rate: {adaptation_rate}")
        
    except Exception as e:
        print(f"Warning: Could not generate diagnostic plots: {e}")
    
    return
