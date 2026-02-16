#!/usr/bin/env python3
"""
Sharpy Sequential Monte Carlo sampler with NUTS kernel.
"""
import os
import json
import time
import numpy as np
import jax
import pandas as pd
import logging
from sharpy.smc_functions import run_sharpy as sharpy_run

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

jax.config.update("jax_enable_x64", True)


def run_sharpy(event_name, config, output_dir, seed=42):
    """Run Sharpy SMC sampler with NUTS kernel for a single event."""

    # Sampler configuration
    n_particles = 9_000 # number of particles
    alpha = 0.95        # ESS threshold fraction
    step_size = 0.3     # NUTS step size

    logger.info("=" * 70)
    logger.info(f"RUNNING: Sharpy SMC with NUTS Kernel - {event_name}")
    logger.info("=" * 70)

    # Extract configuration
    sharpy_prior_fn = config['sharpy_prior_fn']
    sharpy_likelihood_fn = config['sharpy_likelihood_fn']
    boundary_conditions = config['boundary_conditions']
    prior = config['prior']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']

    param_names = prior.parameter_names
    n_dims = len(param_names)
    
    # Extract parameter bounds from prior
    if len(sample_transforms) > 0:
        logger.error("prior bounds extraction does not currently support sample transforms. Please ensure your prior bounds are compatible with sharpy and do not use sample transforms for now.")
    prior_bounds = np.array([[p.xmin, p.xmax] for p in prior.base_prior])

    logger.info(f"Configuration: {n_particles} particles, alpha={alpha}, step_size={step_size}")
    logger.info(f"Number of parameters: {n_dims}")
    logger.info("MCMC Kernel: NUTS with locally-adapted mass matrix")

    # Log periodic boundary information
    logger.info("\nPeriodic boundary conditions:")
    periodic_info = config.get('periodic_info', {})
    periodic_params = periodic_info.get('periodic_params', [])
    logger.info(f"Periodic parameters: {periodic_params}")
    logger.info(f"Boundary conditions: {boundary_conditions}")

    # JIT compile the functions
    log_likelihood_fn = jax.jit(sharpy_likelihood_fn)
    prior_fn = jax.jit(sharpy_prior_fn)

    # Run sharpy sampler
    logger.info("\nStarting Sharpy SMC sampling...")
    sampling_start_time = time.time()

    result_dict = sharpy_run(
        log_likelihood=log_likelihood_fn,
        prior=prior_fn,
        prior_bounds=prior_bounds,
        boundary_conditions=boundary_conditions,
        alpha=alpha,
        number_of_particles=n_particles,
        step_size=step_size,
        master_key=jax.random.PRNGKey(seed),
        folder=output_dir,
        label=event_name,
    )

    sampling_end_time = time.time()
    sampling_time = sampling_end_time - sampling_start_time

    logger.info("\nSharpy sampling completed!")
    logger.info(f"Sampling time: {(sampling_time)//60:.1f} minutes {(sampling_time)%60:.1f} seconds")
    logger.info(f"Log evidence: {result_dict['logZ']:.2f} ± {result_dict['dlogZ']:.2f}")

    # Extract final ESS from last SMC step
    final_step = max(result_dict['SMC'].keys())
    final_beta = result_dict['SMC'][final_step]['beta']
    final_ess = result_dict['SMC'][final_step]['ess']
    
    logger.info(f"\nFinal SMC step: {final_step}, beta = {final_beta:.4f}")
    logger.info(f"Final ESS: {final_ess:.1f}")
    
    # Extract IID posterior samples (from rejection sampling)
    logger.info("Extracting IID posterior samples from rejection sampling...")
    posterior_samples = np.array(result_dict['posterior_samples'])
    logL = np.array(result_dict['posterior_log_likelihoods'])
    
    n_samples = len(posterior_samples)
    logger.info(f"Number of IID posterior samples: {n_samples}")
    
    # IID samples have equal weights
    weights = np.ones(n_samples) / n_samples
    
    # Convert to pytree dict
    samples_dict = {name: posterior_samples[:, i] for i, name in enumerate(param_names)}

    # Create DataFrame with samples and metadata
    df = pd.DataFrame(samples_dict)
    df['logL'] = np.array(logL)
    df['weight'] = weights

    # Save samples to CSV file
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "samples.csv")
    df.to_csv(output_file, index=False)

    # Save metadata to JSON file
    metadata = {
        'event_name': event_name,
        'sampler': 'sharpy',
        'seed': seed,
        # Jim configuration
        'prior': prior.__repr__(),
        'sample_transforms': [transform.__repr__() for transform in sample_transforms],
        'likelihood_transforms': [transform.__repr__() for transform in likelihood_transforms],
        # Periodic parameter handling
        'periodic_params': periodic_params,
        'periodic_periods': periodic_info.get('periods', {}),
        # Sampler configuration
        'n_particles': n_particles,
        'alpha': alpha,
        'step_size': step_size,
        # Sampling results
        'sampling_time_minutes': sampling_time / 60,
        'n_samples': n_samples,
        'n_annealing_steps': len(result_dict['SMC']),
        'logZ': float(result_dict['logZ']),
        'dlogZ': float(result_dict['dlogZ']),
        'effective_sample_size': float(final_ess),
    }

    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)

    logger.info(f"\nSaved results to: {output_file}")
    logger.info(f"Saved metadata to: {metadata_file}")

    # Generate diagnostic plots
    logger.info("\nGenerating diagnostic plots...")
    try:
        import matplotlib.pyplot as plt
        from seaborn import color_palette

        # Setup colorblind-friendly colors
        palette = color_palette("colorblind", n_colors=7)

        # Extract SMC history
        steps = sorted(result_dict['SMC'].keys())
        beta_history = [result_dict['SMC'][step]['beta'] for step in steps]
        ess_history = [result_dict['SMC'][step]['ess'] for step in steps]

        # Create a 2-panel figure
        fig, axes = plt.subplots(2, 1, figsize=(10, 8))

        # Panel 1: Beta (tempering parameter) vs step
        axes[0].plot(steps, beta_history, color=palette[1], linewidth=2, marker='o', markersize=4)
        axes[0].set_xlabel('SMC Step', fontsize=11)
        axes[0].set_ylabel(r'Inverse Temperature $\beta$', fontsize=11)
        axes[0].set_title('Sharpy SMC Tempering Schedule', fontsize=12)
        axes[0].grid(alpha=0.3)
        axes[0].set_ylim([0, 1.05])

        # Panel 2: ESS vs step
        axes[1].plot(steps, ess_history, color=palette[2], linewidth=2, marker='s', markersize=4)
        axes[1].axhline(y=alpha * n_particles, color='red', linestyle='--',
                        label=f'ESS threshold ({alpha * n_particles:.0f})')
        axes[1].set_xlabel('SMC Step', fontsize=11)
        axes[1].set_ylabel('ESS', fontsize=11)
        axes[1].set_title('Effective Sample Size Evolution', fontsize=12)
        axes[1].grid(alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        plot_file = os.path.join(output_dir, "smc_diagnostics.jpg")
        plt.savefig(plot_file, dpi=150)
        plt.close()
        logger.info(f"Saved diagnostic plot to: {plot_file}")

        # Save diagnostic data to CSV for later analysis
        diagnostics_df = pd.DataFrame({
            'step': steps,
            'beta': beta_history,
            'ess': ess_history,
        })
        diagnostics_file = os.path.join(output_dir, "smc_diagnostics.csv")
        diagnostics_df.to_csv(diagnostics_file, index=False)
        logger.info(f"Saved diagnostic data to: {diagnostics_file}")

    except Exception as e:
        logger.warning(f"Could not generate diagnostic plots: {e}")

    return
