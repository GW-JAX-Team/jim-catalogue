#!/usr/bin/env python3
"""
FlowMC sampler for jim-catalogue.
"""
import os
import json
import time
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import arviz as az
import corner
from seaborn import color_palette
from matplotlib.patches import Patch

jax.config.update("jax_enable_x64", True)

from jimgw.core.jim import Jim
from .utils import (
    extract_xla_memory_info,
    calculate_reduced_batch_size,
    print_oom_retry_info,
    print_oom_failure_info,
)


def run_flowmc(event_name, config, output_dir, seed=42, local_sampler_type="MALA"):
    """Run FlowMC sampling on a single event.
    
    Parameters
    ----------
    event_name : str
        Name of the event to analyze
    config : dict
        Configuration dictionary from setup_complete_configuration
    output_dir : str
        Directory to save outputs
    seed : int
        Random seed (default: 42)
    local_sampler_type : str
        Local MCMC kernel type: "MALA", "HMC", or "GRW" (default: "MALA")
    """
    
    # Sampler configuration (edit these values directly to change settings)
    n_chains = 1000
    n_local_steps = 100
    n_global_steps = 1000
    n_training_loops = 20
    n_production_loops = 10
    n_epochs = 20
    
    # Step size scaling for all local samplers (applied per-parameter)
    step_size_scale = {
        'd_L': 1e2,
        't_c': 1e-3,
        't_det': 1e-3,
    }
    
    # MALA-specific settings (used when local_sampler_type="MALA")
    mala_step_size = 2e-3  # Global factor, multiplied by step_size_scale
    
    # HMC-specific settings (used when local_sampler_type="HMC")
    hmc_step_size = 0.1
    hmc_n_leapfrog = 10
    hmc_condition_matrix = 2e-3  # Global factor, multiplied by step_size_scale
    
    # GRW-specific settings (used when local_sampler_type="GRW")
    grw_step_size = 2e-3  # Global factor, multiplied by step_size_scale
    
    chain_batch_size = 0  # 0 means full batch
    # periodic = True
    rq_spline_hidden_units = [128, 128]
    rq_spline_n_bins = 10
    rq_spline_n_layers = 8
    learning_rate = 1e-3
    batch_size = 10000
    n_max_examples = 30000
    local_thinning = 1
    global_thinning = 100
    n_NFproposal_batch_size = 100
    history_window = 100
    n_temperatures = 0
    
    # Downsampling configuration
    downsample_size = 10000
    downsample_seed = 123
    
    print("=" * 70)
    print(f"RUNNING: FlowMC Sampling - {event_name}")
    print("=" * 70)
    
    # Extract configuration
    likelihood = config['likelihood']
    prior = config['prior']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']

    # Get parameter names after transforms
    parameter_names = prior.parameter_names
    for transform in sample_transforms:
        parameter_names = transform.propagate_name(parameter_names)

    # Build step size scaling array from step_size_scale dict
    step_size_scale_array = jnp.ones(prior.n_dims)
    for k, v in step_size_scale.items():
        try:
            index = parameter_names.index(k)
            step_size_scale_array = step_size_scale_array.at[index].set(v)
        except ValueError:
            print(f"Skipping step size scaling for parameter '{k}': not found in parameter names.")
            pass  # Parameter not in the list

    # Apply scaling to all local sampler step sizes
    mala_step_size *= step_size_scale_array
    hmc_condition_matrix *= step_size_scale_array
    grw_step_size *= step_size_scale_array
    
    print(f"Chains: {n_chains}, Local steps: {n_local_steps}")
    print(f"Global steps: {n_global_steps}, Training loops: {n_training_loops}")
    print(f"Production loops: {n_production_loops}")
    print(f"Local sampler: {local_sampler_type}")
    
    max_retries = 5
    
    # Get SLURM job ID for error file reading
    slurm_job_id = os.environ.get('SLURM_JOB_ID', None)
    slurm_error_file = None
    if slurm_job_id:
        # Construct error file path (assumes SLURM output directory structure)
        slurm_error_file = os.path.join(output_dir, f"{event_name}_flowmc.err")
    
    total_time = 0.0
    jim = None
    for retry_count in range(max_retries + 1):
        # Configure and initialize Jim
        jim = Jim(
            likelihood,
            prior,
            sample_transforms=sample_transforms,
            likelihood_transforms=likelihood_transforms,
            n_chains=n_chains,
            n_local_steps=n_local_steps,
            n_global_steps=n_global_steps,
            n_training_loops=n_training_loops,
            n_production_loops=n_production_loops,
            n_epochs=n_epochs,
            local_sampler_type=local_sampler_type,
            mala_step_size=mala_step_size,
            hmc_step_size=hmc_step_size,
            hmc_n_leapfrog=hmc_n_leapfrog,
            hmc_condition_matrix=hmc_condition_matrix,
            grw_step_size=grw_step_size,
            chain_batch_size=chain_batch_size,
            rq_spline_hidden_units=rq_spline_hidden_units,
            rq_spline_n_bins=rq_spline_n_bins,
            rq_spline_n_layers=rq_spline_n_layers,
            learning_rate=learning_rate,
            batch_size=batch_size,
            n_max_examples=n_max_examples,
            local_thinning=local_thinning,
            global_thinning=global_thinning,
            n_NFproposal_batch_size=n_NFproposal_batch_size,
            history_window=history_window,
            n_temperatures=n_temperatures,
            verbose=True,
        )

        try:
            # Run sampling
            total_time_start = time.time()
            print("Starting FlowMC sampling...")
            
            jim.sample()
            
            total_time_end = time.time()
            total_time = total_time_end - total_time_start
            print(f"Total time: {(total_time)//60:.1f} minutes {(total_time)%60:.1f} seconds")
            break  # Success, exit retry loop
            
        except (jax.errors.JaxRuntimeError, ValueError) as e:
            error_msg = str(e)
            
            # Check if this is an OOM error
            if "RESOURCE_EXHAUSTED" in error_msg or "Out of memory" in error_msg:
                # Extract XLA memory info from SLURM error file (with debug output)
                memory_info = extract_xla_memory_info(slurm_error_file, debug=True)
                
                if memory_info and retry_count < max_retries:
                    min_required_bytes, attempted_bytes = memory_info
                    new_batch_size = calculate_reduced_batch_size(
                        min_required_bytes, attempted_bytes, n_NFproposal_batch_size
                    )
                    
                    print_oom_retry_info(
                        retry_count, max_retries, min_required_bytes, attempted_bytes,
                        n_NFproposal_batch_size, new_batch_size
                    )
                    
                    n_NFproposal_batch_size = new_batch_size
                    continue
                else:
                    # Could not extract memory info or max retries exceeded
                    print_oom_failure_info(retry_count, max_retries, slurm_error_file)
                    raise
            else:
                # Not an OOM error, re-raise immediately
                raise
    
    # Post-process and save results
    assert isinstance(jim, Jim)
    chains = jim.sampler.resources["positions_production"].data

    samples = chains.reshape(-1, prior.n_dims)
    n_samples = samples.shape[0]

    samples = jax.vmap(jim.add_name)(samples)
    for sample_transform in reversed(sample_transforms):
        samples = jax.vmap(sample_transform.backward)(samples)

    # Downsample
    downsample_indices = jax.random.choice(
        jax.random.PRNGKey(downsample_seed),
        jnp.arange(n_samples),
        shape=(downsample_size,),
        replace=False,
    )
    samples = {key: samples[key][downsample_indices] for key in samples.keys()}

    samples_logL = samples.copy()
    for likelihood_transform in likelihood_transforms:
        samples_logL = jax.vmap(likelihood_transform.forward)(samples_logL)
    
    # Compute log-likelihoods with OOM protection
    max_logL_retries = 5
    logL_batch_size = n_chains * n_NFproposal_batch_size
    
    for logL_retry_count in range(max_logL_retries + 1):
        try:
            if logL_batch_size >= downsample_size:
                # Process all at once
                samples['logL'] = jax.vmap(likelihood.evaluate)(samples_logL, {})
            else:
                # Process in batches using lax.map with batch_size parameter
                print(f"Computing log-likelihoods in batches of {logL_batch_size}...")
                
                # Define function to evaluate likelihood for a single sample
                def eval_single(sample_dict):
                    return likelihood.evaluate(sample_dict, {})
                
                # Use lax.map with batch_size to process in memory-efficient batches
                samples['logL'] = lax.map(eval_single, samples_logL, batch_size=logL_batch_size)
                
                n_batches = (downsample_size + logL_batch_size - 1) // logL_batch_size
                print(f"Completed log-likelihood computation in {n_batches} batches.")
            
            break  # Success, exit retry loop
            
        except (jax.errors.JaxRuntimeError, ValueError) as e:
            error_msg = str(e)
            
            # Check if this is an OOM error
            if "RESOURCE_EXHAUSTED" in error_msg or "Out of memory" in error_msg:
                # Extract XLA memory info from SLURM error file (with debug output)
                memory_info = extract_xla_memory_info(slurm_error_file, debug=True)
                
                if memory_info and logL_retry_count < max_logL_retries:
                    min_required_bytes, attempted_bytes = memory_info
                    new_batch_size = calculate_reduced_batch_size(
                        min_required_bytes, attempted_bytes, logL_batch_size
                    )
                    
                    print_oom_retry_info(
                        logL_retry_count, max_logL_retries, min_required_bytes, attempted_bytes,
                        logL_batch_size, new_batch_size, context="IN LOG-LIKELIHOOD COMPUTATION"
                    )
                    
                    logL_batch_size = new_batch_size
                    continue
                else:
                    # Could not extract memory info or max retries exceeded
                    print_oom_failure_info(logL_retry_count, max_logL_retries, slurm_error_file, 
                                          context="(LOG-LIKELIHOOD)")
                    raise
            else:
                # Not an OOM error, re-raise immediately
                raise
    
    # Save samples to CSV file
    os.makedirs(output_dir, exist_ok=True)
    
    # Save as CSV
    df = pd.DataFrame(samples)
    csv_output_file = os.path.join(output_dir, "samples.csv")
    df.to_csv(csv_output_file, index=False)

    parameter_names = jim.parameter_names
    
    # Save metadata to JSON file
    metadata = {
        'event_name': event_name,
        'sampler': 'flowmc',
        'seed': seed,
        # Jim configuration
        'prior': prior.__repr__(),
        'sample_transforms': [transform.__repr__() for transform in sample_transforms],
        'likelihood_transforms': [transform.__repr__() for transform in likelihood_transforms],
        # Sampler configuration
        'n_chains': n_chains,
        'n_local_steps': n_local_steps,
        'n_global_steps': n_global_steps,
        'n_training_loops': n_training_loops,
        'n_production_loops': n_production_loops,
        'n_epochs': n_epochs,
        'local_sampler_type': local_sampler_type,
        'mala_step_size': mala_step_size.tolist() if isinstance(mala_step_size, jnp.ndarray) else mala_step_size,
        'hmc_step_size': hmc_step_size,
        'hmc_n_leapfrog': hmc_n_leapfrog,
        'hmc_condition_matrix': hmc_condition_matrix.tolist() if isinstance(hmc_condition_matrix, jnp.ndarray) else hmc_condition_matrix,
        'grw_step_size': grw_step_size.tolist() if isinstance(grw_step_size, jnp.ndarray) else grw_step_size,
        'chain_batch_size': chain_batch_size,
        'rq_spline_hidden_units': rq_spline_hidden_units,
        'rq_spline_n_bins': rq_spline_n_bins,
        'rq_spline_n_layers': rq_spline_n_layers,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'n_max_examples': n_max_examples,
        'local_thinning': local_thinning,
        'global_thinning': global_thinning,
        'n_NFproposal_batch_size': n_NFproposal_batch_size,
        'history_window': history_window,
        'n_temperatures': n_temperatures,
        # Sampling results
        'sampling_time_minutes': total_time / 60,
        'n_samples_raw': n_samples,
        'n_samples_downsampled': downsample_size,
        'downsample_seed': downsample_seed,
        'effective_sample_size': {key: float(az.ess(np.array(chains[:, :, i]))) for i, key in enumerate(parameter_names)},
        'n_likelihood_evaluations': n_chains * (n_local_steps + n_global_steps) * (n_training_loops + n_production_loops)
    }
    
    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"Saved results to: {csv_output_file}")
    print(f"Generated {n_samples} samples")
    
    # Generate diagnostic plots (plotting time not counted in sample time)
    print("Generating diagnostic plots...")

    palette = color_palette("colorblind", n_colors=7)
    color_local = palette[0]  # Blue
    color_global = palette[2]  # Green
    color_chain = palette[5]  # Brown
    color_nf = palette[4]  # Purple
    
    try:
        # Plot R-hat evolution
        n_total_steps = chains.shape[1]
        step_intervals = np.linspace(max(100, n_total_steps // 10), n_total_steps, 10, dtype=int)
        
        rhat_evolution = {key: [] for key in parameter_names}
        for n_step in step_intervals:
            chains_subset = chains[:, :n_step, :]
            for i, key in enumerate(parameter_names):
                rhat_val = float(az.rhat(np.array(chains_subset[:, :, i])))
                rhat_evolution[key].append(rhat_val)
        
        plt.figure(figsize=(10, 6))
        for key in parameter_names:
            plt.plot(step_intervals, rhat_evolution[key], marker='o', label=key)
        plt.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
        plt.xlabel("Iteration")
        plt.ylabel(r"$\hat{R}$")
        plt.title(r"Convergence")
        plt.tight_layout()
        rhat_plot_path = os.path.join(output_dir, "convergence.jpg")
        plt.savefig(rhat_plot_path)
        plt.close()
        print(f"Saved convergence plot to: {rhat_plot_path}")
    except Exception as e:
        print(f"Warning: Could not generate R-hat plot: {e}")
    
    try:
        # Plot loss history
        loss_data = jim.sampler.resources["loss_buffer"].data
        plt.figure(figsize=(10, 8))
        plt.title("NF Training Loss")
        plt.plot(loss_data, color=palette[1])
        plt.xlabel("Iteration")
        plt.xlim(0, None)
        plt.ylabel("Loss")
        plt.tight_layout()
        loss_plot_path = os.path.join(output_dir, "loss.jpg")
        plt.savefig(loss_plot_path)
        plt.close()
        print(f"Saved loss plot to: {loss_plot_path}")
    except Exception as e:
        print(f"Warning: Could not generate loss plot: {e}")
    
    try:
        # Plot acceptance rates
        local_acc = jim.sampler.resources["local_accs_production"].data
        global_acc = jim.sampler.resources["global_accs_production"].data
        
        # All chains are synchronized - if one chain has -inf at a step, all do
        # So we can just check one chain to find valid steps for each move type
        local_valid_steps = np.isfinite(local_acc[0, :])  # Boolean array of valid local steps
        global_valid_steps = np.isfinite(global_acc[0, :])  # Boolean array of valid global steps
        
        # Calculate mean acceptance across chains for valid steps
        local_acc_mean = np.mean(local_acc[:, local_valid_steps], axis=0)  # Mean over chains
        global_acc_mean = np.mean(global_acc[:, global_valid_steps], axis=0)  # Mean over chains

        # Create 6-panel figure with gridspec (3 rows x 2 cols)
        fig = plt.figure(figsize=(14, 12))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.35, wspace=0.3)
        
        # Top row: Scatter plot spanning both columns
        ax_scatter_local = fig.add_subplot(gs[0, :])
        
        # Get iteration indices for valid steps
        local_iterations = np.where(local_valid_steps)[0]
        global_iterations = np.where(global_valid_steps)[0]
        
        # Plot local acceptance on left y-axis with circle markers
        ax_scatter_local.scatter(local_iterations, local_acc_mean, 
                                color=color_local, alpha=0.6, s=8, marker='o', label='Local')
        ax_scatter_local.set_xlabel("Iteration", fontsize=11)
        ax_scatter_local.set_ylabel("Local Acceptance Fraction", color=color_local, fontsize=11)
        ax_scatter_local.tick_params(axis='y', labelcolor=color_local)
        ax_scatter_local.grid(alpha=0.3)
        
        # Plot global acceptance on right y-axis with triangle markers
        ax_scatter_global = ax_scatter_local.twinx()
        ax_scatter_global.scatter(global_iterations, global_acc_mean, 
                                 color=color_global, alpha=0.6, s=8, marker='^', label='Global')
        ax_scatter_global.set_ylabel("Global Acceptance Fraction", color=color_global, fontsize=11)
        ax_scatter_global.tick_params(axis='y', labelcolor=color_global)
        
        ax_scatter_local.set_title("Acceptance vs Iteration", fontsize=12)
        
        # Combined legend
        lines1, labels1 = ax_scatter_local.get_legend_handles_labels()
        lines2, labels2 = ax_scatter_global.get_legend_handles_labels()
        ax_scatter_local.legend(lines1 + lines2, labels1 + labels2)
        
        # Middle row left: Vertical histogram of local iteration acceptance
        ax_hist_iter_local = fig.add_subplot(gs[1, 0])
        
        local_bins = np.linspace(local_acc_mean.min(), local_acc_mean.max(), 20)
        ax_hist_iter_local.hist(local_acc_mean, bins=local_bins, 
                                color=color_local, alpha=0.6, label='Local', density=True)
        ax_hist_iter_local.set_xlabel("Local Acceptance Fraction", fontsize=11)
        ax_hist_iter_local.set_ylabel("Density", fontsize=11)
        ax_hist_iter_local.set_title("Local: Acceptance Rate per Iteration", fontsize=12)
        ax_hist_iter_local.grid(alpha=0.3)

        # Middle row right: Vertical histogram of global iteration acceptance
        ax_hist_iter_global = fig.add_subplot(gs[1, 1])
        
        global_bins = np.linspace(global_acc_mean.min(), global_acc_mean.max(), 20)
        ax_hist_iter_global.hist(global_acc_mean, bins=global_bins, 
                                 color=color_global, alpha=0.6, label='Global', density=True)
        ax_hist_iter_global.set_xlabel("Global Acceptance Fraction", fontsize=11)
        ax_hist_iter_global.set_ylabel("Density", fontsize=11)
        ax_hist_iter_global.set_title("Global: Acceptance Rate per Iteration", fontsize=12)
        ax_hist_iter_global.grid(alpha=0.3)
        
        # Bottom row left: Vertical histogram of per-chain local acceptance
        ax_hist_chain_local = fig.add_subplot(gs[2, 0])
        
        # Mean over valid local steps (axis=1) to get per-chain acceptance
        local_acc_per_chain = np.mean(local_acc[:, local_valid_steps], axis=1)
        
        local_bins = np.linspace(local_acc_per_chain.min(), local_acc_per_chain.max(), 20)
        ax_hist_chain_local.hist(local_acc_per_chain, bins=local_bins, 
                                 color=color_local, alpha=0.6, label='Local', density=True)
        
        ax_hist_chain_local.set_xlabel("Local Acceptance Fraction", fontsize=11)
        ax_hist_chain_local.set_ylabel("Density", fontsize=11)
        ax_hist_chain_local.set_title("Local: Acceptance Rate per Chain", fontsize=12)
        ax_hist_chain_local.grid(alpha=0.3)
        
        # Bottom right: Vertical histogram of per-chain global acceptance
        ax_hist_chain_global = fig.add_subplot(gs[2, 1])
        
        # Mean over valid global steps (axis=1) to get per-chain acceptance
        global_acc_per_chain = np.mean(global_acc[:, global_valid_steps], axis=1)
        
        global_bins = np.linspace(global_acc_per_chain.min(), global_acc_per_chain.max(), 20)
        ax_hist_chain_global.hist(global_acc_per_chain, bins=global_bins, 
                                  color=color_global, alpha=0.6, label='Global', density=True)
        
        ax_hist_chain_global.set_xlabel("Global Acceptance Fraction", fontsize=11)
        ax_hist_chain_global.set_ylabel("Density", fontsize=11)
        ax_hist_chain_global.set_title("Global: Acceptance Rate per Chain", fontsize=12)
        ax_hist_chain_global.grid(alpha=0.3)
        
        plt.tight_layout()
        acc_plot_path = os.path.join(output_dir, "acceptance.jpg")
        plt.savefig(acc_plot_path)
        plt.close()
        print(f"Saved acceptance plot to: {acc_plot_path}")
    except Exception as e:
        print(f"Warning: Could not generate plots: {e}")
    
    try:
        # Plot acceptance rates for training phase
        local_acc = jim.sampler.resources["local_accs_training"].data
        global_acc = jim.sampler.resources["global_accs_training"].data
        
        # All chains are synchronized - if one chain has -inf at a step, all do
        # So we can just check one chain to find valid steps for each move type
        local_valid_steps = np.isfinite(local_acc[0, :])  # Boolean array of valid local steps
        global_valid_steps = np.isfinite(global_acc[0, :])  # Boolean array of valid global steps
        
        # Calculate mean acceptance across chains for valid steps
        local_acc_mean = np.mean(local_acc[:, local_valid_steps], axis=0)  # Mean over chains
        global_acc_mean = np.mean(global_acc[:, global_valid_steps], axis=0)  # Mean over chains

        # Create 6-panel figure with gridspec (3 rows x 2 cols)
        fig = plt.figure(figsize=(14, 12))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.35, wspace=0.3)
        
        # Top row: Scatter plot spanning both columns
        ax_scatter_local = fig.add_subplot(gs[0, :])
        
        # Get iteration indices for valid steps
        local_iterations = np.where(local_valid_steps)[0]
        global_iterations = np.where(global_valid_steps)[0]
        
        # Plot local acceptance on left y-axis with circle markers
        ax_scatter_local.scatter(local_iterations, local_acc_mean, 
                                color=color_local, alpha=0.6, s=8, marker='o', label='Local')
        ax_scatter_local.set_xlabel("Iteration", fontsize=11)
        ax_scatter_local.set_ylabel("Local Acceptance Fraction", color=color_local, fontsize=11)
        ax_scatter_local.tick_params(axis='y', labelcolor=color_local)
        ax_scatter_local.grid(alpha=0.3)
        
        # Plot global acceptance on right y-axis with triangle markers
        ax_scatter_global = ax_scatter_local.twinx()
        ax_scatter_global.scatter(global_iterations, global_acc_mean, 
                                 color=color_global, alpha=0.6, s=8, marker='^', label='Global')
        ax_scatter_global.set_ylabel("Global Acceptance Fraction", color=color_global, fontsize=11)
        ax_scatter_global.tick_params(axis='y', labelcolor=color_global)
        
        ax_scatter_local.set_title("Acceptance vs Iteration (Training)", fontsize=12)
        
        # Combined legend
        lines1, labels1 = ax_scatter_local.get_legend_handles_labels()
        lines2, labels2 = ax_scatter_global.get_legend_handles_labels()
        ax_scatter_local.legend(lines1 + lines2, labels1 + labels2)
        
        # Middle row left: Vertical histogram of local iteration acceptance
        ax_hist_iter_local = fig.add_subplot(gs[1, 0])
        
        local_bins = np.linspace(local_acc_mean.min(), local_acc_mean.max(), 20)
        ax_hist_iter_local.hist(local_acc_mean, bins=local_bins, 
                                color=color_local, alpha=0.6, label='Local', density=True)
        ax_hist_iter_local.set_xlabel("Local Acceptance Fraction", fontsize=11)
        ax_hist_iter_local.set_ylabel("Density", fontsize=11)
        ax_hist_iter_local.set_title("Local: Acceptance Rate per Iteration", fontsize=12)
        ax_hist_iter_local.grid(alpha=0.3)

        # Middle row right: Vertical histogram of global iteration acceptance
        ax_hist_iter_global = fig.add_subplot(gs[1, 1])
        
        global_bins = np.linspace(global_acc_mean.min(), global_acc_mean.max(), 20)
        ax_hist_iter_global.hist(global_acc_mean, bins=global_bins, 
                                 color=color_global, alpha=0.6, label='Global', density=True)
        ax_hist_iter_global.set_xlabel("Global Acceptance Fraction", fontsize=11)
        ax_hist_iter_global.set_ylabel("Density", fontsize=11)
        ax_hist_iter_global.set_title("Global: Acceptance Rate per Iteration", fontsize=12)
        ax_hist_iter_global.grid(alpha=0.3)
        
        # Bottom row left: Vertical histogram of per-chain local acceptance
        ax_hist_chain_local = fig.add_subplot(gs[2, 0])
        
        # Mean over valid local steps (axis=1) to get per-chain acceptance
        local_acc_per_chain = np.mean(local_acc[:, local_valid_steps], axis=1)
        
        local_bins = np.linspace(local_acc_per_chain.min(), local_acc_per_chain.max(), 20)
        ax_hist_chain_local.hist(local_acc_per_chain, bins=local_bins, 
                                 color=color_local, alpha=0.6, label='Local', density=True)
        
        ax_hist_chain_local.set_xlabel("Local Acceptance Fraction", fontsize=11)
        ax_hist_chain_local.set_ylabel("Density", fontsize=11)
        ax_hist_chain_local.set_title("Local: Acceptance Rate per Chain", fontsize=12)
        ax_hist_chain_local.grid(alpha=0.3)
        
        # Bottom right: Vertical histogram of per-chain global acceptance
        ax_hist_chain_global = fig.add_subplot(gs[2, 1])
        
        # Mean over valid global steps (axis=1) to get per-chain acceptance
        global_acc_per_chain = np.mean(global_acc[:, global_valid_steps], axis=1)
        
        global_bins = np.linspace(global_acc_per_chain.min(), global_acc_per_chain.max(), 20)
        ax_hist_chain_global.hist(global_acc_per_chain, bins=global_bins, 
                                  color=color_global, alpha=0.6, label='Global', density=True)
        
        ax_hist_chain_global.set_xlabel("Global Acceptance Fraction", fontsize=11)
        ax_hist_chain_global.set_ylabel("Density", fontsize=11)
        ax_hist_chain_global.set_title("Global: Acceptance Rate per Chain", fontsize=12)
        ax_hist_chain_global.grid(alpha=0.3)
        
        plt.tight_layout()
        acc_plot_path = os.path.join(output_dir, "acceptance_training.jpg")
        plt.savefig(acc_plot_path)
        plt.close()
        print(f"Saved training acceptance plot to: {acc_plot_path}")
    except Exception as e:
        print(f"Warning: Could not generate training acceptance plots: {e}")

    try:
        # Plot chain samples vs NF model samples in sampling space
        
        # Get final chain samples (in sampling space, no transforms applied)
        chain_samples = chains.reshape(-1, prior.n_dims)
        
        # Sample from the trained NF model
        nf_model = jim.sampler.resources["model"]
        n_nf_samples = min(chain_samples.shape[0], 10000)  # Limit for plotting
        nf_samples = nf_model.sample(jax.random.PRNGKey(42), n_nf_samples)
        
        # Subsample chain samples for plotting if needed
        if chain_samples.shape[0] > n_nf_samples:
            subsample_idx = jax.random.choice(
                jax.random.PRNGKey(43), 
                jnp.arange(chain_samples.shape[0]), 
                shape=(n_nf_samples,), 
                replace=False
            )
            chain_samples_plot = chain_samples[subsample_idx]
        else:
            chain_samples_plot = chain_samples
        
        # Create corner plot comparing chain samples and NF samples

        # NF samples plotted first (background), then chain samples (foreground)
        fig = corner.corner(
            np.array(nf_samples),
            color=color_nf,
            alpha=0.6,
            plot_density=False,
            plot_datapoints=False,
            fill_contours=True,
            plot_contours=True,
            levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-4.5)),
            hist_kwargs={'alpha': 0.6, 'density': True, 'histtype': 'step'},
            contour_kwargs={'alpha': 0.4},
        )
        corner.corner(
            np.array(chain_samples_plot),
            fig=fig,
            labels=parameter_names,
            color=color_chain,
            levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-4.5)),
            plot_density=True,
            plot_datapoints=True,
            fill_contours=True,
            hist_kwargs={'alpha': 0.8, 'density': True},
            contour_kwargs={'alpha': 0.8},
        )
        
        # Add legend
        legend = [
            Patch(facecolor=color_chain, alpha=0.8, label='Production'),
            Patch(facecolor=color_nf, alpha=0.6, label='Normalizing Flow'),
        ]
        fig.legend(handles=legend, loc='upper right')
        
        nf_comparison_path = os.path.join(output_dir, "nf_comparison.jpg")
        fig.savefig(nf_comparison_path, dpi=150)
        plt.close(fig)
        print(f"Saved NF comparison plot to: {nf_comparison_path}")
    except Exception as e:
        print(f"Warning: Could not generate NF comparison plot: {e}")

    return
