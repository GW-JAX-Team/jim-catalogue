#!/usr/bin/env python3
"""
FlowMC sampler for jim-catalogue.
"""
import os
import json
import time
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import arviz as az

jax.config.update("jax_enable_x64", True)

from jimgw.core.jim import Jim


def run_flowmc(event_name, config, output_dir, seed=42):
    """Run FlowMC sampling on a single event."""
    
    # Sampler configuration (edit these values directly to change settings)
    n_chains = 1000
    n_local_steps = 100
    n_global_steps = 1000
    n_training_loops = 20
    n_production_loops = 10
    n_epochs = 20
    mala_step_size = 3e-3  # Will be multiplied by identity matrix and scaled based on mala_step_size_scale
    mala_step_size_scale = {
        'd_L': 1e2,
        't_c': 1e-2,
        't_det': 1e-2,
    }
    rq_spline_hidden_units = [128, 128]
    rq_spline_n_bins = 10
    rq_spline_n_layers = 8
    learning_rate = 1e-3
    batch_size = 10000
    n_max_examples = 30000
    n_NFproposal_batch_size = 100
    local_thinning = 1
    global_thinning = 1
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

    # Adjust mala step size
    mala_step_size_matrix = jnp.eye(prior.n_dims)

    parameter_names = prior.parameter_names
    for transform in sample_transforms:
        parameter_names = transform.propagate_name(parameter_names)

    for k, v in mala_step_size_scale.items():
        try:
            index = parameter_names.index(k)
            mala_step_size_matrix = mala_step_size_matrix.at[index, index].set(v)
        except ValueError:
            print(f"Skipping MALA step size scaling for parameter '{k}': not found in parameter names.")
            pass  # Parameter not in the list

    mala_step_size *= mala_step_size_matrix
    
    print(f"Chains: {n_chains}, Local steps: {n_local_steps}")
    print(f"Global steps: {n_global_steps}, Training loops: {n_training_loops}")
    print(f"Production loops: {n_production_loops}")
    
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
        mala_step_size=mala_step_size,
        rq_spline_hidden_units=rq_spline_hidden_units,
        rq_spline_n_bins=rq_spline_n_bins,
        rq_spline_n_layers=rq_spline_n_layers,
        learning_rate=learning_rate,
        batch_size=batch_size,
        n_max_examples=n_max_examples,
        n_NFproposal_batch_size=n_NFproposal_batch_size,
        local_thinning=local_thinning,
        global_thinning=global_thinning,
        n_temperatures=n_temperatures,
        verbose=True,
    )
    
    # Run sampling
    total_time_start = time.time()
    print("Starting FlowMC sampling...")
    
    jim.sample()
    
    total_time_end = time.time()
    total_time = total_time_end - total_time_start
    print(f"Total time: {(total_time)//60:.1f} minutes {(total_time)%60:.1f} seconds")
    
    # Post-process and save results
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
        # Sampler configuration
        'n_chains': n_chains,
        'n_local_steps': n_local_steps,
        'n_global_steps': n_global_steps,
        'n_training_loops': n_training_loops,
        'n_production_loops': n_production_loops,
        # Jim configuration
        'n_epochs': n_epochs,
        'mala_step_size': mala_step_size.diagonal().tolist() if isinstance(mala_step_size, jnp.ndarray) else mala_step_size,
        'rq_spline_hidden_units': rq_spline_hidden_units,
        'rq_spline_n_bins': rq_spline_n_bins,
        'rq_spline_n_layers': rq_spline_n_layers,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'n_max_examples': n_max_examples,
        'n_NFproposal_batch_size': n_NFproposal_batch_size,
        'local_thinning': local_thinning,
        'global_thinning': global_thinning,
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
        
        # Plot loss history
        loss_data = jim.sampler.resources["loss_buffer"].data
        plt.figure(figsize=(10, 8))
        plt.title("NF Training Loss")
        plt.plot(loss_data)
        plt.xlabel("Iteration")
        plt.xlim(0, None)
        plt.ylabel("Loss")
        plt.tight_layout()
        loss_plot_path = os.path.join(output_dir, "loss.jpg")
        plt.savefig(loss_plot_path)
        plt.close()
        print(f"Saved loss plot to: {loss_plot_path}")
        
        # Plot acceptance rates
        local_acc = jim.sampler.resources["local_accs_production"].data
        global_acc = jim.sampler.resources["global_accs_production"].data
        local_acc_mean = np.mean(local_acc, axis=0)
        global_acc_mean = np.mean(global_acc, axis=0)

        fig, ax1 = plt.subplots(figsize=(10, 6))
        iterations = np.arange(len(local_acc_mean))
        
        # Plot local acceptance on left y-axis
        local_mask = np.isfinite(local_acc_mean)
        line1 = ax1.plot(iterations[local_mask], local_acc_mean[local_mask], 
                 color='#0057e7', label='Local')
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Accepted Fraction (Local)")
        ax1.tick_params(axis='y', labelcolor='#0057e7')
        
        # Create second y-axis for global acceptance
        ax2 = ax1.twinx()
        global_mask = np.isfinite(global_acc_mean)
        line2 = ax2.plot(iterations[global_mask], global_acc_mean[global_mask], 
                 color='#008744', label='Global')
        ax2.set_ylabel("Accepted Fraction (Global)")
        ax2.tick_params(axis='y', labelcolor='#008744')
        
        plt.title("Acceptance")
        
        # Create combined legend
        ax1.legend(handles=[line1, line2], labels=['Local', 'Global'], loc='upper right')
        
        plt.tight_layout()
        acc_plot_path = os.path.join(output_dir, "acceptance.jpg")
        plt.savefig(acc_plot_path)
        plt.close()
        print(f"Saved acceptance plot to: {acc_plot_path}")
        
    except Exception as e:
        print(f"Warning: Could not generate plots: {e}")

    return
