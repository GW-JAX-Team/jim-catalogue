#!/usr/bin/env python3
"""
flowMC sampler for jim-catalogue.
"""
import os
import json
import shutil
import traceback
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import flowMC
import jimgw
import matplotlib.pyplot as plt
import arviz as az
import corner
from seaborn import color_palette
from matplotlib.patches import Patch

jax.config.update("jax_enable_x64", True)

from jimgw.core.jim import Jim
from jimgw.samplers.config import FlowMCConfig

from common_config import WAVEFORMS_NEEDING_BATCHING


def run_flowmc(event_name, config, output_dir, seed=42):
    """Run flowMC sampling on a single event.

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

    # MALA-specific settings
    mala_step_size_base = 1e-2  # Global factor, multiplied by step_size_scale

    checkpoint_interval = 3600.0  # Seconds between checkpoint writes (1 hour)

    # chain_batch_size is set by the n_freq lookup below after extracting the likelihood.
    rq_spline_hidden_units = [128, 128]
    rq_spline_n_bins = 10
    rq_spline_n_layers = 8
    learning_rate = 1e-3
    batch_size = 10000
    n_max_examples = 30000
    local_thinning = 1
    global_thinning = 100
    # n_NFproposal_batch_size is computed from n_freq and chain_batch_size below,
    # after the likelihood is extracted.
    history_window = 100

    # Downsampling configuration
    downsample_size = 10000

    print("=" * 70)
    print(f"RUNNING: flowMC Sampling - {event_name}")
    print("=" * 70)

    # Extract configuration
    likelihood = config['likelihood']
    prior = config['prior']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']

    # Set chain_batch_size based on n_freq to avoid MALA kernel OOM without retries.
    # Only the memory-heavy XPHM forward pass needs chain batching; lighter waveforms
    # (XHM, XAS, XP, Pv2) run the full vmap. Thresholds from observed failures across
    # the XPHM catalog on H100 (80 GB):
    #   n_freq > 100k (e.g. GW190924, GW230627): chain_batch=31
    #   n_freq >  50k (e.g. GW191105):           chain_batch=125
    #   otherwise:                                chain_batch=n_chains (full vmap)
    n_freq = len(likelihood.frequencies)
    needs_batching = config['waveform_name'] in WAVEFORMS_NEEDING_BATCHING
    if needs_batching and n_freq > 100_000:
        chain_batch_size = 31
    elif needs_batching and n_freq > 50_000:
        chain_batch_size = 125
    else:
        chain_batch_size = n_chains

    # Set NFbatch so the NF proposal tensor stays within the XLA autotuner's scratch budget.
    # The NF proposal step evaluates the likelihood over c128[chain_batch, n_NF, n_freq].
    # For XPHM the per-eval forward-pass intermediates are huge, so this output tensor must
    # be capped tightly. Empirical boundary on H100 (XPHM, cuda_async allocator):
    #   1.81 GiB raw tensor → OK  (chain_batch=31,  n_NF=64,  n_freq=57025)
    #   1.66 GiB raw tensor → OK  (chain_batch=7,   n_NF=130, n_freq=114049)
    #   3.56 GiB raw tensor → OOM (chain_batch=15,  n_NF=130, n_freq=114049)
    #   3.62 GiB raw tensor → OOM (chain_batch=62,  n_NF=64,  n_freq=57025)
    # Limit to 2 GiB: safe margin below the 3.56 GiB failure, above the 1.81 GiB success.
    #
    # Lighter waveforms (XHM, XAS, XP, Pv2) have small forward-pass intermediates, so the
    # XPHM-calibrated limit is far too conservative and would throttle throughput. Use a
    # fixed batch instead — high enough for good throughput, and the NF-OOM retry loop below
    # halves it for the rare very-high-n_freq event if it ever bites.
    _FIXED_NF_BATCH = 100  # non-XPHM NF proposal batch (tune for throughput vs. memory)
    if needs_batching:
        _NF_TENSOR_LIMIT = 2e9  # bytes, complex128 (16 bytes/element)
        n_NFproposal_batch_size = max(1, min(
            n_global_steps,
            int(_NF_TENSOR_LIMIT / (chain_batch_size * n_freq * 16)),
        ))
    else:
        n_NFproposal_batch_size = min(n_global_steps, _FIXED_NF_BATCH)
    print(f"n_freq={n_freq} → chain_batch_size={chain_batch_size}, n_NFproposal_batch_size={n_NFproposal_batch_size}")

    # Get parameter names in sampling space (after all transforms)
    parameter_names = list(prior.parameter_names)
    for transform in sample_transforms:
        parameter_names = list(transform.propagate_name(parameter_names))

    # Build step size scaling array from step_size_scale dict
    step_size_scale_array = np.ones(len(parameter_names))
    for k, v in step_size_scale.items():
        try:
            index = parameter_names.index(k)
            step_size_scale_array[index] = v
        except ValueError:
            print(f"Skipping step size scaling for parameter '{k}': not found in parameter names.")

    mala_step_size = mala_step_size_base * step_size_scale_array

    # Periodic boundary conditions for angular parameters
    periodic = config['periodic']
    print(f"Periodic parameters: {list(periodic.keys()) if periodic else []}")

    print(f"Chains: {n_chains}, Local steps: {n_local_steps}")
    print(f"Global steps: {n_global_steps}, Training loops: {n_training_loops}")
    print(f"Production loops: {n_production_loops}")

    max_retries = 5
    oom_keywords = (
        "RESOURCE_EXHAUSTED",
        "Out of memory",
        "Autotuning failed",
        "Failed to get configs",
    )

    # Checkpoint and batch-config sidecar paths.
    # The sidecar records which chain_batch_size / n_NFproposal_batch_size actually ran
    # (after any OOM retries), so a resumed job can restore them without re-running the
    # retry loop and wasting an hour of recompilation per OOM attempt.
    os.makedirs(output_dir, exist_ok=True)
    _checkpoint_path = os.path.join(output_dir, "checkpoint.pkl")
    _batch_config_path = os.path.join(output_dir, "batch_config.json")

    if os.path.exists(_checkpoint_path) and os.path.exists(_batch_config_path):
        with open(_batch_config_path) as _f:
            _cached = json.load(_f)
        chain_batch_size = _cached["chain_batch_size"]
        n_NFproposal_batch_size = _cached["n_NFproposal_batch_size"]
        print(f"Resuming from checkpoint — restoring saved batch config: "
              f"chain_batch_size={chain_batch_size}, n_NFproposal_batch_size={n_NFproposal_batch_size}")
        max_retries = 0  # Do not retry on resume; config must match the checkpoint.
    elif os.path.exists(_batch_config_path):
        # Batch sizes that ran in a reference run of this event (copied in by submit.sh -T):
        # start there so its OOM retries are not repeated; the retry loop still halves on OOM.
        with open(_batch_config_path) as _f:
            _reference = json.load(_f)
        chain_batch_size = _reference["chain_batch_size"]
        n_NFproposal_batch_size = _reference["n_NFproposal_batch_size"]
        print(f"Starting from the reference batch config: "
              f"chain_batch_size={chain_batch_size}, n_NFproposal_batch_size={n_NFproposal_batch_size}")

    jim = None
    for retry_count in range(max_retries + 1):
        # Write the current config before attempting so a resumed run can restore it.
        with open(_batch_config_path, 'w') as _f:
            json.dump({
                "chain_batch_size": chain_batch_size,
                "n_NFproposal_batch_size": n_NFproposal_batch_size,
            }, _f)

        jim = Jim(
            likelihood,
            prior,
            sampler_config=FlowMCConfig(
                n_chains=n_chains,
                n_local_steps=n_local_steps,
                n_global_steps=n_global_steps,
                n_training_loops=n_training_loops,
                n_production_loops=n_production_loops,
                n_epochs=n_epochs,
                local_kernel={"kernel": "MALA", "step_size": mala_step_size},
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
                checkpoint_dir=output_dir,
                checkpoint_interval=checkpoint_interval,
            ),
            sample_transforms=sample_transforms,
            likelihood_transforms=likelihood_transforms,
            periodic=periodic,
            seed=seed,
            verbose=True,
        )

        try:
            print(f"Starting flowMC sampling (chain_batch_size={chain_batch_size}, n_NFproposal_batch_size={n_NFproposal_batch_size})...")
            jim.sample()
            break

        except Exception as e:
            if any(kw in str(e) for kw in oom_keywords):
                if retry_count >= max_retries:
                    print(f"\n{'='*70}")
                    print(f"OOM ERROR - Failed after {max_retries} retries")
                    print(f"Final: chain_batch_size={chain_batch_size}, n_NFproposal_batch_size={n_NFproposal_batch_size}")
                    print(f"{'='*70}\n")
                    raise

                tb_str = traceback.format_exc()
                e_str = str(e)
                # XLA HLO errors never contain 'NF_proposal'. Distinguish by op_name pattern:
                # - NF proposal step: "...closed_call/vmap(jit(_where))..." (vmap after closed_call)
                # - MALA gradient step: "...closed_call/while/body/closed_call..." (nested while)
                nf_oom = (
                    'NF_proposal' in tb_str
                    or (
                        'closed_call/vmap(jit' in e_str
                        and 'closed_call/while/body/closed_call' not in e_str
                    )
                )

                print(f"\n{'='*70}")
                print(f"OOM ERROR ({'NF step' if nf_oom else 'MALA step'}) - Retry {retry_count + 1}/{max_retries}")
                if nf_oom and n_NFproposal_batch_size > 1:
                    new_nf = max(1, n_NFproposal_batch_size // 2)
                    print(f"Halving n_NFproposal_batch_size: {n_NFproposal_batch_size} -> {new_nf}")
                    print(f"(chain_batch_size stays at {chain_batch_size})")
                    n_NFproposal_batch_size = new_nf
                else:
                    new_cb = max(1, chain_batch_size // 2)
                    print(f"Halving chain_batch_size: {chain_batch_size} -> {new_cb}")
                    chain_batch_size = new_cb
                print(f"{'='*70}\n")
                continue
            else:
                raise

    # Post-process and save results
    assert isinstance(jim, Jim)

    # Get diagnostics
    diagnostics = jim.get_diagnostics()
    total_time = diagnostics['sampling_time']
    actual_training_loops = diagnostics['n_training_loops_actual']
    print(f"Total time: {total_time // 60:.1f} minutes {total_time % 60:.1f} seconds")

    # Access raw production chains for ESS, R-hat, and NF comparison plots
    flowmc_resources = jim.sampler._flowmc_sampler.resources
    chains = np.array(flowmc_resources["positions_production"].data)  # (n_chains, n_steps, n_dims)
    n_samples_total = chains.shape[0] * chains.shape[1]

    # Get posterior samples (already backward-transformed to prior space)
    # log_likelihood computed as log_posterior - log_prior (avoids re-evaluating likelihood)
    samples = jim.get_samples(n_samples=downsample_size)
    logL = samples.pop('log_likelihood')
    samples['logL'] = logL

    # Save samples to CSV file
    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(samples)
    csv_output_file = os.path.join(output_dir, "samples.csv")
    df.to_csv(csv_output_file, index=False)

    # Compute per-parameter ESS from the full (non-downsampled) production chains
    ess_dict = {
        key: float(az.ess(np.array(chains[:, :, i])))
        for i, key in enumerate(parameter_names)
    }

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
        'n_training_loops_actual': actual_training_loops,
        'n_production_loops': n_production_loops,
        'n_epochs': n_epochs,
        'mala_step_size': np.array(mala_step_size).tolist(),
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
        'jimgw_version': jimgw.__version__,
        'flowmc_version': flowMC.__version__,
        'periodic_params': list(periodic.keys()) if periodic else [],
        'periodic_periods': {p: upper for p, (_, upper) in periodic.items()} if periodic else {},
        # Sampling results
        'sampling_time_minutes': total_time / 60,
        'n_samples_raw': n_samples_total,
        'n_samples_downsampled': len(df),
        'effective_sample_size': ess_dict,
        'n_likelihood_evaluations': diagnostics['n_likelihood_evaluations'],
    }

    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)

    print(f"Saved results to: {csv_output_file}")
    print(f"Generated {n_samples_total} samples ({len(df)} after downsampling)")

    # Generate diagnostic plots (plotting time not counted in sample time)
    print("Generating diagnostic plots...")

    palette = color_palette("colorblind", n_colors=7)
    color_local = palette[0]  # Blue
    color_global = palette[2]  # Green
    color_chain = palette[5]  # Brown
    color_nf = palette[4]  # Purple

    try:
        # Plot R-hat evolution using raw production chains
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
        loss_data = diagnostics['training_loss_history']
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
        # Plot acceptance rates (production phase)
        local_acc = diagnostics['acceptance_production_local']
        global_acc = diagnostics['acceptance_production_global']

        local_valid_steps = np.isfinite(local_acc[0, :])
        global_valid_steps = np.isfinite(global_acc[0, :])

        local_acc_mean = np.mean(local_acc[:, local_valid_steps], axis=0)
        global_acc_mean = np.mean(global_acc[:, global_valid_steps], axis=0)

        fig = plt.figure(figsize=(14, 12))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.35, wspace=0.3)

        ax_scatter_local = fig.add_subplot(gs[0, :])

        local_iterations = np.where(local_valid_steps)[0]
        global_iterations = np.where(global_valid_steps)[0]

        ax_scatter_local.scatter(local_iterations, local_acc_mean,
                                color=color_local, alpha=0.6, s=8, marker='o', label='Local')
        ax_scatter_local.set_xlabel("Iteration", fontsize=11)
        ax_scatter_local.set_ylabel("Local Acceptance Fraction", color=color_local, fontsize=11)
        ax_scatter_local.tick_params(axis='y', labelcolor=color_local)
        ax_scatter_local.grid(alpha=0.3)

        ax_scatter_global = ax_scatter_local.twinx()
        ax_scatter_global.scatter(global_iterations, global_acc_mean,
                                 color=color_global, alpha=0.6, s=8, marker='^', label='Global')
        ax_scatter_global.set_ylabel("Global Acceptance Fraction", color=color_global, fontsize=11)
        ax_scatter_global.tick_params(axis='y', labelcolor=color_global)

        ax_scatter_local.set_title("Acceptance vs Iteration", fontsize=12)

        lines1, labels1 = ax_scatter_local.get_legend_handles_labels()
        lines2, labels2 = ax_scatter_global.get_legend_handles_labels()
        ax_scatter_local.legend(lines1 + lines2, labels1 + labels2)

        ax_hist_iter_local = fig.add_subplot(gs[1, 0])
        local_bins = np.linspace(local_acc_mean.min(), local_acc_mean.max(), 20)
        ax_hist_iter_local.hist(local_acc_mean, bins=local_bins,
                                color=color_local, alpha=0.6, label='Local', density=True)
        ax_hist_iter_local.set_xlabel("Local Acceptance Fraction", fontsize=11)
        ax_hist_iter_local.set_ylabel("Density", fontsize=11)
        ax_hist_iter_local.set_title("Local: Acceptance Rate per Iteration", fontsize=12)
        ax_hist_iter_local.grid(alpha=0.3)

        ax_hist_iter_global = fig.add_subplot(gs[1, 1])
        global_bins = np.linspace(global_acc_mean.min(), global_acc_mean.max(), 20)
        ax_hist_iter_global.hist(global_acc_mean, bins=global_bins,
                                 color=color_global, alpha=0.6, label='Global', density=True)
        ax_hist_iter_global.set_xlabel("Global Acceptance Fraction", fontsize=11)
        ax_hist_iter_global.set_ylabel("Density", fontsize=11)
        ax_hist_iter_global.set_title("Global: Acceptance Rate per Iteration", fontsize=12)
        ax_hist_iter_global.grid(alpha=0.3)

        ax_hist_chain_local = fig.add_subplot(gs[2, 0])
        local_acc_per_chain = np.mean(local_acc[:, local_valid_steps], axis=1)
        local_bins = np.linspace(local_acc_per_chain.min(), local_acc_per_chain.max(), 20)
        ax_hist_chain_local.hist(local_acc_per_chain, bins=local_bins,
                                 color=color_local, alpha=0.6, label='Local', density=True)
        ax_hist_chain_local.set_xlabel("Local Acceptance Fraction", fontsize=11)
        ax_hist_chain_local.set_ylabel("Density", fontsize=11)
        ax_hist_chain_local.set_title("Local: Acceptance Rate per Chain", fontsize=12)
        ax_hist_chain_local.grid(alpha=0.3)

        ax_hist_chain_global = fig.add_subplot(gs[2, 1])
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
        local_acc = diagnostics['acceptance_training_local']
        global_acc = diagnostics['acceptance_training_global']

        local_valid_steps = np.isfinite(local_acc[0, :])
        global_valid_steps = np.isfinite(global_acc[0, :])

        local_acc_mean = np.mean(local_acc[:, local_valid_steps], axis=0)
        global_acc_mean = np.mean(global_acc[:, global_valid_steps], axis=0)

        fig = plt.figure(figsize=(14, 12))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.35, wspace=0.3)

        ax_scatter_local = fig.add_subplot(gs[0, :])
        local_iterations = np.where(local_valid_steps)[0]
        global_iterations = np.where(global_valid_steps)[0]

        ax_scatter_local.scatter(local_iterations, local_acc_mean,
                                color=color_local, alpha=0.6, s=8, marker='o', label='Local')
        ax_scatter_local.set_xlabel("Iteration", fontsize=11)
        ax_scatter_local.set_ylabel("Local Acceptance Fraction", color=color_local, fontsize=11)
        ax_scatter_local.tick_params(axis='y', labelcolor=color_local)
        ax_scatter_local.grid(alpha=0.3)

        ax_scatter_global = ax_scatter_local.twinx()
        ax_scatter_global.scatter(global_iterations, global_acc_mean,
                                 color=color_global, alpha=0.6, s=8, marker='^', label='Global')
        ax_scatter_global.set_ylabel("Global Acceptance Fraction", color=color_global, fontsize=11)
        ax_scatter_global.tick_params(axis='y', labelcolor=color_global)
        ax_scatter_local.set_title("Acceptance vs Iteration (Training)", fontsize=12)

        lines1, labels1 = ax_scatter_local.get_legend_handles_labels()
        lines2, labels2 = ax_scatter_global.get_legend_handles_labels()
        ax_scatter_local.legend(lines1 + lines2, labels1 + labels2)

        ax_hist_iter_local = fig.add_subplot(gs[1, 0])
        local_bins = np.linspace(local_acc_mean.min(), local_acc_mean.max(), 20)
        ax_hist_iter_local.hist(local_acc_mean, bins=local_bins,
                                color=color_local, alpha=0.6, label='Local', density=True)
        ax_hist_iter_local.set_xlabel("Local Acceptance Fraction", fontsize=11)
        ax_hist_iter_local.set_ylabel("Density", fontsize=11)
        ax_hist_iter_local.set_title("Local: Acceptance Rate per Iteration", fontsize=12)
        ax_hist_iter_local.grid(alpha=0.3)

        ax_hist_iter_global = fig.add_subplot(gs[1, 1])
        global_bins = np.linspace(global_acc_mean.min(), global_acc_mean.max(), 20)
        ax_hist_iter_global.hist(global_acc_mean, bins=global_bins,
                                 color=color_global, alpha=0.6, label='Global', density=True)
        ax_hist_iter_global.set_xlabel("Global Acceptance Fraction", fontsize=11)
        ax_hist_iter_global.set_ylabel("Density", fontsize=11)
        ax_hist_iter_global.set_title("Global: Acceptance Rate per Iteration", fontsize=12)
        ax_hist_iter_global.grid(alpha=0.3)

        ax_hist_chain_local = fig.add_subplot(gs[2, 0])
        local_acc_per_chain = np.mean(local_acc[:, local_valid_steps], axis=1)
        local_bins = np.linspace(local_acc_per_chain.min(), local_acc_per_chain.max(), 20)
        ax_hist_chain_local.hist(local_acc_per_chain, bins=local_bins,
                                 color=color_local, alpha=0.6, label='Local', density=True)
        ax_hist_chain_local.set_xlabel("Local Acceptance Fraction", fontsize=11)
        ax_hist_chain_local.set_ylabel("Density", fontsize=11)
        ax_hist_chain_local.set_title("Local: Acceptance Rate per Chain", fontsize=12)
        ax_hist_chain_local.grid(alpha=0.3)

        ax_hist_chain_global = fig.add_subplot(gs[2, 1])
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
        chain_samples = chains.reshape(-1, len(parameter_names))

        nf_model = flowmc_resources["model"]
        n_nf_samples = min(chain_samples.shape[0], 10000)
        nf_samples = nf_model.sample(jax.random.key(42), n_nf_samples)

        if chain_samples.shape[0] > n_nf_samples:
            subsample_idx = jax.random.choice(
                jax.random.key(43),
                jnp.arange(chain_samples.shape[0]),
                shape=(n_nf_samples,),
                replace=False
            )
            chain_samples_plot = chain_samples[subsample_idx]
        else:
            chain_samples_plot = chain_samples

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

    shutil.rmtree(os.path.join(output_dir, "jax_cache"), ignore_errors=True)

    return
