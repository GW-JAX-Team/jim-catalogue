#!/usr/bin/env python3
"""
BlackJAX Adaptive Persistent Sampling SMC with adaptive temperature ladder.
"""
import os
import json
import shutil
from typing import Literal

import jax
import pandas as pd

jax.config.update("jax_enable_x64", True)

from jimgw.core.jim import Jim
from jimgw.samplers.config import BlackJAXSMCConfig, BlackJAXSMCGRWConfig

from common_config import WAVEFORMS_NEEDING_BATCHING


def run_blackjax_smc(event_name, config, output_dir, seed=42):
    """Run BlackJAX Adaptive Persistent Sampling SMC with adaptive temperature ladder for a single event."""

    # Sampler configuration (edit these values directly to change settings)
    n_particles = 5_000
    n_mcmc_steps_per_dim = 100
    target_ess = 10_000  # Absolute ESS target for convergence
    inner_kernel = "DE"  # "DE" (differential evolution) or "GRW" (adaptive-covariance random walk)
    initial_cov_scale = 0.5  # GRW only: initial covariance scaling for RW proposals
    target_acceptance_rate = 0.234  # GRW only: optimal acceptance rate
    scale_adaptation_gain = 3.0  # GRW only: gain for covariance scale adaptation (>1 for more aggressive)
    checkpoint_interval = 3600.0  # Seconds between checkpoint writes (1 hour)

    print("=" * 70)
    print(f"RUNNING: BlackJAX Adaptive Persistent Sampling SMC - {event_name}")
    print("=" * 70)

    # Extract configuration
    prior = config['prior']
    likelihood = config['likelihood']
    sample_transforms = config['sample_transforms']
    likelihood_transforms = config['likelihood_transforms']
    periodic = config['periodic']

    n_dims = len(prior.parameter_names)
    n_mcmc_steps = n_mcmc_steps_per_dim * n_dims

    # Set batch_size to avoid BFC contiguous-block OOM.
    # The memory-heavy XPHM forward pass always needs batching. Lighter waveforms
    # (XHM, XAS, XP, Pv2) run the full vmap EXCEPT on the very-high-n_freq events: SMC
    # vmaps all n_particles through the likelihood at once, and XAS was observed to OOM
    # on the two ~113k–114k n_freq events (GW190924, GW230627). The next-largest events
    # are ~57k and run fine full-vmap, so a threshold at 80k cleanly separates them.
    # Calibrated from: 2000 × 28353 × 16 × N_eff = 1.69 GiB OOM → N_eff = 1.886.
    # Use 80% of the observed failure allocation as safe target.
    n_freq = len(likelihood.frequencies)
    _OOM_NFREQ = 80_000  # above this, even light waveforms OOM the full SMC vmap
    needs_batching = (config['waveform_name'] in WAVEFORMS_NEEDING_BATCHING) or (n_freq > _OOM_NFREQ)
    if needs_batching:
        _N_EFF_SMC = 1.886
        _BFC_SAFE_SMC = 0.8 * 1.69e9  # 80% of observed-failure allocation
        batch_size = max(1, min(n_particles, int(_BFC_SAFE_SMC / (n_freq * 16 * _N_EFF_SMC))))
        if batch_size >= n_particles:
            batch_size = 0  # no batching needed
    else:
        batch_size = 0  # full vmap

    print(f"Configuration: {n_particles} particles, {n_mcmc_steps} MCMC steps per tempering stage")
    print(f"Adaptive temperature ladder with target ESS: {target_ess}")
    if inner_kernel == "DE":
        print("MCMC Kernel: differential-evolution move over the particle ensemble "
              "(BlackJAX NS acceptance-walk proposal)")
    else:
        print(f"MCMC Kernel: Gaussian Random Walk with adaptive covariance (target acceptance: {target_acceptance_rate})")
        print(f"Initial covariance scale: {initial_cov_scale}, adaptation gain: {scale_adaptation_gain}")
    print(f"n_freq={n_freq} → batch_size={batch_size or 'full vmap'}")

    # GRW-only settings are ignored (with a warning) when inner_kernel="DE", so
    # only build a non-default sub-config when GRW is actually selected.
    grw_config = (
        BlackJAXSMCGRWConfig(
            initial_cov_scale=initial_cov_scale,
            target_acceptance_rate=target_acceptance_rate,
            scale_adaptation_gain=scale_adaptation_gain,
        )
        if inner_kernel == "GRW"
        else BlackJAXSMCGRWConfig()
    )

    jim = Jim(
        likelihood,
        prior,
        sample_transforms=sample_transforms,
        likelihood_transforms=likelihood_transforms,
        sampler_config=BlackJAXSMCConfig(
            n_particles=n_particles,
            n_mcmc_steps_per_dim=n_mcmc_steps_per_dim,
            target_ess=target_ess,
            inner_kernel=inner_kernel,
            grw=grw_config,
            checkpoint_dir=output_dir,
            checkpoint_interval=checkpoint_interval,
            batch_size=batch_size,
        ),
        periodic=periodic,
        seed=seed,
    )

    print("Starting SMC sampling with adaptive temperature ladder...")
    jim.sample()

    diagnostics = jim.get_diagnostics()
    sampling_time = diagnostics['sampling_time']
    steps = diagnostics['n_iterations']
    logZ = diagnostics['log_Z']
    logZ_err = diagnostics['log_Z_error']
    n_likelihood_evaluations = diagnostics['n_likelihood_evaluations']
    acceptance_history = diagnostics['acceptance_history']
    ess_history = diagnostics['ess_history']
    tempering_param_history = diagnostics['tempering_schedule']
    cov_scale_history = diagnostics['cov_scale_history']
    final_cov_scale = float(cov_scale_history[-1]) if len(cov_scale_history) > 0 else initial_cov_scale

    print(f"SMC sampling completed! Performed {steps} annealing steps.")
    print(f"Sampling time: {sampling_time // 60:.1f} minutes {sampling_time % 60:.1f} seconds")
    if inner_kernel == "GRW":
        print(f"Final adaptive covariance scale: {final_cov_scale:.6f} (initial: {initial_cov_scale})")
    print(f"\nEvidence: log(Z) = {logZ:.2f} ± {logZ_err:.2f}")
    print(f"Likelihood evaluations: {n_likelihood_evaluations:,}")

    # Get posterior samples (already backward-transformed to prior space)
    print("\nExtracting posterior samples...")
    samples_dict = jim.get_samples()
    logL = samples_dict.pop('log_likelihood')

    df = pd.DataFrame(samples_dict)
    df['logL'] = logL

    # Persistent ESS at final temperature step
    effective_sample_size = float(ess_history[-1])
    print(f"Effective sample size (persistent ESS): {effective_sample_size:.1f}")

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
        'periodic_params': list(periodic.keys()) if periodic else [],
        'periodic_periods': {p: upper for p, (_, upper) in periodic.items()} if periodic else {},
        # Sampler configuration
        'n_particles': n_particles,
        'n_mcmc_steps': n_mcmc_steps,
        'target_ess': target_ess,
        'inner_kernel': inner_kernel,
        **({
            'initial_cov_scale': initial_cov_scale,
            'final_cov_scale': final_cov_scale,
            'target_acceptance_rate': target_acceptance_rate,
            'scale_adaptation_gain': scale_adaptation_gain,
        } if inner_kernel == "GRW" else {}),
        'batch_size': batch_size,  # 0 = full vmap; >0 = lax.map sub-batch size
        # Sampling results
        'sampling_time_minutes': sampling_time / 60,
        'n_samples': len(df),
        'n_annealing_steps': steps,
        'logZ': logZ,
        'logZ_err': logZ_err,
        'effective_sample_size': effective_sample_size,
        'n_likelihood_evaluations': n_likelihood_evaluations,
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

        palette = color_palette("colorblind", n_colors=7)

        tempering_param_np = np.array(tempering_param_history)
        ess_np = np.array(ess_history)
        acceptance_np = np.array(acceptance_history)
        steps_arr = np.arange(steps)

        n_plots = 4 if inner_kernel == "GRW" else 3
        fig, axes = plt.subplots(n_plots, 1, figsize=(10, 4 * n_plots))

        axes[0].plot(steps_arr, tempering_param_np, color=palette[1], linewidth=2, marker='o', markersize=4)
        axes[0].set_xlabel('Annealing Step', fontsize=11)
        axes[0].set_ylabel('Inverse Temperature', fontsize=11)
        axes[0].set_title('SMC Tempering Schedule', fontsize=12)
        axes[0].grid(alpha=0.3)
        axes[0].set_ylim([0, 1])

        axes[1].plot(steps_arr, ess_np, color=palette[2], linewidth=2, marker='s', markersize=4)
        axes[1].set_xlabel('Annealing Step', fontsize=11)
        axes[1].set_ylabel('Persistent ESS', fontsize=11)
        axes[1].set_title('Persistent Effective Sample Size', fontsize=12)
        axes[1].grid(alpha=0.3)

        axes[2].plot(steps_arr, acceptance_np, color=palette[0], linewidth=2, marker='^', markersize=4)
        axes[2].set_xlabel('Annealing Step', fontsize=11)
        axes[2].set_ylabel('Mean Acceptance Rate', fontsize=11)
        axes[2].grid(alpha=0.3)
        axes[2].set_ylim([0, 1])
        if inner_kernel == "GRW":
            axes[2].axhline(y=target_acceptance_rate, color='gray', linestyle='--', linewidth=1.5, label=f'Target ({target_acceptance_rate})')
            axes[2].set_title('RW Acceptance Rate per Annealing Step', fontsize=12)
            axes[2].legend(fontsize=10)

            scale_np = np.array(cov_scale_history)
            axes[3].plot(steps_arr, scale_np, color=palette[3], linewidth=2, marker='D', markersize=4)
            axes[3].axhline(y=initial_cov_scale, color='gray', linestyle='--', linewidth=1.5, label=f'Initial ({initial_cov_scale})')
            axes[3].set_xlabel('Annealing Step', fontsize=11)
            axes[3].set_ylabel('Covariance Scale', fontsize=11)
            axes[3].set_title('Adaptive Covariance Scale Factor', fontsize=12)
            axes[3].set_yscale('log')
            axes[3].legend(fontsize=10)
            axes[3].grid(alpha=0.3)
        else:
            axes[2].set_title('DE Acceptance Rate per Annealing Step', fontsize=12)

        plt.tight_layout()
        plot_file = os.path.join(output_dir, "smc_diagnostics.jpg")
        plt.savefig(plot_file, dpi=150)
        plt.close()
        print(f"Saved diagnostic plot to: {plot_file}")

        # Save diagnostic data to CSV for later analysis
        diagnostics_data = {
            'step': steps_arr.flatten(),
            'temperature': tempering_param_np.flatten(),
            'ess': ess_np.flatten(),
            'acceptance_rate': acceptance_np.flatten(),
        }
        if inner_kernel == "GRW":
            diagnostics_data['cov_scale'] = np.array(cov_scale_history).flatten()
        diagnostics_df = pd.DataFrame(diagnostics_data)
        diagnostics_file = os.path.join(output_dir, "smc_diagnostics.csv")
        diagnostics_df.to_csv(diagnostics_file, index=False)
        print(f"Saved diagnostic data to: {diagnostics_file}")

    except Exception as e:
        print(f"Warning: Could not generate diagnostic plots: {e}")

    shutil.rmtree(os.path.join(output_dir, "jax_cache"), ignore_errors=True)

    return
