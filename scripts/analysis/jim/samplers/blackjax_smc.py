#!/usr/bin/env python3
"""BlackJAX adaptive persistent sampling SMC (Jim 0.6.0 defaults: t-pCN kernel in the latent space
of a normalizing flow trained afresh at each temperature).
"""

import json
import os
import shutil

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from jimgw.core.jim import Jim
from jimgw.samplers.config import BlackJAXSMCConfig

from scripts.analysis.jim.event_config import DEFAULT_OUTPUT_DIR, WAVEFORMS_NEEDING_BATCHING

# Checkpoints of running events go to scratch: each holds the padded persistent particle arrays
# (~0.6 GB for 15 parameters), too much to keep for many concurrent runs in $HOME.
_SCRATCH_SHARED = "/scratch-shared"


def checkpoint_dir_for(output_dir):
    """Scratch directory mirroring ``output_dir``; ``output_dir`` itself if there is no scratch."""
    if not os.path.isdir(_SCRATCH_SHARED):
        return output_dir
    relative = os.path.relpath(output_dir, DEFAULT_OUTPUT_DIR)
    return os.path.join(_SCRATCH_SHARED, os.environ["USER"], "jim-catalogue-checkpoints", relative)


def run_blackjax_smc(event_name, config, output_dir, seed=42):
    """Run BlackJAX adaptive persistent sampling SMC for a single event."""

    # Sampler configuration: everything not set here is Jim's default (see metadata.json).
    n_particles = 5_000
    checkpoint_interval = 1800.0  # Seconds between checkpoint writes

    print(f"RUNNING: BlackJAX Adaptive Persistent Sampling SMC - {event_name}")

    # Extract configuration
    prior = config["prior"]
    likelihood = config["likelihood"]
    sample_transforms = config["sample_transforms"]
    likelihood_transforms = config["likelihood_transforms"]
    periodic = config["periodic"]

    # Set batch_size to avoid BFC contiguous-block OOM.
    n_freq = len(likelihood.frequencies)
    _OOM_NFREQ = 80_000  # above this, even light waveforms OOM the full SMC vmap
    needs_batching = (config["waveform_name"] in WAVEFORMS_NEEDING_BATCHING) or (
        n_freq > _OOM_NFREQ
    )
    if needs_batching:
        _N_EFF_SMC = 1.886
        _BFC_SAFE_SMC = 0.8 * 1.69e9  # 80% of observed-failure allocation
        batch_size = max(1, min(n_particles, int(_BFC_SAFE_SMC / (n_freq * 16 * _N_EFF_SMC))))
        if batch_size >= n_particles:
            batch_size = 0  # no batching needed
    else:
        batch_size = 0  # full vmap

    checkpoint_dir = checkpoint_dir_for(output_dir)
    sampler_config = BlackJAXSMCConfig(
        n_particles=n_particles,
        batch_size=batch_size,
        checkpoint_dir=checkpoint_dir,
        checkpoint_interval=checkpoint_interval,
    )
    sampler_settings = sampler_config.model_dump(mode="json", exclude={"checkpoint_dir"})
    print(f"Sampler configuration: {sampler_settings}")
    print(f"n_freq={n_freq} → batch_size={batch_size or 'full vmap'}")
    print(f"Checkpoints: {checkpoint_dir}")

    jim = Jim(
        likelihood,
        prior,
        sample_transforms=sample_transforms,
        likelihood_transforms=likelihood_transforms,
        sampler_config=sampler_config,
        periodic=periodic,
        seed=seed,
    )

    print("Starting SMC sampling with adaptive temperature ladder...")
    jim.sample()

    diagnostics = jim.get_diagnostics()
    sampling_time = diagnostics["sampling_time"]
    steps = diagnostics["n_iterations"]
    logZ = diagnostics["log_Z"]
    logZ_err = diagnostics["log_Z_error"]
    n_likelihood_evaluations = diagnostics["n_likelihood_evaluations"]
    acceptance_history = diagnostics["acceptance_history"]
    rho_history = diagnostics["scale_history"]
    n_steps_history = diagnostics["n_steps_history"]
    training_loss_history = diagnostics["training_loss_history"]
    ess_history = diagnostics["ess_history"]
    tempering_param_history = diagnostics["tempering_schedule"]

    print(f"SMC sampling completed! Performed {steps} annealing steps.")
    print(f"Sampling time: {sampling_time // 60:.1f} minutes {sampling_time % 60:.1f} seconds")
    print(f"MCMC steps per annealing step: {list(map(int, n_steps_history))}")
    print(f"\nEvidence: log(Z) = {logZ:.2f} ± {logZ_err:.2f}")
    print(f"Likelihood evaluations: {n_likelihood_evaluations:,}")

    # Get posterior samples (already backward-transformed to prior space)
    print("\nExtracting posterior samples...")
    samples_dict = jim.get_samples()
    logL = samples_dict.pop("log_likelihood")

    df = pd.DataFrame(samples_dict)
    df["logL"] = logL

    # Persistent ESS at final temperature step
    effective_sample_size = float(ess_history[-1])
    print(f"Effective sample size (persistent ESS): {effective_sample_size:.1f}")

    # Save samples to CSV file
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "samples.csv")
    df.to_csv(output_file, index=False)

    # Save metadata to JSON file
    metadata = {
        "event_name": event_name,
        "sampler": "blackjax_smc",
        "seed": seed,
        # Jim configuration
        "prior": prior.__repr__(),
        "sample_transforms": [transform.__repr__() for transform in sample_transforms],
        "likelihood_transforms": [transform.__repr__() for transform in likelihood_transforms],
        # Periodic parameter handling
        "periodic_params": list(periodic.keys()) if periodic else [],
        "periodic_periods": {p: upper for p, (_, upper) in periodic.items()} if periodic else {},
        # Sampler configuration (Jim's BlackJAXSMCConfig, defaults included)
        "sampler_config": sampler_settings,
        "n_particles": n_particles,
        "target_ess_fraction": sampler_config.target_ess_fraction,
        "batch_size": batch_size,  # 0 = full vmap; >0 = lax.map sub-batch size
        # Sampling results
        "sampling_time_minutes": sampling_time / 60,
        "n_samples": len(df),
        "n_annealing_steps": steps,
        "n_mcmc_steps_total": int(sum(n_steps_history)),
        "logZ": logZ,
        "logZ_err": logZ_err,
        "effective_sample_size": effective_sample_size,
        "n_likelihood_evaluations": n_likelihood_evaluations,
    }

    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"Saved results to: {output_file}")

    diagnostics_df = pd.DataFrame(
        {
            "step": np.arange(steps),
            "temperature": np.asarray(tempering_param_history).flatten(),
            "ess": np.asarray(ess_history).flatten(),
            "acceptance_rate": np.asarray(acceptance_history).flatten(),
            "rho": np.asarray(rho_history).flatten(),
            "n_mcmc_steps": np.asarray(n_steps_history).flatten(),
            "final_flow_loss": np.asarray(training_loss_history)[:, -1].flatten(),
        }
    )
    diagnostics_df.to_csv(os.path.join(output_dir, "smc_diagnostics.csv"), index=False)

    # Jim removes the checkpoint and its JAX cache on completion; drop the empty directory.
    if checkpoint_dir != output_dir:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
    shutil.rmtree(os.path.join(output_dir, "jax_cache"), ignore_errors=True)

    return
