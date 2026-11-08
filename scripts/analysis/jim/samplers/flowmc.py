#!/usr/bin/env python3
"""flowMC sampler for jim-catalogue."""

import json
import os
import shutil
import traceback

import arviz as az
import flowMC
import jax
import jimgw
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from jimgw.core.jim import Jim
from jimgw.samplers.config import FlowMCConfig

from scripts.analysis.jim.event_config import WAVEFORMS_NEEDING_BATCHING


def run_flowmc(event_name, config, output_dir, seed=42):
    """Run flowMC sampling on a single event."""

    # Sampler configuration (edit these values directly to change settings)
    n_chains = 1000
    n_local_steps = 100
    n_global_steps = 1000
    n_training_loops = 20
    n_production_loops = 10
    n_epochs = 20

    # Step size scaling for all local samplers (applied per-parameter)
    step_size_scale = {
        "d_L": 1e2,
        "t_c": 1e-3,
        "t_det": 1e-3,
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
    # n_NFproposal_batch_size is computed from n_freq and chain_batch_size below, after the
    # likelihood is extracted.
    history_window = 100

    # Downsampling configuration
    downsample_size = 10000

    print(f"RUNNING: flowMC Sampling - {event_name}")

    # Extract configuration
    likelihood = config["likelihood"]
    prior = config["prior"]
    sample_transforms = config["sample_transforms"]
    likelihood_transforms = config["likelihood_transforms"]

    # Set chain_batch_size based on n_freq to avoid MALA kernel OOM without retries.
    n_freq = len(likelihood.frequencies)
    needs_batching = config["waveform_name"] in WAVEFORMS_NEEDING_BATCHING
    if needs_batching and n_freq > 100_000:
        chain_batch_size = 31
    elif needs_batching and n_freq > 50_000:
        chain_batch_size = 125
    else:
        chain_batch_size = n_chains

    # Set NFbatch so the NF proposal tensor stays within the XLA autotuner's scratch budget.
    _FIXED_NF_BATCH = 100  # non-XPHM NF proposal batch (tune for throughput vs. memory)
    if needs_batching:
        _NF_TENSOR_LIMIT = 2e9  # bytes, complex128 (16 bytes/element)
        n_NFproposal_batch_size = max(
            1,
            min(
                n_global_steps,
                int(_NF_TENSOR_LIMIT / (chain_batch_size * n_freq * 16)),
            ),
        )
    else:
        n_NFproposal_batch_size = min(n_global_steps, _FIXED_NF_BATCH)
    print(
        f"n_freq={n_freq} → chain_batch_size={chain_batch_size}, n_NFproposal_batch_size={n_NFproposal_batch_size}"
    )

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
    periodic = config["periodic"]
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
    os.makedirs(output_dir, exist_ok=True)
    _checkpoint_path = os.path.join(output_dir, "checkpoint.pkl")
    _batch_config_path = os.path.join(output_dir, "batch_config.json")

    if os.path.exists(_checkpoint_path) and os.path.exists(_batch_config_path):
        with open(_batch_config_path) as _f:
            _cached = json.load(_f)
        chain_batch_size = _cached["chain_batch_size"]
        n_NFproposal_batch_size = _cached["n_NFproposal_batch_size"]
        print(
            f"Resuming from checkpoint — restoring saved batch config: "
            f"chain_batch_size={chain_batch_size}, n_NFproposal_batch_size={n_NFproposal_batch_size}"
        )
        max_retries = 0  # Do not retry on resume; config must match the checkpoint.
    elif os.path.exists(_batch_config_path):
        # Batch sizes that ran in a reference run of this event (copied in by submit.sh -T): start
        # there so its OOM retries are not repeated; the retry loop still halves on OOM.
        with open(_batch_config_path) as _f:
            _reference = json.load(_f)
        chain_batch_size = _reference["chain_batch_size"]
        n_NFproposal_batch_size = _reference["n_NFproposal_batch_size"]
        print(
            f"Starting from the reference batch config: "
            f"chain_batch_size={chain_batch_size}, n_NFproposal_batch_size={n_NFproposal_batch_size}"
        )

    jim = None
    for retry_count in range(max_retries + 1):
        # Write the current config before attempting so a resumed run can restore it.
        with open(_batch_config_path, "w") as _f:
            json.dump(
                {
                    "chain_batch_size": chain_batch_size,
                    "n_NFproposal_batch_size": n_NFproposal_batch_size,
                },
                _f,
            )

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
            print(
                f"Starting flowMC sampling (chain_batch_size={chain_batch_size}, n_NFproposal_batch_size={n_NFproposal_batch_size})..."
            )
            jim.sample()
            break

        except Exception as e:
            if any(kw in str(e) for kw in oom_keywords):
                if retry_count >= max_retries:
                    print(f"\n{'=' * 70}")
                    print(f"OOM ERROR - Failed after {max_retries} retries")
                    print(
                        f"Final: chain_batch_size={chain_batch_size}, n_NFproposal_batch_size={n_NFproposal_batch_size}"
                    )
                    print(f"{'=' * 70}\n")
                    raise

                tb_str = traceback.format_exc()
                e_str = str(e)
                # XLA HLO errors never contain 'NF_proposal'.
                nf_oom = "NF_proposal" in tb_str or (
                    "closed_call/vmap(jit" in e_str
                    and "closed_call/while/body/closed_call" not in e_str
                )

                print(f"\n{'=' * 70}")
                print(
                    f"OOM ERROR ({'NF step' if nf_oom else 'MALA step'}) - Retry {retry_count + 1}/{max_retries}"
                )
                if nf_oom and n_NFproposal_batch_size > 1:
                    new_nf = max(1, n_NFproposal_batch_size // 2)
                    print(f"Halving n_NFproposal_batch_size: {n_NFproposal_batch_size} -> {new_nf}")
                    print(f"(chain_batch_size stays at {chain_batch_size})")
                    n_NFproposal_batch_size = new_nf
                else:
                    new_cb = max(1, chain_batch_size // 2)
                    print(f"Halving chain_batch_size: {chain_batch_size} -> {new_cb}")
                    chain_batch_size = new_cb
                print(f"{'=' * 70}\n")
                continue
            else:
                raise

    # Post-process and save results
    assert isinstance(jim, Jim)

    # Get diagnostics
    diagnostics = jim.get_diagnostics()
    total_time = diagnostics["sampling_time"]
    actual_training_loops = diagnostics["n_training_loops_actual"]
    print(f"Total time: {total_time // 60:.1f} minutes {total_time % 60:.1f} seconds")

    # Use the raw production chains for effective sample sizes.
    flowmc_resources = jim.sampler._flowmc_sampler.resources
    chains = np.array(flowmc_resources["positions_production"].data)  # (n_chains, n_steps, n_dims)
    n_samples_total = chains.shape[0] * chains.shape[1]

    # Get posterior samples (already backward-transformed to prior space) log_likelihood computed
    # as log_posterior - log_prior (avoids re-evaluating likelihood)
    samples = jim.get_samples(n_samples=downsample_size)
    logL = samples.pop("log_likelihood")
    samples["logL"] = logL

    # Save samples to CSV file
    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(samples)
    csv_output_file = os.path.join(output_dir, "samples.csv")
    df.to_csv(csv_output_file, index=False)

    # Compute per-parameter ESS from the full (non-downsampled) production chains
    ess_dict = {
        key: float(az.ess(np.array(chains[:, :, i]))) for i, key in enumerate(parameter_names)
    }

    # Save metadata to JSON file
    metadata = {
        "event_name": event_name,
        "sampler": "flowmc",
        "seed": seed,
        # Jim configuration
        "prior": prior.__repr__(),
        "sample_transforms": [transform.__repr__() for transform in sample_transforms],
        "likelihood_transforms": [transform.__repr__() for transform in likelihood_transforms],
        # Sampler configuration
        "n_chains": n_chains,
        "n_local_steps": n_local_steps,
        "n_global_steps": n_global_steps,
        "n_training_loops": n_training_loops,
        "n_training_loops_actual": actual_training_loops,
        "n_production_loops": n_production_loops,
        "n_epochs": n_epochs,
        "mala_step_size": np.array(mala_step_size).tolist(),
        "chain_batch_size": chain_batch_size,
        "rq_spline_hidden_units": rq_spline_hidden_units,
        "rq_spline_n_bins": rq_spline_n_bins,
        "rq_spline_n_layers": rq_spline_n_layers,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "n_max_examples": n_max_examples,
        "local_thinning": local_thinning,
        "global_thinning": global_thinning,
        "n_NFproposal_batch_size": n_NFproposal_batch_size,
        "history_window": history_window,
        "jimgw_version": jimgw.__version__,
        "flowmc_version": flowMC.__version__,
        "periodic_params": list(periodic.keys()) if periodic else [],
        "periodic_periods": {p: upper for p, (_, upper) in periodic.items()} if periodic else {},
        # Sampling results
        "sampling_time_minutes": total_time / 60,
        "n_samples_raw": n_samples_total,
        "n_samples_downsampled": len(df),
        "effective_sample_size": ess_dict,
        "n_likelihood_evaluations": diagnostics["n_likelihood_evaluations"],
    }

    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"Saved results to: {csv_output_file}")
    print(f"Generated {n_samples_total} samples ({len(df)} after downsampling)")

    shutil.rmtree(os.path.join(output_dir, "jax_cache"), ignore_errors=True)
