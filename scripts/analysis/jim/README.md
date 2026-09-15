# Jim Catalogue Analysis

## Quick Start

### Single Event

```bash
# Nested sampling
python run_sampler.py blackjax-ns-aw --event GW150914_095045 --run-id test

# Sequential Monte Carlo
python run_sampler.py blackjax-smc --event GW150914_095045 --run-id test

# Nested slice within Gibbs (block-Gibbs slice sampling)
python run_sampler.py blackjax-swig --event GW150914_095045 --run-id test

# flowMC
python run_sampler.py flowmc --event GW150914_095045 --run-id test
```

### Batch Processing (SLURM)

```bash
# Test mode (GW150914_095045 only)
bash submit.sh blackjax-ns-aw -t 1

# Production (all 150 events)
bash submit.sh blackjax-ns-aw

# Custom sampler/run
bash submit.sh flowmc -r my_run

# With custom waveform
bash submit.sh blackjax-ns-aw -w IMRPhenomXPHM -r my_run

# Dry run: build event list and generate array script without submitting
bash submit.sh blackjax-ns-aw -n

# Phase-marginalized likelihood
bash submit.sh blackjax-smc -l 1 -r my_pm_run
```

**Usage:** `submit.sh <sampler> [-r run_id] [-w waveform] [-t test_mode] [-m transform_mode] [-l likelihood_type] [-n]`

**Arguments:**
- `<sampler>`: Sampler to use - `blackjax-ns-aw`, `blackjax-nss`, `blackjax-swig`, `blackjax-smc`, or `flowmc` (required)

**Options:**
- `-r`: Run ID (default: `test`)
- `-w`: Waveform (default: `IMRPhenomXPHM`)
- `-t`: Test mode (default: `0`)
  - `0`: Full run (all 150 events)
  - `1`: Quick test with GW150914_095045 only
  - `2`–`7`: Bilby-runtime-ranked batches of 50/40/30/20/8/2 events
  - `<event>`: Single named event (e.g. `-t GW150914_095045`)
- `-m`: Transform mode for SMC/NSS/flowMC (default: `0`; blackjax-swig only supports `0`)
- `-l`: Likelihood type: `0`=base, `1`=phase marginalized (default: `0`)
- `-n`: Dry run — build event list and generate array script without submitting

## Configuration

### Sampler Settings

Edit sampler files directly to change parameters:
- `samplers/blackjax_ns_aw.py`: `n_live`, `n_target`, `max_mcmc`, `termination_dlogz`
- `samplers/blackjax_nss.py`: `n_live`, `termination_dlogz`
- `samplers/blackjax_swig.py`: `n_live`, `num_gibbs_sweeps`, `num_inner_steps_per_dim`, `termination_dlogz`, block partition (`_BLOCK_CATEGORIES`)
- `samplers/blackjax_smc.py`: `n_particles`, `n_mcmc_steps_per_dim`, `target_ess`, `initial_cov_scale`, `use_precondition`
- `samplers/flowmc.py`: `n_chains`, `n_local_steps`, `n_global_steps`, `n_training_loops`, `n_production_loops`

Note: `n_delete_frac` (NS-AW, NSS, SwiG) and `batch_size` (SMC, flowMC) are auto-computed based on the waveform and frequency resolution to avoid GPU OOM — do not set them manually.

### Cluster Resources

Edit `template.sh` SLURM directives:
- `--time`: Walltime
- `--mem`: Memory
- `--partition`: Partition
- `--gpus`: GPU count

## Output

```
outdir/<waveform>/<sampler>/<run_id>/<event>/
├── samples.csv
└── metadata.json
```

## Available Samplers

- **blackjax-ns-aw**: Nested sampling with acceptance walk kernel
- **blackjax-nss**: Nested sampling with slice sampling kernel
- **blackjax-swig**: Nested sampling with cache-aware block-Gibbs slice sampling (8 named parameter blocks: masses, spin1, spin2, inclination, time, distance, sky location, psi & phase)
- **blackjax-smc**: Sequential Monte Carlo with adaptive tempering and adaptive temperature ladder
- **flowmc**: flowMC with normalizing flows

## Utilities

### `check_runs.py`

Prints a status table of all sampler runs — which events are done, pending, or running in SLURM — for the configured samplers and run IDs. Edit `OUTDIR` and the `samplers` dict at the top of the file to match the waveform and active runs.

```bash
python check_runs.py
```

## More Information

- Technical details: `TECHNICAL_REFERENCE.md`
- Data preparation: `../data_preparation/`
