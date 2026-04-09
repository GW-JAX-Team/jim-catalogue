# Jim Catalogue Analysis

## Quick Start

### Single Event

```bash
# Nested sampling
python run_sampler.py blackjax-ns-aw --event GW150914_095045 --run-id test

# Sequential Monte Carlo
python run_sampler.py blackjax-smc --event GW150914_095045 --run-id test

# flowMC
python run_sampler.py flowmc --event GW150914_095045 --run-id test
```

### Batch Processing (SLURM)

```bash
# Test mode (GW150914_095045 only)
bash submit.sh blackjax-ns-aw -t

# Production (all 150 events)
bash submit.sh blackjax-ns-aw

# Custom sampler/run
bash submit.sh flowmc -r my_run

# With custom waveform
bash submit.sh blackjax-ns-aw -w IMRPhenomXPHM -r my_run
```

**Usage:** `submit.sh <sampler> [-r run_id] [-w waveform] [-t]`

**Arguments:**
- `<sampler>`: Sampler to use - `blackjax-ns-aw`, `blackjax-smc`, or `flowmc` (required)

**Options:**
- `-r`: Run ID (default: test)
- `-w`: Waveform (default: IMRPhenomXPHM)
- `-t`: Test mode

## Configuration

### Sampler Settings

Edit sampler files directly:
- `samplers/blackjax_ns_aw.py`: `n_live`, `n_delete_frac`
- `samplers/blackjax_smc.py`: `n_particles`, `n_mcmc_steps_factor`, `target_ess`
- `samplers/flowmc.py`: `n_chains`, `n_local_steps`, etc.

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
- **blackjax-smc**: Sequential Monte Carlo with adaptive tempering
- **flowmc**: flowMC with normalizing flows

## More Information

- Technical details: `TECHNICAL_REFERENCE.md`
- Data preparation: `../data_preparation/`
