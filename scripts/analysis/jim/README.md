# Jim Catalogue Analysis

## Quick Start

### Single Event

```bash
# Nested sampling
python run_sampler.py blackjax-ns-aw --event GW150914_095045 --run-id test

# FlowMC
python run_sampler.py flowmc --event GW150914_095045 --run-id test
```

### Batch Processing (SLURM)

```bash
# Test mode (GW150914_095045 only)
bash submit.sh -t

# Production (all 150 events)
bash submit.sh

# Custom sampler/run
bash submit.sh -s flowmc -r my_run
```

**Options:**
- `-s`: Sampler (blackjax-ns-aw or flowmc, default: blackjax-ns-aw)
- `-r`: Run ID (default: production_YYYYMMDD)
- `-w`: Waveform (default: IMRPhenomPv2)
- `-t`: Test mode

## Configuration

### Sampler Settings

Edit sampler files directly:
- `samplers/blackjax_ns_aw.py`: `n_live`, `n_delete_frac`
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

- **blackjax-ns-aw**: Nested sampling with acceptance walk
- **flowmc**: FlowMC with normalizing flows

## More Information

- Technical details: `TECHNICAL_REFERENCE.md`
- Data preparation: `../data_preparation/`
