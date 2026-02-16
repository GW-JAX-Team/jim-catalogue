# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Important Developer Guidelines

- **Use logger**: do not use `print`, but instead call to a logger

## Project Overview

This is the **jim-catalogue** project, a gravitational wave parameter estimation pipeline for analyzing 150 BBH events from GWTC-2.1, GWTC-3, and GWTC-4.0 catalogs. The project uses JAX-based samplers (FlowMC, BlackJAX) via the `jimgw` library and compares results against LVK analyses and bilby.

## Key Commands

### Running Samplers

```bash
# Single event (from scripts/analysis/jim/)
python run_sampler.py blackjax-ns-aw --event GW150914_095045 --run-id test
python run_sampler.py blackjax-nss --event GW150914_095045 --run-id test
python run_sampler.py blackjax-smc --event GW150914_095045 --run-id test
python run_sampler.py flowmc --event GW150914_095045 --run-id test

# Batch processing via SLURM (from scripts/analysis/jim/)
bash submit.sh blackjax-ns-aw           # Production (150 events)
bash submit.sh blackjax-ns-aw -t        # Test mode (GW150914 only)
bash submit.sh flowmc -r custom_run     # Custom run ID
```

### Bilby Analysis

```bash
# From scripts/analysis/bilby/
./launch_bilby_runs.sh --event GW150914_095045        # Single event
./launch_bilby_runs.sh --event GW150914_095045 --submit  # Submit to SLURM
./launch_bilby_runs.sh --submit                        # All events
```

### Data Preparation

```bash
# From scripts/data_preparation/
bash download_lvk_data.sh       # Download LVK data from Zenodo
python extract_psd.py           # Extract PSDs from result files
python generate_configs.py      # Generate bilby config files
```

### Plotting

```bash
# From scripts/plotting/
python plot_bilby.py                                    # Compare bilby vs LVK
python plot_jim.py flowmc -e GW150914_095045           # Compare jim vs bilby
python plot_jim.py blackjax-ns-aw -r test              # Specific run ID
sbatch submit_plot.sh flowmc                           # Submit plot job to SLURM
```

## Architecture

### Directory Structure

- `scripts/data_preparation/`: Download and prepare LVK data, generate bilby configs
- `scripts/analysis/jim/`: JAX-based samplers (FlowMC, BlackJAX NS/SMC/NSS)
- `scripts/analysis/bilby/`: Bilby parameter estimation
- `scripts/plotting/`: Posterior comparison plots
- `bilby_configs/`: Generated bilby .ini files for 150 events
- `outdir/`: Analysis outputs organized as `<waveform>/<sampler>/<run_id>/<event>/`

### Sampler Architecture

The jim analysis pipeline (`scripts/analysis/jim/`) uses a modular configuration system:

1. **Configuration Loading** (`common_config.py`):
   - Loads bilby data dump pickles containing strain, PSD, priors, and metadata
   - Supports flexible reference frames (time: geocent/detector, sky: equatorial/detector frame)
   - Creates jimgw components: waveform, IFOs, prior, likelihood, transforms
   - JIT-compiles logprior and loglikelihood functions

2. **Parameter Spaces**:
   - **Prior space**: 15 parameters (M_c, q, spins, extrinsic, time/sky location)
   - **Sampling space**: Depends on sampler
     - Nested sampling: Unit cube [0,1]^15 with periodic wrapping
     - SMC: Prior space with periodic wrapping
     - FlowMC: Augmented 20D space (15 params + 5 Rayleigh periodic helpers)
   - **Likelihood space**: Applies transforms (spin→Cartesian, q→eta, frame conversions)

3. **Available Samplers** (`samplers/`):
   - `blackjax_ns_aw.py`: Nested sampling with acceptance walk kernel
   - `blackjax_nss.py`: Nested slice sampling
   - `blackjax_smc.py`: Sequential Monte Carlo with adaptive tempering
   - `flowmc.py`: FlowMC with normalizing flows
   - `flowmc_is.py`: FlowMC importance sampling

4. **Reference Frames**:
   - Time reference: `geocent` (t_c at Earth center) or `<detector>` (t_det at specific detector)
   - Sky reference: `sky` (ra, dec equatorial) or `<detectors>` (azimuth, zenith detector frame)
   - IFOs are reordered to match detector frame specifications
   - Transforms handle conversions between frames for likelihood evaluation

### Output Format

All samplers output to: `outdir/<waveform>/<sampler>/<run_id>/<event>/`
- `samples.csv`: Posterior samples (15 parameters + log-likelihood)
- `metadata.json`: Run metadata (timing, sampler settings, n_likelihood_evaluations)

### Data Files

- `scripts/data_preparation/event_list.txt`: 150 BBH events (excludes 4 problematic events)
- `scripts/data_preparation/events_deglitched.txt`: 21 events requiring deglitched frames
- LVK PE results: `data/LVK_PE_results/`
- PSDs: `data/psds/{event}/{detector}-psd.txt`
- Deglitched frames: `data/deglitched_frames/`

## Testing

No explicit test suite is present. For sampler validation:
- Run single event with known result (e.g., GW150914_095045)
- Use plotting scripts to compare against bilby/LVK
- Check JS divergence in `plots/IMRPhenomPv2/{sampler}/{run_id}/js_divergences.csv`
- Events "pass" if all parameter JSD ≤ 0.1

## Important Notes

### JAX Configuration
- All jim samplers require JAX with x64 enabled: `jax.config.update("jax_enable_x64", True)`
- This is set in `common_config.py` and sampler scripts

### Path Handling
- Bilby scripts must run from project root for correct path resolution
- Jim scripts use relative paths from script location to find repo root
- Output directories are created automatically

### SLURM Configuration
- Jim submit.sh: Uses template.sh, configurable partition/GPU/memory
- Bilby configs: Default 24 CPUs, 40GB RAM, 48hr on genoa partition
- Plotting: 16 cores, 28GB RAM, 2hr on rome partition

### Excluded Events
Four events excluded from event_list.txt:
- GW190814_211039: Uncertain NSBH/BBH classification
- GW170729_185629, GW170809_082821: Missing Virgo PSD
- GW190720_000836: V1 data contains NaN values

### Waveform
Default waveform is `IMRPhenomPv2` (RippleIMRPhenomPv2 in jimgw). Can be changed via `--waveform` argument.
