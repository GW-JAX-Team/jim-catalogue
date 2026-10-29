# Bilby Analysis Scripts

Scripts for running bilby.

## Overview

This directory contains the `launch_bilby_runs.sh` script for batch submission of bilby_pipe jobs to SLURM. The script automates the process of running parameter estimation on multiple events from the jim-catalogue.

## Quick Start

```bash
# Run a specific event (e.g., GW150914)
./launch_bilby_runs.sh --event GW150914_095045

# Run a specific event and submit to SLURM
./launch_bilby_runs.sh --event GW150914_095045 --submit

# Run all events (150 events from event_list.txt)
./launch_bilby_runs.sh

# Run all events and submit to SLURM
./launch_bilby_runs.sh --submit

# Other waveforms and the phase-marginalized likelihood
./launch_bilby_runs.sh --waveform IMRPhenomXAS --submit
./launch_bilby_runs.sh --waveform IMRPhenomPv2 --submit
./launch_bilby_runs.sh --waveform IMRPhenomPv2 --phase-marginalization --submit

# IMRPhenomXPHM with sampling seeds 177, 271, 314 and 409
./launch_bilby_seed_runs.sh --submit
```

## Scripts

### `launch_bilby_runs.sh`

Batch script to run `bilby_pipe` for multiple events.

**Usage:**
```bash
./launch_bilby_runs.sh [OPTIONS]

Options:
  --submit                 Submit jobs to SLURM after generating DAG
  --event                  Only run a specific event (e.g., --event GW150914_095045)
  --waveform               Waveform approximant (default: IMRPhenomXPHM)
  --phase-marginalization  Use the phase-marginalized likelihood
  --help                   Show help message
```

The configs in `bilby_configs/` are for IMRPhenomXPHM. For other settings, a copy with only the waveform, phase marginalization and outdir changed is written to `<outdir>/configs/`; aligned-spin waveforms (IMRPhenomXAS, IMRPhenomXHM) replace the precessing spin priors by `chi_1` and `chi_2`, uniform in [-0.99, 0.99]. Runs go to `outdir/<waveform>[_PM]/bilby/<event>/`.

**Features:**
- Reads event list from `../../data_preparation/event_list.txt` (150 events)
- Automatically changes to project root for correct path resolution
- Activates bilby virtual environment (`/home/cng/.venv/bilby`)
- Supports running a specific event for testing or re-running individual analyses

**Path Resolution:**
The script changes to the project root (`/home/cng/projects/jim-catalogue`) before running `bilby_pipe`. This is critical because `bilby_pipe` needs to compute relative paths between the working directory and output directory. Running from the project root ensures all paths resolve correctly.

### `relaunch_failed_bilby_runs.sh`

Detects and relaunches events whose data generation failed (missing `_data_dump.pickle`).

**Usage:**
```bash
# Preview which events would be relaunched
./relaunch_failed_bilby_runs.sh --dry-run

# Relaunch all failed events and submit to SLURM
./relaunch_failed_bilby_runs.sh --submit
```

Scans all event output directories under `outdir/IMRPhenomXPHM/bilby/` and relaunches any event missing a data dump pickle, without touching events that completed successfully.

### `launch_bilby_seed_runs.sh`

Runs `bilby_pipe` for every event with sampling seeds 177, 271, 314 and 409.

**Usage:**
```bash
# Generate the DAG for one event and seed without submitting
./launch_bilby_seed_runs.sh --event GW150914_095045 --seed 177

# Run all events and seeds and submit to SLURM
./launch_bilby_seed_runs.sh --submit
```

Each config is `bilby_configs/<event>_config.ini` with only `sampling-seed` and `outdir` changed; it is written to `outdir/IMRPhenomXPHM/bilby_seed<seed>/configs/` and the run to `outdir/IMRPhenomXPHM/bilby_seed<seed>/<event>/`.

- [Data Preparation README](../../data_preparation/README.md) - For generating configs
