# Bilby Analysis Scripts

Scripts for running bilby.

## Overview

This directory contains the `launch_bilby_runs.sh` script for batch submission of bilby_pipe jobs to SLURM. The script automates the process of running parameter estimation on multiple events from the jim-catalogue.

## Quick Start

```bash
# Test with single event (GW150914)
./launch_bilby_runs.sh --test

# Test with single event and submit to SLURM
./launch_bilby_runs.sh --test --submit

# Run all events (156 events from event_list.txt)
./launch_bilby_runs.sh

# Run all events and submit to SLURM
./launch_bilby_runs.sh --submit
```

## Scripts

### `launch_bilby_runs.sh`

Batch script to run `bilby_pipe` for multiple events.

**Usage:**
```bash
./launch_bilby_runs.sh [OPTIONS]

Options:
  --submit    Submit jobs to SLURM after generating DAG
  --test      Only run GW150914_095045 (for testing)
  --help      Show help message
```

**Features:**
- Reads event list from `../../data_preparation/event_list.txt` (156 events)
- Automatically changes to project root for correct path resolution
- Activates bilby virtual environment (`/home/cng/.venv/bilby`)
- Test mode for quick validation with GW150914

**Path Resolution:**
The script changes to the project root (`/home/cng/projects/jim-catalogue`) before running `bilby_pipe`. This is critical because `bilby_pipe` needs to compute relative paths between the working directory and output directory. Running from the project root ensures all paths resolve correctly.

- [Data Preparation README](../../data_preparation/README.md) - For generating configs
