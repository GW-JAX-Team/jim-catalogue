#!/bin/bash
#SBATCH --job-name=plot_jim
#SBATCH --partition=rome
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --mem=28G
#SBATCH --output=logs/plot_%j.out
#SBATCH --error=logs/plot_%j.err

# Ensure logs directory exists
mkdir -p logs

# Print job info
echo "Job started at $(date)"
echo "Running on node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"

# Initialize environment (the jim-catalogue project venv; submit from scripts/postprocessing)
source ../../.venv/bin/activate

# Run the plotting script
# Usage examples:
# - Plot all events for flowmc: python plot_jim.py flowmc
# - Plot specific event: python plot_jim.py flowmc --event GW150914_095045
# - Specify run ID: python plot_jim.py flowmc --run-id 20250101_120000

# Default: plot all events for the sampler specified as first argument
SAMPLER=${1:-flowmc}
python plot_jim.py $SAMPLER "${@:2}"

echo "Job finished at $(date)"
