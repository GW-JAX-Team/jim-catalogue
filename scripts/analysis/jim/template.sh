#!/bin/bash
#SBATCH --job-name={{{JOB_NAME}}}
#SBATCH --output={{{OUTPUT_PATH}}}/{{{RUN_ID}}}/{{{EVENT}}}/%x.out
#SBATCH --error={{{OUTPUT_PATH}}}/{{{RUN_ID}}}/{{{EVENT}}}/%x.err
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1

# Initialize environment
# source ~/.venv/jim/bin/activate
source /home/twouters2/projects/04_jim_catalogue/.venv/bin/activate

# Print GPU info
nvidia-smi

# Change to jim scripts directory
cd {{{REPO_ROOT}}}/scripts/analysis/jim

# Run the sampler
python run_sampler.py {{{SAMPLER}}} \
--event {{{EVENT}}} \
--run-id {{{RUN_ID}}} \
--waveform {{{WAVEFORM}}} \
--transform-mode {{{TRANSFORM_MODE}}} \
--likelihood-type {{{LIKELIHOOD_TYPE}}} \
--data-root {{{DATA_ROOT}}}
