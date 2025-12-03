#!/bin/bash
#SBATCH --job-name={{{JOB_NAME}}}
#SBATCH --output={{{OUTDIR}}}/{{{RUN_ID}}}/{{{EVENT}}}/%x.out
#SBATCH --error={{{OUTDIR}}}/{{{RUN_ID}}}/{{{EVENT}}}/%x.err
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1

# Initialize environment
source ~/.venv/jim/bin/activate

# Print GPU info
nvidia-smi

# Run the sampler
if [ "{{{PERIODIC}}}" = "1" ]; then
    python run_sampler.py {{{SAMPLER}}} \
        --event {{{EVENT}}} \
        --run-id {{{RUN_ID}}} \
        --waveform {{{WAVEFORM}}} \
        --periodic \
        --local-sampler {{{KERNEL}}}
else
    python run_sampler.py {{{SAMPLER}}} \
        --event {{{EVENT}}} \
        --run-id {{{RUN_ID}}} \
        --waveform {{{WAVEFORM}}} \
        --local-sampler {{{KERNEL}}}
fi
