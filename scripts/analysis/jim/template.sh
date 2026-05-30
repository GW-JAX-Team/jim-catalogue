#!/bin/bash
#SBATCH --job-name={{{ARRAY_JOB_NAME}}}
#SBATCH --output={{{LOG_DIR}}}/%A_%a.out
#SBATCH --error={{{LOG_DIR}}}/%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --array=1-{{{N_EVENTS}}}

# Read the event name for this task from the events file
EVENT=$(sed -n "${SLURM_ARRAY_TASK_ID}p" {{{EVENTS_FILE}}})
EVENT_DIR="{{{OUTDIR}}}/{{{RUN_ID}}}/$EVENT"

echo "Array job $SLURM_ARRAY_JOB_ID, task $SLURM_ARRAY_TASK_ID: $EVENT"

# Skip if output already exists (safe against accidental double-submission)
if [ -f "$EVENT_DIR/samples.csv" ] || [ -f "$EVENT_DIR/samples.npz" ]; then
    echo "Output already exists for $EVENT, skipping"
    exit 0
fi

mkdir -p "$EVENT_DIR"

# Initialize environment
source ~/.venv/jim/bin/activate

# Print GPU info
nvidia-smi

# Use CUDA async allocator: avoids BFC fragmentation OOM when JAX's pool is large
export TF_GPU_ALLOCATOR=cuda_malloc_async

# Run the sampler
python run_sampler.py {{{SAMPLER}}} \
--event "$EVENT" \
--run-id {{{RUN_ID}}} \
--waveform {{{WAVEFORM}}} \
--transform-mode {{{TRANSFORM_MODE}}} \
--likelihood-type {{{LIKELIHOOD_TYPE}}}

# Move logs to event output directory
mv "{{{LOG_DIR}}}/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" "$EVENT_DIR/" 2>/dev/null || true
mv "{{{LOG_DIR}}}/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" "$EVENT_DIR/" 2>/dev/null || true

# Print GPU info
nvidia-smi
