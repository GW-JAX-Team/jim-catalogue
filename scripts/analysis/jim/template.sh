#!/bin/bash
#SBATCH --job-name={{{ARRAY_JOB_NAME}}}
#SBATCH --output={{{LOG_DIR}}}/%A_%a.out
#SBATCH --error={{{LOG_DIR}}}/%A_%a.err
#SBATCH --time=24:00:00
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

# Use CUDA async allocator to prevent BFC fragmentation OOM: XLA's BFC allocator
# accumulates fragmentation during JIT auto-tuning (many small alloc/free cycles),
# leaving no contiguous block for the ~3.4 GiB NS init vmap even when total free
# memory is sufficient. cuda_async uses CUDA's stream-ordered allocator which
# handles fragmentation internally and grows on demand up to the full GPU capacity.
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Redirecting stdout to a file (rather than a TTY) makes Python fully
# block-buffer instead of line-buffer, so print() output only shows up once
# the buffer fills or the process exits. Force unbuffered so logs stream live.
export PYTHONUNBUFFERED=1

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
