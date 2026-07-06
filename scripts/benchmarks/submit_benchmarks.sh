#!/bin/bash -l
# Submit one GPU job per benchmark config, then a CPU postprocessing job for plots.
# Usage: bash scripts/benchmarks/submit_benchmarks.sh  (from repo root or anywhere)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$(dirname "${SCRIPT_DIR}")")"

PYTHON="${REPO_DIR}/.venv/bin/python"
RESULTS_DIR="${REPO_DIR}/outdir/benchmarks"
PLOTS_DIR="${REPO_DIR}/plots/benchmarks"
LOGS_DIR="${RESULTS_DIR}/logs"

mkdir -p "${RESULTS_DIR}" "${PLOTS_DIR}" "${LOGS_DIR}"

JOB_IDS=()

# ---------------------------------------------------------------------------
# Waveform benchmark: one job per (waveform, freq-key)
# ---------------------------------------------------------------------------

WAVEFORMS=("IMRPhenomPv2" "IMRPhenomXPHM" "IMRPhenomXAS")
FREQ_KEYS=("cheap" "median" "expensive")

declare -A WF_TIME=(
    ["IMRPhenomPv2"]="00:30:00"
    ["IMRPhenomXPHM"]="01:00:00"
    ["IMRPhenomXAS"]="00:30:00"
)

for WF in "${WAVEFORMS[@]}"; do
    for FK in "${FREQ_KEYS[@]}"; do
        JOB_NAME="bench-wf-${WF}-${FK}"
        JOB_ID=$(sbatch \
            --partition=gpu_h100 \
            --time="${WF_TIME[$WF]}" \
            --ntasks=1 \
            --gpus-per-task=1 \
            --job-name="${JOB_NAME}" \
            --output="${LOGS_DIR}/${JOB_NAME}-%j.out" \
            --error="${LOGS_DIR}/${JOB_NAME}-%j.err" \
            --parsable \
            --wrap="${PYTHON} ${SCRIPT_DIR}/batch_scaling_waveform.py \
                --waveform ${WF} \
                --freq-key ${FK} \
                --outdir ${RESULTS_DIR}")
        echo "Submitted waveform ${WF} / ${FK}: job ${JOB_ID}"
        JOB_IDS+=("${JOB_ID}")
    done
done

# ---------------------------------------------------------------------------
# Likelihood benchmark: one job per event-key
# ---------------------------------------------------------------------------

EVENT_KEYS=("cheap_xphm" "cheap_xas" "cheap_pv2" "cheap_pv2pm"
            "median_xphm" "median_xas" "median_pv2" "median_pv2pm"
            "expensive_xphm" "expensive_xas" "expensive_pv2" "expensive_pv2pm")

declare -A LH_TIME=(
    ["cheap_xphm"]="01:00:00"
    ["cheap_xas"]="00:30:00"
    ["cheap_pv2"]="00:30:00"
    ["cheap_pv2pm"]="00:30:00"
    ["median_xphm"]="01:00:00"
    ["median_xas"]="00:30:00"
    ["median_pv2"]="00:30:00"
    ["median_pv2pm"]="00:30:00"
    ["expensive_xphm"]="01:00:00"
    ["expensive_xas"]="00:30:00"
    ["expensive_pv2"]="00:30:00"
    ["expensive_pv2pm"]="00:30:00"
)

for EK in "${EVENT_KEYS[@]}"; do
    JOB_NAME="bench-lh-${EK}"
    JOB_ID=$(sbatch \
        --partition=gpu_h100 \
        --time="${LH_TIME[$EK]}" \
        --ntasks=1 \
        --gpus-per-task=1 \
        --job-name="${JOB_NAME}" \
        --output="${LOGS_DIR}/${JOB_NAME}-%j.out" \
        --error="${LOGS_DIR}/${JOB_NAME}-%j.err" \
        --parsable \
        --wrap="${PYTHON} ${SCRIPT_DIR}/batch_scaling_likelihood.py \
            --event-key ${EK} \
            --outdir ${RESULTS_DIR}")
    echo "Submitted likelihood ${EK}: job ${JOB_ID}"
    JOB_IDS+=("${JOB_ID}")
done

# ---------------------------------------------------------------------------
# Postprocessing: plot once all benchmark jobs finish
# ---------------------------------------------------------------------------

DEPENDENCY=$(IFS=:; echo "afterany:${JOB_IDS[*]}")

sbatch \
    --partition=rome \
    --time=00:05:00 \
    --ntasks=1 \
    --cpus-per-task=1 \
    --mem=4G \
    --dependency="${DEPENDENCY}" \
    --job-name="bench-plot" \
    --output="${LOGS_DIR}/bench-plot-%j.out" \
    --error="${LOGS_DIR}/bench-plot-%j.err" \
    --wrap="${PYTHON} ${SCRIPT_DIR}/plot_benchmarks.py \
        --results-dir ${RESULTS_DIR} \
        --plots-dir ${PLOTS_DIR}"

echo ""
echo "Postprocessing job submitted with dependency on: ${JOB_IDS[*]}"
echo "Results → ${RESULTS_DIR}"
echo "Plots   → ${PLOTS_DIR}"
