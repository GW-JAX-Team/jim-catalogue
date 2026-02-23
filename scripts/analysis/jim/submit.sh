#!/bin/bash

# Submit jobs for jim-catalogue sampler
# Creates individual job scripts from template and submits them to SLURM

# Define usage
usage() {
    echo "Usage: $0 <sampler> [-r run_id] [-w waveform] [-t test_mode] [-m transform_mode] [-l likelihood_type]"
    echo "  sampler               Sampler to use: blackjax-ns-aw, blackjax-nss, flowmc, or blackjax-smc (required)"
    echo "  -r run_id             Run identifier (default: test)"
    echo "  -w waveform           Waveform model (default: IMRPhenomPv2)"
    echo "  -t test_mode          Test mode (default: 0)"
    echo "                        0: Full run (all events)"
    echo "                        1: Quick test with GW150914_095045"
    echo "                        2: GPU memory test with GW230627_015337"
    echo "                        3: Periodic boundary test (14 events)"
    echo "                        4: SMC debug (3 events)"
    echo "  -m transform_mode     Transform mode for SMC/NSS/flowMC (default: 0 for flowMC and SMC, 15 for NSS)"
    echo "                        SMC/NSS/flowMC can use different transform options (0, 5, 11-15)"
    echo "  -l likelihood_type    Likelihood type (default: 0)"
    echo "                        0: Base likelihood"
    echo "                        1: Phase marginalized likelihood"
    exit 1
}

# Check for required positional argument
if [ $# -eq 0 ]; then
    echo "Error: sampler argument is required"
    usage
fi

# Get sampler from first positional argument
SAMPLER="$1"
shift  # Remove first argument so getopts can process the rest

# Validate sampler
if ! [[ "$SAMPLER" =~ ^(blackjax-ns-aw|blackjax-nss|flowmc|blackjax-smc)$ ]]; then
    echo "Invalid sampler: $SAMPLER. Use blackjax-ns-aw, blackjax-nss, flowmc, or blackjax-smc."
    usage
fi

# Default configuration
RUN_ID="test"
WAVEFORM="IMRPhenomPv2"
TEST_MODE=0
LIKELIHOOD_TYPE=0

# Set transform mode default based on sampler
# BlackJAX SMC and NSS: default is 15
# flowMC and others: default is 0
if [ "$SAMPLER" = "blackjax-nss" ]; then
    TRANSFORM_MODE=15
else
TRANSFORM_MODE=0
fi

# Parse command line arguments
while getopts "r:w:t:m:l:" opt; do
    case $opt in
        r) RUN_ID=$OPTARG ;;
        w) WAVEFORM=$OPTARG ;;
        t) TEST_MODE=$OPTARG ;;
        m) TRANSFORM_MODE=$OPTARG ;;
        l) LIKELIHOOD_TYPE=$OPTARG ;;
        ?) usage ;;
    esac
done

# Validate test mode
if ! [[ "$TEST_MODE" =~ ^[0-4]$ ]]; then
    echo "Error: Invalid test mode '$TEST_MODE'. Must be 0, 1, 2, 3, or 4."
    usage
fi

# Validate transform mode
if ! [[ "$TRANSFORM_MODE" =~ ^[0-9]+$ ]]; then
    echo "Error: Invalid transform mode '$TRANSFORM_MODE'. Must be an integer."
    usage
fi

# Directory setup
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd $SCRIPT_DIR

# Create directories
mkdir -p slurm_scripts

# Template file
TEMPLATE_FILE="template.sh"
if [ ! -f "$TEMPLATE_FILE" ]; then
    echo "Error: Template file $TEMPLATE_FILE not found!"
    exit 1
fi

# Get event list based on test mode
if [ "$TEST_MODE" -eq 1 ]; then
    echo "Test mode 1: running GW150914_095045 only"
    EVENT_LIST="GW150914_095045"
elif [ "$TEST_MODE" -eq 2 ]; then
    echo "Test mode 2: GPU memory test with GW230627_015337"
    EVENT_LIST="GW230627_015337"
elif [ "$TEST_MODE" -eq 3 ]; then
    echo "Test mode 3: periodic boundary test (14 events)"
    EVENT_LIST="GW170818_022509 GW170823_131358 GW190513_205428 GW190519_153544 GW190620_030421 GW190630_185205 GW190706_222641 GW200128_022011 GW200219_094415 GW200311_115853 GW230606_004305 GW230704_021211 GW230824_033047 GW230922_040658"
elif [ "$TEST_MODE" -eq 4 ]; then
    echo "Test mode 4: SMC debug (3 events)"
    EVENT_LIST="GW150914_095045 GW191103_012549 GW200202_154313"
else
    echo "Getting full event list..."
    EVENT_LIST_FILE="$SCRIPT_DIR/../../data_preparation/event_list.txt"
    ALL_EVENTS=$(cat "$EVENT_LIST_FILE")
    EVENT_LIST=$(echo "$ALL_EVENTS" | tr '\n' ' ')
fi

# Output directory structure (repo root)
REPO_ROOT="$( cd "$SCRIPT_DIR/../../.." && pwd )"

# Adjust waveform directory name for phase marginalization
WAVEFORM_DIR="$WAVEFORM"
if [ "$LIKELIHOOD_TYPE" -eq 1 ]; then
    WAVEFORM_DIR="${WAVEFORM}_PM"
fi

OUTDIR="$REPO_ROOT/outdir/$WAVEFORM_DIR/$SAMPLER"

echo "=============================="
echo "Jim Catalogue Job Submission"
echo "=============================="
echo "Sampler: $SAMPLER"
echo "Run ID: $RUN_ID"
echo "Waveform: $WAVEFORM"
echo "Output dir: $OUTDIR"
echo "Test mode: $TEST_MODE"
echo "Likelihood type: $LIKELIHOOD_TYPE (0=base, 1=phase marginalized)"
if [ "$SAMPLER" = "flowmc" ] || [ "$SAMPLER" = "blackjax-smc" ] || [ "$SAMPLER" = "blackjax-nss" ]; then
    echo "Transform mode: $TRANSFORM_MODE"
fi
echo "============================="

# Counters
N_SUBMITTED=0
N_SKIPPED_DONE=0
N_SKIPPED_RUNNING=0

# Fetch all currently queued job names matching this sampler/run once
QUEUED_JOBS=$(squeue -u "$USER" --format="%j" --noheader 2>/dev/null | grep "_${SAMPLER}_${RUN_ID}$" || true)

# Submit jobs for each event
for EVENT in $EVENT_LIST; do
    # Create event-specific output directory with new structure: sampler/run_id/event
    EVENT_DIR="$OUTDIR/$RUN_ID/$EVENT"
    
    # Check if already completed
    if [ -f "$EVENT_DIR/samples.csv" ] || [ -f "$EVENT_DIR/samples.npz" ]; then
        echo "Skipping $EVENT: output already exists"
        N_SKIPPED_DONE=$((N_SKIPPED_DONE + 1))
        continue
    fi
    
    # Check if already running or pending in SLURM
    JOB_NAME="${EVENT}_${SAMPLER}_${RUN_ID}"
    if echo "$QUEUED_JOBS" | grep -qx "$JOB_NAME"; then
        echo "Skipping $EVENT: job already in queue"
        N_SKIPPED_RUNNING=$((N_SKIPPED_RUNNING + 1))
        continue
    fi
    
    # Create output directory
    mkdir -p "$EVENT_DIR"
    
    # Generate job script from template
    JOB_SCRIPT="slurm_scripts/submit_${JOB_NAME}.sh"
    cp "$TEMPLATE_FILE" "$JOB_SCRIPT"
    
    # Replace placeholders in template
    sed -i "s|{{{JOB_NAME}}}|$JOB_NAME|g" "$JOB_SCRIPT"
    sed -i "s|{{{EVENT}}}|$EVENT|g" "$JOB_SCRIPT"
    sed -i "s|{{{SAMPLER}}}|$SAMPLER|g" "$JOB_SCRIPT"
    sed -i "s|{{{RUN_ID}}}|$RUN_ID|g" "$JOB_SCRIPT"
    sed -i "s|{{{WAVEFORM}}}|$WAVEFORM|g" "$JOB_SCRIPT"
    sed -i "s|{{{OUTDIR}}}|$OUTDIR|g" "$JOB_SCRIPT"
    sed -i "s|{{{TRANSFORM_MODE}}}|$TRANSFORM_MODE|g" "$JOB_SCRIPT"
    sed -i "s|{{{LIKELIHOOD_TYPE}}}|$LIKELIHOOD_TYPE|g" "$JOB_SCRIPT"
    
    # Make executable
    chmod +x "$JOB_SCRIPT"
    
    # Submit job
    if sbatch "$JOB_SCRIPT"; then
        echo "Submitted job for $EVENT"
        N_SUBMITTED=$((N_SUBMITTED + 1))
    else
        echo "ERROR: sbatch failed for $EVENT"
    fi
done

N_TOTAL=$((N_SUBMITTED + N_SKIPPED_DONE + N_SKIPPED_RUNNING))
N_IN_QUEUE=$(squeue --format="%j" --noheader 2>/dev/null | grep -c "_${SAMPLER}_${RUN_ID}$" || true)
echo "=============================="
echo "Submission summary"
echo "=============================="
echo "Already done:     $N_SKIPPED_DONE"
echo "Already running:  $N_SKIPPED_RUNNING"
echo "Submitted:        $N_SUBMITTED"
echo "Total events:     $N_TOTAL"
echo ""
echo "In queue now:     $N_IN_QUEUE"
echo "=============================="
