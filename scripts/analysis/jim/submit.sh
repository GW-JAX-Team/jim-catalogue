#!/bin/bash

# Submit jobs for jim-catalogue sampler
# Creates individual job scripts from template and submits them to SLURM

# Define usage
usage() {
    echo "Usage: $0 <sampler> [-r run_id] [-w waveform] [-t test_mode] [-m transform_mode] [-l likelihood_type]"
    echo "  sampler               Sampler to use: blackjax-ns-aw, blackjax-nss, flowmc, blackjax-smc, or blackjax-ps (required)"
    echo "  -r run_id             Run identifier (default: test)"
    echo "  -w waveform           Waveform model (default: IMRPhenomPv2)"
    echo "  -t test_mode          Test mode (default: 0)"
    echo "                        0: Full run (all events)"
    echo "                        1: Quick test with GW150914_095045"
    echo "                        2: GPU memory test with GW230627_015337"
    echo "                        3: Periodic boundary test (14 events)"
    echo "  -m transform_mode     FlowMC/BlackJAX SMC/NSS/PS: transform mode (default: 0 for FlowMC, 15 for BlackJAX SMC/NSS/PS)"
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
if ! [[ "$SAMPLER" =~ ^(blackjax-ns-aw|blackjax-nss|flowmc|blackjax-smc|blackjax-ps)$ ]]; then
    echo "Invalid sampler: $SAMPLER. Use blackjax-ns-aw, blackjax-nss, flowmc, blackjax-smc, or blackjax-ps."
    usage
fi

# Default configuration
RUN_ID="test"
WAVEFORM="IMRPhenomPv2"
TEST_MODE=0
LIKELIHOOD_TYPE=0

# Set transform mode default based on sampler
# BlackJAX SMC, NSS, and PS: default is 15
# FlowMC and others: default is 0
if [ "$SAMPLER" = "blackjax-smc" ] || [ "$SAMPLER" = "blackjax-nss" ] || [ "$SAMPLER" = "blackjax-ps" ]; then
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
if ! [[ "$TEST_MODE" =~ ^[0-3]$ ]]; then
    echo "Error: Invalid test mode '$TEST_MODE'. Must be 0, 1, 2, or 3."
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
else
    echo "Getting full event list..."
    EVENT_LIST_FILE="$SCRIPT_DIR/../../data_preparation/event_list.txt"
    ALL_EVENTS=$(cat "$EVENT_LIST_FILE")
    EVENT_LIST=$(echo "$ALL_EVENTS" | tr '\n' ' ')
fi

# Output directory structure
# OUTDIR: relative path for writing outputs
REPO_ROOT="$( cd "$SCRIPT_DIR/../../.." && pwd )"
OUTDIR="$REPO_ROOT/outdir"

# DATA_ROOT: absolute path where bilby data dumps are stored on cluster
DATA_ROOT="/projects/prjs1678/thomas/projects/jim-catalogue/outdir"

# Adjust waveform directory name for phase marginalization
WAVEFORM_DIR="$WAVEFORM"
if [ "$LIKELIHOOD_TYPE" -eq 1 ]; then
    WAVEFORM_DIR="${WAVEFORM}_PM"
fi

# Full output path for this run
OUTPUT_PATH="$OUTDIR/$WAVEFORM_DIR/$SAMPLER"

echo "=============================="
echo "Jim Catalogue Job Submission"
echo "=============================="
echo "Sampler: $SAMPLER"
echo "Run ID: $RUN_ID"
echo "Waveform: $WAVEFORM"
echo "Output dir: $OUTPUT_PATH"
echo "Data dir: $DATA_ROOT"
echo "Test mode: $TEST_MODE"
echo "Likelihood type: $LIKELIHOOD_TYPE (0=base, 1=phase marginalized)"
if [ "$SAMPLER" = "flowmc" ] || [ "$SAMPLER" = "blackjax-smc" ] || [ "$SAMPLER" = "blackjax-nss" ] || [ "$SAMPLER" = "blackjax-ps" ]; then
    echo "Transform mode: $TRANSFORM_MODE"
fi
echo "============================="

# Submit jobs for each event
for EVENT in $EVENT_LIST; do
    # Create event-specific output directory with new structure: sampler/run_id/event
    EVENT_DIR="$OUTPUT_PATH/$RUN_ID/$EVENT"

    # Check if already completed
    if [ -f "$EVENT_DIR/samples.csv" ] || [ -f "$EVENT_DIR/samples.npz" ]; then
        echo "Skipping $EVENT: output already exists"
        continue
    fi

    # Create output directory
    mkdir -p "$EVENT_DIR"

    # Job name
    JOB_NAME="${EVENT}_${SAMPLER}"

    # Generate job script from template
    JOB_SCRIPT="slurm_scripts/submit_${JOB_NAME}.sh"
    cp "$TEMPLATE_FILE" "$JOB_SCRIPT"

    # Replace placeholders in template
    sed -i "s|{{{JOB_NAME}}}|$JOB_NAME|g" "$JOB_SCRIPT"
    sed -i "s|{{{EVENT}}}|$EVENT|g" "$JOB_SCRIPT"
    sed -i "s|{{{SAMPLER}}}|$SAMPLER|g" "$JOB_SCRIPT"
    sed -i "s|{{{RUN_ID}}}|$RUN_ID|g" "$JOB_SCRIPT"
    sed -i "s|{{{WAVEFORM}}}|$WAVEFORM|g" "$JOB_SCRIPT"
    sed -i "s|{{{OUTPUT_PATH}}}|$OUTPUT_PATH|g" "$JOB_SCRIPT"
    sed -i "s|{{{DATA_ROOT}}}|$DATA_ROOT|g" "$JOB_SCRIPT"
    sed -i "s|{{{TRANSFORM_MODE}}}|$TRANSFORM_MODE|g" "$JOB_SCRIPT"
    sed -i "s|{{{LIKELIHOOD_TYPE}}}|$LIKELIHOOD_TYPE|g" "$JOB_SCRIPT"
    sed -i "s|{{{REPO_ROOT}}}|$REPO_ROOT|g" "$JOB_SCRIPT"
    
    # Make executable
    chmod +x "$JOB_SCRIPT"
    
    # Submit job
    sbatch "$JOB_SCRIPT"
    
    echo "Submitted job for $EVENT"
done

echo "=============================="
echo "All jobs submitted!"
echo "=============================="
