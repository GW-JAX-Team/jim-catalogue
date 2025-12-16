#!/bin/bash

# Submit jobs for jim-catalogue sampler
# Creates individual job scripts from template and submits them to SLURM

# Define usage
usage() {
    echo "Usage: $0 <sampler> [-r run_id] [-w waveform] [-t test_mode] [-m transform_mode] [-k kernel]"
    echo "  sampler               Sampler to use: blackjax-ns-aw, flowmc, or blackjax-smc (required)"
    echo "  -r run_id             Run identifier (default: test)"
    echo "  -w waveform           Waveform model (default: IMRPhenomPv2)"
    echo "  -t test_mode          Test mode (default: 0)"
    echo "                        0: Full run (all events)"
    echo "                        1: Quick test with GW150914_095045"
    echo "                        2: GPU memory test with GW230627_015337"
    echo "                        3: Periodic boundary test (16 events)"
    echo "  -m transform_mode     FlowMC only: transform mode (default: 0)"
    echo "  -k kernel             FlowMC only: local MCMC kernel (MALA, HMC, GRW, default: MALA)"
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
if ! [[ "$SAMPLER" =~ ^(blackjax-ns-aw|flowmc|blackjax-smc)$ ]]; then
    echo "Invalid sampler: $SAMPLER. Use blackjax-ns-aw, flowmc, or blackjax-smc."
    usage
fi

# Default configuration
RUN_ID="test"
WAVEFORM="IMRPhenomPv2"
TEST_MODE=0
TRANSFORM_MODE=0
KERNEL="MALA"

# Parse command line arguments
while getopts "r:w:t:m:k:" opt; do
    case $opt in
        r) RUN_ID=$OPTARG ;;
        w) WAVEFORM=$OPTARG ;;
        t) TEST_MODE=$OPTARG ;;
        m) TRANSFORM_MODE=$OPTARG ;;
        k) KERNEL=$OPTARG ;;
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

# Validate kernel (only relevant for flowmc)
if ! [[ "$KERNEL" =~ ^(MALA|HMC|GRW)$ ]]; then
    echo "Error: Invalid kernel '$KERNEL'. Must be MALA, HMC, or GRW."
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
    echo "Test mode 3: periodic boundary test (16 events)"
    EVENT_LIST="GW170818_022509 GW170823_131358 GW190513_205428 GW190519_153544 GW190620_030421 GW190630_185205 GW190706_222641 GW191129_134029 GW200128_022011 GW200219_094415 GW200311_115853 GW230606_004305 GW230704_021211 GW230824_033047 GW230922_040658 GW231110_040320"
else
    echo "Getting full event list..."
    EVENT_LIST_FILE="$SCRIPT_DIR/../../data_preparation/event_list.txt"
    EXCLUDED_FILE="$SCRIPT_DIR/temp_excluded_events.txt"
    
    # Get all events
    ALL_EVENTS=$(cat "$EVENT_LIST_FILE")
    
    # Get excluded events if file exists
    if [ -f "$EXCLUDED_FILE" ]; then
        EXCLUDED_EVENTS=$(cat "$EXCLUDED_FILE" | grep -v '^#' | grep -v '^$')
        echo "Found excluded events file. Excluding events:"
        echo "$EXCLUDED_EVENTS" | sed 's/^/  - /'
        
        # Filter out excluded events
        EVENT_LIST=$(echo "$ALL_EVENTS" | grep -v -F -f "$EXCLUDED_FILE" | tr '\n' ' ')
    else
        EVENT_LIST=$(echo "$ALL_EVENTS" | tr '\n' ' ')
    fi
fi

# Output directory structure (repo root)
REPO_ROOT="$( cd "$SCRIPT_DIR/../../.." && pwd )"
OUTDIR="$REPO_ROOT/outdir/$WAVEFORM/$SAMPLER"

echo "=============================="
echo "Jim Catalogue Job Submission"
echo "=============================="
echo "Sampler: $SAMPLER"
echo "Run ID: $RUN_ID"
echo "Waveform: $WAVEFORM"
echo "Output dir: $OUTDIR"
echo "Test mode: $TEST_MODE"
if [ "$SAMPLER" = "flowmc" ]; then
    echo "Transform mode: $TRANSFORM_MODE"
    echo "Kernel: $KERNEL"
fi
echo "=============================="

# Submit jobs for each event
for EVENT in $EVENT_LIST; do
    # Create event-specific output directory with new structure: sampler/run_id/event
    EVENT_DIR="$OUTDIR/$RUN_ID/$EVENT"
    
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
    sed -i "s|{{{OUTDIR}}}|$OUTDIR|g" "$JOB_SCRIPT"
    sed -i "s|{{{TRANSFORM_MODE}}}|$TRANSFORM_MODE|g" "$JOB_SCRIPT"
    sed -i "s|{{{KERNEL}}}|$KERNEL|g" "$JOB_SCRIPT"
    
    # Make executable
    chmod +x "$JOB_SCRIPT"
    
    # Submit job
    sbatch "$JOB_SCRIPT"
    
    echo "Submitted job for $EVENT"
done

echo "=============================="
echo "All jobs submitted!"
echo "=============================="
