#!/bin/bash
#
# Batch script to run bilby_pipe for multiple events
#
# Usage: ./launch_bilby_runs.sh [OPTIONS]
#
# Options:
#   --submit    Submit jobs to SLURM after generating DAG
#   --test      Only run GW150914_095045 (for testing)
#   --help      Show this help message

set -e  # Exit on error

# Default values
SUBMIT_FLAG=""
TEST_MODE=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --submit)
            SUBMIT_FLAG="--submit"
            echo "Will submit jobs to SLURM after generating DAG"
            shift
            ;;
        --test)
            TEST_MODE=true
            echo "Running only GW150914_095045 (test mode)"
            shift
            ;;
        --help)
            echo "Usage: ./launch_bilby_runs.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --submit    Submit jobs to SLURM after generating DAG"
            echo "  --test      Only run GW150914_095045 (for testing)"
            echo "  --help      Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Activate bilby environment
source /home/cng/.venv/bilby/bin/activate

# Change to project root (important for bilby_pipe path resolution)
PROJECT_ROOT="/home/cng/projects/jim-catalogue"
cd "$PROJECT_ROOT"

echo "Working from: $(pwd)"
echo "================================"

# Load events from event_list.txt
EVENT_LIST_FILE="scripts/data_preparation/event_list.txt"

if [[ ! -f "$EVENT_LIST_FILE" ]]; then
    echo "ERROR: Event list file not found: $EVENT_LIST_FILE"
    exit 1
fi

# Read events into array
if [[ "$TEST_MODE" == true ]]; then
    EVENTS=("GW150914_095045")
    echo "Processing only GW150914_095045 (test mode)"
else
    mapfile -t EVENTS < "$EVENT_LIST_FILE"
    echo "Loaded ${#EVENTS[@]} events from $EVENT_LIST_FILE"
fi

# Process each event
for EVENT in "${EVENTS[@]}"; do
    echo ""
    echo "Processing $EVENT..."
    echo "--------------------------------"
    
    CONFIG_FILE="bilby_configs/${EVENT}_config.ini"
    
    if [[ ! -f "$CONFIG_FILE" ]]; then
        echo "ERROR: Config file not found: $CONFIG_FILE"
        continue
    fi
    
    # Run bilby_pipe from project root
    if bilby_pipe "$CONFIG_FILE" $SUBMIT_FLAG; then
        echo "✓ Successfully processed $EVENT"
    else
        echo "✗ Failed to process $EVENT"
    fi
    
    echo "--------------------------------"
done

echo ""
echo "================================"
echo "Batch processing complete!"
echo ""

echo "To submit all jobs, run the SLURM master scripts in each outdir"
