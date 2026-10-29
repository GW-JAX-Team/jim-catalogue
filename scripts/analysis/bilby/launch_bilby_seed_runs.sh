#!/bin/bash
#
# Batch script to run bilby_pipe for multiple events with sampling seeds
# 177, 271, 314 and 409. Each config is bilby_configs/<event>_config.ini with
# only sampling-seed, outdir and scheduler-analysis-time changed. A running job
# holds its whole time limit against the CPU budget, so the analysis time limit
# is set per event from the seed-42 run's sampling time (time_limits.py).
#
# Usage: ./launch_bilby_seed_runs.sh [OPTIONS]
#
# Options:
#   --submit    Submit jobs to SLURM after generating DAG
#   --event     Only run a specific event (e.g., --event GW150914_095045)
#   --seed      Only run a specific seed (e.g., --seed 177)
#   --factor    Time limit per minute of seed-42 sampling time (default: 2.0)
#   --help      Show this help message
#
# Output: outdir/IMRPhenomXPHM/bilby_seed<seed>/<event>/

set -e  # Exit on error

SEEDS=(177 271 314 409)

SUBMIT_FLAG=""
SPECIFIC_EVENT=""
TIME_FACTOR=2.0

while [[ $# -gt 0 ]]; do
    case $1 in
        --submit)
            SUBMIT_FLAG="--submit"
            echo "Will submit jobs to SLURM after generating DAG"
            shift
            ;;
        --event|--seed|--factor)
            if [[ -z "$2" || "$2" == --* ]]; then
                echo "ERROR: $1 requires a value"
                exit 1
            fi
            case $1 in
                --event) SPECIFIC_EVENT="$2"; echo "Running only $SPECIFIC_EVENT" ;;
                --seed) SEEDS=("$2") ;;
                --factor) TIME_FACTOR="$2" ;;
            esac
            shift 2
            ;;
        --help)
            sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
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

if [[ -n "$SPECIFIC_EVENT" ]]; then
    EVENTS=("$SPECIFIC_EVENT")
else
    mapfile -t EVENTS < "scripts/data_preparation/event_list.txt"
fi
echo "${#EVENTS[@]} events x ${#SEEDS[@]} seeds"

declare -A TIME_LIMIT
while read -r EVENT LIMIT; do
    TIME_LIMIT[$EVENT]=$LIMIT
done < <(python scripts/analysis/bilby/time_limits.py "${EVENTS[@]}" --factor "$TIME_FACTOR")

for SEED in "${SEEDS[@]}"; do
    RUN_DIR="outdir/IMRPhenomXPHM/bilby_seed${SEED}"
    mkdir -p "$RUN_DIR/configs"

    for EVENT in "${EVENTS[@]}"; do
        echo ""
        echo "Processing $EVENT, seed $SEED..."
        echo "--------------------------------"

        BASE_CONFIG="bilby_configs/${EVENT}_config.ini"
        CONFIG_FILE="$RUN_DIR/configs/${EVENT}_config.ini"

        if [[ ! -f "$BASE_CONFIG" ]]; then
            echo "ERROR: Config file not found: $BASE_CONFIG"
            continue
        fi

        sed -e "s|^outdir = .*|outdir = $PROJECT_ROOT/$RUN_DIR/$EVENT/|" \
            -e "s|^sampling-seed = .*|sampling-seed = $SEED|" \
            -e "s|^scheduler-analysis-time = .*|scheduler-analysis-time = ${TIME_LIMIT[$EVENT]}|" \
            "$BASE_CONFIG" > "$CONFIG_FILE"

        if bilby_pipe "$CONFIG_FILE" $SUBMIT_FLAG; then
            echo "✓ Successfully processed $EVENT, seed $SEED"
        else
            echo "✗ Failed to process $EVENT, seed $SEED"
        fi
    done
done

echo ""
echo "================================"
echo "Batch processing complete!"
