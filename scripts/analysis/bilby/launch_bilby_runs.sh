#!/bin/bash
#
# Batch script to run bilby_pipe for multiple events
#
# Usage: ./launch_bilby_runs.sh [OPTIONS]
#
# Options:
#   --submit                 Submit jobs to SLURM after generating DAG
#   --event                  Only run a specific event (e.g., --event GW150914_095045)
#   --waveform               Waveform approximant (default: IMRPhenomXPHM)
#   --phase-marginalization  Use the phase-marginalized likelihood
#   --help                   Show this help message
#
# The configs in bilby_configs/ are for IMRPhenomXPHM. For any other setting, a
# copy with the waveform, phase marginalization and outdir changed is written to
# <outdir>/configs/ and run instead. Aligned-spin waveforms (IMRPhenomXAS,
# IMRPhenomXHM) replace the six precessing spin priors by chi_1 and chi_2,
# uniform in [-0.99, 0.99].
#
# Output: outdir/<waveform>[_PM]/bilby/<event>/

set -e  # Exit on error

# Default values
SUBMIT_FLAG=""
SPECIFIC_EVENT=""
WAVEFORM="IMRPhenomXPHM"
PHASE_MARGINALIZATION=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --submit)
            SUBMIT_FLAG="--submit"
            echo "Will submit jobs to SLURM after generating DAG"
            shift
            ;;
        --event|--waveform)
            if [[ -z "$2" || "$2" == --* ]]; then
                echo "ERROR: $1 requires a value"
                exit 1
            fi
            case $1 in
                --event) SPECIFIC_EVENT="$2"; echo "Running only $SPECIFIC_EVENT" ;;
                --waveform) WAVEFORM="$2" ;;
            esac
            shift 2
            ;;
        --phase-marginalization)
            PHASE_MARGINALIZATION=true
            shift
            ;;
        --help)
            sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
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

# Output directory for this setting, as for the jim runs
WAVEFORM_DIR="$WAVEFORM"
$PHASE_MARGINALIZATION && WAVEFORM_DIR="${WAVEFORM}_PM"
RUN_DIR="outdir/$WAVEFORM_DIR/bilby"

DEFAULT_SETTING=false
if [[ "$WAVEFORM" == "IMRPhenomXPHM" ]] && ! $PHASE_MARGINALIZATION; then
    DEFAULT_SETTING=true
fi

case $WAVEFORM in
    IMRPhenomXAS|IMRPhenomXHM) ALIGNED_SPIN=true ;;
    *) ALIGNED_SPIN=false ;;
esac

echo "Waveform: $WAVEFORM, phase marginalization: $PHASE_MARGINALIZATION"
echo "Output: $RUN_DIR"

# Load events from event_list.txt
EVENT_LIST_FILE="scripts/data_preparation/event_list.txt"

if [[ ! -f "$EVENT_LIST_FILE" ]]; then
    echo "ERROR: Event list file not found: $EVENT_LIST_FILE"
    exit 1
fi

# Read events into array
if [[ -n "$SPECIFIC_EVENT" ]]; then
    EVENTS=("$SPECIFIC_EVENT")
    echo "Processing only $SPECIFIC_EVENT"
else
    mapfile -t EVENTS < "$EVENT_LIST_FILE"
    echo "Loaded ${#EVENTS[@]} events from $EVENT_LIST_FILE"
fi

$DEFAULT_SETTING || mkdir -p "$RUN_DIR/configs"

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

    # Write the config for this setting
    if ! $DEFAULT_SETTING; then
        SED_ARGS=(
            -e "s|^outdir = .*|outdir = $PROJECT_ROOT/$RUN_DIR/$EVENT/|"
            -e "s|^waveform-approximant = .*|waveform-approximant = $WAVEFORM|"
            -e "s|^phase-marginalization = .*|phase-marginalization = $([[ $PHASE_MARGINALIZATION == true ]] && echo True || echo False)|"
        )
        if $ALIGNED_SPIN; then
            SED_ARGS+=(
                -e "s|^  a_1 = .*|  chi_1 = Uniform(minimum=-0.99, maximum=0.99, name='chi_1', latex_label='\$\\\\\\\\chi_1\$', unit=None),|"
                -e "s|^  a_2 = .*|  chi_2 = Uniform(minimum=-0.99, maximum=0.99, name='chi_2', latex_label='\$\\\\\\\\chi_2\$', unit=None),|"
                -e "/^  \(tilt_1\|tilt_2\|phi_12\|phi_jl\) = /d"
            )
        fi
        BASE_CONFIG="$CONFIG_FILE"
        CONFIG_FILE="$RUN_DIR/configs/${EVENT}_config.ini"
        sed "${SED_ARGS[@]}" "$BASE_CONFIG" > "$CONFIG_FILE"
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
