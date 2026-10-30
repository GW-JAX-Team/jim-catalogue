#!/bin/bash

# Submit jobs for jim-catalogue sampler
# Builds a pending-event list and submits a single SLURM array job, or with -T one
# array job per time limit (time_limits.py).

# Define usage
usage() {
    echo "Usage: $0 <sampler> [-r run_id] [-w waveform] [-t test_mode] [-m transform_mode] [-l likelihood_type] [-T reference_dir] [-f factor] [-n]"
    echo "  sampler               Sampler to use: blackjax-ns-aw, blackjax-nss, flowmc, or blackjax-smc (required)"
    echo "  -r run_id             Run identifier (default: test)"
    echo "  -w waveform           Waveform model (default: IMRPhenomXPHM)"
    echo "  -t test_mode          Test mode (default: 0)"
    echo "                        0: Full run (all events)"
    echo "                        1: Quick test with GW150914_095045"
    echo "                        2: Bilby runtime (50 events, rank 1-50)"
    echo "                        3: Bilby runtime (40 events, rank 51-90)"
    echo "                        4: Bilby runtime (30 events, rank 91-120)"
    echo "                        5: Bilby runtime (20 events, rank 121-140)"
    echo "                        6: Bilby runtime (8 events, rank 141-148)"
    echo "                        7: Bilby runtime (2 events, rank 149-150)"
    echo "                        <event>: Run a single named event (e.g. GW150914_095045)"
    echo "  -m transform_mode     Transform mode for NSS/flowMC (default: 0)"
    echo "                        NSS/flowMC can use different transform options (0, 5, 11-15); SMC ignores it"
    echo "  -l likelihood_type    Likelihood type (default: 0)"
    echo "                        0: Base likelihood"
    echo "                        1: Phase marginalized likelihood"
    echo "  -T reference_dir      Per-event time limits from this run's <event>/metadata.json"
    echo "                        (default: template.sh's walltime for every event); flowMC also"
    echo "                        starts from its <event>/batch_config.json (batch sizes that ran)"
    echo "  -f factor             Time limit per reference sampling minute, with -T (default: 2.0)"
    echo "  -n                    Dry run: build event list and generate array script, but do not submit"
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
WAVEFORM="IMRPhenomXPHM"
TEST_MODE=0
LIKELIHOOD_TYPE=0
TRANSFORM_MODE=0
REFERENCE_DIR=""
TIME_FACTOR=2.0
DRY_RUN=0

# Parse command line arguments
while getopts "r:w:t:m:l:T:f:n" opt; do
    case $opt in
        r) RUN_ID=$OPTARG ;;
        w) WAVEFORM=$OPTARG ;;
        t) TEST_MODE=$OPTARG ;;
        m) TRANSFORM_MODE=$OPTARG ;;
        l) LIKELIHOOD_TYPE=$OPTARG ;;
        T) REFERENCE_DIR=$(realpath "$OPTARG") ;;
        f) TIME_FACTOR=$OPTARG ;;
        n) DRY_RUN=1 ;;
        ?) usage ;;
    esac
done

# Validate test mode
if ! [[ "$TEST_MODE" =~ ^[0-7]$ ]] && ! [[ "$TEST_MODE" =~ ^GW[0-9]+ ]]; then
    echo "Error: Invalid test mode '$TEST_MODE'. Must be 0-7 or an event name (e.g. GW150914_095045)."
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

# Array template file
ARRAY_TEMPLATE_FILE="template.sh"
if [ ! -f "$ARRAY_TEMPLATE_FILE" ]; then
    echo "Error: Array template file $ARRAY_TEMPLATE_FILE not found!"
    exit 1
fi

# Get event list based on test mode
if [[ "$TEST_MODE" =~ ^GW ]]; then
    echo "Running single event: $TEST_MODE"
    EVENT_LIST="$TEST_MODE"
elif [ "$TEST_MODE" -eq 1 ]; then
    echo "Test mode 1: running GW150914_095045 only"
    EVENT_LIST="GW150914_095045"
elif [ "$TEST_MODE" -eq 2 ]; then
    echo "Test mode 2: Bilby runtime (50 events, rank 1-50)"
    EVENT_LIST="GW190413_134308 GW190421_213856 GW190521_030229 GW190602_175927 GW190620_030421 \
GW190701_203306 GW190706_222641 GW190719_215514 GW190731_140936 GW190803_022701 GW190805_211137 \
GW190910_112807 GW191230_180458 GW200128_022011 GW200216_220804 GW230601_224134 GW230608_205047 \
GW230609_064958 GW230630_125806 GW230704_212616 GW230707_124047 GW230708_230935 GW230709_122727 \
GW230726_002940 GW230803_033412 GW230806_204041 GW230814_061920 GW230819_171910 GW230820_212515 \
GW230824_033047 GW230825_041334 GW230831_015414 GW230922_040658 GW230928_215827 GW230930_110730 \
GW231001_140220 GW231004_232346 GW231005_021030 GW231028_153006 GW231029_111508 GW231102_071736 \
GW231118_071402 GW231119_075248 GW231127_165300 GW231206_233134 GW231213_111417 GW231223_032836 \
GW231230_170116 GW240104_164932 GW240107_013215"
elif [ "$TEST_MODE" -eq 3 ]; then
    echo "Test mode 3: Bilby runtime (40 events, rank 51-90)"
    EVENT_LIST="GW170823_131358 GW190413_052954 GW190503_185404 GW190513_205428 GW190519_153544 \
GW190521_074359 GW190527_092055 GW190727_060333 GW190828_063405 GW190929_012149 GW191109_010717 \
GW191127_050227 GW191222_033537 GW200112_155838 GW200208_130117 GW200209_085452 GW200219_094415 \
GW200224_222234 GW230606_004305 GW230628_231200 GW230704_021211 GW230708_053705 GW230805_034249 \
GW230811_032116 GW230911_195324 GW230914_111401 GW230920_071124 GW230922_020344 GW230924_124453 \
GW230927_043729 GW231005_091549 GW231008_142521 GW231113_122623 GW231123_135430 GW231129_081745 \
GW231206_233901 GW231221_135041 GW231226_101520 GW231231_154016 GW240109_050431"
elif [ "$TEST_MODE" -eq 4 ]; then
    echo "Test mode 4: Bilby runtime (30 events, rank 91-120)"
    EVENT_LIST="GW150914_095045 GW151012_095443 GW170104_101158 GW170814_103043 GW170818_022509 \
GW190408_181802 GW190512_180714 GW190517_055101 GW190630_185205 GW190828_065509 GW190915_235702 \
GW190925_232845 GW191215_223052 GW200225_060421 GW200302_015811 GW200311_115853 GW230605_065343 \
GW230624_113103 GW230702_185453 GW230706_104333 GW230712_090405 GW230723_101834 GW230814_230901 \
GW230919_215712 GW230927_153832 GW231014_040532 GW231108_125142 GW231110_040320 GW231114_043211 \
GW231118_005626"
elif [ "$TEST_MODE" -eq 5 ]; then
    echo "Test mode 5: Bilby runtime (20 events, rank 121-140)"
    EVENT_LIST="GW170608_020116 GW190412_053044 GW190707_093326 GW190708_232457 GW190725_174728 \
GW190728_064510 GW190930_133541 GW191103_012549 GW191129_134029 GW200129_065458 GW200316_215756 \
GW230630_234532 GW230729_082317 GW230731_215307 GW230904_051013 GW231018_233037 GW231020_142947 \
GW231104_133418 GW231113_200417 GW231223_202619"
elif [ "$TEST_MODE" -eq 6 ]; then
    echo "Test mode 6: Bilby runtime (8 events, rank 141-148)"
    EVENT_LIST="GW151226_033853 GW191105_143521 GW191204_171526 GW191216_213338 \
GW200202_154313 GW231118_090602 GW231223_075055 GW231224_024321"
elif [ "$TEST_MODE" -eq 7 ]; then
    echo "Test mode 7: Bilby runtime (2 events, rank 149-150)"
    EVENT_LIST="GW190924_021846 GW230627_015337"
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

echo "==============================="
echo "Jim Catalogue Job Submission"
echo "==============================="
echo "Sampler: $SAMPLER"
echo "Run ID: $RUN_ID"
echo "Waveform: $WAVEFORM"
echo "Output dir: $OUTDIR"
echo "Test mode: $TEST_MODE"
echo "Likelihood type: $LIKELIHOOD_TYPE (0=base, 1=phase marginalized)"
if [ "$SAMPLER" = "flowmc" ] || [ "$SAMPLER" = "blackjax-nss" ]; then
    echo "Transform mode: $TRANSFORM_MODE"
fi
echo "==============================="

# Build the list of pending events, skipping those already done
ARRAY_JOB_NAME="${SAMPLER}_${RUN_ID}"
# Tasks read their event from this file at run time, so it must be unique per submission
EVENTS_FILE="slurm_scripts/events_${WAVEFORM_DIR}_${ARRAY_JOB_NAME}_$(date +%Y%m%d_%H%M%S)_$$.txt"
LOG_DIR="$OUTDIR/$RUN_ID/slurm_logs"
mkdir -p "$LOG_DIR"

N_SKIPPED_DONE=0
N_BATCH_SEEDED=0
> "$EVENTS_FILE"

for EVENT in $EVENT_LIST; do
    EVENT_DIR="$OUTDIR/$RUN_ID/$EVENT"
    if [ -f "$EVENT_DIR/samples.csv" ] || [ -f "$EVENT_DIR/samples.npz" ]; then
        N_SKIPPED_DONE=$((N_SKIPPED_DONE + 1))
        continue
    fi
    mkdir -p "$EVENT_DIR"
    # flowMC starts from the batch sizes that ran in the reference run (memory only),
    # unless this run already wrote its own batch config.
    REFERENCE_BATCH="$REFERENCE_DIR/$EVENT/batch_config.json"
    if [ "$SAMPLER" = "flowmc" ] && [ -n "$REFERENCE_DIR" ] && [ -f "$REFERENCE_BATCH" ] \
        && [ ! -f "$EVENT_DIR/batch_config.json" ]; then
        cp "$REFERENCE_BATCH" "$EVENT_DIR/batch_config.json"
        N_BATCH_SEEDED=$((N_BATCH_SEEDED + 1))
    fi
    echo "$EVENT" >> "$EVENTS_FILE"
done

N_PENDING=$(wc -l < "$EVENTS_FILE")

if [ "$N_PENDING" -eq 0 ]; then
    echo "All events already done. Nothing to submit."
    rm "$EVENTS_FILE"
    echo "==============================="
    echo "Already done: $N_SKIPPED_DONE"
    echo "==============================="
    exit 0
fi

# Generate an array job script from the template:
# make_array_script <events file> <script> [time limit, default template.sh's]
make_array_script() {
    cp "$ARRAY_TEMPLATE_FILE" "$2"
    if [ -n "$3" ]; then
        sed -i "s|^#SBATCH --time=.*|#SBATCH --time=$3|" "$2"
    fi
    sed -i "s|{{{ARRAY_JOB_NAME}}}|$ARRAY_JOB_NAME|g" "$2"
    sed -i "s|{{{SAMPLER}}}|$SAMPLER|g" "$2"
    sed -i "s|{{{RUN_ID}}}|$RUN_ID|g" "$2"
    sed -i "s|{{{WAVEFORM}}}|$WAVEFORM|g" "$2"
    sed -i "s|{{{OUTDIR}}}|$OUTDIR|g" "$2"
    sed -i "s|{{{REPO_ROOT}}}|$REPO_ROOT|g" "$2"
    sed -i "s|{{{LOG_DIR}}}|$LOG_DIR|g" "$2"
    sed -i "s|{{{TRANSFORM_MODE}}}|$TRANSFORM_MODE|g" "$2"
    sed -i "s|{{{LIKELIHOOD_TYPE}}}|$LIKELIHOOD_TYPE|g" "$2"
    sed -i "s|{{{EVENTS_FILE}}}|$(realpath "$1")|g" "$2"
    sed -i "s|{{{N_EVENTS}}}|$(wc -l < "$1")|g" "$2"
    chmod +x "$2"
}

# A running job holds its whole time limit against the budget. With -T, events are
# grouped by their time limit (time_limits.py) and each group is one array job,
# longest limit first so the longest events start earliest; otherwise one array
# job takes every pending event with template.sh's walltime.
GROUP_FILES=()
GROUP_LIMITS=()
if [ -n "$REFERENCE_DIR" ]; then
    LIMITS_FILE="${EVENTS_FILE%.txt}_limits.txt"
    "$REPO_ROOT/.venv/bin/python" time_limits.py "$EVENTS_FILE" "$REFERENCE_DIR" "$LOG_DIR" \
        --factor "$TIME_FACTOR" > "$LIMITS_FILE" || exit 1
    for LIMIT in $(awk '{print $2}' "$LIMITS_FILE" | sort -ru); do
        GROUP_FILE="${EVENTS_FILE%.txt}_${LIMIT//:/}.txt"
        awk -v limit="$LIMIT" '$2 == limit {print $1}' "$LIMITS_FILE" > "$GROUP_FILE"
        GROUP_FILES+=("$GROUP_FILE")
        GROUP_LIMITS+=("$LIMIT")
    done
else
    GROUP_FILES=("$EVENTS_FILE")
    GROUP_LIMITS=("")
fi

echo "==============================="
echo "Submission summary"
echo "==============================="
echo "Already done:  $N_SKIPPED_DONE"
echo "Pending:       $N_PENDING tasks"
if [ -n "$REFERENCE_DIR" ] && [ "$SAMPLER" = "flowmc" ]; then
    echo "Batch configs: $N_BATCH_SEEDED copied from the reference run"
fi
echo "Events file:   $EVENTS_FILE"
ARRAY_SCRIPTS=()
for i in "${!GROUP_FILES[@]}"; do
    LIMIT="${GROUP_LIMITS[$i]}"
    GROUP_NAME=$(basename "${GROUP_FILES[$i]%.txt}")
    ARRAY_SCRIPT="slurm_scripts/array_${GROUP_NAME#events_}.sh"
    make_array_script "${GROUP_FILES[$i]}" "$ARRAY_SCRIPT" "$LIMIT"
    ARRAY_SCRIPTS+=("$ARRAY_SCRIPT")
    echo "Array script:  $ARRAY_SCRIPT ($(wc -l < "${GROUP_FILES[$i]}") tasks${LIMIT:+, time limit $LIMIT})"
done
if [ -n "$REFERENCE_DIR" ]; then
    echo "Reference:     $REFERENCE_DIR (factor $TIME_FACTOR)"
    echo "Sum of limits: $(awk '{split($2, t, ":"); s += t[1] + t[2] / 60} END {printf "%.1f", s}' "$LIMITS_FILE") GPU-hours"
fi

if [ "$DRY_RUN" -eq 1 ]; then
    echo "DRY RUN — not submitting. Run without -n to submit."
    echo "==============================="
    exit 0
fi

# Submit the array job(s)
for ARRAY_SCRIPT in "${ARRAY_SCRIPTS[@]}"; do
    SBATCH_OUTPUT=$(sbatch "$ARRAY_SCRIPT")
    echo "$SBATCH_OUTPUT"
    JOB_ID=$(echo "$SBATCH_OUTPUT" | awk '{print $NF}')
    echo "Submitted:     array job $JOB_ID ($ARRAY_SCRIPT)"
done
echo "==============================="
