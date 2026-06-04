#!/bin/bash
#
# Relaunch bilby runs where data dump is missing (failed data generation).
# Usage: ./relaunch_failed_bilby_runs.sh [--dry-run] [--submit]
#
# Options:
#   --dry-run   Print which events would be relaunched, without doing anything
#   --submit    Submit jobs to SLURM after regenerating DAG
#   --help      Show this help message

set -e

DRY_RUN=false
SUBMIT_FLAG=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run) DRY_RUN=true; shift ;;
        --submit)  SUBMIT_FLAG="--submit"; shift ;;
        --help)
            sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTDIR="/home/cng/projects/jim-catalogue/outdir/IMRPhenomXPHM/bilby"

failed=()
for event_dir in "$OUTDIR"/*/; do
    event=$(basename "$event_dir")
    if ! ls "$event_dir/data/"*"_data_dump.pickle" &>/dev/null; then
        failed+=("$event")
    fi
done

echo "Found ${#failed[@]} failed events (missing data dump):"
printf '  %s\n' "${failed[@]}"
echo ""

if $DRY_RUN; then
    echo "[dry-run] Would relaunch the above events."
    exit 0
fi

echo "Relaunching..."
for event in "${failed[@]}"; do
    echo ""
    echo ">>> $event"
    bash "$SCRIPT_DIR/launch_bilby_runs.sh" --event "$event" $SUBMIT_FLAG
done

echo ""
echo "Done. ${#failed[@]} events relaunched."
