#!/bin/bash
# Download catalogue PE results and deglitched frames for configs/event_list.txt.

set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: bash scripts/data/download_lvk_results.sh"
    echo "Download selected LVK PE results and deglitched frames."
    echo "Optional destinations: LVK_RESULTS_DIR and JIM_DATA_DIR."
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PE_RESULTS_DIR="${LVK_RESULTS_DIR:-$REPO_ROOT/LVK_PE_results}"
DATA_DIR="${JIM_DATA_DIR:-$REPO_ROOT/data}"
EVENT_LIST="$REPO_ROOT/configs/event_list.txt"

mkdir -p "$PE_RESULTS_DIR"
mkdir -p "$DATA_DIR"

if [ ! -f "$EVENT_LIST" ]; then
    echo "ERROR: event_list.txt not found at $EVENT_LIST"
    exit 1
fi

echo "Reading events from event_list.txt..."
mapfile -t EVENTS < "$EVENT_LIST"
echo "Found ${#EVENTS[@]} events in event_list.txt"

declare -A pe_datasets=(
    ["GWTC-2.1"]="10.5281/zenodo.6513631"
    ["GWTC-3"]="10.5281/zenodo.8177023"
    ["GWTC-4.0"]="10.5281/zenodo.17014085"
)

declare -A deglitch_datasets=(
    ["GWTC-2.1"]="10.5281/zenodo.6477076"
    ["GWTC-3"]="10.5281/zenodo.5546680"
    ["GWTC-4.0"]="10.5281/zenodo.16857060"
)

event_in_list() {
    local event="$1"
    for e in "${EVENTS[@]}"; do
        if [[ "$e" == "$event" ]]; then
            return 0
        fi
    done
    return 1
}

download_pe_results() {
    echo ""
    echo "DOWNLOADING PE RESULT FILES"
    
    for label in "${!pe_datasets[@]}"; do
        doi="${pe_datasets[$label]}"
        target_dir="$PE_RESULTS_DIR/$label"
        
        echo ""
        echo "Processing $label PE results"
        echo "DOI: $doi"
        echo "Target directory: $target_dir"
        
        mkdir -p "$target_dir"
        
        # Download md5sums.txt to check what files are available
        cd "$target_dir"
        echo "Fetching file list from Zenodo..."
        
        rm -f md5sums.txt
        
        # Use -m flag to create md5sums.txt without downloading files
        zenodo_get -m "$doi" > /dev/null 2>&1 || true
        
        if [ ! -f "md5sums.txt" ]; then
            echo "WARNING: Could not fetch file list for $label, skipping..."
            cd "$SCRIPT_DIR"
            continue
        fi
        
        # Count files to download
        downloaded=0
        skipped=0
        total=0
        
        # Process each event
        for event in "${EVENTS[@]}"; do
            # Skip empty lines
            [[ -z "$event" ]] && continue
            
            # Construct expected filename based on catalog
            if [ "$label" == "GWTC-2.1" ] || [ "$label" == "GWTC-3" ]; then
                # Pattern: IGWN-GWTC*-v2-{event}_PEDataRelease_mixed_nocosmo.h5
                if [ "$label" == "GWTC-2.1" ]; then
                    filename="IGWN-GWTC2p1-v2-${event}_PEDataRelease_mixed_nocosmo.h5"
                else
                    filename="IGWN-GWTC3p0-v2-${event}_PEDataRelease_mixed_nocosmo.h5"
                fi
            elif [ "$label" == "GWTC-4.0" ]; then
                # Pattern: IGWN-GWTC4p0-*-{event}-combined_PEDataRelease.hdf5
                filename="IGWN-GWTC4p0-1a206db3d_721-${event}-combined_PEDataRelease.hdf5"
            else
                continue
            fi
            
            if ! grep -q "$filename" md5sums.txt 2>/dev/null; then
                # File not in this catalog (event might be in different catalog)
                continue
            fi
            
            total=$((total + 1))
            
            if [ -f "$filename" ]; then
                echo "  [SKIP] $event (already downloaded)"
                skipped=$((skipped + 1))
            else
                echo "  [DOWNLOAD] $event"
                zenodo_get -g "$filename" "$doi"
                downloaded=$((downloaded + 1))
            fi
        done
        
        cd "$SCRIPT_DIR"
        
        echo ""
        echo "$label Summary: $total events found, $downloaded downloaded, $skipped skipped"
    done
}

# Specific deglitched frames needed for 21 BBH events (avoiding 6 non-BBH events)
# Mapped by matching event trigger times to frame GPS time windows
# Zenodo documentation: https://zenodo.org/records/6477076, 5546680, 16857060

# GWTC-2.1: 5 L1 frames for 5 O2 BBH events (excluding GW190425_081805, GW190514_065416 - BNS)
declare -a GWTC21_FRAMES=(
    "L-L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1239195648-4096.gwf"  # GW190413_134308
    "L-L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1240944640-4096.gwf"  # GW190503_185404
    "L-L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1241812992-4096.gwf"  # GW190513_205428
    "L-L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1246048256-4096.gwf"  # GW190701_203306
    "L-L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1253322752-4096.gwf"  # GW190924_021846
)

# GWTC-3: 5 frames for 4 O3a BBH events 
# Excluding: GW191113_071753, GW191219_163120 (NSBH), GW200105_162426, GW200115_042309 (BNS)
declare -a GWTC3_FRAMES=(
    "V-V1Online_T1700406_v4-1256998000-2000.gwf"                   # GW191105_143521 (V1)
    "H-H1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1257296641-3327.gwf"  # GW191109_010717 (H1, non-standard duration)
    "L-L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1257295872-4096.gwf"  # GW191109_010717 (L1)
    "H-H1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1258864640-4096.gwf"  # GW191127_050227 (H1)
    "L-L1_HOFT_CLEAN_SUB60HZ_C01_P1800169_v4-1264314068-4096.gwf"  # GW200129_065458 (L1, linear subtraction)
)

# GWTC-4.0: 12 frames for 12 O3b BBH events (from Zenodo documentation table)
declare -a GWTC4_FRAMES=(
    "H-H1_HOFT_C00_BAYESWAVE_S00-1370046464-4096.gwf"      # GW230606_004305
    "H-H1_HOFT_C00_BAYESWAVE_S00-1372766208-4096.gwf"      # GW230707_124047
    "H-H1_HOFT_C00_BAYESWAVE_S00-1372827648-4096.gwf"      # GW230708_053705
    "H-H1_HOFT_C00_AR_BAYESWAVE_S00-1375387648-4096.gwf"   # GW230806_204041
    "L-L1_HOFT_C00_BAYESWAVE_S00-1376497664-4096.gwf"      # GW230819_171910
    "H-H1_HOFT_C00_BAYESWAVE_S00-1384779776-4096.gwf"      # GW231123_135430
    "L-L1_HOFT_C00_BAYESWAVE_S00-1383911424-4096.gwf"      # GW231113_122623
    "H-H1_HOFT_C00_BAYESWAVE_S00-1383968768-4096.gwf"      # GW231114_043211
    "H-H1_HOFT_C00_BAYESWAVE_S00-1384333312-4096.gwf"      # GW231118_090602
    "L-L1_HOFT_C00_BAYESWAVE_S00-1385279488-4096.gwf"      # GW231129_081745
    "H-H1_HOFT_C00_AR_BAYESWAVE_S00-1387200512-4096.gwf"   # GW231221_135041
    "H-H1_HOFT_C00_BAYESWAVE_S00-1387335680-4096.gwf"      # GW231223_032836
)

# 16kHz GWOSC data for events requiring higher sampling rate
# GW190725_174728: Requires 16kHz data (8192 Hz sampling frequency)
# GW191105_143521: Requires 16kHz data for H1, L1 (V1 uses deglitched)
# GW190924_021846: Requires 16kHz data for H1, V1 (L1 uses deglitched)
declare -a GWOSC_16KHZ_FILES=(
    "https://gwosc.org/eventapi/html/GWTC-2.1-confident/GW190725_174728/v1/H-H1_GWOSC_16KHZ_R1-1248112051-32.gwf"
    "https://gwosc.org/eventapi/html/GWTC-2.1-confident/GW190725_174728/v1/L-L1_GWOSC_16KHZ_R1-1248112051-32.gwf"
    "https://gwosc.org/eventapi/html/GWTC-2.1-confident/GW190725_174728/v1/V-V1_GWOSC_16KHZ_R1-1248112051-32.gwf"
    "https://gwosc.org/eventapi/html/GWTC-3-confident/GW191105_143521/v1/H-H1_GWOSC_16KHZ_R1-1256997692-4096.gwf"
    "https://gwosc.org/eventapi/html/GWTC-3-confident/GW191105_143521/v1/L-L1_GWOSC_16KHZ_R1-1256997692-4096.gwf"
    "https://gwosc.org/eventapi/html/GWTC-2.1-confident/GW190924_021846/v2/H-H1_GWOSC_16KHZ_R1-1253324697-4096.gwf"
    "https://gwosc.org/eventapi/html/GWTC-2.1-confident/GW190924_021846/v2/V-V1_GWOSC_16KHZ_R1-1253324697-4096.gwf"
)

download_16khz_frames() {
    echo ""
    echo "DOWNLOADING 16kHz GWOSC FRAME FILES (.gwf)"
    echo "Downloading 16kHz frames for special events requiring high sampling rate"
    echo "  GW190725_174728: 3 frames (H1, L1, V1 - all at 16kHz)"
    echo "  GW191105_143521: 2 frames (H1, L1 at 16kHz; V1 uses deglitched)"
    echo "  GW190924_021846: 2 frames (H1, V1 at 16kHz; L1 uses deglitched)"
    echo ""
    
    target_dir="$DATA_DIR/16k"
    
    echo "Target directory: $target_dir"
    mkdir -p "$target_dir"
    cd "$target_dir"
    
    total=0
    downloaded=0
    skipped=0
    
    for url in "${GWOSC_16KHZ_FILES[@]}"; do
        filename=$(basename "$url")
        total=$((total + 1))
        
        if [ -f "$filename" ]; then
            echo "  [SKIP] $filename (already exists)"
            skipped=$((skipped + 1))
        else
            echo "  [DOWNLOAD] $filename"
            wget -q "$url" -O "$filename"
            if [ $? -eq 0 ]; then
                downloaded=$((downloaded + 1))
                echo "    ✓ Downloaded successfully"
            else
                echo "    ✗ Download failed"
            fi
        fi
    done
    
    cd "$SCRIPT_DIR"
    
    echo ""
    echo "16kHz Summary: $total frames needed, $downloaded downloaded, $skipped skipped"
}

download_deglitched_frames() {
    echo ""
    echo "DOWNLOADING DEGLITCHED FRAME FILES (.gwf)"
    echo "Downloading specific frames for 22 BBH events (22 total files)"
    echo "  GWTC-2.1:  5 frames (5 events)"
    echo "  GWTC-3:    5 frames (4 events)"
    echo "  GWTC-4.0:   12 frames (12 events)"
    echo ""
    echo "Excluding 6 non-BBH events: 2 BNS (GWTC-2.1), 4 BNS/NSBH (GWTC-3)"
    echo ""
    
    for label in "${!deglitch_datasets[@]}"; do
        doi="${deglitch_datasets[$label]}"
        target_dir="$DATA_DIR/deglitched_frames/$label"
        
        echo ""
        echo "Processing $label deglitched frames"
        echo "DOI: $doi"
        echo "Target directory: $target_dir"
        
        # Get frame list for this catalog
        # Remove hyphens and dots from label to get valid bash variable name
        clean_label="${label//-/}"
        clean_label="${clean_label//./}"
        declare -n frame_list="${clean_label}_FRAMES"
        
        mkdir -p "$target_dir"
        cd "$target_dir"
        
        # Download md5sums.txt to check what files are available
        echo "Fetching file list from Zenodo..."
        
        rm -f md5sums.txt
        
        # Use -m flag to create md5sums.txt without downloading files
        zenodo_get -m "$doi" > /dev/null 2>&1 || true
        
        if [ ! -f "md5sums.txt" ]; then
            echo "WARNING: Could not fetch file list for $label deglitched frames, skipping..."
            cd "$SCRIPT_DIR"
            continue
        fi
        
        # Count and download specific frame files
        total=0
        downloaded=0
        skipped=0
        
        for frame_file in "${frame_list[@]}"; do
            total=$((total + 1))
            
            if ! grep -q "$frame_file" md5sums.txt 2>/dev/null; then
                echo "  [WARNING] $frame_file not found in Zenodo dataset"
                continue
            fi
            
            if [ -f "$frame_file" ]; then
                echo "  [SKIP] $frame_file (already exists)"
                skipped=$((skipped + 1))
            else
                echo "  [DOWNLOAD] $frame_file"
                zenodo_get -g "$frame_file" "$doi"
                downloaded=$((downloaded + 1))
            fi
        done
        
        cd "$SCRIPT_DIR"
        
        echo ""
        echo "$label Summary: $total frames needed, $downloaded downloaded, $skipped skipped"
    done
}

# Main execution
echo "LVK Data Download Script"
echo "Event list: $EVENT_LIST"
echo "PE results directory: $PE_RESULTS_DIR"
echo "Data frames directory: $DATA_DIR"
echo ""

# Download PE results
download_pe_results

# Download 16kHz frames
download_16khz_frames

# Download deglitched frames
download_deglitched_frames

echo ""
echo "All downloads completed successfully!"
