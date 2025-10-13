#!/bin/bash

# Script to download LVK PE results from Zenodo
# Uses zenodo-get package to download datasets
# Only downloads specific file patterns:
# - GWTC-2.1 and GWTC-3: Only *_nocosmo.h5 files
# - GWTC-4: Only *-combined_PEDataRelease.hdf5 files

set -e  # Exit on error

# Base directory for downloads
BASE_DIR="../../LVK_PE_results"

# Create base directory if it doesn't exist
mkdir -p "$BASE_DIR"

# Array of Zenodo DOIs and their corresponding labels
declare -A datasets=(
    ["GWTC-2.1"]="10.5281/zenodo.6513631"
    ["GWTC-3"]="10.5281/zenodo.8177023"
    ["GWTC-4"]="10.5281/zenodo.17014085"
)

# Download each dataset
for label in "${!datasets[@]}"; do
    doi="${datasets[$label]}"
    target_dir="$BASE_DIR/$label"
    
    echo "========================================"
    echo "Downloading $label"
    echo "DOI: $doi"
    echo "Target directory: $target_dir"
    echo "========================================"
    
    # Create subdirectory for this dataset
    mkdir -p "$target_dir"
    
    # Change to target directory and download
    cd "$target_dir"
    
    # Download using zenodo_get with file pattern matching
    if [ "$label" == "GWTC-2.1" ] || [ "$label" == "GWTC-3" ]; then
        # For GWTC-2.1 and GWTC-3: only download nocosmo files
        echo "Downloading only *_nocosmo.h5 files..."
        zenodo_get -g "*_nocosmo.h5" "$doi"
    elif [ "$label" == "GWTC-4" ]; then
        # For GWTC-4: only download combined PE data release files
        echo "Downloading only *-combined_PEDataRelease.hdf5 files..."
        zenodo_get -g "*-combined_PEDataRelease.hdf5" "$doi"
    else
        # Fallback: download everything
        zenodo_get "$doi"
    fi
    
    # Return to scripts directory
    cd -
    
    echo "Completed download of $label"
    echo ""
done

echo "All downloads completed successfully!"
