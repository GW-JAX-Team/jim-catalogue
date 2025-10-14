#!/usr/bin/env python3
"""
Extract PSDs from LVK PE result h5 files and save as txt files.

This script extracts Power Spectral Density (PSD) data from LVK result files
across GWTC-2.1, GWTC-3, and GWTC-4 catalogs. PSDs are saved as two-column
text files (frequency, psd_value) compatible with bilby's psd-dict format.

Output structure:
    data/psds/{EVENT_NAME}/{IFO}-psd.txt

Usage:
    python extract_psd.py --lvk-dir /path/to/LVK_PE_results --output-dir /path/to/data/psds
    python extract_psd.py --lvk-dir /path/to/LVK_PE_results --event GW150914
"""

import argparse
import logging
from pathlib import Path
from typing import List, Dict, Optional
import sys
import numpy as np
import matplotlib.pyplot as plt
from pesummary.io import read
from scipy.interpolate import interp1d

# Import from same directory
from lvk_data_utils import (
    extract_psd_data,
    get_event_name_from_filename,
    get_catalog_from_path,
    get_available_waveforms,
    extract_detector_list,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def find_h5_files(lvk_dir: Path, catalog: Optional[str] = None) -> List[Path]:
    """
    Find all h5/hdf5 files in LVK directory.
    
    Args:
        lvk_dir: Path to LVK_PE_results directory
        catalog: Optional catalog filter ('GWTC-2.1', 'GWTC-3', 'GWTC-4')
    
    Returns:
        List of h5 file paths
    """
    h5_files = []
    
    # Search patterns for different catalogs
    if catalog:
        search_dirs = [lvk_dir / catalog]
    else:
        search_dirs = [
            lvk_dir / 'GWTC-2.1',
            lvk_dir / 'GWTC-3',
            lvk_dir / 'GWTC-4',
        ]
    
    for search_dir in search_dirs:
        if not search_dir.exists():
            logger.warning(f"Directory not found: {search_dir}")
            continue
        
        # Find .h5 and .hdf5 files recursively
        h5_files.extend(search_dir.glob('**/*.h5'))
        h5_files.extend(search_dir.glob('**/*.hdf5'))
    
    logger.info(f"Found {len(h5_files)} h5 files")
    return sorted(h5_files)


def save_psd_to_txt(psd_dict: Dict, output_dir: Path, event_name: str) -> None:
    """
    Save PSD data to text files in bilby-compatible format.
    
    Args:
        psd_dict: Dictionary mapping detector names to 2-column numpy arrays [frequency, psd]
        output_dir: Base output directory (data/psds/)
        event_name: Name of the event (e.g., 'GW150914')
    """
    event_dir = output_dir / event_name
    event_dir.mkdir(parents=True, exist_ok=True)
    
    for detector, psd_data in psd_dict.items():
        # psd_data is already a 2-column array [frequency, psd]
        output_file = event_dir / f"{detector}-psd.txt"
        
        # Save with header
        header = f"Frequency [Hz]  PSD [1/Hz]\nExtracted from LVK PE results for {event_name} detector {detector}"
        np.savetxt(output_file, psd_data, fmt='%.18e', header=header)
        
        logger.info(f"  Saved {detector} PSD: {output_file} ({len(psd_data)} points)")


def plot_psd_comparison(
    h5_file: Path,
    psd_dict: Dict,
    output_dir: Path,
    event_name: str,
    waveform: str
) -> bool:
    """
    Plot comparison between original PSD (from h5 file) and extracted PSD (from txt file).
    
    Args:
        h5_file: Path to original h5 result file
        psd_dict: Dictionary mapping detector names to extracted PSDs
        output_dir: Output directory for plots
        event_name: Name of the event
        waveform: Waveform name used for extraction
    
    Returns:
        True if successful, False otherwise
    """
    try:
        # Read original data with pesummary
        data = read(str(h5_file))
        
        # Get PSD from pesummary data
        if not hasattr(data, 'psd') or waveform not in data.psd:
            logger.warning(f"  PSD not available in pesummary data for waveform {waveform}")
            return False
        
        psd = data.psd[waveform]
        
        # Use pesummary's built-in plot method for all detectors
        fig = psd.plot(fmin=20)
        ax = fig.gca()
        
        # Create comparison plots for each detector
        event_dir = output_dir / event_name
        event_dir.mkdir(parents=True, exist_ok=True)
        
        for detector in psd_dict.keys():
            if detector not in psd:
                logger.warning(f"  Detector {detector} not in original PSD data")
                continue
            
            # Get extracted PSD data
            extracted_data = psd_dict[detector]
            extracted_freq = extracted_data[:, 0]
            extracted_psd_values = extracted_data[:, 1]
            
            # Filter to only plot frequencies >= 20 Hz
            mask = extracted_freq >= 20.0
            extracted_freq_filtered = extracted_freq[mask]
            extracted_psd_filtered = extracted_psd_values[mask]
            
            # Overlay the extracted PSD on the same axes
            ax.loglog(extracted_freq_filtered, extracted_psd_filtered, '--', 
                     label=f'{detector} Extracted', alpha=0.7, linewidth=2)
        
        # Update title and legend
        ax.set_title(f'{event_name} - PSD Comparison', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.set_xlim(left=20)  # Start x-axis from 20 Hz
        
        # Save plot
        plot_file = event_dir / f"psd_comparison.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"  Saved comparison plot: {plot_file}")
        
        return True
        
    except Exception as e:
        logger.error(f"  Error creating comparison plot: {e}", exc_info=True)
        return False


def extract_psd_from_file(
    h5_file: Path,
    output_dir: Path,
    waveform: Optional[str] = None,
    overwrite: bool = False,
    plot: bool = False
) -> bool:
    """
    Extract PSD from a single h5 file and save to txt files.
    
    Args:
        h5_file: Path to h5 result file
        output_dir: Output directory for PSD files
        waveform: Optional specific waveform to use (e.g., 'C01:IMRPhenomXPHM')
        overwrite: Whether to overwrite existing PSD files
        plot: Whether to generate comparison plots
    
    Returns:
        True if successful, False otherwise
    """
    try:
        # Get event name from filename
        event_name = get_event_name_from_filename(h5_file.name)
        if not event_name:
            logger.warning(f"Could not extract event name from: {h5_file.name}")
            return False
        
        catalog = get_catalog_from_path(h5_file)
        logger.info(f"Processing {event_name} from {catalog}: {h5_file.name}")
        
        # Check if output already exists
        event_dir = output_dir / event_name
        if event_dir.exists() and not overwrite:
            existing_psds = list(event_dir.glob('*-psd.txt'))
            if existing_psds:
                logger.info(f"  Skipping {event_name} - PSDs already exist (use --overwrite to regenerate)")
                return True
        
        # Get available waveforms
        available_waveforms = get_available_waveforms(h5_file)
        if not available_waveforms:
            logger.warning(f"  No waveforms found in {h5_file.name}")
            return False
        
        # Select waveform to use
        if waveform and waveform in available_waveforms:
            selected_waveform = waveform
        else:
            # Default: use first available waveform
            selected_waveform = available_waveforms[0]
        
        logger.info(f"  Available waveforms: {available_waveforms}")
        logger.info(f"  Using waveform: {selected_waveform}")
        
        # Extract PSD data
        psd_dict = extract_psd_data(h5_file, waveform=selected_waveform)
        
        if not psd_dict:
            logger.warning(f"  No PSD data found for {selected_waveform}")
            return False
        
        # Save to txt files
        save_psd_to_txt(psd_dict, output_dir, event_name)
        
        # Create comparison plots if requested
        if plot:
            plot_psd_comparison(h5_file, psd_dict, output_dir, event_name, selected_waveform)
        
        return True
        
    except Exception as e:
        logger.error(f"Error processing {h5_file.name}: {e}", exc_info=True)
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Extract PSDs from LVK PE result files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract PSDs from all events
  python extract_psd.py --lvk-dir /path/to/LVK_PE_results
  
  # Extract PSDs from specific catalog
  python extract_psd.py --lvk-dir /path/to/LVK_PE_results --catalog GWTC-3
  
  # Extract PSD for specific event
  python extract_psd.py --lvk-dir /path/to/LVK_PE_results --event GW150914
  
  # Use specific waveform
  python extract_psd.py --lvk-dir /path/to/LVK_PE_results --waveform C01:IMRPhenomXPHM
  
  # Extract and create comparison plots
  python extract_psd.py --lvk-dir /path/to/LVK_PE_results --plot
        """
    )
    
    parser.add_argument(
        '--lvk-dir',
        type=Path,
        default=Path.cwd() / 'LVK_PE_results',
        help='Path to LVK PE results directory (default: ./LVK_PE_results)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path.cwd() / 'data' / 'psds',
        help='Output directory for PSD files (default: ./data/psds)'
    )
    
    parser.add_argument(
        '--catalog',
        choices=['GWTC-2.1', 'GWTC-3', 'GWTC-4'],
        help='Process only specific catalog'
    )
    
    parser.add_argument(
        '--event',
        type=str,
        help='Process only specific event (e.g., GW150914)'
    )
    
    parser.add_argument(
        '--event-list',
        type=Path,
        help='Path to file containing list of events to process (one per line)'
    )
    
    parser.add_argument(
        '--waveform',
        type=str,
        help='Use specific waveform (e.g., C01:IMRPhenomXPHM)'
    )
    
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing PSD files'
    )
    
    parser.add_argument(
        '--plot',
        action='store_true',
        help='Generate comparison plots between original and extracted PSDs'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Validate input directory
    if not args.lvk_dir.exists():
        logger.error(f"LVK directory not found: {args.lvk_dir}")
        sys.exit(1)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {args.output_dir}")
    
    # Find h5 files
    h5_files = find_h5_files(args.lvk_dir, catalog=args.catalog)
    
    if not h5_files:
        logger.error("No h5 files found")
        sys.exit(1)
    
    # Filter by event list if specified
    if args.event_list:
        if not args.event_list.exists():
            logger.error(f"Event list file not found: {args.event_list}")
            sys.exit(1)
        
        # Read event list
        with open(args.event_list, 'r') as f:
            event_list = [line.strip() for line in f if line.strip()]
        
        logger.info(f"Loaded {len(event_list)} events from {args.event_list}")
        
        # Filter h5 files to only include events in the list
        filtered_files = []
        for h5_file in h5_files:
            event_name = get_event_name_from_filename(h5_file.name)
            if event_name in event_list:
                filtered_files.append(h5_file)
        
        h5_files = filtered_files
        logger.info(f"Filtered to {len(h5_files)} files matching event list")
    
    # Filter by event if specified
    if args.event:
        h5_files = [f for f in h5_files if args.event in f.name]
        if not h5_files:
            logger.error(f"No files found for event: {args.event}")
            sys.exit(1)
    
    # Process files
    logger.info(f"Processing {len(h5_files)} files...")
    
    success_count = 0
    fail_count = 0
    
    for h5_file in h5_files:
        if extract_psd_from_file(h5_file, args.output_dir, args.waveform, args.overwrite, args.plot):
            success_count += 1
        else:
            fail_count += 1
    
    # Summary
    logger.info("="*60)
    logger.info(f"Extraction complete!")
    logger.info(f"  Successful: {success_count}")
    logger.info(f"  Failed: {fail_count}")
    logger.info(f"  Total: {len(h5_files)}")
    logger.info("="*60)
    
    if fail_count > 0:
        sys.exit(1)


if __name__ == '__main__':
    main()
