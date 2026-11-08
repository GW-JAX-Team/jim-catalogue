#!/usr/bin/env python3
"""Extract the PSDs used by the catalogue analyses."""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from scripts.shared.lvk_results import (
    extract_psd_data,
    get_available_waveforms,
    get_catalog_from_path,
    get_event_name_from_filename,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def find_h5_files(lvk_dir: Path, catalog: str | None = None) -> list[Path]:
    """Find all h5/hdf5 files in LVK directory."""
    h5_files = []

    # Search patterns for different catalogs
    if catalog:
        search_dirs = [lvk_dir / catalog]
    else:
        search_dirs = [
            lvk_dir / "GWTC-2.1",
            lvk_dir / "GWTC-3",
            lvk_dir / "GWTC-4.0",
        ]

    for search_dir in search_dirs:
        if not search_dir.exists():
            logger.warning(f"Directory not found: {search_dir}")
            continue

        # Find .h5 and .hdf5 files recursively
        h5_files.extend(search_dir.glob("**/*.h5"))
        h5_files.extend(search_dir.glob("**/*.hdf5"))

    logger.info(f"Found {len(h5_files)} h5 files")
    return sorted(h5_files)


def save_psd_to_txt(psd_dict: dict, output_dir: Path, event_name: str) -> None:
    """Save PSD data to text files in bilby-compatible format."""
    event_dir = output_dir / event_name
    event_dir.mkdir(parents=True, exist_ok=True)

    for detector, psd_data in psd_dict.items():
        # psd_data is already a 2-column array [frequency, psd]
        output_file = event_dir / f"{detector}-psd.txt"

        # Save with header
        header = f"Frequency [Hz]  PSD [1/Hz]\nExtracted from LVK PE results for {event_name} detector {detector}"
        np.savetxt(output_file, psd_data, fmt="%.18e", header=header)

        logger.info(f"  Saved {detector} PSD: {output_file} ({len(psd_data)} points)")


def extract_psd_from_file(
    h5_file: Path,
    output_dir: Path,
    waveform: str | None = None,
    overwrite: bool = False,
) -> bool:
    """Extract PSD from a single h5 file and save to txt files."""
    try:
        # Get event name from filename
        event_name = get_event_name_from_filename(h5_file.name)
        if not event_name:
            logger.warning(f"Could not extract event name from: {h5_file.name}")
            return False

        catalog = get_catalog_from_path(h5_file)
        logger.info(f"Processing {event_name} from {catalog}: {h5_file.name}")

        event_dir = output_dir / event_name
        if event_dir.exists() and not overwrite:
            existing_psds = list(event_dir.glob("*-psd.txt"))
            if existing_psds:
                logger.info(
                    f"  Skipping {event_name} - PSDs already exist (use --overwrite to regenerate)"
                )
                return True

        available_waveforms = get_available_waveforms(h5_file)
        if not available_waveforms:
            logger.warning(f"  No waveforms found in {h5_file.name}")
            return False

        if waveform and waveform in available_waveforms:
            selected_waveform = waveform
        else:
            # Default: use first available waveform
            selected_waveform = available_waveforms[0]

        logger.info(f"  Available waveforms: {available_waveforms}")
        logger.info(f"  Using waveform: {selected_waveform}")

        psd_dict = extract_psd_data(h5_file, waveform=selected_waveform)

        if not psd_dict:
            logger.warning(f"  No PSD data found for {selected_waveform}")
            return False

        save_psd_to_txt(psd_dict, output_dir, event_name)

        return True

    except Exception as e:
        logger.error(f"Error processing {h5_file.name}: {e}", exc_info=True)
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Extract PSDs from LVK PE result files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract PSDs from all events
  python -m scripts.data.extract_psds --lvk-dir /path/to/LVK_PE_results

  # Extract PSDs from specific catalog
  python -m scripts.data.extract_psds --lvk-dir /path/to/LVK_PE_results --catalog GWTC-3

  # Extract PSD for specific event
  python -m scripts.data.extract_psds --lvk-dir /path/to/LVK_PE_results --event GW150914

  # Use specific waveform
  python -m scripts.data.extract_psds --lvk-dir /path/to/LVK_PE_results --waveform C01:IMRPhenomXPHM

        """,
    )

    parser.add_argument(
        "--lvk-dir",
        type=Path,
        default=Path.cwd() / "LVK_PE_results",
        help="Path to LVK PE results directory (default: ./LVK_PE_results)",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd() / "data" / "psds",
        help="Output directory for PSD files (default: ./data/psds)",
    )

    parser.add_argument(
        "--catalog",
        choices=["GWTC-2.1", "GWTC-3", "GWTC-4.0"],
        help="Process only specific catalog",
    )

    parser.add_argument("--event", type=str, help="Process only specific event (e.g., GW150914)")

    parser.add_argument(
        "--event-list",
        type=Path,
        help="Path to file containing list of events to process (one per line)",
    )

    parser.add_argument(
        "--waveform", type=str, help="Use specific waveform (e.g., C01:IMRPhenomXPHM)"
    )

    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing PSD files")

    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    # Validate input directory
    if not args.lvk_dir.exists():
        logger.error(f"LVK directory not found: {args.lvk_dir}")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {args.output_dir}")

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
        with open(args.event_list, "r") as f:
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
        if extract_psd_from_file(h5_file, args.output_dir, args.waveform, args.overwrite):
            success_count += 1
        else:
            fail_count += 1

    # Summary
    logger.info("Extraction complete!")
    logger.info(f"  Successful: {success_count}")
    logger.info(f"  Failed: {fail_count}")
    logger.info(f"  Total: {len(h5_files)}")

    if fail_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
