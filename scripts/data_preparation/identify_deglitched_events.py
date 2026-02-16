#!/usr/bin/env python3
"""
Deglitched Event Identification Tool for LVK PE Results

This script identifies gravitational wave events that use deglitched/glitch-subtracted
data in their LVK PE analyses. These events require downloading special deglitched
frame files rather than using the standard GWOSC strain data.

Deglitched data variants detected:
- T1700406_v4 / P1800169_v4 (LIGO glitch models for O3)
- BAYESWAVE_S00 (BayesWave glitch subtraction for O4)
- AR_BAYESWAVE_S00 (Autoregressive BayesWave for O4)

Standard (non-deglitched) channels by catalog:
- GWTC-1 (O1/O2): DCS-CALIB_STRAIN_C02, DCH-CLEAN_STRAIN_C02
- GWTC-2.1/GWTC-3 (O3a/O3b): DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01
- GWTC-4.0 (O4a): GDS-CALIB_STRAIN_CLEAN, GDS-CALIB_STRAIN_CLEAN_AR

Usage:
    # Check all events from event_list.txt
    python identify_deglitched_events.py
    
    # Check specific events
    python identify_deglitched_events.py GW150914_095045 GW190412_053044
    
    # Check first N events
    python identify_deglitched_events.py --first 20
    
    # Check events from specific catalogue
    python identify_deglitched_events.py --catalogue GWTC-3
    
    # Quiet mode (summary only)
    python identify_deglitched_events.py --quiet
    
    # Custom output directory
    python identify_deglitched_events.py --output results/

Output:
    - events_deglitched.txt: Events using deglitched data (one per line)
"""

import sys
import re
import argparse
from pathlib import Path
import h5py
import logging

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


# ============================================================================
# Configuration
# ============================================================================

# Paths
SCRIPT_DIR = Path(__file__).parent
EVENT_LIST = SCRIPT_DIR / "event_list.txt"
RESULT_BASE_DIR = Path("/home/tng/projects/jim-catalogue/LVK_PE_results")

# Catalogue mapping for filtering
CATALOGUE_PREFIXES = {
    'GWTC-2.1': ['GW15', 'GW16', 'GW17', 'GW18', 'GW190'],  # O1, O2, O3a
    'GWTC-3': ['GW191', 'GW200'],  # O3b
    'GWTC-4.0': ['GW23', 'GW24'],    # O4a
}


# ============================================================================
# Standard Channel Definitions
# ============================================================================

def _add_to_standard(detector, *names):
    """Helper to add allowed channel names for a detector into STANDARD_CHANNELS."""
    s = STANDARD_CHANNELS.setdefault(detector, set())
    for n in names:
        if n:
            s.add(n)


# Consolidated standard channels across all catalogs
# Any channel NOT in this list is considered custom and requires special data
STANDARD_CHANNELS = {}

# GWTC-1 O1/O2 standard channels
_add_to_standard('H1', 
    'H1:DCS-CALIB_STRAIN_C02', 'H1_HOFT_C02', 'DCS-CALIB_STRAIN_C02',
    'H1:DCH-CLEAN_STRAIN_C02', 'H1_CLEANED_HOFT_C02', 'DCH-CLEAN_STRAIN_C02'
)
_add_to_standard('L1',
    'L1:DCS-CALIB_STRAIN_C02', 'L1_HOFT_C02', 'DCS-CALIB_STRAIN_C02',
    'L1:DCH-CLEAN_STRAIN_C02', 'L1_CLEANED_HOFT_C02', 'DCH-CLEAN_STRAIN_C02'
)
_add_to_standard('V1',
    'V1:Hrec_hoft_V1O2Repro1A_16384Hz', 'V1O2Repro1A', 'Hrec_hoft_V1O2Repro1A_16384Hz',
    'V1:Hrec_hoft_V1O2Repro2A_16384Hz', 'V1O2Repro2A', 'Hrec_hoft_V1O2Repro2A_16384Hz',
    'V1:Hrec_hoft_16384Hz', 'Hrec_hoft_16384Hz'
)
_add_to_standard('G1',
    'G1:DER_DATA_H', 'G1_RDS_C01_L3'
)

# GWTC-2.1 / GWTC-3 (O3a/O3b) standard channels
_add_to_standard('H1',
    'H1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01', 'H1_HOFT_CLEAN_SUB60HZ_C01',
    'DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01'
)
_add_to_standard('L1',
    'L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01', 'L1_HOFT_CLEAN_SUB60HZ_C01',
    'DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01'
)
_add_to_standard('V1',
    'V1:Hrec_hoft_16384Hz', 'V1Online', 'Hrec_hoft_16384Hz',
    'V1:Hrec_hoft_V1O3ARepro1A_16384Hz', 'V1O3ARepro1A', 'Hrec_hoft_V1O3ARepro1A_16384Hz'
)

# GWTC-4.0 (O4a) standard channels
_add_to_standard('H1',
    'H1:GDS-CALIB_STRAIN_CLEAN_AR', 'H1_HOFT_C00_AR', 'GDS-CALIB_STRAIN_CLEAN_AR',
    'H1:GDS-CALIB_STRAIN_CLEAN', 'GDS-CALIB_STRAIN_CLEAN'
)
_add_to_standard('L1',
    'L1:GDS-CALIB_STRAIN_CLEAN_AR', 'L1_HOFT_C00_AR', 'GDS-CALIB_STRAIN_CLEAN_AR',
    'L1:GDS-CALIB_STRAIN_CLEAN', 'GDS-CALIB_STRAIN_CLEAN'
)

# Convert sets to sorted tuples for deterministic iteration
for k in list(STANDARD_CHANNELS.keys()):
    STANDARD_CHANNELS[k] = tuple(sorted(STANDARD_CHANNELS[k]))


# ============================================================================
# File I/O Functions
# ============================================================================

def read_event_list():
    """Read all events from event_list.txt."""
    events = []
    with open(EVENT_LIST, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                events.append(line)
    return events


def filter_events_by_catalogue(events, catalogue):
    """Filter events by catalogue based on event name prefix."""
    if catalogue not in CATALOGUE_PREFIXES:
        return events
    
    prefixes = CATALOGUE_PREFIXES[catalogue]
    return [e for e in events if any(e.startswith(p) for p in prefixes)]


def find_result_file(event_name):
    """
    Find the LVK PE result file for an event.
    
    Args:
        event_name: Event name (e.g., 'GW150914_095045')
    
    Returns:
        Path to result file or None if not found
    """
    patterns = [
        RESULT_BASE_DIR / "GWTC-2.1" / f"IGWN-GWTC2p1-v2-{event_name}_PEDataRelease_mixed_nocosmo.h5",
        RESULT_BASE_DIR / "GWTC-3" / f"IGWN-GWTC3p0-v2-{event_name}_PEDataRelease_mixed_nocosmo.h5",
        RESULT_BASE_DIR / "GWTC-4.0" / f"IGWN-GWTC4p0-1a206db3d_721-{event_name}-combined_PEDataRelease.hdf5",
    ]
    
    for pattern in patterns:
        if pattern.exists():
            return pattern
    
    return None


def extract_channels_from_result_file(result_file):
    """
    Extract channel information from LVK PE result file.
    
    Tries two HDF5 locations:
    1. config_file/config/channel-dict (bilby format)
    2. config_file/data/channels (alternative format)
    
    Args:
        result_file: Path to result file
    
    Returns:
        dict: {detector: channel_name} or None if extraction fails
    """
    try:
        with h5py.File(result_file, 'r') as f:
            # Use first analysis group
            analysis_groups = [key for key in f.keys() if key.startswith('C0')]
            if not analysis_groups:
                return None
            
            analysis = f[analysis_groups[0]]
            
            # Try bilby format: config_file/config/channel-dict
            try:
                if 'config_file/config/channel-dict' in analysis:
                    channel_dict_str = analysis['config_file/config/channel-dict'][()][0].decode()
                    matches = re.findall(r'([HLV]\d+):\s*([^,}]+)', channel_dict_str)
                    if matches:
                        return {detector: channel.strip() for detector, channel in matches}
            except:
                pass
            
            # Try alternative format: config_file/data/channels
            try:
                if 'config_file/data/channels' in analysis:
                    channel_dict_str = analysis['config_file/data/channels'][()][0].decode()
                    import ast
                    channels_dict = ast.literal_eval(channel_dict_str)
                    return {k: v for k, v in channels_dict.items() if v}
            except:
                pass
    
    except Exception:
        return None
    
    return None


# ============================================================================
# Channel Verification Logic
# ============================================================================

def normalize_channel_name(channel):
    """
    Normalize channel name for comparison by removing detector prefix.
    
    Examples:
        'H1:DCS-CALIB_STRAIN_C02' -> 'DCS-CALIB_STRAIN_C02'
        'DCS-CALIB_STRAIN_C02' -> 'DCS-CALIB_STRAIN_C02'
    
    Args:
        channel: Channel name string
    
    Returns:
        Normalized channel name (without detector prefix)
    """
    channel = channel.strip()
    if ':' in channel:
        return channel.split(':', 1)[1]
    return channel


def verify_event(event_name):
    """
    Verify if an event uses standard or custom channels.
    
    Process:
    1. Find the result file
    2. Extract channels from result file
    3. Compare against consolidated STANDARD_CHANNELS
    4. Return verification status
    
    Args:
        event_name: Event name (e.g., 'GW150914_095045')
    
    Returns:
        dict: Verification results with keys:
            - event: event name
            - status: 'STANDARD_CHANNELS', 'DEGLITCHED_DATA', or error status
            - message: human-readable message
            - result_file: path to result file (or None)
            - result_channels: channels from result file (or None)
            - match: whether channels match standard (bool)
            - mismatches: list of mismatch descriptions
    """
    result = {
        'event': event_name,
        'result_file_found': False,
        'result_file': None,
        'result_channels': None,
        'match': False,
        'mismatches': [],
        'status': 'UNKNOWN',
        'message': '',
    }
    
    # Step 1: Find result file
    result_file = find_result_file(event_name)
    if not result_file:
        result['status'] = 'NO_RESULT_FILE'
        result['message'] = 'Result file not found'
        return result
    
    result['result_file_found'] = True
    result['result_file'] = str(result_file)
    
    # Step 2: Extract channels from result file
    result_channels = extract_channels_from_result_file(result_file)
    if not result_channels:
        result['status'] = 'EXTRACTION_FAILED'
        result['message'] = 'Could not extract channels from result file'
        return result
    
    result['result_channels'] = result_channels
    
    # Step 3: Compare each detector's channel against standard channels
    mismatches = []
    match = True
    
    for det, res_chan in result_channels.items():
        # Check if detector is known
        allowed = STANDARD_CHANNELS.get(det)
        if not allowed:
            mismatches.append(f"{det}: detector not recognized in standard mapping")
            match = False
            continue
        
        # Normalize and compare - require exact match (no extra suffixes like BAYESWAVE, T1700406, P1800169)
        res_norm = normalize_channel_name(res_chan)
        found = False
        
        for std in allowed:
            std_norm = normalize_channel_name(std)
            # Exact match required to avoid accepting glitch-subtracted variants
            if res_norm == std_norm:
                found = True
                break
        
        if not found:
            mismatches.append(f"{det}: result='{res_chan}', expected one of {allowed}")
            match = False
    
    result['match'] = match
    result['mismatches'] = mismatches
    
    # Step 4: Set final status
    if match:
        result['status'] = 'STANDARD_CHANNELS'
        result['message'] = 'Uses standard strain data'
    else:
        result['status'] = 'DEGLITCHED_DATA'
        result['message'] = 'Uses deglitched data - requires deglitched frame files'
    
    return result


# ============================================================================
# Reporting Functions
# ============================================================================

def print_event_result(result, verbose=True):
    """
    Print verification result for a single event.
    
    Args:
        result: Result dict from verify_event()
        verbose: If True, print detailed info; if False, print brief status
    """
    status = result['status']
    
    if not verbose:
        # Brief output: just status indicator
        if status == 'STANDARD_CHANNELS':
            logger.info("[OK]")
        elif status == 'DEGLITCHED_DATA':
            logger.info("[DEGLITCH]")
        else:
            logger.info("[ERROR]")
        return

    # Detailed output
    event = result['event']
    logger.info(f"\n{event}:")

    if status == 'NO_RESULT_FILE':
        logger.info(f"  [ERROR] {result['message']}")
        return

    if status == 'EXTRACTION_FAILED':
        logger.warning(f"  [WARN] {result['message']}")
        return

    logger.info(f"  Result channels: {result['result_channels']}")

    if status == 'STANDARD_CHANNELS':
        logger.info(f"  [OK] {result['message']}")
    elif status == 'DEGLITCHED_DATA':
        logger.info(f"  [DEGLITCH] {result['message']}")
        for mismatch in result['mismatches']:
            logger.info(f"      {mismatch}")


def generate_reports(results, output_dir):
    """
    Generate output file with events using deglitched data.
    
    Creates:
    - events_deglitched.txt: Plain list of event names (one per line)
    
    Args:
        results: List of result dicts from verify_event()
        output_dir: Directory to write output files
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Categorize results
    standard_channels = [r for r in results if r['status'] == 'STANDARD_CHANNELS']
    deglitched_events = [r for r in results if r['status'] == 'DEGLITCHED_DATA']
    errors = [r for r in results if r['status'] not in ['STANDARD_CHANNELS', 'DEGLITCHED_DATA']]
    
    total = len(results)
    
    # Write events using deglitched data (one event per line, no comments)
    if deglitched_events:
        deglitch_file = output_dir / "events_deglitched.txt"
        with open(deglitch_file, 'w') as f:
            for r in deglitched_events:
                f.write(f"{r['event']}\n")

        logger.info(f"\nOutput: {deglitch_file}")

    # Print console summary
    logger.info("\n" + "="*80)
    logger.info("VERIFICATION SUMMARY")
    logger.info("="*80)
    logger.info(f"Total events checked:      {total}")
    logger.info(f"  Standard strain data:    {len(standard_channels):3d} ({len(standard_channels)/total*100:.1f}%)")
    logger.info(f"  Deglitched data:         {len(deglitched_events):3d} ({len(deglitched_events)/total*100:.1f}%)")
    if errors:
        logger.info(f"  Errors/warnings:         {len(errors):3d} ({len(errors)/total*100:.1f}%)")
    logger.info("="*80)

    # Show details of deglitched events
    if deglitched_events:
        logger.info("\nEvents using deglitched data:")
        logger.info("-"*80)
        for r in deglitched_events:
            logger.info(f"\n{r['event']}")
            logger.info(f"  Channels used: {r['result_channels']}")
            for m in r['mismatches']:
                logger.info(f"  - {m}")


# ============================================================================
# Command Line Interface
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Identify events using deglitched/glitch-subtracted data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                              # Check all events
  %(prog)s GW150914_095045              # Check specific event
  %(prog)s --first 20                   # Check first 20 events
  %(prog)s --catalogue GWTC-3           # Check GWTC-3 events only
  %(prog)s --quiet                      # Quiet mode
  %(prog)s --output results/            # Custom output directory
        """
    )
    
    parser.add_argument(
        'events',
        nargs='*',
        help='Specific event names to check'
    )
    
    parser.add_argument(
        '--first',
        type=int,
        metavar='N',
        help='Check only first N events from event_list.txt'
    )
    
    parser.add_argument(
        '--catalogue',
        choices=['GWTC-2.1', 'GWTC-3', 'GWTC-4.0'],
        help='Check only events from specific catalogue'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Quiet mode - minimal output'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=SCRIPT_DIR,
        help='Output directory for reports'
    )
    
    return parser.parse_args()


def main():
    """Main verification workflow."""
    args = parse_args()

    if not args.quiet:
        logger.info("Deglitched Event Identification for LVK PE Results")
        logger.info("="*80)
        logger.info("\nIdentifying events that use deglitched/glitch-subtracted data")
        logger.info("(These events require downloading special deglitched frame files)")
        logger.info("="*80)
    
    # Determine events to check
    if args.events:
        events = args.events
        if not args.quiet:
            logger.info(f"\nChecking {len(events)} specified event(s)")
    else:
        events = read_event_list()
        if not args.quiet:
            logger.info(f"\nRead {len(events)} events from event_list.txt")

        if args.catalogue:
            events = filter_events_by_catalogue(events, args.catalogue)
            if not args.quiet:
                logger.info(f"Filtered to {len(events)} {args.catalogue} events")

        if args.first:
            events = events[:args.first]
            if not args.quiet:
                logger.info(f"Limited to first {len(events)} events")

    if not events:
        logger.info("No events to check!")
        return 1

    if not args.quiet:
        logger.info(f"\nChecking {len(events)} events...")
        logger.info("="*80)
    
    # Verify events
    results = []
    for i, event_name in enumerate(events, 1):
        if not args.quiet:
            logger.info(f"\n[{i}/{len(events)}] {event_name}... ")

        result = verify_event(event_name)
        results.append(result)

        if args.quiet:
            print_event_result(result, verbose=False)
        else:
            # Brief status
            if result['status'] == 'STANDARD_CHANNELS':
                logger.info("[OK] Standard")
            elif result['status'] == 'DEGLITCHED_DATA':
                logger.info("[DEGLITCH] Deglitched")
            else:
                logger.info(f"[WARN] {result['status']}")

    if args.quiet:
        logger.info("")  # Newline after progress indicators

    # Generate reports
    if not args.quiet:
        logger.info("\n" + "="*80)
        logger.info("GENERATING REPORT")
        logger.info("="*80)

    generate_reports(results, args.output)

    if not args.quiet:
        logger.info("\n" + "="*80)
        logger.info("Check complete!")
        logger.info("="*80)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
