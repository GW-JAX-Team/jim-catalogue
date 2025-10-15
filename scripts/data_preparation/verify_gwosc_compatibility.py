#!/usr/bin/env python3
"""
GWOSC Channel Verification Tool

This script verifies that GWOSC data channels match the channels used in
LVK PE result files. The purpose is to determine which events can safely use
the GWOSC shorthand in bilby_pipe configs:

    gwosc=True
    channel-dict={H1:GWOSC, L1:GWOSC, V1:GWOSC}

When bilby_pipe uses GWOSC, it automatically fetches strain data from GWOSC's
open data repository. This script checks if the channels GWOSC will provide
match the channels that were actually used in the original LVK analysis.

IMPORTANT: This script does NOT use hardcoded channel mappings. It fetches
actual GWOSC metadata to determine what channels GWOSC provides, then compares
against result files. Mismatches are EXPECTED and useful - they tell us which
events cannot use GWOSC shorthand and need custom data configuration.

Usage:
    # Verify all events from event_list.txt
    python verify_gwosc_channels.py
    
    # Verify specific events
    python verify_gwosc_channels.py GW150914_095045 GW190412_053044
    
    # Verify first N events
    python verify_gwosc_channels.py --first 20
    
    # Verify events from specific catalogue
    python verify_gwosc_channels.py --catalogue GWTC-3
    
    # Quiet mode (summary only)
    python verify_gwosc_channels.py --quiet
    
    # Custom output directory
    python verify_gwosc_channels.py --output results/

Output Files:
    - gwosc_verification_report.json: Full verification results in JSON
    - gwosc_verification_summary.txt: Human-readable summary
    - events_gwosc_ready.txt: Events verified to work with GWOSC
    - events_need_custom_data.txt: Events requiring custom data configuration
"""

import sys
import json
import h5py
import re
import argparse
from pathlib import Path
from datetime import datetime
from gwosc import datasets, api as gwosc_api


# Paths
SCRIPT_DIR = Path(__file__).parent
EVENT_LIST = SCRIPT_DIR / "event_list.txt"
RESULT_BASE_DIR = Path("/home/tng/projects/jim-catalogue/LVK_PE_results")


# Catalogue mapping for filtering
CATALOGUE_PREFIXES = {
    'GWTC-2.1': ['GW15', 'GW16', 'GW17', 'GW18', 'GW190'],  # O1, O2, O3a
    'GWTC-3': ['GW191', 'GW200'],  # O3b
    'GWTC-4': ['GW23', 'GW24'],    # O4a
}


# ============================================================================
# GWOSC Data Fetching Functions
# ============================================================================

def get_gwosc_event_info(event_name):
    """
    Get GWOSC event information including which detectors have data.
    
    This fetches actual GWOSC metadata to determine what data is available,
    NOT from a hardcoded mapping.
    
    Args:
        event_name: Event name with timestamp (e.g., 'GW190412_053044')
    
    Returns:
        dict with keys: 'catalog', 'run', 'detectors', 'gps', 'gwosc_event'
        or None if event not in GWOSC
    """
    event_full = event_name  # Full name with timestamp
    event_short = event_name.split('_')[0]  # Short name without timestamp
    
    # Try to find event in GWOSC catalogs
    for catalog in ['GWTC-1-confident', 'GWTC-2.1-confident', 'IAS-O3a', 
                    'GWTC-3-confident', 'O4_Discovery_Papers']:
        try:
            events = datasets.find_datasets(type='events', catalog=catalog)
            if not events:
                continue
            
            # Try both full name and short name
            matching_events = [
                e for e in events 
                if e.startswith(event_full) or e.startswith(event_short + '-')
            ]
            
            if matching_events:
                gwosc_event = matching_events[0]
                
                try:
                    gps = datasets.event_gps(gwosc_event)
                    detectors = datasets.event_detectors(gwosc_event)
                    run = datasets.run_at_gps(gps)
                    
                    return {
                        'catalog': catalog,
                        'run': run,
                        'detectors': sorted(list(detectors)) if detectors else [],
                        'gps': gps,
                        'gwosc_event': gwosc_event,
                    }
                except:
                    continue
        except:
            continue
    
    return None


def get_gwosc_channel_dict(event_name):
    """
    Get the channel-dict that would be used for GWOSC in bilby_pipe config.
    
    For GWOSC, bilby_pipe uses: channel-dict={H1:GWOSC, L1:GWOSC, V1:GWOSC}
    which tells bilby_pipe to fetch data from GWOSC for these detectors.
    
    NOTE: This does NOT tell us what specific channels GWOSC will provide.
    That's determined by GWOSC based on the event and detector.
    
    Args:
        event_name: Event name (e.g., 'GW190412_053044')
    
    Returns:
        dict like {H1: 'GWOSC', L1: 'GWOSC', V1: 'GWOSC'} or None
    """
    info = get_gwosc_event_info(event_name)
    if not info:
        return None
    
    # Return GWOSC shorthand for each detector
    return {det: 'GWOSC' for det in info['detectors']}


def fetch_gwosc_channel_metadata(event_name):
    """
    Fetch GWOSC channel metadata from the API.
    
    This attempts to extract channel information from GWOSC's API response.
    The channel info is often in the description field as unstructured text.
    
    Args:
        event_name: Event name
    
    Returns:
        dict: GWOSC metadata including any channel information found
        or None if not available
    """
    event_short = event_name.split('_')[0]
    
    try:
        # Try fetching dataset info
        url = f"https://gwosc.org/api/v2/event-versions/{event_short}/dataset"
        data = gwosc_api.fetch_json(url)
        return data
    except:
        return None


def extract_channels_from_gwosc_description(gwosc_data):
    """
    Extract channel names from GWOSC description field.
    
    GWOSC sometimes includes channel info in the description like:
    "FrameChannels: [ H1:DCS-CALIB_STRAIN_C02, L1:DCS-CALIB_STRAIN_C02 ]"
    
    Args:
        gwosc_data: GWOSC API response data
    
    Returns:
        dict: {detector: channel_name} or None if not found
    """
    if not gwosc_data or 'description' not in gwosc_data:
        return None
    
    description = gwosc_data['description']
    
    # Look for FrameChannels in description
    match = re.search(r'FrameChannels:\s*\[(.*?)\]', description, re.DOTALL)
    if not match:
        return None
    
    channels_str = match.group(1)
    
    # Parse channel list
    channels = {}
    for item in channels_str.split(','):
        item = item.strip()
        if ':' in item:
            detector, channel = item.split(':', 1)
            channels[detector.strip()] = item.strip()  # Keep full format H1:CHANNEL
    
    return channels if channels else None


# ============================================================================
# Result File Processing Functions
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
    Find the result file for an event.
    
    Args:
        event_name: Event name (e.g., 'GW150914_095045')
    
    Returns:
        Path to result file or None if not found
    """
    patterns = [
        RESULT_BASE_DIR / "GWTC-2.1" / f"IGWN-GWTC2p1-v2-{event_name}_PEDataRelease_mixed_nocosmo.h5",
        RESULT_BASE_DIR / "GWTC-3" / f"IGWN-GWTC3p0-v2-{event_name}_PEDataRelease_mixed_nocosmo.h5",
        RESULT_BASE_DIR / "GWTC-4" / f"IGWN-GWTC4p0-1a206db3d_721-{event_name}-combined_PEDataRelease.hdf5",
    ]
    
    for pattern in patterns:
        if pattern.exists():
            return pattern
    
    return None


def extract_channels_from_result_file(result_file):
    """
    Extract channel information from LVK PE result file.
    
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
    
    except Exception as e:
        return None
    
    return None


# ============================================================================
# Channel Comparison Functions
# ============================================================================

def normalize_channel_name(channel):
    """
    Normalize channel name for comparison.
    
    Removes detector prefix if present (H1:, L1:, V1:) and strips whitespace.
    
    Args:
        channel: Channel name (e.g., 'H1:DCS-CALIB_STRAIN_C02' or 'DCS-CALIB_STRAIN_C02')
    
    Returns:
        Normalized channel name (without detector prefix)
    """
    channel = channel.strip()
    if ':' in channel:
        return channel.split(':', 1)[1]
    return channel


def channels_match(result_channels, gwosc_channels):
    """
    Compare result file channels with GWOSC channels.
    
    This is the key comparison function. It checks if the channels used in
    the result file match what GWOSC would provide.
    
    Args:
        result_channels: dict {detector: channel_name} from result file
        gwosc_channels: dict {detector: channel_name} from GWOSC (if available)
    
    Returns:
        tuple: (bool: match_status, list: mismatches, str: match_type)
            match_type can be: 'EXACT', 'COMPATIBLE', 'MISMATCH', 'UNKNOWN'
    """
    if not gwosc_channels:
        # No GWOSC channel info available - cannot verify
        return (False, ['No GWOSC channel information available'], 'UNKNOWN')
    
    mismatches = []
    exact_matches = 0
    partial_matches = 0
    
    for detector in result_channels.keys():
        if detector not in gwosc_channels:
            mismatches.append(f"{detector}: not in GWOSC data")
            continue
        
        result_channel = normalize_channel_name(result_channels[detector])
        gwosc_channel = normalize_channel_name(gwosc_channels[detector])
        
        if result_channel == gwosc_channel:
            exact_matches += 1
        elif result_channel in gwosc_channel or gwosc_channel in result_channel:
            # Partial match - might be acceptable
            partial_matches += 1
        else:
            mismatches.append(
                f"{detector}: result='{result_channels[detector]}', "
                f"GWOSC='{gwosc_channels[detector]}'"
            )
    
    total_detectors = len(result_channels)
    
    if mismatches:
        return (False, mismatches, 'MISMATCH')
    elif exact_matches == total_detectors:
        return (True, [], 'EXACT')
    elif exact_matches + partial_matches == total_detectors:
        return (True, [], 'COMPATIBLE')
    else:
        return (False, ['Unknown comparison result'], 'UNKNOWN')


# ============================================================================
# Main Verification Function
# ============================================================================

def verify_event(event_name):
    """
    Verify GWOSC channels for a single event.
    
    This is the main verification logic. It:
    1. Finds the result file
    2. Extracts channels from result file
    3. Checks if event is in GWOSC
    4. Attempts to get GWOSC channel information
    5. Compares channels to determine if GWOSC can be used
    
    Args:
        event_name: Event name (e.g., 'GW150914_095045')
    
    Returns:
        dict: Verification results with keys:
            - event: event name
            - status: verification status code
            - message: human-readable message
            - result_channels: channels from result file
            - gwosc_info: GWOSC metadata
            - gwosc_channels: channels GWOSC would provide
            - gwosc_channel_dict: channel-dict for bilby_pipe config
            - match: whether channels match
            - match_type: type of match (EXACT, COMPATIBLE, MISMATCH, UNKNOWN)
            - mismatches: list of mismatches
    """
    result = {
        'event': event_name,
        'result_file_found': False,
        'result_file': None,
        'result_channels': None,
        'in_gwosc': False,
        'gwosc_info': None,
        'gwosc_channels': None,
        'gwosc_channel_dict': None,
        'match': False,
        'match_type': 'UNKNOWN',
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
    
    # Step 3: Check GWOSC
    gwosc_info = get_gwosc_event_info(event_name)
    if not gwosc_info:
        result['status'] = 'NOT_IN_GWOSC'
        result['message'] = 'Event not found in GWOSC open data'
        return result
    
    result['in_gwosc'] = True
    result['gwosc_info'] = gwosc_info
    
    # Step 4: Get GWOSC channel dict (what goes in config)
    gwosc_channel_dict = get_gwosc_channel_dict(event_name)
    result['gwosc_channel_dict'] = gwosc_channel_dict
    
    # Step 5: Try to get actual GWOSC channel information
    gwosc_metadata = fetch_gwosc_channel_metadata(event_name)
    gwosc_channels = extract_channels_from_gwosc_description(gwosc_metadata)
    result['gwosc_channels'] = gwosc_channels
    
    if not gwosc_channels:
        result['status'] = 'NO_GWOSC_CHANNEL_INFO'
        result['message'] = 'Event in GWOSC but channel info not available in API'
        return result
    
    # Step 6: Compare channels
    match, mismatches, match_type = channels_match(result_channels, gwosc_channels)
    result['match'] = match
    result['match_type'] = match_type
    result['mismatches'] = mismatches
    
    if match:
        result['status'] = 'VERIFIED_MATCH'
        result['message'] = f'{match_type} match - can use GWOSC'
    else:
        result['status'] = 'VERIFIED_MISMATCH'
        result['message'] = f'Channel mismatch - must use custom data'
    
    return result


# ============================================================================
# Reporting Functions
# ============================================================================

def print_event_result(result, verbose=True):
    """Print verification result for a single event."""
    event = result['event']
    status = result['status']
    
    if not verbose:
        # Brief output
        if status == 'VERIFIED_MATCH':
            print("✅", end='')
        elif status == 'VERIFIED_MISMATCH':
            print("⚠️", end='')
        else:
            print("❌", end='')
        return
    
    print(f"\n{event}:")
    
    if status == 'NO_RESULT_FILE':
        print(f"  ❌ {result['message']}")
        return
    
    if status == 'EXTRACTION_FAILED':
        print(f"  ⚠️  {result['message']}")
        return
    
    print(f"  Result channels: {result['result_channels']}")
    
    if status == 'NOT_IN_GWOSC':
        print(f"  ❌ {result['message']}")
        return
    
    # Event is in GWOSC
    info = result['gwosc_info']
    print(f"  GWOSC: {info['catalog']}, {info['run']}")
    print(f"  Config: channel-dict={result['gwosc_channel_dict']}")
    
    if status == 'NO_GWOSC_CHANNEL_INFO':
        print(f"  ⚠️  {result['message']}")
        return
    
    print(f"  GWOSC channels: {result['gwosc_channels']}")
    
    if status == 'VERIFIED_MATCH':
        print(f"  ✅ {result['message']}")
    elif status == 'VERIFIED_MISMATCH':
        print(f"  ⚠️  {result['message']}")
        for mismatch in result['mismatches']:
            print(f"      {mismatch}")


def generate_reports(results, output_dir):
    """Generate comprehensive reports from verification results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Categorize results
    verified_match = [r for r in results if r['status'] == 'VERIFIED_MATCH']
    verified_mismatch = [r for r in results if r['status'] == 'VERIFIED_MISMATCH']
    not_in_gwosc = [r for r in results if r['status'] == 'NOT_IN_GWOSC']
    no_channel_info = [r for r in results if r['status'] == 'NO_GWOSC_CHANNEL_INFO']
    other = [r for r in results if r['status'] not in [
        'VERIFIED_MATCH', 'VERIFIED_MISMATCH', 'NOT_IN_GWOSC', 'NO_GWOSC_CHANNEL_INFO'
    ]]
    
    total = len(results)
    
    # 1. JSON report
    json_file = output_dir / "gwosc_verification_report.json"
    report_data = {
        'timestamp': datetime.now().isoformat(),
        'summary': {
            'total': total,
            'verified_match': len(verified_match),
            'verified_mismatch': len(verified_mismatch),
            'not_in_gwosc': len(not_in_gwosc),
            'no_channel_info': len(no_channel_info),
            'other_errors': len(other),
        },
        'results': results,
    }
    
    with open(json_file, 'w') as f:
        json.dump(report_data, f, indent=2)
    
    print(f"\nJSON report: {json_file}")
    
    # 2. Summary report
    summary_file = output_dir / "gwosc_verification_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("GWOSC CHANNEL VERIFICATION SUMMARY\n")
        f.write("="*80 + "\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total events: {total}\n\n")
        
        f.write("RESULTS:\n")
        f.write(f"  ✅ Verified GWOSC match:     {len(verified_match):3d} ({len(verified_match)/total*100:.1f}%)\n")
        f.write(f"  ⚠️  Verified mismatch:        {len(verified_mismatch):3d} ({len(verified_mismatch)/total*100:.1f}%)\n")
        f.write(f"  ❌ Not in GWOSC:             {len(not_in_gwosc):3d} ({len(not_in_gwosc)/total*100:.1f}%)\n")
        f.write(f"  ⚠️  No channel info in GWOSC: {len(no_channel_info):3d} ({len(no_channel_info)/total*100:.1f}%)\n")
        if other:
            f.write(f"  ⚠️  Other errors:             {len(other):3d} ({len(other)/total*100:.1f}%)\n")
        f.write("\n" + "="*80 + "\n\n")
        
        # Verified matches
        if verified_match:
            f.write(f"\n✅ VERIFIED GWOSC MATCHES ({len(verified_match)} events)\n")
            f.write("These events can safely use: gwosc=True, channel-dict={H1:GWOSC, L1:GWOSC, ...}\n")
            f.write("-"*80 + "\n")
            for r in verified_match:
                f.write(f"\n{r['event']} ({r['match_type']})\n")
                f.write(f"  Catalog: {r['gwosc_info']['catalog']}, Run: {r['gwosc_info']['run']}\n")
                f.write(f"  Config: channel-dict={r['gwosc_channel_dict']}\n")
        
        # Verified mismatches
        if verified_mismatch:
            f.write(f"\n\n⚠️  VERIFIED MISMATCHES ({len(verified_mismatch)} events)\n")
            f.write("GWOSC channels do NOT match result file - must use custom data configuration\n")
            f.write("-"*80 + "\n")
            for r in verified_mismatch:
                f.write(f"\n{r['event']}\n")
                f.write(f"  Catalog: {r['gwosc_info']['catalog']}, Run: {r['gwosc_info']['run']}\n")
                f.write(f"  Result: {r['result_channels']}\n")
                f.write(f"  GWOSC:  {r['gwosc_channels']}\n")
                for m in r['mismatches']:
                    f.write(f"  - {m}\n")
        
        # Not in GWOSC
        if not_in_gwosc:
            f.write(f"\n\n❌ NOT IN GWOSC ({len(not_in_gwosc)} events)\n")
            f.write("These events have no GWOSC open data - must use custom data\n")
            f.write("-"*80 + "\n")
            for r in not_in_gwosc:
                f.write(f"  {r['event']}\n")
        
        # No channel info
        if no_channel_info:
            f.write(f"\n\n⚠️  NO CHANNEL INFO IN GWOSC ({len(no_channel_info)} events)\n")
            f.write("Event in GWOSC but channel info not in API - cannot verify\n")
            f.write("-"*80 + "\n")
            for r in no_channel_info:
                f.write(f"  {r['event']} ({r['gwosc_info']['catalog']}, {r['gwosc_info']['run']})\n")
    
    print(f"Summary report: {summary_file}")
    
    # 3. GWOSC-ready events list
    if verified_match:
        ready_file = output_dir / "events_gwosc_ready.txt"
        with open(ready_file, 'w') as f:
            f.write("# Events verified to work with GWOSC\n")
            f.write("# Config: gwosc=True, channel-dict={H1:GWOSC, L1:GWOSC, ...}\n")
            f.write(f"# Total: {len(verified_match)} events\n")
            f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            for r in verified_match:
                f.write(f"{r['event']}\n")
        
        print(f"GWOSC-ready events: {ready_file}")
    
    # 4. Events needing custom data
    need_custom = verified_mismatch + not_in_gwosc + no_channel_info
    if need_custom:
        custom_file = output_dir / "events_need_custom_data.txt"
        with open(custom_file, 'w') as f:
            f.write("# Events requiring custom data configuration\n")
            f.write("# Cannot use GWOSC shorthand\n")
            f.write(f"# Total: {len(need_custom)} events\n")
            f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            for r in need_custom:
                f.write(f"\n# {r['event']} - {r['status']}\n")
                if r['result_channels']:
                    f.write(f"# Channels: {r['result_channels']}\n")
                if r['message']:
                    f.write(f"# {r['message']}\n")
                f.write(f"{r['event']}\n")
        
        print(f"Events needing custom data: {custom_file}")
    
    # Console summary
    print("\n" + "="*80)
    print("VERIFICATION SUMMARY")
    print("="*80)
    print(f"Total events: {total}")
    print(f"  ✅ Verified GWOSC match:     {len(verified_match):3d} ({len(verified_match)/total*100:.1f}%)")
    print(f"  ⚠️  Verified mismatch:        {len(verified_mismatch):3d} ({len(verified_mismatch)/total*100:.1f}%)")
    print(f"  ❌ Not in GWOSC:             {len(not_in_gwosc):3d} ({len(not_in_gwosc)/total*100:.1f}%)")
    print(f"  ⚠️  No channel info:          {len(no_channel_info):3d} ({len(no_channel_info)/total*100:.1f}%)")
    if other:
        print(f"  ⚠️  Other errors:             {len(other):3d} ({len(other)/total*100:.1f}%)")
    print("="*80)


# ============================================================================
# Command Line Interface
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Verify GWOSC channels match result file channels',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                              # Verify all events
  %(prog)s GW150914_095045              # Verify specific event
  %(prog)s --first 20                   # Verify first 20 events
  %(prog)s --catalogue GWTC-3           # Verify GWTC-3 events only
  %(prog)s --quiet                      # Quiet mode
  %(prog)s --output results/            # Custom output directory
        """
    )
    
    parser.add_argument(
        'events',
        nargs='*',
        help='Specific event names to verify'
    )
    
    parser.add_argument(
        '--first',
        type=int,
        metavar='N',
        help='Verify only first N events from event_list.txt'
    )
    
    parser.add_argument(
        '--catalogue',
        choices=['GWTC-2.1', 'GWTC-3', 'GWTC-4'],
        help='Verify only events from specific catalogue'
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
        print("GWOSC Channel Verification")
        print("="*80)
        print("\nPurpose: Verify if GWOSC channels match result file channels")
        print("This determines which events can use: channel-dict={H1:GWOSC, L1:GWOSC, ...}")
        print("="*80)
    
    # Determine events to check
    if args.events:
        events = args.events
        if not args.quiet:
            print(f"\nVerifying {len(events)} specified event(s)")
    else:
        events = read_event_list()
        if not args.quiet:
            print(f"\nRead {len(events)} events from event_list.txt")
        
        if args.catalogue:
            events = filter_events_by_catalogue(events, args.catalogue)
            if not args.quiet:
                print(f"Filtered to {len(events)} {args.catalogue} events")
        
        if args.first:
            events = events[:args.first]
            if not args.quiet:
                print(f"Limited to first {len(events)} events")
    
    if not events:
        print("No events to verify!")
        return 1
    
    if not args.quiet:
        print(f"\nVerifying {len(events)} events...")
        print("="*80)
    
    # Verify events
    results = []
    for i, event_name in enumerate(events, 1):
        if not args.quiet:
            print(f"\n[{i}/{len(events)}] {event_name}...", end=' ')
        
        result = verify_event(event_name)
        results.append(result)
        
        if args.quiet:
            print_event_result(result, verbose=False)
        else:
            # Brief status
            if result['status'] == 'VERIFIED_MATCH':
                print("✅ MATCH")
            elif result['status'] == 'VERIFIED_MISMATCH':
                print("⚠️  MISMATCH")
            elif result['status'] == 'NOT_IN_GWOSC':
                print("❌ Not in GWOSC")
            elif result['status'] == 'NO_GWOSC_CHANNEL_INFO':
                print("⚠️  No channel info")
            else:
                print(f"⚠️  {result['status']}")
    
    if args.quiet:
        print()  # Newline after progress indicators
    
    # Detailed results
    if not args.quiet:
        print("\n" + "="*80)
        print("DETAILED RESULTS")
        print("="*80)
        
        for result in results:
            print_event_result(result, verbose=True)
    
    # Generate reports
    if not args.quiet:
        print("\n" + "="*80)
        print("GENERATING REPORTS")
        print("="*80)
    
    generate_reports(results, args.output)
    
    if not args.quiet:
        print("\n" + "="*80)
        print("Verification complete!")
        print("="*80)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
