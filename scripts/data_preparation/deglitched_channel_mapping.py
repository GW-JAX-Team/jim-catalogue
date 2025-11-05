"""
Mapping of events to deglitched channels and frame files.

This module provides the mapping between BBH events requiring deglitched data
and their corresponding channel names and frame file locations.

Total: 21 BBH events requiring deglitched data

Data sources:
- GWTC-2.1: Zenodo 6477076 (T1700406_v4, P1800169_v4 glitch models)
- GWTC-3: Zenodo 5546680 (T1700406_v4, P1800169_v4 glitch models)  
- GWTC-4.0: Zenodo 16857060 (BAYESWAVE_S00, AR_BAYESWAVE_S00)
"""

from typing import Dict, Optional, List
from pathlib import Path


# Deglitched channel mappings per event and detector
# Format: {event_name: {detector: deglitched_channel_name}}

DEGLITCHED_CHANNELS = {
    # GWTC-2.1 BBH events - L1 with T1700406_v4
    'GW190413_134308': {
        'L1': 'L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4'
    },
    'GW190503_185404': {
        'L1': 'L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4'
    },
    'GW190513_205428': {
        'L1': 'L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4'
    },
    'GW190701_203306': {
        'L1': 'L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4'
    },
    'GW190924_021846': {
        'L1': 'L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4'
    },
    
    # GWTC-3 BBH events - Various detectors with T1700406_v4 or P1800169_v4
    'GW191105_143521': {
        'V1': 'V1:Hrec_hoft_16384Hz_T1700406_v4'
    },
    'GW191109_010717': {
        'H1': 'H1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4',
        'L1': 'L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4'
    },
    'GW191127_050227': {
        'H1': 'H1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4'
    },
    'GW200129_065458': {
        'L1': 'L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_P1800169_v4'
    },
    
    # GWTC-4.0 events - BAYESWAVE_S00 and AR_BAYESWAVE_S00
    'GW230606_004305': {
        'H1': 'H1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
    },
    'GW230707_124047': {
        'H1': 'H1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
    },
    'GW230708_053705': {
        'H1': 'H1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
    },
    'GW230806_204041': {
        'H1': 'H1:GDS-CALIB_STRAIN_CLEAN_AR_BAYESWAVE_S00'
    },
    'GW230819_171910': {
        'L1': 'L1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
    },
    'GW231113_122623': {
        'L1': 'L1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
    },
    'GW231114_043211': {
        'H1': 'H1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
    },
    'GW231118_090602': {
        'H1': 'H1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
    },
    'GW231123_135430': {
        'H1': 'H1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
    },
    'GW231129_081745': {
        'L1': 'L1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
    },
    'GW231221_135041': {
        'H1': 'H1:GDS-CALIB_STRAIN_CLEAN_AR_BAYESWAVE_S00'
    },
    'GW231223_032836': {
        'H1': 'H1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
    },
}


def is_deglitched_event(event_name: str) -> bool:
    """
    Check if an event requires deglitched data.
    
    Args:
        event_name: Event name (e.g., 'GW190413_134308')
    
    Returns:
        True if event requires deglitched data
    """
    return event_name in DEGLITCHED_CHANNELS


def get_deglitched_channels(event_name: str) -> Optional[Dict[str, str]]:
    """
    Get deglitched channel mapping for an event.
    
    Args:
        event_name: Event name (e.g., 'GW190413_134308')
    
    Returns:
        Dictionary mapping detector to deglitched channel name,
        or None if event doesn't use deglitched data
        
    Example:
        >>> get_deglitched_channels('GW190413_134308')
        {'L1': 'L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4'}
    """
    return DEGLITCHED_CHANNELS.get(event_name)


def get_catalog_from_event(event_name: str) -> Optional[str]:
    """
    Determine catalog from event name.
    
    Args:
        event_name: Event name (e.g., 'GW190413_134308')
    
    Returns:
        Catalog name ('GWTC-2.1', 'GWTC-3', or 'GWTC-4.0')
    """
    if event_name.startswith(('GW15', 'GW16', 'GW17', 'GW18', 'GW190')):
        return 'GWTC-2.1'
    elif event_name.startswith(('GW191', 'GW200')):
        return 'GWTC-3'
    elif event_name.startswith(('GW23', 'GW24')):
        return 'GWTC-4.0'
    return None


def get_deglitched_frame_dir(data_dir: Path, event_name: str) -> Optional[Path]:
    """
    Get the directory containing deglitched frame files for an event.
    
    Args:
        data_dir: Base data directory (e.g., '../../data')
        event_name: Event name
    
    Returns:
        Path to deglitched frame directory, or None if not a deglitched event
        
    Example:
        >>> get_deglitched_frame_dir(Path('../../data'), 'GW190413_134308')
        Path('../../data/deglitched_frames/GWTC-2.1')
    """
    if not is_deglitched_event(event_name):
        return None
    
    catalog = get_catalog_from_event(event_name)
    if not catalog:
        return None
    
    return data_dir / 'deglitched_frames' / catalog


def generate_channel_dict(detectors: list, event_name: str) -> Dict[str, str]:
    """
    Generate channel dict for an event (GWOSC or deglitched).
    
    Args:
        detectors: List of detector names (e.g., ['H1', 'L1', 'V1'])
        event_name: Event name
    
    Returns:
        Dictionary mapping detector to channel name
        
    Example:
        >>> generate_channel_dict(['H1', 'L1'], 'GW190413_134308')
        {'H1': 'GWOSC', 'L1': 'L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4'}
    """
    channel_dict = {}
    deglitched = get_deglitched_channels(event_name)
    
    for detector in detectors:
        if deglitched and detector in deglitched:
            # Use deglitched channel
            channel_dict[detector] = deglitched[detector]
        else:
            # Use GWOSC
            channel_dict[detector] = 'GWOSC'
    
    return channel_dict


def format_channel_dict_for_config(channel_dict: Dict[str, str]) -> str:
    """
    Format channel dict for bilby config file.
    
    Args:
        channel_dict: Dictionary mapping detector to channel name
    
    Returns:
        Formatted string for config file
        
    Example:
        >>> format_channel_dict_for_config({'H1': 'GWOSC', 'L1': 'L1:DCS-...'})
        '{H1:GWOSC, L1:L1:DCS-...}'
    """
    items = []
    for det, chan in channel_dict.items():
        # If channel name already contains detector prefix, don't add it again
        if chan.startswith(f"{det}:"):
            items.append(chan)
        else:
            items.append(f"{det}:{chan}")
    return '{' + ', '.join(items) + '}'


def generate_data_dict(detectors: List[str], event_name: str, data_dir: Path, gps_time: float) -> Optional[Dict[str, str]]:
    """
    Generate data-dict for deglitched events, pointing to local frame files.
    Returns None for non-deglitched events or when deglitched data is not available.
    
    Args:
        detectors: List of detectors (e.g., ['H1', 'L1', 'V1'])
        event_name: Name of the event (e.g., 'GW190413_134308')
        data_dir: Base data directory (should contain deglitched_frames/)
        gps_time: GPS trigger time for the event
    
    Returns:
        Dictionary mapping detector to frame file path, or None
        
    Example:
        >>> generate_data_dict(['H1', 'L1'], 'GW190413_134308', Path('/data'), 1239198206.7)
        {'L1': '/data/deglitched_frames/GWTC-2.1/L-L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1239198144-4096.gwf'}
    
    Frame file naming convention:
        {detector}-{detector}_{description}-{gps_start}-{duration}.gwf
        - gps_start: Actual GPS start time from the frame files (not always formula-based)
        - duration: Typically 4096 seconds for deglitched data (2000s for some V1 files)
        
        GWTC-2.1/3 Example: L-L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1239198144-4096.gwf
        GWTC-4.0 Example: H-H1_HOFT_C00_BAYESWAVE_S00-1370046464-4096.gwf
    """
    deglitched = get_deglitched_channels(event_name)
    if not deglitched:
        return None
    
    frame_dir = get_deglitched_frame_dir(data_dir, event_name)
    if not frame_dir:
        return None
    
    # Hardcoded GPS start times and durations for frame files that don't follow the standard formula
    # These are determined by the actual available frame files from Zenodo
    FRAME_GPS_OVERRIDES = {
        # GW191109_010717: H1 has non-standard GPS time and duration (3327s instead of 4096s)
        ('GW191109_010717', 'H1', 'T1700406_v4'): (1257296641, 3327),
        ('GW191109_010717', 'L1', 'T1700406_v4'): (1257295872, 4096),
        # GW200129_065458: P1800169_v4 file starts at different time
        ('GW200129_065458', 'L1', 'P1800169_v4'): (1264314068, 4096),
        # GW191105_143521: V1 file has non-standard naming and shorter duration
        ('GW191105_143521', 'V1', 'T1700406_v4'): (1256998000, 2000),
    }
    
    # Default: Calculate GPS start time (rounded to 4096-second segment)
    # Frame files typically contain 4096 seconds of data
    gps_int = int(gps_time)
    default_gps_start = (gps_int // 4096) * 4096
    default_duration = 4096
    
    data_dict = {}
    catalog = get_catalog_from_event(event_name)
    
    for detector in detectors:
        if detector in deglitched:
            # Construct specific frame file path based on catalog and channel type
            # Get the channel description from the full channel name
            channel = deglitched[detector]
            
            # Determine glitch model from channel name
            glitch_model = None
            if 'T1700406_v4' in channel:
                glitch_model = 'T1700406_v4'
            elif 'P1800169_v4' in channel:
                glitch_model = 'P1800169_v4'
            
            # Check if this event/detector/model has override GPS times
            gps_start = default_gps_start
            duration = default_duration
            if glitch_model:
                override_key = (event_name, detector, glitch_model)
                if override_key in FRAME_GPS_OVERRIDES:
                    gps_start, duration = FRAME_GPS_OVERRIDES[override_key]
            
            # Extract the description part from channel name
            # GWTC-2.1/3: "L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4" -> "L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4"
            # GWTC-4.0: "H1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00" -> "H1_HOFT_C00_BAYESWAVE_S00"
            # V1 special case: "V1:Hrec_hoft_16384Hz_T1700406_v4" -> "V1Online_T1700406_v4"
            
            if 'T1700406_v4' in channel or 'P1800169_v4' in channel:
                # GWTC-2.1 and GWTC-3 format
                if detector == 'V1' and 'Hrec_hoft' in channel:
                    # Special case for V1: uses V1Online naming instead of HOFT_CLEAN
                    desc = f"V1Online_T1700406_v4"
                elif 'T1700406_v4' in channel:
                    desc = f"{detector}_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4"
                else:  # P1800169_v4
                    desc = f"{detector}_HOFT_CLEAN_SUB60HZ_C01_P1800169_v4"
            elif 'BAYESWAVE_S00' in channel:
                # GWTC-4.0 format
                if 'AR_BAYESWAVE' in channel:
                    desc = f"{detector}_HOFT_C00_AR_BAYESWAVE_S00"
                else:
                    desc = f"{detector}_HOFT_C00_BAYESWAVE_S00"
            else:
                # Fallback to glob pattern if we can't determine the format
                data_dict[detector] = str(frame_dir / f"{detector[0]}-*.gwf")
                continue
            
            # Construct the full frame file path
            frame_file = f"{detector[0]}-{desc}-{gps_start}-{duration}.gwf"
            data_dict[detector] = str(frame_dir / frame_file)
    
    return data_dict if data_dict else None


def format_data_dict_for_config(data_dict: Dict[str, str]) -> str:
    """
    Format data-dict for bilby config file.
    
    Args:
        data_dict: Dictionary mapping detector to frame file path
    
    Returns:
        Formatted string for config file
        
    Example:
        >>> format_data_dict_for_config({'L1': '/path/to/L-*.gwf'})
        '{L1:/path/to/L-*.gwf}'
    """
    items = [f"{det}:{path}" for det, path in data_dict.items()]
    return '{' + ', '.join(items) + '}'
