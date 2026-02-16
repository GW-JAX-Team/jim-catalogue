"""
Utility functions for reading and extracting data from LVK PE result files.

This module provides functions to work with h5 files from GWTC-2.1, GWTC-3, and GWTC-4.0 catalogs.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Union

import h5py
import numpy as np
import logging

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


def get_event_name_from_filename(filename: Union[str, Path]) -> Optional[str]:
    """
    Extract event name from LVK result filename.
    
    Examples:
        IGWN-GWTC2p1-v2-GW150914_095045_PEDataRelease_mixed_nocosmo.h5 -> GW150914_095045
        IGWN-GWTC4p0-1a206db3d_721-GW230601_224134-combined_PEDataRelease.hdf5 -> GW230601_224134
    
    Parameters
    ----------
    filename : str or Path
        Filename or path to the LVK result file
    
    Returns
    -------
    str or None
        Event name if found, None otherwise
    """
    filename = Path(filename).name
    
    # Pattern for GWTC-2.1 and GWTC-3: GW[YY][MM][DD]_[hh][mm][ss]
    # Pattern for GWTC-4.0: Same format
    pattern = r'(GW\d{6}_\d{6})'
    match = re.search(pattern, filename)
    
    if match:
        return match.group(1)
    return None


def get_catalog_from_path(filepath: Union[str, Path]) -> Optional[str]:
    """
    Determine catalog (GWTC-2.1, GWTC-3, or GWTC-4.0) from file path.
    
    Parameters
    ----------
    filepath : str or Path
        Path to the LVK result file
    
    Returns
    -------
    str or None
        Catalog name ('GWTC-2.1', 'GWTC-3', or 'GWTC-4.0') if determined, None otherwise
    """
    filepath = Path(filepath)
    
    # Check if path contains catalog directory
    for part in filepath.parts:
        if 'GWTC-2.1' in part or 'GWTC2p1' in part:
            return 'GWTC-2.1'
        elif 'GWTC-3' in part or 'GWTC3p0' in part:
            return 'GWTC-3'
        elif 'GWTC-4.0' in part or 'GWTC4p0' in part:
            return 'GWTC-4.0'
    
    # Check filename
    filename = filepath.name
    if 'GWTC2p1' in filename:
        return 'GWTC-2.1'
    elif 'GWTC3p0' in filename:
        return 'GWTC-3'
    elif 'GWTC4p0' in filename:
        return 'GWTC-4.0'
    
    return None


def get_available_waveforms(h5_file: Union[str, Path, h5py.File]) -> List[str]:
    """
    Get list of available waveform approximants (datasets) in h5 file.
    
    Parameters
    ----------
    h5_file : str, Path, or h5py.File
        Path to h5 file or open h5py.File object
    
    Returns
    -------
    list of str
        List of waveform approximant labels (e.g., ['C01:IMRPhenomXPHM', 'C01:Mixed'])
    """
    if isinstance(h5_file, (str, Path)):
        with h5py.File(h5_file, 'r') as f:
            return list(f.keys())
    else:
        return list(h5_file.keys())


def extract_detector_list(detectors_str: str) -> List[str]:
    """
    Parse detector string from config into list of detector names.
    
    Parameters
    ----------
    detectors_str : str
        Detector string from config, e.g., "['H1', 'L1']" or "[H1,L1]"
    
    Returns
    -------
    list of str
        List of detector names, e.g., ['H1', 'L1']
    """
    # Remove brackets and quotes
    cleaned = detectors_str.strip("[]'\" ")
    # Split by comma and clean each detector name
    detectors = [d.strip("'\" ") for d in cleaned.split(',') if d.strip()]
    return detectors


def search_dict_key_path(nested_dict: Union[h5py.Group, dict], 
                         target_key: str, 
                         current_path: Optional[List[str]] = None) -> Optional[List[str]]:
    """
    Search for the path to a target key in a nested dictionary or h5 group.
    
    Parameters
    ----------
    nested_dict : h5py.Group or dict
        Nested structure to search
    target_key : str
        Key to search for
    current_path : list of str, optional
        Current path being traversed
    
    Returns
    -------
    list of str or None
        Path to the target key as a list of keys, or None if not found
    """
    if current_path is None:
        current_path = []
    
    # If the target key is at the current level, return the path
    if target_key in nested_dict:
        return current_path + [target_key]
    
    # Otherwise, search recursively
    for key in nested_dict.keys():
        try:
            value = nested_dict[key]
            if isinstance(value, (h5py.Group, dict)):
                result = search_dict_key_path(value, target_key, current_path + [key])
                if result is not None:
                    return result
        except Exception:
            pass
    
    return None


def extract_config_value(config_group: h5py.Group, key: str) -> Optional[str]:
    """
    Extract a configuration value from h5 config group.
    
    Handles both bilby format (with 'config' subgroup) and lalinference format.
    
    Parameters
    ----------
    config_group : h5py.Group
        The config_file group from h5 file
    key : str
        Configuration key to extract
    
    Returns
    -------
    str or None
        Configuration value as string, or None if not found
    """
    # Check bilby format first (config subgroup)
    if 'config' in config_group:
        path = search_dict_key_path(config_group['config'], key)
        if path:
            try:
                value = config_group['config']
                for k in path:
                    value = value[k]
                result = value[()]
                if isinstance(result, np.ndarray) and len(result) > 0:
                    if isinstance(result[0], bytes):
                        return result[0].decode('UTF-8')
                    return str(result[0])
                return str(result)
            except Exception:
                pass
    
    # Try lalinference format - specific known locations
    try:
        # Map of keys to their lalinference locations
        lai_map = {
            'detectors': ('analysis', 'ifos'),
            'duration': ('engine', 'seglen'),
            'sampling-frequency': ('engine', 'srate'),
            'maximum-frequency': ('lalinference', 'fhigh'),
            'minimum-frequency': ('lalinference', 'flow'),
            'reference-frequency': ('engine', 'fref'),
            'channel-dict': ('data', 'channels'),
        }
        
        if key in lai_map:
            group_path, subkey = lai_map[key]
            if group_path in config_group and subkey in config_group[group_path]:
                value = config_group[group_path][subkey][()]
                if isinstance(value, np.ndarray) and len(value) > 0:
                    if isinstance(value[0], bytes):
                        result = value[0].decode('UTF-8')
                        # Remove comments for channel-dict
                        if key == 'channel-dict':
                            result = result.split('#')[0]
                        return result
                return str(value)
    except Exception:
        pass
    
    return None


def read_h5_config(h5_file: Union[str, Path], 
                   waveform: Optional[str] = None) -> Dict[str, str]:
    """
    Read configuration parameters from LVK PE result h5 file.
    
    Extracts ALL configuration parameters from the config_file/config group.
    This provides the complete bilby configuration used in the original analysis.
    
    Parameters
    ----------
    h5_file : str or Path
        Path to h5 file
    waveform : str, optional
        Waveform approximant to use. If None, uses first available waveform.
    
    Returns
    -------
    dict
        Dictionary of ALL configuration parameters
    """
    config = {}
    
    with h5py.File(h5_file, 'r') as f:
        # Get waveform group
        if waveform is None:
            waveform = list(f.keys())[0]
        elif waveform not in f:
            raise ValueError(f"Waveform {waveform} not found in file. Available: {list(f.keys())}")
        
        wf_group = f[waveform]
        
        if 'config_file' not in wf_group:
            return config
        
        config_group = wf_group['config_file']
        
        # Try bilby format first: config_file/config group with all parameters
        if 'config' in config_group:
            config['config_format'] = 'bilby'
            config_subgroup = config_group['config']
            
            # Extract ALL config parameters
            for key in config_subgroup.keys():
                try:
                    val = config_subgroup[key][()][0]  # Get first element from array
                    if isinstance(val, bytes):
                        val = val.decode('utf-8')
                    
                    # Normalize parameter names: convert underscores to dashes
                    # This handles inconsistencies in LVK data releases
                    normalized_key = key.replace('_', '-')
                    
                    # Clean malformed frequency dictionaries from GWTC-4.0
                    # GWTC-4.0 h5 files contain malformed frequency dicts with "waveform:" entries
                    # Example: '{ H1:20,L1:20, waveform: 13.33  }' should be '{ H1:20,L1:20, }'
                    # Preserves GWTC-4.0 format: no space after colon, no space after comma
                    if normalized_key in ['minimum-frequency', 'maximum-frequency']:
                        if isinstance(val, str) and '{' in val and 'waveform:' in val:
                            import re
                            # Extract only detector:value pairs (e.g., "H1:20", "L1:448")
                            # This removes the extraneous "waveform:" entries
                            detector_pairs = re.findall(r'([A-Z]\d+):\s*(\d+(?:\.\d+)?)', val)
                            if detector_pairs:
                                # Reconstruct with GWTC-4.0 format: H1:20,L1:20, (no spaces, trailing comma+space)
                                val = '{ ' + ','.join([f'{det}:{freq}' for det, freq in detector_pairs]) + ', }'
                    
                    config[normalized_key] = str(val)
                except Exception as e:
                    logger.warning(f"Could not read config parameter '{key}': {e}")
            
            return config
        
        # Fall back to lalinference format if bilby format not found
        config['config_format'] = 'lalinference'
        
        # Extract key parameters using the helper function
        keys_to_extract = [
            'trigger-time',
            'detectors',
            'channel-dict',
            'duration',
            'sampling-frequency',
            'maximum-frequency',
            'minimum-frequency',
            'reference-frequency',
            'waveform-approximant',
            'pn-amplitude-order',
            'pn-phase-order',
            'frequency-domain-source-model',
        ]
        
        for key in keys_to_extract:
            value = extract_config_value(config_group, key)
            if value:
                config[key] = value
        
        # Get waveform approximant from metadata if not in config
        if 'waveform-approximant' not in config or config['waveform-approximant'] == 'None':
            if 'approximant' in wf_group:
                approx = wf_group['approximant'][()]
                if isinstance(approx, np.ndarray) and len(approx) > 0:
                    if isinstance(approx[0], bytes):
                        config['waveform-approximant'] = approx[0].decode('UTF-8')
        
        # Get reference frequency from metadata if not in config
        if 'reference-frequency' not in config or config['reference-frequency'] == 'None':
            if 'meta_data' in wf_group and 'meta_data' in wf_group['meta_data']:
                if 'f_ref' in wf_group['meta_data']['meta_data']:
                    f_ref = wf_group['meta_data']['meta_data']['f_ref'][()]
                    if isinstance(f_ref, np.ndarray):
                        config['reference-frequency'] = str(f_ref[0])
    
    return config


def extract_psd_data(h5_file: Union[str, Path], 
                     waveform: Optional[str] = None) -> Dict[str, np.ndarray]:
    """
    Extract Power Spectral Density (PSD) data from LVK PE result h5 file.
    
    Parameters
    ----------
    h5_file : str or Path
        Path to h5 file
    waveform : str, optional
        Waveform approximant to use. If None, uses first available waveform.
    
    Returns
    -------
    dict
        Dictionary with detector names as keys and PSD arrays as values.
        Each PSD array has shape (N, 2) with columns [frequency, psd_value].
        Returns empty dict if no PSDs found.
    """
    psds = {}
    
    with h5py.File(h5_file, 'r') as f:
        # Get waveform group
        if waveform is None:
            waveform = list(f.keys())[0]
        elif waveform not in f:
            raise ValueError(f"Waveform {waveform} not found in file. Available: {list(f.keys())}")
        
        wf_group = f[waveform]
        
        # Check for PSDs
        if 'psds' not in wf_group:
            return psds
        
        psd_group = wf_group['psds']
        
        for detector in psd_group.keys():
            psd_data = psd_group[detector][()]
            
            # PSDs should be 2-column arrays: [frequency, psd_value]
            if len(psd_data.shape) == 2 and psd_data.shape[1] == 2:
                psds[detector] = psd_data
            else:
                logger.warning(f"Unexpected PSD shape for {detector}: {psd_data.shape}")
    
    return psds
