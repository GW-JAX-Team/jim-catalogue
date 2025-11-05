#!/usr/bin/env python3
"""
Generate bilby config files from LVK PE result metadata.

This script extracts configuration parameters from LVK result files and generates
INI config files for running bilby. The configs point to the extracted PSD files
and include all necessary parameters.

Paths are hardcoded for /home/cng:
    - LVK PE results: /home/cng/projects/jim-catalogue/LVK_PE_results
    - PSDs: /home/cng/projects/jim-catalogue/data/psds
    - Output: /home/cng/projects/jim-catalogue/bilby_configs

Output structure:
    bilby_configs/{EVENT_NAME}_config.ini

Usage:
    # Generate configs for all events with default Slurm settings
    python generate_configs.py
    
    # Generate configs without Slurm configuration
    python generate_configs.py --no-slurm
    
    # Generate config for specific event with custom resources
    python generate_configs.py --event GW150914 --slurm-cpus 24 --slurm-mem 64G --slurm-time 72:00:00
    
    # Use different partition and environment
    python generate_configs.py --slurm-partition genoa --slurm-env /path/to/venv
"""

import argparse
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any
import sys
import h5py
import numpy as np
import re
from multiprocessing import Pool

# Import from same directory
from lvk_data_utils import (
    read_h5_config,
    get_event_name_from_filename,
    get_catalog_from_path,
    get_available_waveforms,
    extract_detector_list,
)
from deglitched_channel_mapping import (
    is_deglitched_event,
    get_deglitched_channels,
    generate_channel_dict,
    generate_data_dict,
    format_channel_dict_for_config,
    format_data_dict_for_config,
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
        catalog: Optional catalog filter ('GWTC-2.1', 'GWTC-3', 'GWTC-4.0')
    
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
            lvk_dir / 'GWTC-4.0',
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


def extract_priors_from_lalinference_engine(h5_file: Path, waveform: str) -> Dict[str, Any]:
    """
    Extract prior parameters from LALInference config_file/engine in h5 file.
    
    This is used for LALInference results that don't have CommandLine but have
    prior bounds stored in config_file/engine.
    
    Args:
        h5_file: Path to h5 result file
        waveform: Waveform name to extract priors for
    
    Returns:
        Dictionary with prior parameters (chirp_mass, mass_ratio, etc.)
    """
    priors = {}
    
    try:
        with h5py.File(h5_file, 'r') as f:
            if waveform not in f:
                logger.warning(f"  Waveform {waveform} not found in h5 file")
                return priors
            
            # Check for config_file/engine
            if 'config_file' not in f[waveform] or 'engine' not in f[waveform]['config_file']:
                logger.warning(f"  No config_file/engine found")
                return priors
            
            engine = f[waveform]['config_file']['engine']
            
            # Helper to extract value
            def get_val(key):
                if key not in engine:
                    return None
                val = engine[key][()]
                if isinstance(val, np.ndarray) and len(val) > 0:
                    val = val[0]
                if isinstance(val, bytes):
                    val = val.decode('utf-8')
                return float(val)
            
            # Extract prior bounds
            chirpmass_min = get_val('chirpmass-min')
            chirpmass_max = get_val('chirpmass-max')
            q_min = get_val('q-min')
            comp_min = get_val('comp-min')
            comp_max = get_val('comp-max')
            distance_max = get_val('distance-max')
            
            # Convert to bilby prior format strings
            if chirpmass_min is not None and chirpmass_max is not None:
                priors['chirp_mass'] = (
                    f"Uniform(minimum={chirpmass_min}, maximum={chirpmass_max}, "
                    f"name='chirp_mass', latex_label='$\\mathcal{{M}}$', unit='$M_{{\\odot}}$')"
                )
            
            if q_min is not None:
                priors['mass_ratio'] = (
                    f"Uniform(minimum={q_min}, maximum=1.0, "
                    f"name='mass_ratio', latex_label='$q$', unit=None)"
                )
            
            if comp_min is not None and comp_max is not None:
                priors['mass_1'] = (
                    f"Constraint(minimum={comp_min}, maximum={comp_max}, "
                    f"name='mass_1', latex_label='$m_1$', unit='$M_{{\\odot}}$')"
                )
                priors['mass_2'] = (
                    f"Constraint(minimum={comp_min}, maximum={comp_max}, "
                    f"name='mass_2', latex_label='$m_2$', unit='$M_{{\\odot}}$')"
                )
            
            if distance_max is not None:
                priors['luminosity_distance'] = (
                    f"PowerLaw(minimum=10.0, maximum={distance_max}, "
                    f"alpha=2.0, name='luminosity_distance', latex_label='$d_L$', unit='Mpc')"
                )
            
            # geocent_time: use median from posterior samples
            if 'posterior_samples' in f[waveform]:
                samples = f[waveform]['posterior_samples']
                if samples.dtype.names and 'geocent_time' in samples.dtype.names:
                    data = samples[()]
                    trigger_time = float(np.median(data['geocent_time']))
                    priors['geocent_time'] = (
                        f"Uniform(minimum={trigger_time - 0.1}, maximum={trigger_time + 0.1}, "
                        f"name='geocent_time', latex_label='$t_c$', unit='$s$')"
                    )
            
            if priors:
                logger.info(f"  Extracted {len(priors)} priors from LALInference config_file/engine")
            
    except Exception as e:
        logger.error(f"  Error extracting priors from engine config: {e}")
    
    return priors


def extract_priors_from_lalinference(h5_file: Path, waveform: str) -> Dict[str, Any]:
    """
    Extract prior parameters from LALInference command line in h5 file.
    
    Args:
        h5_file: Path to h5 result file
        waveform: Waveform name to extract priors for
    
    Returns:
        Dictionary with prior parameters (chirp_mass, mass_ratio, etc.)
    """
    priors = {}
    
    try:
        with h5py.File(h5_file, 'r') as f:
            if waveform not in f:
                logger.warning(f"  Waveform {waveform} not found in h5 file")
                return priors
            
            # Try to get CommandLine from meta_data/other
            cmdline_str = None
            if 'meta_data' in f[waveform] and 'other' in f[waveform]['meta_data']:
                other = f[waveform]['meta_data']['other']
                
                # Try different possible keys
                for key in ['CommandLine', 'command_line_args']:
                    if key in other:
                        cmdline_data = other[key][()]
                        if isinstance(cmdline_data, bytes):
                            cmdline_str = cmdline_data.decode('utf-8')
                        elif isinstance(cmdline_data, (list, tuple, np.ndarray)):
                            # Array of bytes
                            cmdline_str = cmdline_data[0].decode('utf-8') if isinstance(cmdline_data[0], bytes) else str(cmdline_data[0])
                        else:
                            cmdline_str = str(cmdline_data)
                        break
            
            if not cmdline_str:
                # No CommandLine - try config_file/engine instead
                logger.info(f"  No CommandLine found, trying config_file/engine...")
                return extract_priors_from_lalinference_engine(h5_file, waveform)
            
            # Extract prior bounds from command line arguments
            patterns = {
                'chirpmass_min': r'--chirpmass-min\s+([\d.e+-]+)',
                'chirpmass_max': r'--chirpmass-max\s+([\d.e+-]+)',
                'q_min': r'--q-min\s+([\d.e+-]+)',
                'comp_min': r'--comp-min\s+([\d.e+-]+)',
                'comp_max': r'--comp-max\s+([\d.e+-]+)',
                'distance_max': r'--distance-max\s+([\d.e+-]+)',
            }
            
            extracted = {}
            for key, pattern in patterns.items():
                match = re.search(pattern, cmdline_str)
                if match:
                    extracted[key] = float(match.group(1))
            
            # Convert LALInference bounds to bilby prior format strings
            if 'chirpmass_min' in extracted and 'chirpmass_max' in extracted:
                priors['chirp_mass'] = (
                    f"Uniform(minimum={extracted['chirpmass_min']}, "
                    f"maximum={extracted['chirpmass_max']}, "
                    f"name='chirp_mass', latex_label='$\\mathcal{{M}}$', unit='$M_{{\\odot}}$')"
                )
            
            if 'q_min' in extracted:
                priors['mass_ratio'] = (
                    f"Uniform(minimum={extracted['q_min']}, maximum=1.0, "
                    f"name='mass_ratio', latex_label='$q$', unit=None)"
                )
            
            if 'comp_min' in extracted and 'comp_max' in extracted:
                priors['mass_1'] = (
                    f"Constraint(minimum={extracted['comp_min']}, "
                    f"maximum={extracted['comp_max']}, "
                    f"name='mass_1', latex_label='$m_1$', unit='$M_{{\\odot}}$')"
                )
                priors['mass_2'] = (
                    f"Constraint(minimum={extracted['comp_min']}, "
                    f"maximum={extracted['comp_max']}, "
                    f"name='mass_2', latex_label='$m_2$', unit='$M_{{\\odot}}$')"
                )
            
            if 'distance_max' in extracted:
                priors['luminosity_distance'] = (
                    f"PowerLaw(minimum=10.0, maximum={extracted['distance_max']}, "
                    f"alpha=2.0, name='luminosity_distance', latex_label='$d_L$', unit='Mpc')"
                )
            
            # geocent_time: use trigger time from posterior samples
            if 'posterior_samples' in f[waveform]:
                samples = f[waveform]['posterior_samples']
                if 'geocent_time' in samples.dtype.names:
                    trigger_time = float(np.median(samples['geocent_time']))
                    priors['geocent_time'] = (
                        f"Uniform(minimum={trigger_time - 0.1}, maximum={trigger_time + 0.1}, "
                        f"name='geocent_time', latex_label='$t_c$', unit='$s$')"
                    )
            
            logger.info(f"  Extracted {len(priors)} priors from LALInference command line")
            
    except Exception as e:
        logger.error(f"  Error extracting LALInference priors: {e}", exc_info=True)
    
    return priors


def extract_lalinference_config(h5_file: Path, waveform: str) -> Dict[str, Any]:
    """
    Extract all config parameters from LALInference format h5 file.
    
    Implements the parameter extraction strategy from CONFIG_GENERATION.md:
    - trigger-time: from skymap/meta_data/gps_time
    - duration: from --seglen (validate with meta_data/segment_length)
    - sampling-frequency: from --srate (validate with meta_data/sample_rate)
    - reference-frequency: from --fref (validate with meta_data/f_ref)
    - post-trigger-duration: HARDCODE to 2.0
    - reference-frame: first two detectors from detector list
    - pn-amplitude-order: from config_file/engine/amporder
    
    Args:
        h5_file: Path to h5 result file
        waveform: Waveform name
    
    Returns:
        Dictionary with config parameters
    """
    config = {}
    
    try:
        with h5py.File(h5_file, 'r') as f:
            if waveform not in f:
                return config
            
            # Extract trigger-time from skymap/meta_data/gps_time (PRIMARY SOURCE)
            if 'skymap' in f[waveform] and 'meta_data' in f[waveform]['skymap']:
                skymap_meta = f[waveform]['skymap']['meta_data']
                if 'gps_time' in skymap_meta:
                    gps_time = skymap_meta['gps_time'][()]
                    if isinstance(gps_time, np.ndarray):
                        gps_time = gps_time[0]
                    if isinstance(gps_time, bytes):
                        gps_time = gps_time.decode()
                    config['trigger-time'] = str(float(gps_time))
                    logger.info(f"    trigger-time from skymap/meta_data/gps_time: {config['trigger-time']}")
            
            # Get command line from meta_data/other/CommandLine
            cmdline_str = None
            if 'meta_data' in f[waveform] and 'other' in f[waveform]['meta_data']:
                other = f[waveform]['meta_data']['other']
                for key in ['CommandLine', 'command_line_args']:
                    if key in other:
                        cmdline_data = other[key][()]
                        if isinstance(cmdline_data, bytes):
                            cmdline_str = cmdline_data.decode('utf-8')
                        elif isinstance(cmdline_data, (list, tuple, np.ndarray)):
                            cmdline_str = cmdline_data[0].decode('utf-8') if isinstance(cmdline_data[0], bytes) else str(cmdline_data[0])
                        break
            
            # Extract from command line
            if cmdline_str:
                # Detectors from --ifo arguments
                ifo_matches = re.findall(r'--ifo\s+(\w+)', cmdline_str)
                if ifo_matches:
                    config['detectors'] = str(ifo_matches)
                    logger.info(f"    detectors from --ifo: {ifo_matches}")
                
                # Duration from --seglen
                seglen_match = re.search(r'--seglen\s+([\d.]+)', cmdline_str)
                if seglen_match:
                    config['duration'] = seglen_match.group(1)
                    logger.info(f"    duration from --seglen: {config['duration']}")
                
                # Sampling frequency from --srate
                srate_match = re.search(r'--srate\s+([\d.]+)', cmdline_str)
                if srate_match:
                    config['sampling-frequency'] = srate_match.group(1)
                    logger.info(f"    sampling-frequency from --srate: {config['sampling-frequency']}")
                
                # Reference frequency from --fref
                fref_match = re.search(r'--fref\s+([\d.]+)', cmdline_str)
                if fref_match:
                    config['reference-frequency'] = fref_match.group(1)
                    logger.info(f"    reference-frequency from --fref: {config['reference-frequency']}")
            
            # Extract from meta_data/meta_data - for validation and backup
            if 'meta_data' in f[waveform] and 'meta_data' in f[waveform]['meta_data']:
                meta_meta = f[waveform]['meta_data']['meta_data']
                
                # Validate duration (segment_length should match --seglen)
                if 'segment_length' in meta_meta:
                    seg_len_val = meta_meta['segment_length'][()]
                    if isinstance(seg_len_val, np.ndarray):
                        seg_len_val = seg_len_val[0]
                    if isinstance(seg_len_val, bytes):
                        seg_len_val = seg_len_val.decode()
                    segment_length = float(seg_len_val)
                    
                    if 'duration' in config:
                        if abs(float(config['duration']) - segment_length) > 0.01:
                            logger.warning(f"    Duration mismatch: --seglen={config['duration']} vs segment_length={segment_length}")
                    else:
                        config['duration'] = str(segment_length)
                        logger.info(f"    duration from segment_length: {segment_length}")
                
                # Validate sampling frequency (sample_rate should match --srate)
                if 'sample_rate' in meta_meta:
                    sample_rate_val = meta_meta['sample_rate'][()]
                    if isinstance(sample_rate_val, np.ndarray):
                        sample_rate_val = sample_rate_val[0]
                    if isinstance(sample_rate_val, bytes):
                        sample_rate_val = sample_rate_val.decode()
                    sample_rate = float(sample_rate_val)
                    
                    if 'sampling-frequency' in config:
                        if abs(float(config['sampling-frequency']) - sample_rate) > 0.01:
                            logger.warning(f"    Sampling frequency mismatch: --srate={config['sampling-frequency']} vs sample_rate={sample_rate}")
                    else:
                        config['sampling-frequency'] = str(sample_rate)
                        logger.info(f"    sampling-frequency from sample_rate: {sample_rate}")
                
                # Validate reference frequency (f_ref should match --fref)
                if 'f_ref' in meta_meta:
                    f_ref_val = meta_meta['f_ref'][()]
                    if isinstance(f_ref_val, np.ndarray):
                        f_ref_val = f_ref_val[0]
                    if isinstance(f_ref_val, bytes):
                        f_ref_val = f_ref_val.decode()
                    f_ref = float(f_ref_val)
                    
                    if 'reference-frequency' in config:
                        if abs(float(config['reference-frequency']) - f_ref) > 0.01:
                            logger.warning(f"    Reference frequency mismatch: --fref={config['reference-frequency']} vs f_ref={f_ref}")
                    else:
                        config['reference-frequency'] = str(f_ref)
                        logger.info(f"    reference-frequency from f_ref: {f_ref}")
            
            # Extract from config_file/lalinference (flow, fhigh per detector)
            if 'config_file' in f[waveform] and 'lalinference' in f[waveform]['config_file']:
                lal_config = f[waveform]['config_file']['lalinference']
                
                # Get flow and fhigh (per-detector, we'll use the first detector's values)
                for key in lal_config.keys():
                    if key.startswith('flow'):
                        val = lal_config[key][()]
                        if isinstance(val, np.ndarray):
                            val = val[0]
                        if isinstance(val, bytes):
                            val = val.decode()
                        config['minimum-frequency'] = str(val)
                        logger.info(f"    minimum-frequency from {key}: {config['minimum-frequency']}")
                        break
                
                for key in lal_config.keys():
                    if key.startswith('fhigh'):
                        val = lal_config[key][()]
                        if isinstance(val, np.ndarray):
                            val = val[0]
                        if isinstance(val, bytes):
                            val = val.decode()
                        config['maximum-frequency'] = str(val)
                        logger.info(f"    maximum-frequency from {key}: {config['maximum-frequency']}")
                        break
            
            # Extract pn-amplitude-order from config_file/engine/amporder
            if 'config_file' in f[waveform] and 'engine' in f[waveform]['config_file']:
                engine = f[waveform]['config_file']['engine']
                if 'amporder' in engine:
                    amporder_val = engine['amporder'][()]
                    if isinstance(amporder_val, np.ndarray):
                        amporder_val = amporder_val[0]
                    if isinstance(amporder_val, bytes):
                        amporder_val = amporder_val.decode()
                    config['pn-amplitude-order'] = str(int(float(amporder_val)))
                    logger.info(f"    pn-amplitude-order from engine/amporder: {config['pn-amplitude-order']}")
            
            # HARDCODE post-trigger-duration for LALInference format
            config['post-trigger-duration'] = '2.0'
            logger.info(f"    post-trigger-duration (HARDCODED): 2.0")
            
            # Calculate reference-frame from first two detectors
            if 'detectors' in config:
                detector_list = extract_detector_list(config['detectors'])
                if len(detector_list) >= 2:
                    config['reference-frame'] = f"{detector_list[0]}{detector_list[1]}"
                    logger.info(f"    reference-frame from first two detectors: {config['reference-frame']}")
            
            # Add format marker
            config['config_format'] = 'lalinference'
            
            logger.info(f"  Extracted {len(config)} config parameters from LALInference format")
            
    except Exception as e:
        logger.error(f"  Error extracting LALInference config: {e}", exc_info=True)
    
    return config


def extract_priors_from_h5(h5_file: Path, waveform: str) -> Dict[str, Any]:
    """
    Extract prior parameters from h5 file (bilby_pipe format).
    
    Args:
        h5_file: Path to h5 result file
        waveform: Waveform name to extract priors for
    
    Returns:
        Dictionary with prior parameters
    """
    priors = {}
    
    try:
        with h5py.File(h5_file, 'r') as f:
            if waveform not in f:
                logger.warning(f"  Waveform {waveform} not found in h5 file")
                return priors
            
            if 'priors' not in f[waveform] or 'analytic' not in f[waveform]['priors']:
                logger.warning(f"  No priors/analytic found for {waveform}")
                # Try LALInference format
                logger.info(f"  Attempting to extract priors from LALInference format...")
                return extract_priors_from_lalinference(h5_file, waveform)
            
            analytic = f[waveform]['priors']['analytic']
            
            # Extract specific parameters we need
            for param in ['chirp_mass', 'mass_ratio', 'mass_1', 'mass_2', 
                         'luminosity_distance', 'geocent_time']:
                if param in analytic:
                    prior_bytes = analytic[param][()]
                    if isinstance(prior_bytes, bytes):
                        prior_str = prior_bytes.decode('utf-8')
                    elif isinstance(prior_bytes, (list, tuple)) and len(prior_bytes) > 0:
                        prior_str = prior_bytes[0].decode('utf-8') if isinstance(prior_bytes[0], bytes) else str(prior_bytes[0])
                    else:
                        prior_str = str(prior_bytes)
                    
                    priors[param] = prior_str
                    logger.debug(f"    {param}: {prior_str[:80]}...")
            
    except Exception as e:
        logger.error(f"  Error extracting priors: {e}", exc_info=True)
    
    return priors


def parse_prior_bounds(prior_str: str) -> Dict[str, Any]:
    """
    Parse prior string to extract bounds.
    
    Args:
        prior_str: Prior string like "Uniform(minimum=0, maximum=1, ...)"
    
    Returns:
        Dictionary with 'type', 'minimum', 'maximum', 'alpha' (if applicable)
    """
    result = {}
    
    # Extract prior type (first word before parenthesis)
    type_match = re.match(r'(\w+)\(', prior_str)
    if type_match:
        result['type'] = type_match.group(1)
    
    # Extract minimum
    min_match = re.search(r'minimum=([-+]?[\d.e]+)', prior_str)
    if min_match:
        result['minimum'] = float(min_match.group(1))
    
    # Extract maximum
    max_match = re.search(r'maximum=([-+]?[\d.e]+)', prior_str)
    if max_match:
        result['maximum'] = float(max_match.group(1))
    
    # Extract alpha (for PowerLaw)
    alpha_match = re.search(r'alpha=([-+]?[\d.e]+)', prior_str)
    if alpha_match:
        result['alpha'] = float(alpha_match.group(1))
    
    # Extract boundary
    boundary_match = re.search(r"boundary='(\w+)'", prior_str)
    if boundary_match:
        result['boundary'] = boundary_match.group(1)
    
    return result


def generate_prior_dict(priors_from_h5: Dict[str, str], trigger_time: float, is_lalinference: bool = False, reference_frame: str = 'sky') -> str:
    """
    Generate inline prior-dict string for config file.
    
    Combines hardcoded priors (consistent across events) with
    event-specific priors extracted from h5 file.
    
    Sky location parameters depend on reference-frame:
    - If reference-frame='sky': uses ra (right ascension) and dec (declination)
    - Otherwise: uses zenith and azimuth in detector frame
    
    Args:
        priors_from_h5: Priors extracted from h5 file
        trigger_time: GPS trigger time for geocent_time prior
        is_lalinference: True if LALInference format (affects geocent_time handling)
        reference_frame: Reference frame for sky location (default: 'sky')
                        If 'sky', uses ra/dec; otherwise uses zenith/azimuth
    
    Returns:
        Formatted prior-dict string for config file
    """
    lines = ["prior-dict = {"]
    
    # Extract chirp_mass bounds
    chirp_mass_bounds = parse_prior_bounds(priors_from_h5.get('chirp_mass', ''))
    mc_min = chirp_mass_bounds.get('minimum', 2.0)
    mc_max = chirp_mass_bounds.get('maximum', 100.0)
    lines.append(f"  chirp_mass = Uniform(minimum={mc_min}, maximum={mc_max}, name='chirp_mass', latex_label='$\\mathcal{{M}}$', unit='$M_{{\\odot}}$'),")
    
    # Extract mass_ratio bounds
    q_bounds = parse_prior_bounds(priors_from_h5.get('mass_ratio', ''))
    q_min = q_bounds.get('minimum', 0.05)
    lines.append(f"  mass_ratio = Uniform(minimum={q_min}, maximum=1.0, name='mass_ratio', latex_label='$q$', unit=None),")
    
    # Extract mass constraints if present
    if 'mass_1' in priors_from_h5:
        m1_bounds = parse_prior_bounds(priors_from_h5['mass_1'])
        m1_min = m1_bounds.get('minimum', 1.0)
        m1_max = m1_bounds.get('maximum', 1000.0)
        lines.append(f"  mass_1 = Constraint(minimum={m1_min}, maximum={m1_max}, name='mass_1', latex_label='$m_1$', unit='$M_{{\\odot}}$'),")
    
    if 'mass_2' in priors_from_h5:
        m2_bounds = parse_prior_bounds(priors_from_h5['mass_2'])
        m2_min = m2_bounds.get('minimum', 1.0)
        m2_max = m2_bounds.get('maximum', 1000.0)
        lines.append(f"  mass_2 = Constraint(minimum={m2_min}, maximum={m2_max}, name='mass_2', latex_label='$m_2$', unit='$M_{{\\odot}}$'),")
    
    # Extract luminosity_distance
    dl_bounds = parse_prior_bounds(priors_from_h5.get('luminosity_distance', ''))
    dl_type = dl_bounds.get('type', 'PowerLaw')
    dl_min = dl_bounds.get('minimum', 10.0)
    dl_max = dl_bounds.get('maximum', 10000.0)
    if dl_type == 'PowerLaw':
        dl_alpha = dl_bounds.get('alpha', 2.0)
        lines.append(f"  luminosity_distance = PowerLaw(minimum={dl_min}, maximum={dl_max}, alpha={dl_alpha}, name='luminosity_distance', latex_label='$d_L$', unit='Mpc'),")
    else:
        lines.append(f"  luminosity_distance = Uniform(minimum={dl_min}, maximum={dl_max}, name='luminosity_distance', latex_label='$d_L$', unit='Mpc'),")
    
    # geocent_time: HARDCODE for LALInference, extract bounds for Bilby
    if is_lalinference:
        # HARDCODE: trigger_time ± 0.1 for LALInference format
        time_min = trigger_time - 0.1
        time_max = trigger_time + 0.1
        logger.info(f"    geocent_time (HARDCODED for LALInference): [{time_min}, {time_max}]")
    else:
        # FETCH: extract bounds from Bilby priors/analytic
        time_bounds = parse_prior_bounds(priors_from_h5.get('geocent_time', ''))
        time_min = time_bounds.get('minimum', trigger_time - 0.1)
        time_max = time_bounds.get('maximum', trigger_time + 0.1)
    
    lines.append(f"  geocent_time = Uniform(minimum={time_min}, maximum={time_max}, name='geocent_time', latex_label='$t_c$', unit='$s$'),")
    
    # Hardcoded priors (consistent across all events)
    lines.append("  a_1 = Uniform(minimum=0, maximum=0.99, name='a_1', latex_label='$a_1$', unit=None),")
    lines.append("  a_2 = Uniform(minimum=0, maximum=0.99, name='a_2', latex_label='$a_2$', unit=None),")
    lines.append("  tilt_1 = Sine(minimum=0, maximum=3.141592653589793, name='tilt_1', latex_label='$\\\\theta_1$', unit=None),")
    lines.append("  tilt_2 = Sine(minimum=0, maximum=3.141592653589793, name='tilt_2', latex_label='$\\\\theta_2$', unit=None),")
    lines.append("  theta_jn = Sine(minimum=0, maximum=3.141592653589793, name='theta_jn', latex_label='$\\\\theta_{{JN}}$', unit=None),")
    lines.append("  phi_12 = Uniform(minimum=0, maximum=6.283185307179586, name='phi_12', latex_label='$\\\\Delta\\\\phi$', unit=None, boundary='periodic'),")
    lines.append("  phi_jl = Uniform(minimum=0, maximum=6.283185307179586, name='phi_jl', latex_label='$\\\\phi_{{JL}}$', unit=None, boundary='periodic'),")
    lines.append("  psi = Uniform(minimum=0, maximum=3.141592653589793, name='psi', latex_label='$\\\\psi$', unit=None, boundary='periodic'),")
    lines.append("  phase = Uniform(minimum=0, maximum=6.283185307179586, name='phase', latex_label='$\\\\phi$', unit=None, boundary='periodic'),")
    
    # Sky location parameters: ra/dec for sky frame, zenith/azimuth for detector frames
    if reference_frame.lower() == 'sky':
        lines.append("  ra = Uniform(minimum=0, maximum=6.283185307179586, name='ra', latex_label='$\\\\alpha$', unit=None, boundary='periodic'),")
        lines.append("  dec = Cosine(minimum=-1.5707963267948966, maximum=1.5707963267948966, name='dec', latex_label='$\\\\delta$', unit=None)")
    else:
        lines.append("  zenith = Sine(minimum=0, maximum=3.141592653589793, name='zenith', latex_label='$\\\\kappa$', unit=None),")
        lines.append("  azimuth = Uniform(minimum=0, maximum=6.283185307179586, name='azimuth', latex_label='$\\\\epsilon$', unit=None, boundary='periodic')")
    
    lines.append("}")
    
    return '\n'.join(lines)


def format_detector_dict(detector_dict: Dict[str, str], psd_dir: Path, event_name: str) -> str:
    """
    Format detector dict for PSD files.
    
    Args:
        detector_dict: Dictionary mapping detectors to channels
        psd_dir: Base PSD directory
        event_name: Event name
    
    Returns:
        Formatted string for psd-dict config parameter
    """
    psd_paths = []
    for detector in detector_dict.keys():
        psd_file = psd_dir / event_name / f"{detector}-psd.txt"
        psd_paths.append(f"{detector}:{psd_file}")
    
    return "{" + ", ".join(psd_paths) + "}"


def generate_config_from_h5(
    h5_file: Path,
    output_dir: Path,
    psd_dir: Path,
    waveform: Optional[str] = None,
    overwrite: bool = False,
    slurm_config: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Generate config file from a single h5 file.
    
    Args:
        h5_file: Path to h5 result file
        output_dir: Output directory for config files
        psd_dir: Directory containing extracted PSDs
        waveform: Optional specific waveform to use
        overwrite: Whether to overwrite existing config files
        slurm_config: Optional dictionary with Slurm configuration
                     {'cpus': 16, 'mem': '32G', 'time': '48:00:00', 
                      'partition': 'rome', 'env': '~/.venv/blackjax'}
    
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
        output_file = output_dir / f"{event_name}_config.ini"
        if output_file.exists() and not overwrite:
            logger.info(f"  Skipping {event_name} - config already exists (use --overwrite to regenerate)")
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
        
        # Read config from h5 file
        config_params = read_h5_config(h5_file, waveform=selected_waveform)
        
        # Special case: GW231123_135430 has malformed frequency dictionaries and detector strings
        if event_name == 'GW231123_135430':
            logger.info(f"  Special handling for GW231123_135430 (format cleaning)")
            
            # Clean frequency parameters that may contain "waveform:" entries or trailing commas
            for freq_key in ['minimum-frequency', 'maximum-frequency']:
                if freq_key in config_params:
                    val = config_params[freq_key]
                    if isinstance(val, str) and '{' in val:
                        import re
                        # Extract detector entries only, remove "waveform:" entries and clean up
                        # Match detector:value pairs (e.g., "H1:20", "L1:448")
                        detector_pairs = re.findall(r'([A-Z]\d+):\s*(\d+(?:\.\d+)?)', val)
                        if detector_pairs:
                            # Reconstruct clean format
                            val = '{ ' + ', '.join([f'{det}:{freq}' for det, freq in detector_pairs]) + ' }'
                            config_params[freq_key] = val
                            logger.info(f"    Cleaned {freq_key} format: {val}")
            
            # Fix malformed detectors string
            if 'detectors' in config_params:
                det_str = config_params['detectors']
                if '"\'' in det_str:  # Has malformed quotes like ["'H1'", "'L1'"]
                    import ast
                    try:
                        det_list = ast.literal_eval(det_str)
                        # Strip extra quotes from each detector
                        det_list_clean = [d.strip("'\"") for d in det_list]
                        config_params['detectors'] = str(det_list_clean)
                        logger.info(f"    Fixed detectors format: {config_params['detectors']}")
                    except Exception as e:
                        logger.warning(f"    Could not fix detectors format: {e}")
        
        # Check if this is LALInference format and needs special handling
        is_lalinference = config_params.get('config_format') == 'lalinference'
        if is_lalinference:
            logger.info(f"  Detected LALInference format, extracting additional parameters...")
            lai_config = extract_lalinference_config(h5_file, selected_waveform)
            # Merge LALInference config into main config (LAI values take precedence)
            config_params.update(lai_config)
        
        if not config_params:
            logger.warning(f"  No config data found for {selected_waveform}")
            return False
        
        # Extract priors from h5 file
        logger.info(f"  Extracting priors from h5 file...")
        
        if is_lalinference:
            # For LALInference: use engine-based extraction (consistent for all 6 events)
            priors_from_h5 = extract_priors_from_lalinference_engine(h5_file, selected_waveform)
            logger.info(f"  Using LALInference engine extraction method")
        else:
            # For Bilby: use standard priors/analytic extraction
            priors_from_h5 = extract_priors_from_h5(h5_file, selected_waveform)
        
        if not priors_from_h5:
            logger.warning(f"  Could not extract priors from h5 file")
            return False
        
        # Get trigger time for geocent_time prior
        trigger_time = float(config_params.get('trigger-time', 0))
        
        # Get reference frame for sky location priors
        # If None or missing, construct from detector list (detector frame)
        reference_frame = config_params.get('reference-frame', None)
        detectors = extract_detector_list(config_params.get('detectors', '[]'))
        
        if reference_frame is None or reference_frame == 'None' or reference_frame == '':
            # Use detector frame: concatenate detector names
            if len(detectors) == 1:
                # Single detector: use sky frame
                reference_frame = 'sky'
                logger.info(f"  Single detector - using sky frame")
            else:
                # Multi-detector: use detector frame (e.g., H1L1V1)
                reference_frame = ''.join(detectors)
                logger.info(f"  Multiple detectors with None reference-frame - using detector frame: {reference_frame}")
        elif reference_frame == 'sky':
            logger.info(f"  Using sky reference frame")
        else:
            logger.info(f"  Using reference frame: {reference_frame}")
        
        # Generate prior-dict string (with LALInference flag for geocent_time handling and reference frame for sky location)
        prior_dict_str = generate_prior_dict(priors_from_h5, trigger_time, is_lalinference=is_lalinference, reference_frame=reference_frame)
        
        # Check if PSDs exist
        detectors = extract_detector_list(config_params.get('detectors', '[]'))
        psd_event_dir = psd_dir / event_name
        
        if not psd_event_dir.exists():
            logger.warning(f"  PSD directory not found: {psd_event_dir}")
            logger.warning(f"  Please run extract_psd.py first for event {event_name}")
            return False
        
        missing_psds = []
        for detector in detectors:
            psd_file = psd_event_dir / f"{detector}-psd.txt"
            if not psd_file.exists():
                missing_psds.append(detector)
        
        if missing_psds:
            logger.warning(f"  Missing PSDs for detectors: {missing_psds}")
            return False
        
        # Generate channel-dict (using deglitched channels, 16kHz, or standard GWOSC)
        # Events requiring 16kHz GWOSC data (all detectors)
        EVENTS_16KHZ_ALL = ['GW190725_174728']
        
        # Events requiring mixed 16kHz/deglitched data (some detectors use 16kHz, others deglitched)
        # Format: {event_name: [list of detectors needing 16kHz]}
        EVENTS_16KHZ_MIXED = {
            'GW191105_143521': ['H1', 'L1'],  # V1 uses deglitched
            'GW190924_021846': ['H1', 'V1'],  # L1 uses deglitched
        }
        
        # Events requiring enforce-signal-duration=False
        EVENTS_NO_DURATION_CHECK = ['GW230729_082317', 'GW230806_204041']
        
        if event_name in EVENTS_16KHZ_ALL:
            # All detectors use 16kHz
            channel_dict = {det: 'GWOSC-16KHZ_R1_STRAIN' for det in detectors}
            channel_dict_str = format_channel_dict_for_config(channel_dict)
            logger.info(f"  channel-dict (16kHz all): {channel_dict_str}")
        elif event_name in EVENTS_16KHZ_MIXED:
            # Mixed: some detectors use 16kHz, others use deglitched or standard GWOSC
            dets_16khz = EVENTS_16KHZ_MIXED[event_name]
            channel_dict = {}
            deglitched_channels = get_deglitched_channels(event_name) or {}
            
            for det in detectors:
                if det in dets_16khz:
                    channel_dict[det] = 'GWOSC-16KHZ_R1_STRAIN'
                elif det in deglitched_channels:
                    channel_dict[det] = deglitched_channels[det]
                else:
                    channel_dict[det] = 'GWOSC'
            
            channel_dict_str = format_channel_dict_for_config(channel_dict)
            logger.info(f"  channel-dict (mixed 16kHz/deglitched): {channel_dict_str}")
        else:
            # Standard: use deglitched if available, otherwise GWOSC
            channel_dict = generate_channel_dict(detectors, event_name)
            channel_dict_str = format_channel_dict_for_config(channel_dict)
            
            if is_deglitched_event(event_name):
                logger.info(f"  channel-dict (deglitched): {channel_dict_str}")
            else:
                logger.info(f"  channel-dict (GWOSC): {channel_dict_str}")
        
        # Format PSD dict (using detector list)
        psd_dict_str = format_detector_dict(channel_dict, psd_dir, event_name)
        
        # Helper function to get config value with fallback
        def get_param(key, default=None):
            """Get parameter from config, return value or None if 'None' string or missing"""
            value = config_params.get(key, default)
            # Convert 'None' string to actual None
            if value == 'None' or value == 'none':
                return None
            return value
        
        # Assertions for values that should be consistent
        # Check frequency-domain-source-model (must exist)
        freq_domain_model = get_param('frequency-domain-source-model')
        if not freq_domain_model:
            logger.warning(f"  Could not fetch frequency-domain-source-model from h5 file")
        elif freq_domain_model != 'lal_binary_black_hole':
            logger.warning(f"  Unexpected frequency-domain-source-model: {freq_domain_model} (expected: lal_binary_black_hole)")
        
        # Check likelihood-type (must exist)
        likelihood_type = get_param('likelihood-type')
        if not likelihood_type:
            logger.warning(f"  Could not fetch likelihood-type from h5 file")
        elif likelihood_type != 'GravitationalWaveTransient':
            logger.warning(f"  Unexpected likelihood-type: {likelihood_type} (expected: GravitationalWaveTransient)")
        
        # Check extra-likelihood-kwargs (optional, only warn if non-empty)
        extra_likelihood = get_param('extra-likelihood-kwargs')
        if extra_likelihood and extra_likelihood not in ['{}', 'None', None]:
            logger.warning(f"  Non-empty extra-likelihood-kwargs: {extra_likelihood}")
        
        # Write config as flat INI (bilby style, not nested sections)
        config_lines = []
        
        # Calculate absolute outdir path using /home/cng
        outdir_path = Path('/home/cng/projects/jim-catalogue/outdir/IMRPhenomPv2/bilby') / event_name
        
        config_lines.append(f"label = {event_name}")
        config_lines.append(f"outdir = {outdir_path}/")
        config_lines.append(f"overwrite-outdir = True")
        
        # Disable signal duration check for events
        if event_name in EVENTS_NO_DURATION_CHECK:
            config_lines.append(f"enforce-signal-duration = False")
        
        config_lines.append(f"detectors = {get_param('detectors')}")
        config_lines.append(f"reference-frame = {reference_frame}")
        config_lines.append(f"duration = {get_param('duration')}")
        config_lines.append(f"trigger-time = {get_param('trigger-time')}")
        config_lines.append(f"sampling-frequency = {get_param('sampling-frequency')}")
        config_lines.append(f"minimum-frequency = {get_param('minimum-frequency')}")
        config_lines.append(f"maximum-frequency = {get_param('maximum-frequency')}")
        config_lines.append(f"reference-frequency = {get_param('reference-frequency')}")
        
        # Data processing - only include if not None
        deltaT = get_param('deltaT')
        if deltaT is not None:
            config_lines.append(f"deltaT = {deltaT}")
        
        post_trigger = get_param('post-trigger-duration')
        if post_trigger is not None:
            config_lines.append(f"post-trigger-duration = {post_trigger}")
        
        tukey = get_param('tukey-roll-off')
        if tukey is not None:
            config_lines.append(f"tukey-roll-off = {tukey}")
        
        resampling = get_param('resampling-method')
        if resampling is not None:
            config_lines.append(f"resampling-method = {resampling}")
        
        time_ref = get_param('time-reference')
        if time_ref is not None:
            config_lines.append(f"time-reference = {time_ref}")
        
        # waveform-generator: fetch for Bilby, hardcode for LALInference
        if is_lalinference:
            config_lines.append(f"waveform-generator = bilby.gw.waveform_generator.WaveformGenerator")
        else:
            wf_gen = get_param('waveform-generator')
            if wf_gen is not None:
                config_lines.append(f"waveform-generator = {wf_gen}")
        
        config_lines.append(f"waveform-approximant = IMRPhenomPv2")
        config_lines.append(f"frequency-domain-source-model = lal_binary_black_hole")
        
        # PN orders - only include if not None
        pn_amp = get_param('pn-amplitude-order')
        pn_phase = get_param('pn-phase-order')
        pn_spin = get_param('pn-spin-order')
        pn_tidal = get_param('pn-tidal-order')
        
        if pn_amp is not None:
            config_lines.append(f"pn-amplitude-order = {pn_amp}")
        if pn_phase is not None:
            config_lines.append(f"pn-phase-order = {pn_phase}")
        if pn_spin is not None:
            config_lines.append(f"pn-spin-order = {pn_spin}")
        if pn_tidal is not None:
            config_lines.append(f"pn-tidal-order = {pn_tidal}")
        
        config_lines.append(f"likelihood-type = GravitationalWaveTransient")
        
        config_lines.append(f"phase-marginalization = False")
        config_lines.append(f"time-marginalization = False")
        config_lines.append(f"distance-marginalization = False")
        
        # Add channel-dict (uses deglitched channels if available, otherwise GWOSC)
        config_lines.append(f"channel-dict = {channel_dict_str}")
        
        # GPS times for 16kHz frame files (calculated from trigger time)
        # Format: {event_name: gps_start_time}
        GPS_16KHZ_FRAMES = {
            'GW190725_174728': 1248112051,
            'GW191105_143521': 1256997692,  # H1, L1 (4096s duration)
            'GW190924_021846': 1253324697,  # H1, V1 (4096s duration)
        }
        
        # Generate data-dict for events requiring local frame files
        if event_name in EVENTS_16KHZ_ALL:
            # All detectors use 16kHz GWOSC data
            data_dir = Path('/home/cng/projects/jim-catalogue/data/16k')
            gps_start = GPS_16KHZ_FRAMES[event_name]
            data_dict_16k = {}
            for detector in detectors:
                frame_file = f"{detector[0]}-{detector}_GWOSC_16KHZ_R1-{gps_start}-32.gwf"
                data_dict_16k[detector] = str(data_dir / frame_file)
            data_dict_str_16k = format_data_dict_for_config(data_dict_16k)
            config_lines.append(f"data-dict = {data_dict_str_16k}")
            logger.info(f"  data-dict (16kHz all): {data_dict_str_16k}")
        elif event_name in EVENTS_16KHZ_MIXED:
            # Mixed: some detectors use 16kHz, others use deglitched
            data_dir_16k = Path('/home/cng/projects/jim-catalogue/data/16k')
            data_dir_deglitch = Path('/home/cng/projects/jim-catalogue/data')
            gps_start = GPS_16KHZ_FRAMES[event_name]
            dets_16khz = EVENTS_16KHZ_MIXED[event_name]
            
            # Determine frame duration (32s for GW190725, 4096s for others)
            frame_duration = 32 if event_name == 'GW190725_174728' else 4096
            
            data_dict_mixed = {}
            # Add 16kHz frame paths
            for detector in dets_16khz:
                if detector in detectors:
                    frame_file = f"{detector[0]}-{detector}_GWOSC_16KHZ_R1-{gps_start}-{frame_duration}.gwf"
                    data_dict_mixed[detector] = str(data_dir_16k / frame_file)
            
            # Add deglitched frame paths
            data_dict_deglitch = generate_data_dict(detectors, event_name, data_dir_deglitch, trigger_time)
            if data_dict_deglitch:
                data_dict_mixed.update(data_dict_deglitch)
            
            if data_dict_mixed:
                data_dict_str = format_data_dict_for_config(data_dict_mixed)
                config_lines.append(f"data-dict = {data_dict_str}")
                logger.info(f"  data-dict (mixed): {data_dict_str}")
            else:
                logger.warning(f"  Could not generate data-dict for mixed event {event_name}")
        elif is_deglitched_event(event_name):
            # Only deglitched data needed
            data_dir = Path('/home/cng/projects/jim-catalogue/data')
            data_dict = generate_data_dict(detectors, event_name, data_dir, trigger_time)
            if data_dict:
                data_dict_str = format_data_dict_for_config(data_dict)
                config_lines.append(f"data-dict = {data_dict_str}")
                logger.info(f"  data-dict (deglitched): {data_dict_str}")
            else:
                logger.warning(f"  Could not generate data-dict for deglitched event {event_name}")
        
        if psd_dict_str:
            config_lines.append(f"psd-dict = {psd_dict_str}")
        
        config_lines.append(prior_dict_str)
        
        config_lines.append(f"sampler = dynesty")
        config_lines.append(f"sampler-kwargs = {{'nlive': 1000, 'naccept': 60, 'check_point_plot': True, 'check_point_delta_t': 1800, 'print_method': 'interval-60', 'sample': 'acceptance-walk'}}")

        config_lines.append(f"sampling-seed = 42")
        
        # Add Slurm configuration if provided
        if slurm_config:
            # request-cpus: Controls both sampler parallelism AND SLURM ntasks-per-node
            # - Sets npool in sampler-kwargs for dynesty/cpnest/ptemcee parallel sampling
            # - bilby_pipe uses this to set ntasks-per-node in SLURM job script
            # - Do NOT add cpus-per-task or ntasks-per-node to scheduler-args
            config_lines.append(f"request-cpus = {slurm_config['cpus']}")
            config_lines.append(f"scheduler = slurm")
            
            # scheduler-args: Space-separated SBATCH directives (key=value format)
            # bilby_pipe will write these as "#SBATCH --key=value" in job scripts
            # Note: ntasks=1 is for master script; job scripts use ntasks-per-node from request-cpus
            scheduler_args = (
                f"ntasks=1 "
                f"mem={slurm_config['mem']} "
                f"partition={slurm_config['partition']} "
                f"mail-type=FAIL "
                f"mail-user=c.k.ng@uu.nl"
            )
            config_lines.append(f"scheduler-args = {scheduler_args}")
            
            # scheduler-analysis-time: Per-job walltime (overrides default 7-00:00:00)
            config_lines.append(f"scheduler-analysis-time = {slurm_config['time']}")
            
            # scheduler-env: Python environment to activate in job scripts
            config_lines.append(f"scheduler-env = {slurm_config['env']}")
            
            logger.info(f"  Added Slurm config: request-cpus={slurm_config['cpus']}, {slurm_config['mem']} memory, {slurm_config['time']} walltime, partition={slurm_config['partition']}, email notifications on failure")
        
        # Write config file
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            f.write('\n'.join(config_lines))
        
        logger.info(f"  Generated config: {output_file}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error processing {h5_file.name}: {e}", exc_info=True)
        return False


def process_h5_file_wrapper(args):
    """
    Wrapper function for multiprocessing pool.
    
    Args:
        args: Tuple of (h5_file, output_dir, psd_dir, waveform, overwrite, slurm_config)
    
    Returns:
        Tuple of (h5_file, success_bool)
    """
    h5_file, output_dir, psd_dir, waveform, overwrite, slurm_config = args
    success = generate_config_from_h5(h5_file, output_dir, psd_dir, waveform, overwrite, slurm_config)
    return (h5_file, success)


def main():
    parser = argparse.ArgumentParser(
        description='Generate jim-compatible config files from LVK PE result files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate configs for all events with default Slurm settings (24 CPUs, 40GB, 48h, genoa)
  python generate_configs.py
  
  # Generate configs without Slurm configuration
  python generate_configs.py --no-slurm
  
  # Generate config for specific event with custom resources
  python generate_configs.py --event GW150914 --slurm-cpus 24 --slurm-mem 64G --slurm-time 72:00:00
  
  # Use different partition
  python generate_configs.py --slurm-partition rome
  
  # Use custom environment path
  python generate_configs.py --slurm-env /path/to/venv/bin/activate
  
  # Use specific waveform
  python generate_configs.py --event GW150914 --waveform C01:IMRPhenomXPHM

Paths:
  This script uses hardcoded paths for /home/cng:
    - LVK PE results: /home/cng/projects/jim-catalogue/LVK_PE_results
    - PSD directory:  /home/cng/projects/jim-catalogue/data/psds
    - Output configs: /home/cng/projects/jim-catalogue/bilby_configs
  
Slurm Configuration:
  By default, configs include Slurm scheduler settings for HPC clusters:
    - request-cpus=24: Enables parallel sampling with 24 workers
    - 40GB memory (safe for 1/8 genoa node with 42GB available)
    - 48 hour walltime (adequate for dynesty with nlive=1000)
    - genoa partition (single partition for shared node usage)
    - /home/cng/.venv/bilby/bin/activate (activation script path)
    - Email notifications on job failure (mail-type=FAIL, mail-user=c.k.ng@uu.nl)
  
  Note: Multiple partitions (e.g., genoa,rome) require SLURM's --exclusive flag.
  The default uses a single partition to allow shared node usage.
  
  Email Notifications:
    - bilby_pipe's email/notification parameters only work with HTCondor
    - For SLURM, email notifications are configured via scheduler-args
    - mail-user requires full email address (e.g., 'c.k.ng@uu.nl') since MailDomain is not set
    - mail-type=FAIL sends emails only when jobs fail or are held
    - Other options: FAIL,END (both failure and completion), BEGIN, ALL
  
  How request-cpus works in bilby_pipe:
    1. Sets sampler parallelism: automatically adds npool=24 to sampler-kwargs
    2. Sets SLURM allocation: bilby_pipe writes ntasks-per-node=24 in job script
    3. No need for cpus-per-task in scheduler-args (bilby_pipe handles this)
  
  How scheduler-args works:
    - Space-separated key=value pairs (e.g., "mem=40G partition=genoa")
    - bilby_pipe writes these as "#SBATCH --key=value" in SLURM scripts
    - These override bilby_pipe defaults (nodes, mem, partition, etc.)
  
  How scheduler-analysis-time works:
    - Sets the walltime for analysis jobs (default is 7-00:00:00)
    - Can also be set via scheduler-args with "time=48:00:00"
    - Format: days-HH:MM:SS or HH:MM:SS
  
  How scheduler-env works:
    - Must point to the activation script (bin/activate), not just the venv directory
    - SLURM jobs will source this script to activate the environment
    - Use full absolute paths to avoid issues with relative paths
  
  Override these with --slurm-* arguments or disable with --no-slurm.
        """
    )
    
    parser.add_argument(
        '--catalog',
        choices=['GWTC-2.1', 'GWTC-3', 'GWTC-4.0'],
        help='Process only specific catalog'
    )
    
    parser.add_argument(
        '--event',
        type=str,
        help='Process only specific event (e.g., GW150914)'
    )
    
    parser.add_argument(
        '--waveform',
        type=str,
        help='Use specific waveform (e.g., C01:IMRPhenomXPHM)'
    )
    
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing config files'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    # Slurm configuration arguments
    parser.add_argument(
        '--slurm-cpus',
        type=int,
        default=24,
        help='Number of CPUs per job (default: 24, matches 1/8 genoa node)'
    )
    
    parser.add_argument(
        '--slurm-mem',
        type=str,
        default='40G',
        help='Memory per job (default: 40G, safe for 1/8 genoa node with 42GB)'
    )
    
    parser.add_argument(
        '--slurm-time',
        type=str,
        default='48:00:00',
        help='Walltime per job in HH:MM:SS format (default: 48:00:00)'
    )
    
    parser.add_argument(
        '--slurm-partition',
        type=str,
        default='genoa',
        help='Slurm partition (default: genoa). Note: Multiple partitions require --exclusive flag.'
    )
    
    parser.add_argument(
        '--slurm-env',
        type=str,
        default='/home/cng/.venv/bilby/bin/activate',
        help='Path to virtual environment activation script (default: /home/cng/.venv/bilby/bin/activate)'
    )
    
    parser.add_argument(
        '--no-slurm',
        action='store_true',
        help='Do not add Slurm configuration to config files'
    )
    
    args = parser.parse_args()
    
    # Hardcoded paths for /home/cng
    lvk_dir = Path('/home/cng/projects/jim-catalogue/LVK_PE_results')
    psd_dir = Path('/home/cng/projects/jim-catalogue/data/psds')
    output_dir = Path('/home/cng/projects/jim-catalogue/bilby_configs')
    
    # Set logging level
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Validate input directories
    if not lvk_dir.exists():
        logger.error(f"LVK directory not found: {lvk_dir}")
        sys.exit(1)
    
    if not psd_dir.exists():
        logger.error(f"PSD directory not found: {psd_dir}")
        logger.error("Please run extract_psd.py first to extract PSDs")
        sys.exit(1)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"PSD directory: {psd_dir}")
    
    # Prepare Slurm configuration
    slurm_config = None
    if not args.no_slurm:
        slurm_config = {
            'cpus': args.slurm_cpus,
            'mem': args.slurm_mem,
            'time': args.slurm_time,
            'partition': args.slurm_partition,
            'env': args.slurm_env
        }
        logger.info("="*60)
        logger.info("Slurm Configuration:")
        logger.info(f"  CPUs per job: {slurm_config['cpus']}")
        logger.info(f"  Memory per job: {slurm_config['mem']}")
        logger.info(f"  Walltime: {slurm_config['time']}")
        logger.info(f"  Partition: {slurm_config['partition']}")
        logger.info(f"  Environment: {slurm_config['env']}")
        logger.info("="*60)
    else:
        logger.info("Slurm configuration disabled (--no-slurm)")
    
    # Find h5 files
    h5_files = find_h5_files(lvk_dir, catalog=args.catalog)
    
    if not h5_files:
        logger.error("No h5 files found")
        sys.exit(1)
    
    # Filter by event if specified
    if args.event:
        h5_files = [f for f in h5_files if args.event in f.name]
        if not h5_files:
            logger.error(f"No files found for event: {args.event}")
            sys.exit(1)
    
    # Process files
    logger.info(f"Processing {len(h5_files)} files...")
    
    # Hardcode to use 10 processes for parallel processing, but use 1 if --event specified
    num_processes = 1 if args.event else 10
    if num_processes > 1:
        logger.info(f"Using {num_processes} parallel processes")
    else:
        logger.info(f"Using single process (--event specified or single file)")
    
    # Prepare arguments for each h5 file
    process_args = [
        (h5_file, output_dir, psd_dir, args.waveform, args.overwrite, slurm_config)
        for h5_file in h5_files
    ]
    
    success_count = 0
    fail_count = 0
    
    # Process files in parallel using multiprocessing Pool
    with Pool(processes=num_processes) as pool:
        results = pool.map(process_h5_file_wrapper, process_args)
    
    # Count successes and failures
    for h5_file, success in results:
        if success:
            success_count += 1
        else:
            fail_count += 1
    
    # Summary
    logger.info("="*60)
    logger.info(f"Config generation complete!")
    logger.info(f"  Successful: {success_count}")
    logger.info(f"  Failed: {fail_count}")
    logger.info(f"  Total: {len(h5_files)}")
    logger.info("="*60)
    
    if fail_count > 0:
        sys.exit(1)


if __name__ == '__main__':
    main()
