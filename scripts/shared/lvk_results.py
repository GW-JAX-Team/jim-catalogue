"""Read event metadata, configurations, and PSDs from LVK result files."""

import re
from pathlib import Path

import h5py
import numpy as np


def get_event_name_from_filename(filename: str | Path) -> str | None:
    """Extract event name from LVK result filename."""
    filename = Path(filename).name

    # Pattern for GWTC-2.1 and GWTC-3: GW[YY][MM][DD]_[hh][mm][ss] Pattern for GWTC-4.0: Same
    # format
    pattern = r"(GW\d{6}_\d{6})"
    match = re.search(pattern, filename)

    if match:
        return match.group(1)
    return None


def get_catalog_from_path(filepath: str | Path) -> str | None:
    """Determine catalog (GWTC-2.1, GWTC-3, or GWTC-4.0) from file path."""
    filepath = Path(filepath)

    # Check if path contains catalog directory
    for part in filepath.parts:
        if "GWTC-2.1" in part or "GWTC2p1" in part:
            return "GWTC-2.1"
        elif "GWTC-3" in part or "GWTC3p0" in part:
            return "GWTC-3"
        elif "GWTC-4.0" in part or "GWTC4p0" in part:
            return "GWTC-4.0"

    # Check filename
    filename = filepath.name
    if "GWTC2p1" in filename:
        return "GWTC-2.1"
    elif "GWTC3p0" in filename:
        return "GWTC-3"
    elif "GWTC4p0" in filename:
        return "GWTC-4.0"

    return None


def get_available_waveforms(h5_file: str | Path | h5py.File) -> list[str]:
    """Get list of available waveform approximants (datasets) in h5 file."""
    if isinstance(h5_file, (str, Path)):
        with h5py.File(h5_file, "r") as f:
            return list(f.keys())
    else:
        return list(h5_file.keys())


def extract_detector_list(detectors_str: str) -> list[str]:
    """Parse detector string from config into list of detector names."""
    # Remove brackets and quotes
    cleaned = detectors_str.strip("[]'\" ")
    # Split by comma and clean each detector name
    detectors = [d.strip("'\" ") for d in cleaned.split(",") if d.strip()]
    return detectors


def search_dict_key_path(
    nested_dict: h5py.Group | dict, target_key: str, current_path: list[str] | None = None
) -> list[str] | None:
    """Search for the path to a target key in a nested dictionary or h5 group."""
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


def extract_config_value(config_group: h5py.Group, key: str) -> str | None:
    """Extract a configuration value from h5 config group."""
    # Check bilby format first (config subgroup)
    if "config" in config_group:
        path = search_dict_key_path(config_group["config"], key)
        if path:
            try:
                value = config_group["config"]
                for k in path:
                    value = value[k]
                result = value[()]
                if isinstance(result, np.ndarray) and len(result) > 0:
                    if isinstance(result[0], bytes):
                        return result[0].decode("UTF-8")
                    return str(result[0])
                return str(result)
            except Exception:
                pass

    # Try lalinference format - specific known locations
    try:
        # Map of keys to their lalinference locations
        lai_map = {
            "detectors": ("analysis", "ifos"),
            "duration": ("engine", "seglen"),
            "sampling-frequency": ("engine", "srate"),
            "maximum-frequency": ("lalinference", "fhigh"),
            "minimum-frequency": ("lalinference", "flow"),
            "reference-frequency": ("engine", "fref"),
            "channel-dict": ("data", "channels"),
        }

        if key in lai_map:
            group_path, subkey = lai_map[key]
            if group_path in config_group and subkey in config_group[group_path]:
                value = config_group[group_path][subkey][()]
                if isinstance(value, np.ndarray) and len(value) > 0:
                    if isinstance(value[0], bytes):
                        result = value[0].decode("UTF-8")
                        # Remove comments for channel-dict
                        if key == "channel-dict":
                            result = result.split("#")[0]
                        return result
                return str(value)
    except Exception:
        pass

    return None


def read_h5_config(h5_file: str | Path, waveform: str | None = None) -> dict[str, str]:
    """Read configuration parameters from LVK PE result h5 file."""
    config = {}

    with h5py.File(h5_file, "r") as f:
        # Get waveform group
        if waveform is None:
            waveform = list(f.keys())[0]
        elif waveform not in f:
            raise ValueError(f"Waveform {waveform} not found in file. Available: {list(f.keys())}")

        wf_group = f[waveform]

        if "config_file" not in wf_group:
            return config

        config_group = wf_group["config_file"]

        # Try bilby format first: config_file/config group with all parameters
        if "config" in config_group:
            config["config_format"] = "bilby"
            config_subgroup = config_group["config"]

            # Extract ALL config parameters
            for key in config_subgroup.keys():
                try:
                    val = config_subgroup[key][()][0]  # Get first element from array
                    if isinstance(val, bytes):
                        val = val.decode("utf-8")

                    # Normalize parameter names: convert underscores to dashes This handles
                    # inconsistencies in LVK data releases
                    normalized_key = key.replace("_", "-")

                    # Clean malformed frequency dictionaries from GWTC-4.0
                    if normalized_key in ["minimum-frequency", "maximum-frequency"]:
                        if isinstance(val, str) and "{" in val and "waveform:" in val:
                            import re

                            # Extract only detector:value pairs (e.g., "H1:20", "L1:448") This
                            # removes the extraneous "waveform:" entries
                            detector_pairs = re.findall(r"([A-Z]\d+):\s*(\d+(?:\.\d+)?)", val)
                            if detector_pairs:
                                # Reconstruct with GWTC-4.0 format: H1:20,L1:20, (no spaces,
                                # trailing comma+space)
                                val = (
                                    "{ "
                                    + ",".join([f"{det}:{freq}" for det, freq in detector_pairs])
                                    + ", }"
                                )

                    config[normalized_key] = str(val)
                except Exception as e:
                    print(f"Warning: Could not read config parameter '{key}': {e}")

            return config

        # Fall back to lalinference format if bilby format not found
        config["config_format"] = "lalinference"

        # Extract key parameters using the helper function
        keys_to_extract = [
            "trigger-time",
            "detectors",
            "channel-dict",
            "duration",
            "sampling-frequency",
            "maximum-frequency",
            "minimum-frequency",
            "reference-frequency",
            "waveform-approximant",
            "pn-amplitude-order",
            "pn-phase-order",
            "frequency-domain-source-model",
        ]

        for key in keys_to_extract:
            value = extract_config_value(config_group, key)
            if value:
                config[key] = value

        # Get waveform approximant from metadata if not in config
        if "waveform-approximant" not in config or config["waveform-approximant"] == "None":
            if "approximant" in wf_group:
                approx = wf_group["approximant"][()]
                if isinstance(approx, np.ndarray) and len(approx) > 0:
                    if isinstance(approx[0], bytes):
                        config["waveform-approximant"] = approx[0].decode("UTF-8")

        # Get reference frequency from metadata if not in config
        if "reference-frequency" not in config or config["reference-frequency"] == "None":
            if "meta_data" in wf_group and "meta_data" in wf_group["meta_data"]:
                if "f_ref" in wf_group["meta_data"]["meta_data"]:
                    f_ref = wf_group["meta_data"]["meta_data"]["f_ref"][()]
                    if isinstance(f_ref, np.ndarray):
                        config["reference-frequency"] = str(f_ref[0])

    return config


def extract_psd_data(h5_file: str | Path, waveform: str | None = None) -> dict[str, np.ndarray]:
    """Extract Power Spectral Density (PSD) data from LVK PE result h5 file."""
    psds = {}

    with h5py.File(h5_file, "r") as f:
        # Get waveform group
        if waveform is None:
            waveform = list(f.keys())[0]
        elif waveform not in f:
            raise ValueError(f"Waveform {waveform} not found in file. Available: {list(f.keys())}")

        wf_group = f[waveform]

        # Check for PSDs
        if "psds" not in wf_group:
            return psds

        psd_group = wf_group["psds"]

        for detector in psd_group.keys():
            psd_data = psd_group[detector][()]

            # PSDs should be 2-column arrays: [frequency, psd_value]
            if len(psd_data.shape) == 2 and psd_data.shape[1] == 2:
                psds[detector] = psd_data
            else:
                print(f"Warning: Unexpected PSD shape for {detector}: {psd_data.shape}")

    return psds
