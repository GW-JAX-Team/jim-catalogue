# jim-catalogue

Testing different samplers with jim across all events in previous GW catalogs (GWTC-2.1, GWTC-3, GWTC-4).

## Overview

This repository contains tools and workflows for:
1. Extracting PSDs from LVK PE result files
2. Generating jim-compatible configuration files
3. Running jim samplers on catalog events
4. Comparing sampler performance across events

The goal is to systematically test different sampling methods on real gravitational wave events and prepare results suitable for public paper release.

## Repository Structure

```
jim-catalogue/
├── scripts/
│   ├── data_preparation/         # Data extraction and config generation
│   │   ├── extract_psd.py        # Extract PSDs from LVK result files
│   │   ├── generate_configs.py   # Generate jim-compatible configs
│   │   ├── lvk_data_utils.py     # Utility functions for h5 file operations
│   │   └── README.md             # Detailed usage instructions
│   └── test_psd_extraction.py    # Quick test script
├── notebooks/
│   └── explore_lvk_h5_structure.ipynb  # LVK h5 file exploration
├── data/
│   └── psds/                     # Extracted PSD files (generated)
│       └── {EVENT_NAME}/
│           ├── H1-psd.txt
│           ├── L1-psd.txt
│           └── psd_comparison.png  # Validation plot (if --plot used)
├── bilby_configs/                # Generated config files (generated)
│   └── {EVENT_NAME}_config.ini
├── LVK_PE_results/               # Downloaded LVK PE results (not in git)
│   ├── GWTC-2.1/
│   ├── GWTC-3/
│   └── GWTC-4/
└── metadata/
    └── event_metadata.csv        # Master event catalog (to be generated)
```

## Quick Start

### 1. Download LVK PE Results

Download the Parameter Estimation results from Zenodo:

**GWTC-2.1:** https://zenodo.org/record/5546676  
**GWTC-3:** https://zenodo.org/record/5546676  
**GWTC-4:** https://zenodo.org/records/13370131  

```bash
# Create directory
mkdir -p LVK_PE_results/GWTC-2.1

# Example: Download GWTC-2.1 results
cd LVK_PE_results/GWTC-2.1
wget https://zenodo.org/record/5546676/files/GWTC-2.1_AllEvents_IMRPhenomXPHM.tar.gz
tar -xzf GWTC-2.1_AllEvents_IMRPhenomXPHM.tar.gz
```

See [`scripts/data_preparation/README.md`](scripts/data_preparation/README.md) for detailed download instructions.

### 2. Extract PSDs

Extract Power Spectral Densities from LVK result files:

```bash
# Extract PSDs for all events
python scripts/data_preparation/extract_psd.py

# Or for a specific event
python scripts/data_preparation/extract_psd.py --event GW150914

# Extract with validation plot (compares extracted vs original PSD)
python scripts/data_preparation/extract_psd.py --event GW150914 --plot
```

Output: 
- `data/psds/{EVENT_NAME}/{IFO}-psd.txt` - Extracted PSD data files
- `data/psds/{EVENT_NAME}/psd_comparison.png` - Validation plot (if `--plot` used)

### 3. Generate Configs

Generate jim-compatible configuration files:

```bash
# Generate configs for all events (requires PSDs extracted first)
python scripts/data_preparation/generate_configs.py

# Or for a specific event
python scripts/data_preparation/generate_configs.py --event GW150914_095045
```

Output: `bilby_configs/{EVENT_NAME}_config.ini`

### 4. Verify Output

```bash
# Check PSD files
ls data/psds/GW150914_095045/

# Check config file
cat bilby_configs/GW150914_095045_config.ini
```

## Complete Example: GW150914

```bash
# Extract PSD with validation plot
python scripts/data_preparation/extract_psd.py --event GW150914_095045 --plot

# Generate config
python scripts/data_preparation/generate_configs.py --event GW150914_095045

# Verify outputs
ls data/psds/GW150914_095045/      # H1-psd.txt, L1-psd.txt, psd_comparison.png
cat bilby_configs/GW150914_095045_config.ini
```

The `--plot` flag generates a comparison plot overlaying the extracted PSD on top of the original PSD from the result file, useful for validating the extraction process.

See [GW150914_test_results.md](GW150914_test_results.md) for complete test results.

## Workflow Details

### Data Preparation Pipeline

1. **Download**: Get LVK PE result h5 files from Zenodo
2. **Extract PSDs**: Run `extract_psd.py` to extract PSDs from h5 files
3. **Generate Configs**: Run `generate_configs.py` to create jim-compatible configs
4. **Run Samplers**: Use generated configs with jim samplers
5. **Analyze Results**: Compare sampler performance across events

### Configuration Files

Generated configs include all parameters needed for bilby runs:
- **Basic metadata**: label, outdir
- **Detector configuration**: detectors, reference-frame, channel-dict (GWOSC hardcoded)
- **Timing parameters**: trigger-time, duration, post-trigger-duration, sampling-frequency
- **Frequency parameters**: minimum-frequency, maximum-frequency, reference-frequency
- **Waveform settings**: waveform-approximant, frequency-domain-source-model, waveform-generator, PN orders
- **Likelihood configuration**: likelihood-type, time-reference, marginalization settings
- **PSD references**: Absolute paths to extracted PSD files (psd-dict)
- **Data processing**: deltaT, tukey-roll-off, resampling-method
- **Sampler configuration**: Sampler type (dynesty), sampler-kwargs, sampling-seed
- **Prior specifications**: Complete BBH prior-dict with 17 parameters
- **No calibration**: Calibration envelopes are not included (different project)
- **No Condor parameters**: Uses Slurm instead (specify resources in submission script)

**Format handling:**
- **Bilby format** (147 events): Standard parameter extraction
- **LALInference format** (7 events): Special handling with parameters from multiple h5 groups
  - Events: GW170608_020116, GW190707_093326, GW190720_000836, GW190725_174728, GW190728_064510, GW190814_211039, GW190924_021846

Example config structure:
```ini
label = GW150914_095045
outdir = ./outdir/GW150914_095045/
detectors = ['H1', 'L1']
reference-frame = H1L1
channel-dict = {H1:GWOSC, L1:GWOSC}
psd-dict = {H1:/path/to/data/psds/GW150914_095045/H1-psd.txt, L1:/path/to/data/psds/GW150914_095045/L1-psd.txt}
waveform-approximant = IMRPhenomXPHM
sampler = dynesty
sampler-kwargs = {'nlive': 1000, 'naccept': 60, ...}
prior-dict = {
  chirp_mass = Uniform(minimum=10.0, maximum=100.0, ...),
  mass_ratio = Uniform(minimum=0.125, maximum=1.0, ...),
  ... (17 parameters total)
}
...
```

See [config_comparison.md](config_comparison.md) for detailed comparison with example configs.

## Catalog Coverage

### GWTC-2.1
- **Events**: ~50 events
- **Waveforms**: C01:IMRPhenomXPHM, C01:SEOBNRv4PHM, C01:Mixed
- **File format**: .h5

### GWTC-3
- **Events**: Additional O3a events
- **Waveforms**: C01:IMRPhenomXPHM, C01:SEOBNRv4PHM, C01:Mixed
- **File format**: .h5

### GWTC-4
- **Events**: O3b events
- **Waveforms**: C00:IMRPhenomXPHM-SpinTaylor, C00:SEOBNRv5PHM, C00:IMRPhenomXO4a, C00:NRSur7dq4, C00:Mixed
- **File format**: .hdf5
- **Note**: Uses C00 prefix instead of C01

## Dependencies

```bash
# Python packages
pip install h5py numpy pathlib

# For PSD plotting (optional, only needed with --plot flag)
pip install matplotlib pesummary
```

For jim runs, see the [jim repository](https://github.com/ThibeauWouters/jim) for dependencies.

## Development Status

- [x] Analyze h5 file structures across catalogs
- [x] Create utility functions for h5 operations
- [x] PSD extraction script
- [x] Config generation script
- [x] Test workflow on GW150914
- [x] Test on events from each catalog (Bilby and LALInference formats)
- [x] Handle LALInference format variations (7 events)
- [ ] Generate event metadata CSV
- [ ] Batch generate configs for all 154 events
- [ ] Run jim samplers on catalog events
- [ ] Analyze and compare results

## Notes

- PSDs are extracted from the result files (not from external PSD files)
- Calibration envelopes are NOT included (separate project)
- Generated configs use absolute paths for PSDs
- All events use GWOSC channel-dict: {H1:GWOSC, L1:GWOSC, V1:GWOSC}
- LALInference format (7 events) requires special parameter extraction
- The workflow is designed for batch processing of all catalog events

## Documentation

- [`scripts/data_preparation/README.md`](scripts/data_preparation/README.md) - Detailed usage for extraction scripts
- [`notebooks/explore_lvk_h5_structure.ipynb`](notebooks/explore_lvk_h5_structure.ipynb) - LVK h5 file structure exploration
- [`GW150914_test_results.md`](GW150914_test_results.md) - Complete test results for GW150914

## References

- **GWTC-2.1**: [arXiv:2111.03606](https://arxiv.org/abs/2111.03606)
- **GWTC-3**: [arXiv:2111.03634](https://arxiv.org/abs/2111.03634)
- **GWTC-4**: [arXiv:2403.xxxxx](https://arxiv.org/abs/2403.xxxxx) (update with correct reference)
- **jim**: [GitHub](https://github.com/ThibeauWouters/jim)

## License

TBD (to be determined based on publication plans)

## Contact

Thomas Ng (add contact info if desired)
