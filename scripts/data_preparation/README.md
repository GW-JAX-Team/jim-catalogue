# Data Preparation Scripts

This directory contains scripts for extracting data from LVK PE result files and preparing inputs for jim sampler runs.

## Workflow Overview

1. **Download LVK PE results** from Zenodo
2. **Extract PSDs** using `extract_psd.py`
3. **Generate configs** using `generate_configs.py`
4. **Run jim samplers** with prepared configs

## Prerequisites

### Download LVK PE Result Files

LVK PE results are available on Zenodo. Download the result files for the catalogs you want to analyze:

**GWTC-2.1:**
```bash
# Create directory structure
mkdir -p LVK_PE_results/GWTC-2.1
cd LVK_PE_results/GWTC-2.1

# Download from Zenodo (GWTC-2.1)
# https://zenodo.org/record/5546676
# Download the result files for each waveform you need:
# - C01:IMRPhenomXPHM
# - C01:SEOBNRv4PHM
# - C01:Mixed
wget https://zenodo.org/record/5546676/files/GWTC-2.1_AllEvents_IMRPhenomXPHM.tar.gz
tar -xzf GWTC-2.1_AllEvents_IMRPhenomXPHM.tar.gz
```

**GWTC-3:**
```bash
mkdir -p LVK_PE_results/GWTC-3
cd LVK_PE_results/GWTC-3

# Download from Zenodo (GWTC-3)
# https://zenodo.org/record/5546676
wget https://zenodo.org/record/5546676/files/GWTC-3_AllEvents_IMRPhenomXPHM.tar.gz
tar -xzf GWTC-3_AllEvents_IMRPhenomXPHM.tar.gz
```

**GWTC-4:**
```bash
mkdir -p LVK_PE_results/GWTC-4
cd LVK_PE_results/GWTC-4

# Download from Zenodo (GWTC-4)
# https://zenodo.org/records/13370131
# Note: GWTC-4 uses different naming (C00 prefix instead of C01)
wget https://zenodo.org/records/13370131/files/GWTC-4_AllEvents_IMRPhenomXPHM.tar.gz
tar -xzf GWTC-4_AllEvents_IMRPhenomXPHM.tar.gz
```

**Expected directory structure after download:**
```
LVK_PE_results/
├── GWTC-2.1/
│   ├── C01:IMRPhenomXPHM/
│   │   ├── GW150914_*.h5
│   │   ├── GW151012_*.h5
│   │   └── ...
│   ├── C01:SEOBNRv4PHM/
│   └── C01:Mixed/
├── GWTC-3/
│   ├── C01:IMRPhenomXPHM/
│   └── ...
└── GWTC-4/
    ├── C00:IMRPhenomXPHM-SpinTaylor/
    ├── C00:SEOBNRv5PHM/
    └── ...
```

## Scripts

### `extract_psd.py`

Extract Power Spectral Density (PSD) data from LVK result h5 files across all GWTC catalogs.

**Features:**
- Extracts PSDs from GWTC-2.1, GWTC-3, and GWTC-4 result files
- Saves PSDs as two-column text files (frequency, psd_value) compatible with bilby
- Handles multiple waveforms per event
- Supports filtering by catalog, event, or waveform

**Usage:**
```bash
# Extract PSDs from all events
python extract_psd.py --lvk-dir /path/to/LVK_PE_results

# Extract PSDs from specific catalog
python extract_psd.py --lvk-dir /path/to/LVK_PE_results --catalog GWTC-3

# Extract PSD for specific event
python extract_psd.py --lvk-dir /path/to/LVK_PE_results --event GW150914

# Use specific waveform
python extract_psd.py --lvk-dir /path/to/LVK_PE_results --waveform C01:IMRPhenomXPHM

# Overwrite existing PSDs
python extract_psd.py --lvk-dir /path/to/LVK_PE_results --overwrite
```

**Output structure:**
```
data/psds/
├── GW150914/
│   ├── H1-psd.txt
│   └── L1-psd.txt
├── GW151012/
│   ├── H1-psd.txt
│   └── L1-psd.txt
└── ...
```

**Arguments:**
- `--lvk-dir`: Path to LVK PE results directory (default: `./LVK_PE_results`)
- `--output-dir`: Output directory for PSD files (default: `./data/psds`)
- `--catalog`: Process only specific catalog (`GWTC-2.1`, `GWTC-3`, `GWTC-4`)
- `--event`: Process only specific event (e.g., `GW150914`)
- `--waveform`: Use specific waveform (e.g., `C01:IMRPhenomXPHM`)
- `--overwrite`: Overwrite existing PSD files
- `--verbose`: Enable verbose logging

### `generate_configs.py` *(Coming soon)*

Generate jim-compatible config files from LVK result metadata.

## Dependencies

- Python 3.8+
- h5py
- numpy
- pathlib (standard library)

## Output Format

### PSD Files

PSD files are saved as two-column ASCII text files:
```
# Frequency [Hz]  PSD [1/Hz]
# Extracted from LVK PE results for GW150914 detector H1
1.000000000000000000e+01  1.234567890123456789e-45
1.025000000000000000e+01  1.234567890123456789e-45
...
```

This format is directly compatible with bilby's `psd-dict` parameter in config files.

### `generate_configs.py`

Generate jim-compatible config files from LVK result metadata.

**Features:**
- Extracts configuration parameters from LVK h5 files
- Generates bilby-compatible INI files for jim runs
- Points to extracted PSD files automatically
- Handles both Bilby and LALInference config formats
- Hardcodes GWOSC channel-dict for all events
- Extracts all required parameters following CONFIG_GENERATION.md specifications
- No calibration parameters (not needed for this project)

**Usage:**
```bash
# Generate configs for all events (after extracting PSDs)
python generate_configs.py --lvk-dir /path/to/LVK_PE_results --psd-dir /path/to/data/psds

# Generate config for specific event
python generate_configs.py --event GW150914_095045

# Use specific waveform
python generate_configs.py --event GW150914_095045 --waveform C01:IMRPhenomXPHM

# Overwrite existing configs
python generate_configs.py --event GW150914_095045 --overwrite

# Enable verbose logging
python generate_configs.py --event GW150914_095045 --verbose
```

**Output structure:**
```
bilby_configs/
├── GW150914_095045_config.ini
├── GW151012_091854_config.ini
└── ...
```

**Arguments:**
- `--lvk-dir`: Path to LVK PE results directory (default: `./LVK_PE_results`)
- `--psd-dir`: Directory containing extracted PSDs (default: `./data/psds`)
- `--output-dir`: Output directory for config files (default: `./bilby_configs`)
- `--catalog`: Process only specific catalog (`GWTC-2.1`, `GWTC-3`, `GWTC-4`)
- `--event`: Process only specific event (e.g., `GW150914`)
- `--waveform`: Use specific waveform (e.g., `C01:IMRPhenomXPHM`)
- `--overwrite`: Overwrite existing config files
- `--verbose`: Enable verbose logging

**Generated config sections:**
- **Basic metadata**: label, outdir
- **Detector config**: detectors, reference-frame, channel-dict (GWOSC)
- **Timing**: trigger-time, duration, post-trigger-duration, sampling-frequency
- **Frequency**: minimum-frequency, maximum-frequency, reference-frequency
- **Waveform**: waveform-approximant, frequency-domain-source-model, waveform-generator, PN orders
- **Likelihood**: likelihood-type, time-reference, marginalization flags
- **PSD**: psd-dict (pointing to extracted PSDs)
- **Data processing**: deltaT, tukey-roll-off, resampling-method
- **Sampler**: sampler type (dynesty), sampler-kwargs, sampling-seed
- **Priors**: prior-dict with standard BBH priors (17 parameters)

**Format handling:**
- **Bilby format** (147 events): Extracts most parameters from `config_file/config` and `priors/analytic`
- **LALInference format** (7 events): Special handling with parameters from multiple h5 groups
  - Events: GW170608_020116, GW190707_093326, GW190720_000836, GW190725_174728, GW190728_064510, GW190814_211039, GW190924_021846
  - trigger-time from `skymap/meta_data/gps_time`
  - post-trigger-duration hardcoded to 2.0
  - reference-frame from first two detectors
  - geocent_time prior hardcoded to trigger_time±0.1
  - pn-amplitude-order from `config_file/engine/amporder`

**Note**: Condor accounting parameters (accounting, accounting-user, request-cpus) are NOT included since this project uses Slurm. Specify resources in your Slurm submission script instead.

## Complete Workflow Example

Here's a complete example for processing GW150914:

```bash
cd /path/to/jim-catalogue

# Step 1: Extract PSDs
python scripts/data_preparation/extract_psd.py --event GW150914_095045

# Step 2: Generate config
python scripts/data_preparation/generate_configs.py --event GW150914_095045

# Step 3: Check outputs
ls data/psds/GW150914_095045/
ls bilby_configs/GW150914_095045_config.ini

# Step 4: Verify config content
cat bilby_configs/GW150914_095045_config.ini
```

## Output Format

### Config Files

Config files are generated in bilby INI format (flat structure, not nested sections):

```ini
label = GW150914_095045
outdir = ./outdir/GW150914_095045/
detectors = ['H1', 'L1']
reference-frame = H1L1
channel-dict = {H1:GWOSC, L1:GWOSC}
duration = 4
trigger-time = 1126259462.391
reference-frequency = 20
sampling-frequency = 2048
maximum-frequency = {H1:896, L1:896}
minimum-frequency = {H1:20, L1:20}
waveform-approximant = IMRPhenomXPHM
frequency-domain-source-model = lal_binary_black_hole
waveform-generator = bilby.gw.waveform_generator.WaveformGenerator
pn-amplitude-order = 0
pn-phase-order = -1
pn-spin-order = -1
pn-tidal-order = -1
likelihood-type = GravitationalWaveTransient
time-reference = geocent
phase-marginalization = False
time-marginalization = False
distance-marginalization = False
psd-dict = {H1:/path/to/data/psds/GW150914_095045/H1-psd.txt, L1:/path/to/data/psds/GW150914_095045/L1-psd.txt}
deltaT = 0.2
post-trigger-duration = 2.0
tukey-roll-off = 0.4
resampling-method = lal
sampler = dynesty
sampling-seed = None
sampler-kwargs = {'nlive': 1000, 'naccept': 60, 'check_point_plot': True, 'check_point_delta_t': 1800, 'print_method': 'interval-60', 'sample': 'acceptance-walk'}
prior-dict = {
  a_1 = Uniform(minimum=0, maximum=0.99, name='a_1', latex_label='$a_1$', unit=None, boundary=None),
  a_2 = Uniform(minimum=0, maximum=0.99, name='a_2', latex_label='$a_2$', unit=None, boundary=None),
  chirp_mass = Uniform(minimum=10.0, maximum=100.0, name='chirp_mass', latex_label='$\\mathcal{M}$', unit=None, boundary=None),
  mass_ratio = Uniform(minimum=0.125, maximum=1.0, name='mass_ratio', latex_label='$q$', unit=None, boundary=None),
  ... (17 parameters total)
}
```

### PSD Files

## Notes

- PSDs are extracted from the first available waveform by default
- If multiple waveforms exist for an event, they typically have the same PSDs
- The script automatically creates the output directory structure
- Existing PSDs are skipped unless `--overwrite` is specified
- Config generation requires PSDs to be extracted first
- Generated configs do NOT include calibration parameters (not needed for this project)
- All events use GWOSC channel-dict: {H1:GWOSC, L1:GWOSC, V1:GWOSC}
- LALInference format events (7 total) require special parameter extraction handling
- Log messages indicate which files are processed and any errors encountered

## Troubleshooting

**No h5 files found:**
- Check that `--lvk-dir` points to the correct directory containing GWTC-2.1, GWTC-3, and/or GWTC-4 subdirectories

**Could not extract event name:**
- Verify that h5 files follow the expected naming convention (e.g., `GW150914_*_result.h5`)

**No PSD data found:**
- Some events or waveforms may not have PSDs in the result files
- Check the log output for specific error messages

**PSD directory not found (generate_configs.py):**
- Run `extract_psd.py` first to extract PSDs before generating configs

**Missing PSDs for detectors:**
- Ensure PSDs were successfully extracted for all detectors in the event
- Check that the PSD files exist in `data/psds/{EVENT_NAME}/`

**Permission errors:**
- Ensure you have write permissions for the output directories
