# Technical Reference: Config Generation Principles

This document records the technical specifications and principles for generating bilby configuration files from LVK PE results.

## Table of Contents

1. [Event Selection](#event-selection)
2. [Config Parameter Reference](#config-parameter-reference)
3. [File Format Support](#file-format-support)
4. [Data Specifications](#data-specifications)
5. [Prior Specifications](#prior-specifications)
6. [Channel Naming Conventions](#channel-naming-conventions)

---

## Event Selection

### Total Events: 151 BBH Events

The event list (`event_list.txt`) includes all binary black hole (BBH) events from the following LVK population studies:

**GWTC-3 (through O3):**
```bibtex
@article{KAGRA:2021duu,
    author = "Abbott, R. and others",
    collaboration = "KAGRA, VIRGO, LIGO Scientific",
    title = "{Population of Merging Compact Binaries Inferred Using Gravitational Waves through GWTC-3}",
    eprint = "2111.03634",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.HE",
    reportNumber = "LIGO-P2100239",
    doi = "10.1103/PhysRevX.13.011048",
    journal = "Phys. Rev. X",
    volume = "13",
    number = "1",
    pages = "011048",
    year = "2023"
}
```

**GWTC-4 (O4a):**
```bibtex
@article{LIGOScientific:2025pvj,
    author = "Abac, A. G. and others",
    collaboration = "LIGO Scientific, VIRGO, KAGRA",
    title = "{GWTC-4.0: Population Properties of Merging Compact Binaries}",
    eprint = "2508.18083",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.HE",
    reportNumber = "LIGO-P2400004",
    month = "8",
    year = "2025"
}
```

### Excluded Events (3 total)

From the original 154 BBH events, three were excluded:

1. **GW190814_211039**: Uncertain classification - either NSBH or BBH (mentioned in Abbott et al. 2023 as ambiguous)
2. **GW170729_185629**: Missing Virgo PSD - analyzed with H1+L1+V1 but only H1/L1 PSDs available
3. **GW170809_082821**: Missing Virgo PSD - analyzed with H1+L1+V1 but only H1/L1 PSDs available

**Final count: 151 events** with complete data for analysis.

---

## Config Parameter Reference

Complete list of all bilby_pipe config parameters and how they're handled.

**Treatment Legend:**
- **HARDCODE**: Fixed value explicitly written to config file for all events
- **FETCH**: Value extracted from h5 result file (differs per event/format)
- **DEFAULT**: Not specified in config - bilby_pipe uses its default behavior

### Calibration Arguments

| Parameter | Treatment |
|-----------|-----------|
| `calibration-model` | DEFAULT |
| `spline-calibration-*` | DEFAULT |
| `calibration-prior-boundary` | DEFAULT |

**Note:** Calibration parameters are not included (not needed for this project).

### Data Generation Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Notes |
|-----------|--------------|---------------------|-----------|-------|
| `trigger-time` | From `config_file/config` | From `skymap/meta_data/gps_time` | FETCH | |
| `data-dict` | - | - | HARDCODE (conditional) | For 21 deglitched events + 3 16kHz events (1 all-detector, 2 mixed) |
| `channel-dict` | GWOSC or deglitched | GWOSC or deglitched | HARDCODE | Uses deglitched channels for 21 events, GWOSC-16KHZ_R1_STRAIN for 16kHz data, or mixed |
| All others | - | - | DEFAULT | |

### Detector Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Notes |
|-----------|--------------|---------------------|-----------|-------|
| `detectors` | From `config_file/config` | From `--ifo` args | FETCH | |
| `duration` | From `config_file/config` | From `--seglen` | FETCH | LAL: verify --seglen == segment_length |
| `psd-dict` | Paths to extracted PSDs | Paths to extracted PSDs | HARDCODE | |
| `post-trigger-duration` | From `config_file/config` | Hardcode to `2.0` | FETCH/HARDCODE | |
| `sampling-frequency` | From `config_file/config` | From `--srate` | FETCH | LAL: verify --srate == sample_rate. |
| `maximum-frequency` | From `config_file/config` | From `config_file/lalinference/fhigh` | FETCH | Per-detector dict. **Note:** GW231123_135430 requires format cleaning |
| `minimum-frequency` | From `config_file/config` | From `config_file/lalinference/flow` | FETCH | Per-detector dict. **Note:** GW231123_135430 requires format cleaning |
| `tukey-roll-off` | From `config_file/config` | - | FETCH/DEFAULT | Not available in LAL |
| `resampling-method` | From `config_file/config` | - | FETCH/DEFAULT | Not available in LAL |
| All others | - | - | DEFAULT | |

### Likelihood Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Notes |
|-----------|--------------|---------------------|-----------|-------|
| `distance-marginalization` | `False` | `False` | HARDCODE | |
| `phase-marginalization` | `False` | `False` | HARDCODE | |
| `time-marginalization` | `False` | `False` | HARDCODE | |
| `reference-frame` | From `config_file/config` | `sky` (single-detector) or all detectors concatenated (multi-detector) | FETCH | |
| `time-reference` | From `config_file/config` | - | FETCH/DEFAULT | |
| `likelihood-type` | `GravitationalWaveTransient` | `GravitationalWaveTransient` | HARDCODE | Verify matches expected |
| All others | - | - | DEFAULT | |

### Job Submission Arguments

| Parameter | Treatment | Notes |
|-----------|-----------|-------|
| `label` | HARDCODE | Event name |
| `outdir` | HARDCODE | `./outdir/{EVENT}/` |
| `overwrite-outdir` | HARDCODE | `True` |
| `request-cpus` | HARDCODE | `24` |
| `scheduler` | HARDCODE | `slurm` |
| `scheduler-args` | HARDCODE | `ntasks=1 mem=40G time=48:00:00 partition=genoa mail-type=FAIL mail-user=c.k.ng@uu.nl` |
| `scheduler-env` | HARDCODE | Path to virtual environment |
| All others | DEFAULT | |

**Important Notes on Slurm Configuration:**

The `request-cpus` parameter serves two critical functions:
1. **Parallel Sampling**: Sets `npool` in sampler-kwargs automatically for dynesty
2. **SLURM Resources**: bilby_pipe translates this to `ntasks-per-node` in SLURM script

**Do NOT use `cpus-per-task` in `scheduler-args`** - bilby_pipe handles CPU allocation through `request-cpus`.

**Standard Configuration:**
```ini
request-cpus = 24
scheduler = slurm
scheduler-args = ntasks=1 mem=40G time=48:00:00 partition=genoa mail-type=FAIL mail-user=c.k.ng@uu.nl
scheduler-env = /home/cng/.venv/bilby/bin/activate
```

This results in:
- 24 parallel workers for dynesty sampling
- SLURM job with `--ntasks-per-node=24`
- 40GB memory allocation
- 48-hour walltime
- Email notifications on job failure (sent to c.k.ng@uu.nl)

### Prior Arguments

| Parameter | Bilby Format | LALInference Format | Treatment |
|-----------|--------------|---------------------|-----------|
| `prior-dict` | **See Prior Details Below** | **See Prior Details Below** | HARDCODE+FETCH |
| `deltaT` | From `config_file/config` | - | FETCH/DEFAULT |
| All others | DEFAULT | |

### Sampler Arguments

| Parameter | Bilby/LALInference | Treatment |
|-----------|-------------------|-----------|
| `sampler` | `dynesty` | HARDCODE |
| `sampling-seed` | `42` | HARDCODE |
| `sampler-kwargs` | Acceptance-walk config | HARDCODE |
| All others | DEFAULT | |

**Sampler-kwargs value:**
```python
{
    'nlive': 1000,
    'naccept': 60,
    'check_point_plot': True,
    'check_point_delta_t': 1800,
    'print_method': 'interval-60',
    'sample': 'acceptance-walk'
}
```

### Waveform Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Notes |
|-----------|--------------|---------------------|-----------|-------|
| `waveform-generator` | From `config_file/config` | `bilby.gw.waveform_generator.WaveformGenerator` | FETCH/HARDCODE | Bilby: fetch. LAL: hardcode |
| `reference-frequency` | From `config_file/config` | From `--fref` | FETCH | LAL: verify --fref == f_ref |
| `waveform-approximant` | From h5 | From h5 | FETCH | Uses waveform from h5 file |
| `pn-spin-order` | From `config_file/config` | - | FETCH/DEFAULT | Not in LAL |
| `pn-tidal-order` | From `config_file/config` | - | FETCH/DEFAULT | Not in LAL |
| `pn-phase-order` | From `config_file/config` | - | FETCH/DEFAULT | Not in LAL |
| `pn-amplitude-order` | From `config_file/config` | From `config_file/engine/amporder` | FETCH | |
| `frequency-domain-source-model` | `lal_binary_black_hole` | Same | HARDCODE | Verify matches expected |
| All others | DEFAULT | | |

---

## File Format Support

### Bilby Format (145 events)

**Characteristics:**
- Priors from `priors/analytic` group in h5 file
- Config from `config_file/config` group
- Standard parameter extraction

**Supported Parameters:**
- All detector, waveform, and likelihood parameters
- Complete prior specifications
- PN orders (amplitude, phase, spin, tidal)
- Time/frequency domain settings

#### Parameter Name Normalization

**Applied universally via `lvk_data_utils.read_h5_config()`:**
- All parameter names automatically normalized: underscore → dash (e.g., `trigger_time` → `trigger-time`)
- Handles inconsistencies across LVK data releases (GWTC-2.1, GWTC-3, GWTC-4)
- Eliminates need for event-specific parameter name mapping

**Examples:**
- `trigger_time` → `trigger-time`
- `sampling_frequency` → `sampling-frequency`
- `minimum_frequency` → `minimum-frequency`
- `maximum_frequency` → `maximum-frequency`
- `reference_frequency` → `reference-frequency`
- `reference_frame` → `reference-frame`

#### Special Case: GW231123_135430 (Data Format Issues)

**Issue:** Contains malformed data formats in h5 file (not parameter naming - that's handled by normalization).

**Special Handling Required:**
1. **Frequency format cleaning:** Removes extraneous "waveform:" entries from frequency dictionaries
2. **Detector string correction:** Fixes malformed detector list format with extra quotes

**Example raw values from h5:**
- `minimum_frequency`: `"{ H1:20,L1:20, waveform: 10.0  }"` → cleaned to `"{ H1:20, L1:20 }"`
- `maximum_frequency`: `"{ H1:448,L1:448, }"` → cleaned to `"{ H1:448, L1:448 }"`
- `detectors`: `"[\"'H1'\", \"'L1'\"]"` → fixed to `"['H1', 'L1']"`
- `reference_frame`: `"L1H1"` (extracted correctly after parameter normalization)

**Note:** Parameter names are automatically normalized (e.g., `trigger_time` → `trigger-time`), so no manual mapping needed.

### LALInference Format (6 events)

**Events:**
- GW170608_020116
- GW190707_093326
- GW190720_000836
- GW190725_174728
- GW190728_064510
- GW190924_021846

**Characteristics:**
- Priors from `config_file/engine` group
- Config from `meta_data/meta_data` and `config_file/lalinference`
- Requires special parameter extraction

**Special Handling:**
- `trigger-time` from `skymap/meta_data/gps_time`
- `post-trigger-duration` hardcoded to `2.0`
- `reference-frame` constructed from detector list:
  - Multi-detector (2+): Concatenate detector names (e.g., H1L1, H1L1V1)
  - Single-detector: Use `sky` frame (ra/dec)
- `geocent_time` prior hardcoded to `trigger_time ± 0.1`
- `pn-amplitude-order` from `config_file/engine/amporder`
- PN phase/spin/tidal orders use defaults (not available)

---

## Data Specifications

### Overview

**22 out of 154 events** require special data handling:
- **21 events** require deglitched/glitch-subtracted strain data
- **3 events** require 16kHz GWOSC data for high sampling rate analysis (1 all-detector, 2 mixed with deglitched)

### Standard Channels (Non-deglitched)

**GWTC-1 (O1/O2):**
- H1/L1: `DCS-CALIB_STRAIN_C02`, `DCH-CLEAN_STRAIN_C02`
- V1: `Hrec_hoft_V1O2Repro1A_16384Hz`, `Hrec_hoft_V1O2Repro2A_16384Hz`
- G1: `DER_DATA_H`

**GWTC-2.1/GWTC-3 (O3a/O3b):**
- H1/L1: `DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01`
- V1: `Hrec_hoft_16384Hz`, `Hrec_hoft_V1O3ARepro1A_16384Hz`

**GWTC-4 (O4a):**
- H1/L1: `GDS-CALIB_STRAIN_CLEAN_AR`, `GDS-CALIB_STRAIN_CLEAN`

### Deglitched Channel Types

**O3 Events (GWTC-2.1, GWTC-3):**
- `T1700406_v4` suffix - LIGO BayesWave glitch model
- `P1800169_v4` suffix - LIGO BayesWave glitch model

**O4 Events (GWTC-4):**
- `BAYESWAVE_S00` suffix - BayesWave glitch subtraction
- `AR_BAYESWAVE_S00` suffix - Autoregressive BayesWave glitch subtraction

### Deglitched Events by Catalog

**GWTC-2.1 (O3a) - 5 events:**
- GW190413_134308 (L1: T1700406_v4)
- GW190503_185404 (L1: T1700406_v4)
- GW190513_205428 (L1: T1700406_v4)
- GW190701_203306 (L1: T1700406_v4)
- GW190924_021846 (L1: T1700406_v4)

**GWTC-3 (O3b) - 4 events:**
- GW191105_143521 (V1: T1700406_v4)
- GW191109_010717 (H1, L1: T1700406_v4)
- GW191127_050227 (H1: T1700406_v4)
- GW200129_065458 (L1: P1800169_v4)

**GWTC-4 (O4a) - 12 events:**
- GW230606_004305 (H1: BAYESWAVE_S00)
- GW230707_124047 (H1: BAYESWAVE_S00)
- GW230708_053705 (H1: BAYESWAVE_S00)
- GW230806_204041 (H1: AR_BAYESWAVE_S00)
- GW230819_171910 (L1: BAYESWAVE_S00)
- GW231113_122623 (L1: BAYESWAVE_S00)
- GW231114_043211 (H1: BAYESWAVE_S00)
- GW231118_090602 (H1: BAYESWAVE_S00)
- GW231123_135430 (H1: BAYESWAVE_S00)
- GW231129_081745 (L1: BAYESWAVE_S00)
- GW231221_135041 (H1: AR_BAYESWAVE_S00)
- GW231223_032836 (H1: BAYESWAVE_S00)

**Total: 21 deglitched events** across three catalogs

### Special 16kHz Events

Three events require 16kHz GWOSC data due to sampling frequency configuration:

#### 1. GW190725_174728 (GWTC-2.1) - All Detectors Use 16kHz

- **All detectors** use 16kHz GWOSC data
- **Channels:** `GWOSC-16KHZ_R1_STRAIN`
- **Data files:** `data/16k/`
  - `H-H1_GWOSC_16KHZ_R1-1248112051-32.gwf`
  - `L-L1_GWOSC_16KHZ_R1-1248112051-32.gwf`
  - `V-V1_GWOSC_16KHZ_R1-1248112051-32.gwf`
- **Frame duration:** 32 seconds
- **Trigger time:** 1248112066.453929
- **Note:** NOT a deglitched event - uses standard GWOSC strain at 16kHz

#### 2. GW191105_143521 (GWTC-3) - Mixed 16kHz + Deglitched

- **H1, L1:** Use 16kHz GWOSC (`GWOSC-16KHZ_R1_STRAIN`)
- **V1:** Uses deglitched (`V1:Hrec_hoft_16384Hz_T1700406_v4`)
- **Data files:**
  - 16kHz: `H-H1_GWOSC_16KHZ_R1-1256999724-32.gwf`, `L-L1_GWOSC_16KHZ_R1-1256999724-32.gwf`
  - Deglitched: `V-V1Online_T1700406_v4-1256998000-2000.gwf` (non-standard naming, 2000s duration)
- **Trigger time:** 1257000929.647217
- **Note:** V1 uses deglitched with unusual file naming and shorter duration

#### 3. GW190924_021846 (GWTC-2.1) - Mixed 16kHz + Deglitched

- **H1, V1:** Use 16kHz GWOSC (`GWOSC-16KHZ_R1_STRAIN`)
- **L1:** Uses deglitched (`L1:DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01_T1700406_v4`)
- **Data files:**
  - 16kHz: `H-H1_GWOSC_16KHZ_R1-1253326729-32.gwf`, `V-V1_GWOSC_16KHZ_R1-1253326729-32.gwf`
  - Deglitched: `L-L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1253322752-4096.gwf`
- **Trigger time:** 1253326744.830689
- **Note:** L1 deglitched data has 4096 Hz sampling, so H1/V1 need 16kHz to avoid resampling issues

**Implementation:** Mixed events use `EVENTS_16KHZ_MIXED` dict in `generate_configs.py` to specify which detectors need 16kHz vs deglitched data.

### Frame File GPS Time Overrides

Most deglitched frame files follow the standard GPS calculation: `gps_start = (int(trigger_time) // 4096) * 4096`. However, **4 events** require hardcoded GPS times in `FRAME_GPS_OVERRIDES` (in `deglitched_channel_mapping.py`) because their actual frame files don't follow this pattern:

#### GW191109_010717 - Different Segments per Detector

- **H1:** GPS start 1258864640 (different segment than formula would predict)
- **L1:** GPS start 1257295872 (matches formula)
- **Reason:** H1 and L1 deglitched files cover different 4096s time segments
- **Frame files:**
  - `H-H1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1258864640-4096.gwf`
  - `L-L1_HOFT_CLEAN_SUB60HZ_C01_T1700406_v4-1257295872-4096.gwf`

#### GW200129_065458 - Non-Standard P1800169_v4 GPS Time

- **L1:** GPS start 1264314068 (formula gives 1264312320)
- **Reason:** P1800169_v4 glitch model file has custom GPS start time
- **Frame file:** `L-L1_HOFT_CLEAN_SUB60HZ_C01_P1800169_v4-1264314068-4096.gwf`

#### GW191105_143521 - Non-Standard V1 Naming and Duration

- **V1:** GPS start 1256998000, duration 2000s (not standard 4096s)
- **Reason:** V1 uses `V1Online_T1700406_v4` naming (not `HOFT_CLEAN_SUB60HZ`)
- **Frame file:** `V-V1Online_T1700406_v4-1256998000-2000.gwf`
- **Note:** Also a mixed 16kHz event (H1/L1 use 16kHz)

**Implementation:** The `FRAME_GPS_OVERRIDES` dict maps `(event_name, detector, glitch_model)` tuples to `(gps_start, duration)` for these special cases.

---

## Prior Specifications

All configs include a `prior-dict` with 17 binary black hole parameters.

### Mass Parameters

| Parameter | Bilby Format | LALInference Format |
|-----------|--------------|---------------------|
| `chirp_mass` | `Uniform(min, max)` from `priors/analytic/chirp_mass` | `Uniform(min, max)` from `config_file/engine/chirpmass-min/max` |
| `mass_ratio` | `Uniform(min, max=1.0)` from `priors/analytic/mass_ratio` | `Uniform(min, max=1.0)` from `config_file/engine/q-min` |
| `mass_1` | `Constraint(min, max)` from `priors/analytic/mass_1` | `Constraint(min, max)` from `config_file/engine/comp-min/max` |
| `mass_2` | `Constraint(min, max)` from `priors/analytic/mass_2` | `Constraint(min, max)` from `config_file/engine/comp-min/max` |

**Notes:**
- `chirp_mass`: Both min and max fetched
- `mass_ratio`: Min fetched, max hardcoded to 1.0
- `mass_1`, `mass_2`: Constraint priors (derived from chirp mass and ratio)

### Spin Parameters

All spin parameters use **hardcoded** priors:

| Parameter | Prior Definition |
|-----------|------------------|
| `a_1` | `Uniform(minimum=0, maximum=0.99, name='a_1', latex_label='$a_1$')` |
| `a_2` | `Uniform(minimum=0, maximum=0.99, name='a_2', latex_label='$a_2$')` |
| `tilt_1` | `Sine(minimum=0, maximum=3.141592653589793, name='tilt_1', latex_label='$\\theta_1$')` |
| `tilt_2` | `Sine(minimum=0, maximum=3.141592653589793, name='tilt_2', latex_label='$\\theta_2$')` |
| `phi_12` | `Uniform(minimum=0, maximum=6.283185307179586, name='phi_12', latex_label='$\\phi_{12}$', boundary='periodic')` |
| `phi_jl` | `Uniform(minimum=0, maximum=6.283185307179586, name='phi_jl', latex_label='$\\phi_{JL}$', boundary='periodic')` |

**Notes:**
- Spin magnitudes: 0 ≤ a ≤ 0.99
- Tilt angles: Sine prior from 0 to π
- Azimuthal angles: Uniform periodic from 0 to 2π

### Extrinsic Parameters

| Parameter | Bilby Format | LALInference Format |
|-----------|--------------|---------------------|
| `luminosity_distance` | `PowerLaw(min, max, alpha)` from `priors/analytic/luminosity_distance` | `PowerLaw(min=10, max, alpha=2.0)` from `config_file/engine/distance-max` |
| `geocent_time` | `Uniform(min, max)` from `priors/analytic/geocent_time` | `Uniform(trigger_time-0.1, trigger_time+0.1)` hardcoded |

**Other extrinsic parameters (hardcoded):**
- `theta_jn`: `Sine(0, π)` - inclination angle
- `psi`: `Uniform(0, π, boundary='periodic')` - polarization angle
- `phase`: `Uniform(0, 2π, boundary='periodic')` - coalescence phase

### Sky Location Parameters

Sky location parameters depend on the `reference-frame` setting:

#### Sky Frame (`reference-frame = sky`)

Used for events analyzed in the sky coordinate system (e.g., single-detector events):

| Parameter | Prior Definition |
|-----------|------------------|
| `ra` | `Uniform(minimum=0, maximum=6.283185307179586, name='ra', latex_label='$\\alpha$', unit=None, boundary='periodic')` |
| `dec` | `Cosine(minimum=-1.5707963267948966, maximum=1.5707963267948966, name='dec', latex_label='$\\delta$', unit=None)` |

**Notes:**
- `ra`: Right ascension, uniform periodic from 0 to 2π
- `dec`: Declination, Cosine prior from -π/2 to π/2 (accounts for solid angle on celestial sphere)

#### Detector Frame (`reference-frame = H1L1`, `H1L1V1`, etc.)

Used for multi-detector events analyzed in detector coordinates:

| Parameter | Prior Definition |
|-----------|------------------|
| `zenith` | `Sine(minimum=0, maximum=3.141592653589793, name='zenith', latex_label='$\\kappa$', unit=None)` |
| `azimuth` | `Uniform(minimum=0, maximum=6.283185307179586, name='azimuth', latex_label='$\\epsilon$', unit=None, boundary='periodic')` |

**Notes:**
- `zenith`: Sine prior from 0 to π (accounts for solid angle, not to be confused with detector zenith)
- `azimuth`: Uniform periodic from 0 to 2π

### Complete Prior List (17 parameters)

1. `chirp_mass` - Total chirp mass
2. `mass_ratio` - Mass ratio (q = m2/m1 ≤ 1)
3. `mass_1` - Primary mass (constraint)
4. `mass_2` - Secondary mass (constraint)
5. `a_1` - Primary spin magnitude
6. `a_2` - Secondary spin magnitude
7. `tilt_1` - Primary spin tilt
8. `tilt_2` - Secondary spin tilt
9. `phi_12` - Spin precession phase
10. `phi_jl` - Spin-orbit coupling phase
11. `luminosity_distance` - Luminosity distance
12. `geocent_time` - Coalescence time at geocenter
13. `theta_jn` - Inclination angle
14. `psi` - Polarization angle
15. `phase` - Coalescence phase
16. Sky position angle 1:
    - `ra` (right ascension) if `reference-frame = sky`
    - `zenith` if detector frame
17. Sky position angle 2:
    - `dec` (declination) if `reference-frame = sky`
    - `azimuth` if detector frame

---

---

*Last updated: October 21, 2025*

````
