# Config Generation Status

---

## File Format Support

**Total events: 154** (from event_list.txt)

- **Bilby_pipe format** (147 events): ✅ Fully supported
  - Priors from `priors/analytic` group
  - Config from `config_file/config` group
  
- **LALInference format** (7 events): ✅ Fully supported
  - All 7 events: GW170608_020116, GW190707_093326, GW190720_000836, GW190725_174728, GW190728_064510, GW190814_211039, GW190924_021846
    - Priors extracted from `config_file/engine`
    - Config from `meta_data/meta_data` and `config_file/lalinference`
    - Note: GW170608_020116 also has CommandLine in `meta_data/meta_data`, but `config_file/engine` provides consistent extraction for all events

**Supported: 154/154 events (100%)** ✅

---

## Complete Config Parameter List

Following the structure of bilby_pipe config files, organized by section.

**Treatment Legend:**
- **HARDCODE**: Fixed value explicitly written to config file for all events
- **FETCH**: Value extracted from h5 result file (differs per event/format)
- **DEFAULT**: Not specified in config - bilby_pipe uses its default behavior

---

### Calibration Arguments

| Parameter | Treatment |
|-----------|-----------|
| `calibration-model` | DEFAULT |
| `spline-calibration-*` | DEFAULT |
| `calibration-prior-boundary` | DEFAULT |

### Data Generation Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Remarks |
|-----------|--------------|---------------------|-----------|---------|
| `ignore-gwpy-data-quality-check` | - | - | DEFAULT | |
| `gps-tuple` | - | - | DEFAULT | |
| `gps-file` | - | - | DEFAULT | |
| `timeslide-file` | - | - | DEFAULT | |
| `timeslide-dict` | - | - | DEFAULT | |
| `trigger-time` | From `config_file/config` | From `skymap/meta_data/gps_time` | FETCH | |
| `n-simulation` | - | - | DEFAULT | |
| `data-dict` | - | - | DEFAULT+HARDCODE | Set to data paths for specific events |
| `data-format` | - | - | DEFAULT | |
| `allow-tape` | - | - | DEFAULT | |
| `channel-dict` | `{H1:GWOSC, L1:GWOSC, ...}` | `{H1:GWOSC, L1:GWOSC, ...}` | HARDCODE+DEFAULT | DEFAULT for specific events |
| `gaussian-noise` | - | - | DEFAULT | |
| `zero-noise` | - | - | DEFAULT | |

### Detector Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Remarks |
|-----------|--------------|---------------------|-----------|---------|
| `coherence-test` | - | - | DEFAULT | |
| `detectors` | From `config_file/config` | From `--ifo` args | FETCH | |
| `duration` | From `config_file/config` | From `--seglen` AND `meta_data/segment_length` | FETCH | Bilby: fetched from config. LAL: verify --seglen == segment_length |
| `generation-seed` | - | - | DEFAULT | |
| `psd-dict` | Paths to extracted PSDs | Paths to extracted PSDs | HARDCODE | |
| `psd-fractional-overlap` | - | - | DEFAULT | |
| `post-trigger-duration` | From `config_file/config` | Hardcode to `2.0` | FETCH+HARDCODE | |
| `sampling-frequency` | From `config_file/config` | From `--srate` AND `meta_data/sample_rate` | FETCH | Bilby: fetched from config. LAL: verify --srate == sample_rate |
| `psd-length` | - | - | DEFAULT | |
| `psd-maximum-duration` | - | - | DEFAULT | |
| `psd-method` | - | - | DEFAULT | |
| `psd-start-time` | - | - | DEFAULT | |
| `maximum-frequency` | From `config_file/config` | From `config_file/lalinference/fhigh` (per-detector) | FETCH | |
| `minimum-frequency` | From `config_file/config` | From `config_file/lalinference/flow` (per-detector) | FETCH | |
| `tukey-roll-off` | From `config_file/config` (if present) | - | FETCH+DEFAULT | Not available in LAL |
| `resampling-method` | From `config_file/config` (if present) | - | FETCH+DEFAULT | Not available in LAL |

### Injection Arguments

| Parameter | Treatment |
|-----------|-----------|
| `injection` | DEFAULT |
| `injection-dict` | DEFAULT |
| `injection-file` | DEFAULT |
| `injection-numbers` | DEFAULT |
| `injection-waveform-approximant` | DEFAULT |
| `injection-waveform-arguments` | DEFAULT |

### Job Submission Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Remarks |
|-----------|--------------|---------------------|-----------|---------|
| `accounting` | - | - | DEFAULT | |
| `accounting-user` | - | - | DEFAULT | |
| `label` | Event name | Event name | HARDCODE | |
| `local` | - | - | DEFAULT | |
| `local-generation` | - | - | DEFAULT | |
| `local-plot` | - | - | DEFAULT | |
| `outdir` | `./outdir/{EVENT}/` | `./outdir/{EVENT}/` | HARDCODE | |
| `overwrite-outdir` | - | - | DEFAULT | |
| `periodic-restart-time` | - | - | DEFAULT | |
| `request-disk` | - | - | DEFAULT | |
| `request-memory` | - | - | DEFAULT | |
| `request-memory-generation` | - | - | DEFAULT | |
| `request-cpus` | - | - | DEFAULT | |
| `conda-env` | - | - | DEFAULT | |
| `scheduler` | - | - | DEFAULT | |
| `scheduler-args` | - | - | DEFAULT | |
| `scheduler-module` | - | - | DEFAULT | |
| `scheduler-env` | - | - | DEFAULT | |
| `scheduler-analysis-time` | - | - | DEFAULT | |
| `submit` | - | - | DEFAULT | |
| `condor-job-priority` | - | - | DEFAULT | |
| `transfer-files` | - | - | DEFAULT | |
| `additional-transfer-paths` | - | - | DEFAULT | |
| `log-directory` | - | - | DEFAULT | |
| `osg` | - | - | DEFAULT | |
| `desired-sites` | - | - | DEFAULT | |
| `analysis-executable` | - | - | DEFAULT | |
| `analysis-executable-parser` | - | - | DEFAULT | |

### Likelihood Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Remarks |
|-----------|--------------|---------------------|-----------|---------|
| `calibration-marginalization` | - | - | DEFAULT | |
| `distance-marginalization` | `False` | `False` | HARDCODE | |
| `distance-marginalization-lookup-table` | - | - | DEFAULT | |
| `phase-marginalization` | `False` | `False` | HARDCODE | |
| `time-marginalization` | `False` | `False` | HARDCODE | |
| `jitter-time` | - | - | DEFAULT | |
| `reference-frame` | From `config_file/config` | Use first two detectors | FETCH | All 7 LAL events have ≥2 detectors ✅ |
| `time-reference` | From `config_file/config` (if present) | - | FETCH+DEFAULT | Bilby: fetch if available. LAL: use default |
| `likelihood-type` | `GravitationalWaveTransient` | `GravitationalWaveTransient` | HARDCODE | Bilby: verify matches expected value. LAL: set directly |
| `calibration-lookup-table` | - | - | DEFAULT | |
| `roq-folder` | - | - | DEFAULT | |
| `roq-linear-matrix` | - | - | DEFAULT | |
| `roq-quadratic-matrix` | - | - | DEFAULT | |
| `roq-weights` | - | - | DEFAULT | |
| `roq-weight-format` | - | - | DEFAULT | |
| `roq-scale-factor` | - | - | DEFAULT | |
| `fiducial-parameters` | - | - | DEFAULT | |
| `update-fiducial-parameters` | - | - | DEFAULT | |
| `epsilon` | - | - | DEFAULT | |
| `extra-likelihood-kwargs` | - | - | DEFAULT | |

### Output Arguments

| Parameter | Treatment |
|-----------|-----------|
| `plot-trace` | DEFAULT |
| `plot-data` | DEFAULT |
| `plot-injection` | DEFAULT |
| `plot-spectrogram` | DEFAULT |
| `plot-calibration` | DEFAULT |
| `plot-corner` | DEFAULT |
| `plot-marginal` | DEFAULT |
| `plot-skymap` | DEFAULT |
| `plot-waveform` | DEFAULT |
| `plot-format` | DEFAULT |
| `create-summary` | DEFAULT |
| `email` | DEFAULT |
| `notification` | DEFAULT |
| `queue` | DEFAULT |
| `existing-dir` | DEFAULT |
| `webdir` | DEFAULT |
| `summarypages-arguments` | DEFAULT |
| `result-format` | DEFAULT |
| `final-result` | DEFAULT |
| `final-result-nsamples` | DEFAULT |

### Prior Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Remarks |
|-----------|--------------|---------------------|-----------|---------|
| `default-prior` | - | - | DEFAULT | |
| `deltaT` | From `config_file/config` | - | FETCH | Bilby: fetched from config. LAL: use default |
| `prior-file` | - | - | DEFAULT | |
| `prior-dict` | **See Prior Details Below** | **See Prior Details Below** | HARDCODE+FETCH | |
| `enforce-signal-duration` | - | - | DEFAULT | |

#### Prior Details

| Prior Parameter | Bilby Format | LALInference Format | Remarks |
|-----------------|--------------|---------------------|---------|
| `chirp_mass` | `Uniform(min, max)` from `priors/analytic/chirp_mass` | `Uniform(min, max)` from `config_file/engine/chirpmass-min/max` | Both min and max fetched for both formats |
| `mass_ratio` | `Uniform(min, max=1.0)` from `priors/analytic/mass_ratio` | `Uniform(min, max=1.0)` from `config_file/engine/q-min` | Min fetched, max hardcoded to 1.0 for both formats |
| `mass_1` | `Constraint(min, max)` from `priors/analytic/mass_1` | `Constraint(min, max)` from `config_file/engine/comp-min/max` | Both min and max fetched for both formats |
| `mass_2` | `Constraint(min, max)` from `priors/analytic/mass_2` | `Constraint(min, max)` from `config_file/engine/comp-min/max` | Both min and max fetched for both formats |
| `luminosity_distance` | `PowerLaw(min, max, alpha)` from `priors/analytic/luminosity_distance` | `PowerLaw(min=10, max, alpha=2.0)` from `config_file/engine/distance-max` | Bilby: all fetched. LAL: min hardcoded to 10, max fetched, alpha hardcoded to 2.0 |
| `geocent_time` | `Uniform(min, max)` from `priors/analytic/geocent_time` | `Uniform(trigger_time±0.1)` | Bilby: min and max fetched. LAL: hardcoded range |
| `a_1` | `Uniform(0, 0.99)` | `Uniform(0, 0.99)` | Hardcoded for both formats |
| `a_2` | `Uniform(0, 0.99)` | `Uniform(0, 0.99)` | Hardcoded for both formats |
| `tilt_1` | `Sine(0, π)` | `Sine(0, π)` | Hardcoded for both formats |
| `tilt_2` | `Sine(0, π)` | `Sine(0, π)` | Hardcoded for both formats |
| `theta_jn` | `Sine(0, π)` | `Sine(0, π)` | Hardcoded for both formats |
| `phi_12` | `Uniform(0, 2π)` (periodic) | `Uniform(0, 2π)` (periodic) | Hardcoded for both formats |
| `phi_jl` | `Uniform(0, 2π)` (periodic) | `Uniform(0, 2π)` (periodic) | Hardcoded for both formats |
| `psi` | `Uniform(0, π)` (periodic) | `Uniform(0, π)` (periodic) | Hardcoded for both formats |
| `phase` | `Uniform(0, 2π)` (periodic) | `Uniform(0, 2π)` (periodic) | Hardcoded for both formats |
| `zenith` | `Sine(0, π)` | `Sine(0, π)` | Hardcoded for both formats |
| `azimuth` | `Uniform(0, 2π)` (periodic) | `Uniform(0, 2π)` (periodic) | Hardcoded for both formats |

### Post Processing Arguments

| Parameter | Treatment |
|-----------|-----------|
| `postprocessing-executable` | DEFAULT |
| `postprocessing-arguments` | DEFAULT |
| `single-postprocessing-executable` | DEFAULT |
| `single-postprocessing-arguments` | DEFAULT |

### Sampler Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Remarks |
|-----------|--------------|---------------------|-----------|---------|
| `sampler` | `dynesty` | `dynesty` | HARDCODE | |
| `sampling-seed` | `42` | `42` | HARDCODE | |
| `n-parallel` | - | - | DEFAULT | |
| `sampler-kwargs` | Custom acceptance-walk config | Custom acceptance-walk config | HARDCODE | |
| `reweighting-configuration` | - | - | DEFAULT | |
| `reweight-nested-samples` | - | - | DEFAULT | |

### Waveform Arguments

| Parameter | Bilby Format | LALInference Format | Treatment | Remarks |
|-----------|--------------|---------------------|-----------|---------|
| `waveform-generator` | `bilby.gw.waveform_generator.WaveformGenerator` | `bilby.gw.waveform_generator.WaveformGenerator` | HARDCODE | Bilby: verify matches expected value. LAL: set directly |
| `reference-frequency` | From `config_file/config` | From `--fref` AND `meta_data/f_ref` | FETCH | Bilby: fetched from config. LAL: verify --fref == f_ref |
| `waveform-approximant` | `IMRPhenomPv2` | `IMRPhenomPv2` | HARDCODE | Override whatever is in h5 |
| `catch-waveform-errors` | - | - | DEFAULT | |
| `pn-spin-order` | From `config_file/config` (if not None) | - | FETCH+DEFAULT | Not available in LAL |
| `pn-tidal-order` | From `config_file/config` (if not None) | - | FETCH+DEFAULT | Not available in LAL |
| `pn-phase-order` | From `config_file/config` (if not None) | - | FETCH+DEFAULT | Not available in LAL |
| `pn-amplitude-order` | From `config_file/config` (if not None) | From `config_file/engine/amporder` | FETCH | LAL: available in engine as `amporder` |
| `numerical-relativity-file` | - | - | DEFAULT | |
| `waveform-arguments-dict` | - | - | DEFAULT | |
| `mode-array` | - | - | DEFAULT | |
| `frequency-domain-source-model` | `lal_binary_black_hole` | `lal_binary_black_hole` | HARDCODE | Bilby: verify matches expected value. LAL: set directly |
| `conversion-function` | - | - | DEFAULT | |
| `generation-function` | - | - | DEFAULT | |

---
