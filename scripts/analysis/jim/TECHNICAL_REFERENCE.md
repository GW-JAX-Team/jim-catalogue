# Technical Reference

## Configuration Loading

Configuration is loaded from bilby data dump pickle files:
```
outdir/<WAVEFORM>/bilby/<EVENT>/data/<EVENT>_data0_<GPS>-<DURATION>_generation_data_dump.pickle
```

These pickles contain:
- Interferometer data (strain, PSD, frequencies)
- Prior specifications
- Meta-data (trigger time, reference frequency, etc.)
- Original bilby configuration

### Setup Process

```python
config = setup_complete_configuration(
    event_name="GW150914_095045",
    sampler_type="blackjax-ns-aw"  # or "blackjax-nss", "blackjax-swig", "blackjax-smc", "flowmc"
)
```

Creates:
1. **Waveform**: Ripple waveform model — one of `IMRPhenomXPHM`, `IMRPhenomXHM`, `IMRPhenomXAS`, `IMRPhenomXP`, `IMRPhenomPv2`
2. **IFOs**: Detector objects with strain and PSDs from bilby dump
3. **Prior**: Combined prior from bilby priors_dict
4. **Likelihood**: Frequency-domain transient likelihood
5. **Transforms**: Prior → sampling space, sampling → likelihood space
6. **Functions**: JIT-compiled logprior and loglikelihood

### Extracted Parameters

**From bilby dump:**
- Timing: trigger_time, duration, sampling_frequency
- Frequencies: f_min, f_max, f_ref
- Detectors: names, strain data, PSDs
- Prior bounds: masses, spins, distance, time, sky location
- Reference frames: `time_reference` (geocent or detector), `reference_frame` (sky or detector pair)

## Sampler Implementations

### BlackJAX Nested Sampling — Acceptance Walk (blackjax-ns-aw)

**Main Parameters:**
- `n_live`: Number of live points (default: 1000)
- `n_delete_frac`: Fraction deleted per batch (auto-computed for XPHM based on n_freq; 0.5 for all other waveforms)
- `n_target`: Target accepted steps per chain (default: 60)
- `max_mcmc`: Max MCMC steps per chain (default: 5000)
- `max_proposals`: Max attempts to generate a valid unit-cube sample (default: 1000)
- `termination_dlogz`: Termination condition (default: 0.1)

**Termination:** dlogZ < 0.1

**Output:** CSV file with posterior samples

### BlackJAX Nested Sampling — Slice Sampling (blackjax-nss)

**Main Parameters:**
- `n_live`: Number of live points (default: 1000)
- `n_delete_frac`: Fraction deleted per batch (auto-computed for XPHM based on n_freq; 0.5 for all other waveforms)
- `termination_dlogz`: Termination condition (default: 0.1)

**Termination:** dlogZ < 0.1

**Output:** CSV file with posterior samples

### BlackJAX Nested Slice within Gibbs (blackjax-swig)

Cache-aware nested sampling: each live-point update sweeps over 8 named
parameter blocks (masses, spin1, spin2, inclination, time, distance, sky
location, psi & phase) with an inner slice-sampling step, reusing the cached
waveform for blocks that don't affect it and only rebuilding it for the
intrinsic, waveform-affecting blocks. The block partition (`_BLOCK_CATEGORIES`
in `samplers/blackjax_swig.py`) covers both the precessing-spin parametrization
(`a_1`, `tilt_1`, `a_2`, `tilt_2`, `phi_jl`, `phi_12`, `theta_jn`) and the
aligned-spin one (`s1_z`, `s2_z`, `iota`); which set is populated depends on
the waveform's `aligned_spin` flag. Only `transform_mode=0` (sampling directly
in prior space) is supported.

**Main Parameters:**
- `n_live`: Number of live points (default: 500)
- `n_delete_frac`: Fraction deleted per batch (auto-computed for XPHM based on n_freq, capped at 0.125; 0.125 for all other waveforms)
- `num_gibbs_sweeps`: Full sweeps over all 8 blocks per nested-sampling step (default: 2)
- `num_inner_steps_per_dim`: Slice steps per dimension, per block, per sweep (default: 1)
- `max_steps` / `max_shrinkage`: Max stepping-out expansions / shrinkage attempts per slice step (default: 10 / 100)
- `termination_dlogz`: Termination condition (default: 0.1)

**Termination:** dlogZ < 0.1

**Output:** CSV file with posterior samples

### BlackJAX Sequential Monte Carlo (blackjax-smc)

**Main Parameters:**
- `n_particles`: Number of SMC particles (default: 5000)
- `n_mcmc_steps_per_dim`: MCMC steps per dimension per tempering stage (default: 100); total steps = 100 × n_dims
- `target_ess`: Absolute ESS target for adaptive temperature ladder convergence (default: 10000)
- `initial_cov_scale`: Initial covariance scaling for random-walk proposals (default: 0.5)
- `target_acceptance_rate`: Optimal acceptance rate for covariance adaptation (default: 0.234)
- `scale_adaptation_gain`: Gain for covariance scale adaptation (default: 3.0)
- `use_precondition`: Optionally whiten the random-walk proposal covariance with a normalizing flow fit to the current particle ensemble (default: `False`)
- `batch_size`: Particle batch size for likelihood evaluation (auto-computed for XPHM and very-high-n_freq events to avoid GPU OOM; 0 = full vmap)

**Termination:** λ reaches 1.0 (full posterior)

**Output:** CSV file with weighted posterior samples

### flowMC (flowmc)

**Main Parameters:**
- `n_chains`: Parallel chains (default: 1000)
- `n_local_steps`: Local steps per iteration (default: 100)
- `n_global_steps`: Global steps per iteration (default: 1000)
- `n_training_loops`: Training loops (default: 20)
- `n_production_loops`: Production loops (default: 10)

**Output:** CSV file with posterior samples + diagnostic plots

## Parameter Spaces

### Reference Frames

The configuration supports two reference frame modes, determined by bilby metadata:

**Time Reference:**
- `geocent`: Geocentric arrival time (t_c) - time at Earth's center
- `<detector>`: Detector arrival time (t_det) - time at specific detector (e.g., 'H1', 'L1')

**Sky Reference Frame:**
- `sky`: Equatorial coordinates (ra, dec) - right ascension and declination
- `<detectors>`: Detector frame (azimuth, zenith) - relative to detector pair (e.g., 'H1L1')
  - First two characters specify detector ordering for frame definition
  - IFOs are automatically reordered to match the reference frame

### Prior Space (15 params)

The prior space parameters depend on the reference frames:

**Masses:**
- M_c: Chirp mass
- q: Mass ratio

**Spins:**
- a_1, a_2: Spin magnitudes
- tilt_1, tilt_2: Tilt angles
- phi_jl, phi_12: Azimuthal spin angles

**Extrinsic:**
- theta_jn: Inclination angle
- d_L: Luminosity distance
- phase_c: Coalescence phase
- psi: Polarization angle

**Time (depends on time_reference):**
- t_c: Geocentric arrival time (if time_reference='geocent')
- t_det: Detector arrival time (if time_reference='<detector>')

**Sky (depends on reference_frame):**
- ra, dec: Right ascension, declination (if reference_frame='sky')
- azimuth, zenith: Detector frame angles (if reference_frame='<detectors>')

### Sampling Space (Nested Sampling)

**Unit Cube (15 params):**
- All parameters bounded [0, 1] via BoundToBound transforms
- Periodic wrapping in unit cube for: phi_jl, phi_12, phase_c, psi, ra/azimuth

### Sampling Space (BlackJAX SMC)

**Prior Space (15 params):**
- Same as prior parameters (no unit cube transformation)
- Internal representation: flat arrays for BlackJAX compatibility
- Periodic wrapping in unit cube for: phi_jl, phi_12, phase_c, psi, ra/azimuth

### Sampling Space (flowMC)

**Augmented Space (20 params):**
- Original 15 prior parameters
- 5 Rayleigh-distributed periodic helpers
- PeriodicTransform creates (x, y) pairs for:
  - periodic_1 + phi_jl → (phi_jl_x, phi_jl_y)
  - periodic_2 + phi_12 → (phi_12_x, phi_12_y)
  - periodic_3 + phase_c → (phase_c_x, phase_c_y)
  - periodic_4 + psi → (psi_x, psi_y)
  - periodic_5 + ra/azimuth → (ra_x, ra_y) or (azimuth_x, azimuth_y)

### Likelihood Space

**Transforms applied:**
1. **Spin angles → Cartesian:** SpinAnglesToCartesianSpinTransform
   - Converts (a_1, a_2, tilt_1, tilt_2, phi_jl, phi_12) to Cartesian spin components
2. **Mass ratio → Symmetric mass ratio:** MassRatioToSymmetricMassRatioTransform
   - Converts q → eta
3. **Sky frame conversion (if reference_frame != 'sky'):**
   - SkyFrameToDetectorFrameSkyPositionTransform (inverted)
   - Converts (azimuth, zenith) → (ra, dec)
   - Uses first two detectors from reference_frame specification
4. **Time conversion (if time_reference != 'geocent'):**
   - GeocentricArrivalTimeToDetectorArrivalTimeTransform (inverted)
   - Converts t_det → t_c
   - Uses detector specified by time_reference

## Output Format

```
outdir/<waveform>/<sampler>/<run_id>/<event>/
├── samples.csv          # Posterior samples
├── metadata.json        # Run metadata
└── batch_config.json    # GPU batch sizes used (flowMC and SMC only)
```

For phase-marginalized runs (`-l 1`), the waveform directory gains a `_PM` suffix:
```
outdir/<waveform>_PM/<sampler>/<run_id>/<event>/
```

**CSV Format:**
- Columns: 15 parameters in prior space (names depend on reference frames) + log-likelihood
  - Time parameter: t_c (geocent) or t_det (detector)
  - Sky parameters: (ra, dec) for sky frame or (azimuth, zenith) for detector frame
- Rows: Posterior samples
- Load with: `pd.read_csv('samples.csv')`

**Metadata JSON:**
```json
{
  "event_name": "GW150914_095045",
  "sampler": "blackjax_ns_aw",  // or "blackjax_nss", "blackjax_smc", "flowmc"
  "seed": 42,
  "sampling_time_minutes": 20.58,
  "n_live": 1000,                      // Nested sampling (NS-AW, NSS)
  "n_particles": 5000,                 // SMC
  "n_chains": 1000,                    // flowMC
  "n_likelihood_evaluations": 500000,  // All samplers
  ...
}
```

## Event List

Events read from:
```
scripts/data_preparation/event_list.txt
```

150 BBH events up to GWTC-4.0 are included.
