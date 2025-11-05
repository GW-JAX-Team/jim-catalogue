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
    sampler_type="blackjax-ns-aw"  # or "flowmc"
)
```

Creates:
1. **Waveform**: RippleIMRPhenomPv2 model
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

## Sampler Implementations

### BlackJAX Nested Sampling (blackjax-ns-aw)

**Main Parameters:**
- `n_live`: Number of live points (default: 1000)
- `n_delete_frac`: Fraction deleted per batch (default: 0.5)
- `n_target`: Target accepted steps (60)
- `max_mcmc`: Max MCMC steps (5000)

**Termination:** dlogZ < 0.1

**Output:** CSV file with posterior samples

### FlowMC (flowmc)

**Main Parameters:**
- `n_chains`: Parallel chains (default: 1000)
- `n_local_steps`: Local steps per iteration (default: 100)
- `n_global_steps`: Global steps per iteration (default: 1000)
- `n_training_loops`: Training loops (default: 20)
- `n_production_loops`: Production loops (default: 10)

**Output:** CSV file with posterior samples + diagnostic plots

## Parameter Spaces

**Prior Space (15 params):**
- Masses: M_c, q
- Spins: a_1, a_2, tilt_1, tilt_2, phi_jl, phi_12
- Extrinsic: theta_jn, d_L, t_c, phase_c, psi
- Sky: ra, dec

**Unit Cube (Nested Sampling, 15 params):**
- All parameters bounded [0, 1]
- Periodic parameters wrapped
- Sky coordinates (detector frame): azimuth, cos_zenith

**FlowMC (20 params):**
- Original 15 + 5 periodic helpers
- Periodic transforms create (x, y) pairs
- Sky coordinates (detector frame): azimuth, zenith

**Likelihood Space:**
- q → eta (symmetric mass ratio)
- Spin angles → Cartesian components

## Output Format

```
outdir/<waveform>/<sampler>/<run_id>/<event>/
├── samples.csv          # Posterior samples
└── metadata.json        # Run metadata
```

**CSV Format:**
- Columns: 15 parameters in prior space
- Rows: Posterior samples
- Load with: `pd.read_csv('samples.csv')`

**Nested Sampling Notes:**
- Samples are weighted by nested sampling algorithm

**Metadata JSON:**
```json
{
  "event_name": "GW150914_095045",
  "sampler": "blackjax_ns_aw",
  "seed": 42,
  "sampling_time_seconds": 1234.56,
  "n_live": 1000,           // Nested sampling
  "logZ": -1234.5,          // Nested sampling
  "logZ_error": 0.5,        // Nested sampling
  "n_chains": 1000,         // FlowMC
  "n_samples": 10000        // FlowMC
  ...
}
```

## Event List

Events read from:
```
scripts/data_preparation/event_list.txt
```

150 BBH events up to GWTC-4.0 are included.
