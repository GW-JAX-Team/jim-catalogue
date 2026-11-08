# Running analyses

Run commands from the repository root with the analysis dependencies installed.
The event list is `configs/event_list.txt`. See [Analysis configurations](configuration.md)
for the source LVK settings, catalogue choices, priors, and data exceptions.

## Bilby

Prepare one event configuration with an explicit seed:

```bash
python -m scripts.analysis.bilby.run_bilby --seed 177 --events GW150914_095045
```

Without `--events`, the launcher uses the full event list. The default run ID
is `seed_<seed>`; use `--run-id` to choose another. Configurations are written
to `outdir/<waveform>/bilby/<run_id>/configs/`, and event results go under
`outdir/<waveform>/bilby/<run_id>/<event>/`.

The launcher resolves `${REPO_ROOT}` in the committed templates and sets the
seed, output path, waveform, and phase-marginalisation flag. Aligned-spin
waveforms also change the spin priors as described in the configuration notes.
Use `--waveform` and `--phase-marginalization` for those variants.

Add `--prepare-jobs` to invoke `bilby_pipe` and prepare job files, or `--submit`
to prepare and submit them. `--dry-run` only prints the commands. The options
`--environment`, `--partition`, and `--bilby-pipe` select the execution setup.

An optional `--reference-run` estimates each event's time limit from the
reference result's `sampling_time`, in seconds. The estimate is 10 minutes
plus `--time-factor` times the sampling time, rounded up to a step in
`estimate_time_limits.LIMIT_STEPS` and capped at the template's time limit.
If there is not exactly one matching reference result, the template limit is
used. The reference must have the same waveform-directory selection.

## Jim inputs

Jim reads the selected Bilby data-generation dump:

```text
outdir/<waveform>/bilby/<bilby_run_id>/<event>/data/<event>_data0_*_generation_data_dump.pickle
```

The Bilby data-generation stage must therefore complete before running Jim.
`--bilby-run-id` selects the input run; its default comes from
`bilby_timing_run` in the paper configuration. Phase-marginalised runs use
`<waveform>_PM` for both the input and output directories.

`scripts.analysis.jim.event_config` builds Ripple waveforms, detector strain
and PSD objects, priors, the frequency-domain transient likelihood, and
parameter transforms. Detector strain, PSDs, frequency limits, trigger time,
reference frequency, and reference-frame settings come from the dump.
Mass, spin, distance, and time bounds are read when constructing Jim's priors;
the construction itself is specified in `setup_prior`, rather than importing
the Bilby prior object unchanged. Time parameters are offsets from the trigger.

Supported waveforms are `IMRPhenomXPHM`, `IMRPhenomXP`, `IMRPhenomPv2`,
`IMRPhenomXHM`, and `IMRPhenomXAS`. The last two use aligned spins. The base
likelihood samples the coalescence phase; `--likelihood-type 1` marginalises
over it and omits that parameter from the prior. Calculations enable JAX
double precision.

## Jim commands

Run a single event with:

```bash
python -m scripts.analysis.jim.run_event blackjax-ns-aw \
    --event GW150914_095045 --seed 177 --run-id example --bilby-run-id seed_177
```

Use the same sampler, seed, and input-run options to prepare an event array:

```bash
python -m scripts.analysis.jim.prepare_jobs blackjax-ns-aw \
    --seed 177 --run-id example --bilby-run-id seed_177
```

The array command prepares job files without submitting them. Add `--submit`
to submit, or `--dry-run` to report pending events without writing files.
It skips events that already have both `samples.csv` and `metadata.json`.
`--events` selects a subset; `--python`, `--partition`, `--memory`, and `--time`
set the executable and scheduler resources. Each task requests one GPU.
Job files and logs go under the selected run's `jobs/` directory.

Check completed outputs with:

```bash
python -m scripts.analysis.check_runs blackjax-ns-aw --run-id example
python -m scripts.analysis.check_runs bilby --run-id seed_177
```

The checker inspects output-file presence; it does not assess posterior
accuracy or query scheduler state. Jim completion requires metadata and a
sample file. Bilby completion requires an HDF5 file under `final_result/`.

## Sampler settings

The wrappers under `scripts/analysis/jim/samplers/` set the catalogue parameters.
Their metadata records the settings used by each event.

| Sampler | Catalogue settings |
| --- | --- |
| `blackjax-ns-aw` | 1000 live points; 60 target accepted steps; at most 5000 MCMC steps per chain; termination at `dlogZ < 0.1` |
| `blackjax-nss` | 1000 live points; 20 inner steps per dimension; termination at `dlogZ < 0.1` |
| `blackjax-smc` | 5000 particles; other statistical settings use `BlackJAXSMCConfig` defaults |
| `flowmc` | 1000 chains; 100 local and 1000 global steps; 20 training and 10 production loops; 20 epochs per training loop |

The SMC configuration used here has persistent sampling with a target ESS of
three times the particle count, a t-pCN kernel, and a normalising flow trained
at each temperature. Its defaults use a six-layer rational-quadratic spline
flow, hidden sizes `[64, 64]`, eight bins, and 200 training epochs. The t-pCN
target acceptance is 0.15; its stopping controls are 20 patience steps per
dimension and at most 100 steps per dimension. These are upstream defaults:
the full resolved configuration is saved in each event's `metadata.json`.
The sampler finishes when the tempering parameter reaches one.

flowMC uses MALA local steps with a base step size of `1e-2`, scaled by
`1e2` for distance and `1e-3` for time. Its spline flow has eight layers,
hidden sizes `[128, 128]`, ten bins, and a learning rate of `1e-3`.
The training batch size is 10000 and the example buffer holds 30000 samples.
Local and global thinning factors are 1 and 100. The wrapper saves 10000
posterior draws and computes per-parameter ESS from the full production chains.

### Memory and checkpoints

Batch sizes depend on the waveform and number of frequency bins. These
heuristics were set for the H100 analyses and are not automatic estimates of
the available memory on another GPU.

For nested sampling, the deletion fraction is at most 0.5 and is reduced for
memory-heavy XPHM likelihoods. SMC batches XPHM evaluations and evaluations
with more than 80000 frequency bins. A zero SMC batch size means full `vmap`.
flowMC uses chain batches of 31 for XPHM above 100000 frequency bins, 125 above
50000, and all chains otherwise. Its proposal batch size is also limited by
the estimated proposal-tensor size; non-XPHM runs use 100 proposals per batch.
The flowMC wrapper retains its memory-error retry and batch-sidecar handling.

Nested sampling and flowMC checkpoint hourly; SMC checkpoints every 1800
seconds. SMC's `checkpoint_dir_for` uses its scratch location when
present and otherwise falls back to the event output directory. Checkpoints
and compilation caches are cleaned up after successful completion.

## Parameter spaces

Precessing, unmarginalised analyses have 15 physical parameters: chirp mass
`M_c`, mass ratio `q`, six spin parameters (`a_1`, `a_2`, `tilt_1`, `tilt_2`,
`phi_jl`, `phi_12`), inclination `theta_jn`, distance `d_L`, phase `phase_c`,
polarisation `psi`, time, and two sky-position coordinates. Aligned-spin
analyses instead use `s1_z`, `s2_z`, and inclination `iota` in place of the
precessing spin and inclination parameters.

Time is `t_c` for a geocentric reference and `t_det` for a detector reference.
Sky position is `(ra, dec)` for the sky frame and `(azimuth, zenith)` for a
detector frame. The detector ordering follows the first two detector codes
in the reference-frame setting.

Acceptance-walk nested sampling maps the prior to unit-cube coordinates,
with periodic wrapping for angular parameters. NSS and flowMC use the
physical coordinates at `--transform-mode 0`; other supported modes apply
the transforms defined in `setup_sample_transforms`. SMC uses Jim's default
unbounded transforms: non-periodic parameters map through their unit cube
to the real line, while periodic angles retain their ranges and are
re-centred by the sampler.

Likelihood transforms convert precessing spin angles to Cartesian components,
`q` to symmetric mass ratio, detector-frame sky coordinates to `(ra, dec)`,
and detector arrival time to geocentric time where required. Samples are
transformed back before saving.

## Saved outputs

Jim event outputs are under `outdir/<waveform>/<sampler>/<run_id>/<event>/`:

| File | Contents |
| --- | --- |
| `samples.csv` | Posterior samples in physical coordinates and `logL` |
| `metadata.json` | Seed, parameter transforms, sampler settings, timing, evaluation counts, and numerical diagnostics |
| `batch_config.json` | flowMC batch sizes for retries and checkpoint continuation |
| `smc_diagnostics.csv` | SMC temperature, ESS, acceptance, scale, step, and training histories |

Metadata fields vary by sampler. Nested sampling records evidence, its
reported uncertainty, and Kish and entropy ESS; SMC records evidence and
persistent ESS; flowMC records per-parameter ESS. Diagnostic figures are
generated separately from saved results.
