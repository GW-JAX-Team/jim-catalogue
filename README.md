# jim-catalogue

Scripts and analysis configurations for comparing GPU-based gravitational-wave
parameter estimation with Bilby–dynesty across a catalogue of observed events.
The GPU analyses use Jim with acceptance-walk nested sampling, nested slice
sampling, flowMC, and sequential Monte Carlo.

## Requirements

Use Python 3.12 with Jim (`jimgw`), JAX, BlackJAX, ripple, flowMC, Bilby, and
bilby_pipe installed. Data preparation and postprocessing also use NumPy,
SciPy, pandas, h5py, PESummary, ArviZ, Matplotlib, seaborn, and corner. The
figures require LaTeX and `curved_text`. GPU analyses and likelihood benchmarks
require a GPU-enabled JAX installation; job submission uses Slurm.

Run the commands below from the repository root in your Python environment.

## Repository layout

| Directory | Contents |
| --- | --- |
| `configs/` | Event lists, Bilby configurations, and paper run selections |
| `scripts/data/` | Data download, PSD extraction, and configuration generation |
| `scripts/analysis/` | Analysis runners, job preparation, and completion checks |
| `scripts/benchmarks/` | Likelihood throughput benchmarks |
| `scripts/validation/` | Posterior comparisons with reference runs |
| `scripts/figures/` | Paper figures and event corner plots |
| `scripts/tables/` | TeX macros and table generation |
| `scripts/shared/` | Shared loading, calculations, and plot settings |

Analysis results follow `outdir/<waveform>/<sampler>/<run_id>/<event>/`.
The default GPU run ID is `paper`. Bilby repeats use run IDs such as
`seed_42` and `seed_177`. Phase-marginalised analyses use waveform directories
ending in `_PM`.

`configs/paper.json` specifies the runs and validation settings used for the
paper. `JIM_CATALOGUE_CONFIG` selects an alternative configuration file, and
`JIM_CATALOGUE_ROOT` selects an alternative root for input data and results.
Evidence comparisons use the same Bilby run as the performance comparison,
selected by `bilby_timing_run`. Posterior validation uses all configured
`bilby_validation_seeds`.

## Reproduce the figures and tables

Figure and table generation requires the saved sampler results, Bilby results,
likelihood benchmark JSON files, and posterior-comparison tables. Place analysis
results under `outdir/`, benchmark inputs under `outdir/benchmarks/likelihood/`,
and comparison tables under `outdir/postprocessing/`.

```bash
python -m scripts.reproduce_paper
```

The command writes figures to `plots/paper/` and TeX files to
`outdir/postprocessing/tables/`. It uses saved results and calculates the
supporting angle-shift and time-outlier diagnostics. `--tables-only` generates
the TeX files and diagnostics alone.

Choose a different output directory with:

```bash
python -m scripts.reproduce_paper --output-dir outputs
```

That directory receives `data/` and `plots/` subdirectories.

| Figure | Module under `scripts.figures` |
| --- | --- |
| `wall-time-distributions.pdf` | `plot_wall_times` |
| `speedup-decomposition-medians.pdf` | `plot_speedup_decomposition` |
| `batch-scaling-likelihood-speedup.pdf` | `plot_likelihood_throughput` |
| `batch-scaling-likelihood-parity.pdf` | `plot_likelihood_throughput` |
| `sampler-efficiency.pdf` | `plot_sampler_efficiency` |
| `likelihood-share.pdf` | `plot_sampler_efficiency` |
| `js-divergence-violins-xphm-all.pdf` | `plot_posterior_agreement` |
| `evidence-hist-ns-xphm-all.pdf` | `plot_evidence` |
| `evidence-hist-smc-xphm-all.pdf` | `plot_evidence` |
| `smc-evidence-first-step.pdf` | `plot_evidence` |
| `bilby-pair-jsd.pdf` | `plot_reference_variability` |
| `criterion-calibration.pdf` | `plot_reference_variability` |

Individual figure modules accept `--plots-dir`. The table modules
`generate_performance_macros`, `generate_validation_macros`, and
`generate_likelihood_macros` accept `--tex-dir`.

## Prepare and run analyses

See [Running analyses](docs/analysis.md) for commands, sampler settings,
parameter spaces, and saved outputs.

See [Analysis configurations](docs/configuration.md) for the settings retained
from the LVK releases, catalogue-specific choices, and event exceptions.

Download the selected LVK data, extract PSDs, and generate configurations with:

```bash
bash scripts/data/download_lvk_results.sh
python -m scripts.data.extract_psds --help
python -m scripts.data.generate_bilby_configs --help
```

Prepare a Bilby configuration for one event and seed:

```bash
python -m scripts.analysis.bilby.run_bilby --seed 177 --events GW150914_095045
```

Add `--prepare-jobs` to generate bilby_pipe job files or `--submit` to submit
them. The launcher resolves `${REPO_ROOT}` in the configuration templates.

The distance-marginalised repeats use `--distance-marginalization` and run IDs
such as `distmarg_seed_177`:

```bash
python -m scripts.analysis.bilby.run_bilby --seed 177 --run-id distmarg_seed_177 \
    --distance-marginalization --events GW150914_095045 --submit
```

Before calling bilby_pipe, the launcher builds each run's distance lookup table
with `scripts.analysis.bilby.distance_lookup`, using the Python next to
`--bilby-pipe`. The table depends only on the distance prior, so each distinct
prior is built once and reused across run IDs. Sampler comparisons use the
`seed_<seed>` runs.

Prepare a Jim job array and check an existing run with:

```bash
python -m scripts.analysis.jim.prepare_jobs blackjax-ns-aw --run-id example --seed 177
python -m scripts.analysis.check_runs bilby --run-id seed_177
```

Jim and benchmark job preparation submit only with `--submit`. All job
preparation commands support `--dry-run`. Their options include the execution
environment and Slurm partition. Use `--help` for event and run selection.

## Posterior comparisons

The modules under `scripts.validation` calculate single-reference sampler
JSDs, Bilby pair JSDs, and sampler JSDs against the reference ensemble. They
store comparison tables and caches under `outdir/postprocessing/`. The
single-reference command skips cached events unless `--recompute` is given.
The pair and ensemble commands take `--reference distmarg` to use the
distance-marginalised repeats, for the events where all five have finished.

See [Calculation notes](docs/methods.md) for definitions, parameter coverage,
and periodic-KDE limitations. Event corner plots are available through
`scripts.figures.plot_event_corners` and are saved under `plots/corners/`.

## Code checks

```bash
uv tool run ruff check scripts
uv tool run ruff format --check scripts
```

Third-party JSD source and attribution are in `scripts/shared/vendor/`.
