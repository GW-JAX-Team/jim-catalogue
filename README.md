# jim-catalogue

Analysis code for *Accelerating Bayesian inference of GWTC-4.0 with GPU-native samplers*. It
analyses 150 binary black hole events with Jim, using four GPU samplers (acceptance-walk nested
sampling, nested slice sampling, flowMC and sequential Monte Carlo), and with Bilby–dynesty, and
makes the figures and tables of the paper. The results are in the data release,
[doi:10.5281/zenodo.24721878](https://doi.org/10.5281/zenodo.24721878).

## Installation

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r environments/analysis.txt
uv venv --python 3.12 bilby-env
uv pip install --python bilby-env/bin/python -r environments/bilby.txt
```

The first environment runs the Jim analyses and the postprocessing, the second the Bilby analyses
and the data download. The Jim analyses need a CUDA 12 GPU and the figures need LaTeX. Run all
commands from the repository root.

## Paper figures and tables

Extract the archives of the data release in the repository root, then run

```bash
python -m scripts.reproduce_paper --output-dir outputs
```

The TeX files go to `outputs/data/` and the figures to `outputs/plots/`.

## Running the analyses

```bash
# LVK results and PSDs used by configs/bilby/
bash scripts/data/download_lvk_results.sh
python -m scripts.data.extract_psds

# Bilby, one event
python -m scripts.analysis.bilby.run_bilby --seed 42 --events GW150914_095045 --submit

# Jim, one event, reading the Bilby data dump of run seed_42
python -m scripts.analysis.jim.run_event blackjax-ns-aw \
    --event GW150914_095045 --seed 42 --run-id example --bilby-run-id seed_42

# Jim, Slurm job array over all events
python -m scripts.analysis.jim.prepare_jobs blackjax-ns-aw \
    --seed 42 --run-id example --bilby-run-id seed_42 --submit
```

The data and Bilby commands run in the Bilby environment, the Jim commands in the analysis
environment; `--help` lists the scheduler options. Results go to
`outdir/<waveform>/<sampler>/<run_id>/<event>/`, and `configs/paper.json` lists the runs used in
the paper. The further Bilby runs of the paper add `--distance-marginalization` (run IDs
`distmarg_seed_<seed>`), `--nlive 700` (`nlive700_seed_42`) or, for GW230814_230901 only,
`--max-mcmc 50000` (`maxmcmc_seed_42`) to the Bilby command, with the matching `--run-id`. The
posterior comparisons against the Bilby runs are in `scripts/validation/`.

## Layout

| Directory | Contents |
| --- | --- |
| `configs/` | Event list, Bilby configurations, paper run selection |
| `environments/` | Python packages of the two environments |
| `scripts/data/` | Data download, PSD extraction, configuration generation |
| `scripts/analysis/` | Bilby and Jim launchers and sampler settings |
| `scripts/benchmarks/` | Likelihood throughput benchmarks |
| `scripts/validation/` | Posterior comparisons |
| `scripts/figures/`, `scripts/tables/` | Paper figures and TeX macros |
| `scripts/shared/` | Shared loading and calculations; `vendor/` holds third-party code with its licences |
