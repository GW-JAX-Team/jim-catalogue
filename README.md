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

Download the release archives and `MANIFEST.txt` into one directory. From a clean checkout, run

```bash
python -m scripts.reproduce_paper --archives-dir /path/to/archives --output-dir outputs
```

The command verifies the archive sizes and SHA-256 checksums, extracts the data into `outdir/`,
then uses the released samples and JSD tables to generate TeX files in `outputs/data/` and figures
in `outputs/plots/`. If you already extracted the archives, omit `--archives-dir`.

The release manifest is a UTF-8 tab-separated file with one row per `.tar` or `.tar.gz` archive
and the header `archive<TAB>files<TAB>bytes<TAB>sha256<TAB>contents`. The file count covers
regular files in the archive and the byte count is the size of the archive on disk.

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
