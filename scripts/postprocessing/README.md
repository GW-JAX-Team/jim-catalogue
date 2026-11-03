# Postprocessing Scripts

Generate comparison plots and summary statistics from jim-catalogue sampler runs.

## Scripts

### `plot_per_wf_summary.py` — Per-waveform summary plots

Generates a full suite of plots comparing all Jim samplers against Bilby (dynesty) for a given waveform. Outputs plots for both `all` events and `pass` events (events where all samplers passed the JSD threshold).

```bash
# All waveforms
python plot_per_wf_summary.py

# Subset of waveforms
python plot_per_wf_summary.py -w IMRPhenomXPHM IMRPhenomXAS

# Exclude specific events
python plot_per_wf_summary.py -e GW150914_095045 GW151012_095443
```

**Output:** `plots/{waveform}/summary/{all,pass}/`

Plots produced per waveform and subset:
- `runtime_ratio_histogram.pdf` — histogram of sampler runtime / dynesty runtime
- `time_vs_snr.pdf` / `time_vs_snr_ndet.pdf` — sampling time vs network SNR
- `time_vs_bilby_time.pdf` / `time_vs_bilby_time_ndet.pdf` — sampler vs dynesty runtime
- `time_vs_likelihood_evals.pdf` / `time_vs_likelihood_evals_ndet.pdf`
- `time_ratio_vs_likelihood_ratio.pdf` / `*_ndet.pdf` — normalised ratios
- `parallelisation_speedup.pdf` — GPU parallelisation factor histogram
- `time_per_ess_vs_likelihood_per_ess.pdf` / `*_ndet.pdf`
- `ess_vs_time.pdf` / `ess_vs_time_ndet.pdf`
- `ess_vs_likelihood_evals.pdf` / `ess_vs_likelihood_evals_ndet.pdf`
- `js_divergence_violins.pdf` — JSD per parameter across events
- `evidence_residuals_{ns,smc}.pdf` / `evidence_scatter_{ns,smc}.pdf`
- `evidence_hist_{ns,smc}.pdf`

### `plot_all_wf_summary.py` — Cross-waveform runtime violin

Violin plot of sampling runtime (minutes) with waveform as the x-axis group and sampler as the colour/sub-group. Produced for both `all` and `pass` event subsets.

```bash
python plot_all_wf_summary.py

# Subset of waveforms
python plot_all_wf_summary.py -w IMRPhenomXAS IMRPhenomXPHM
```

**Output:** `plots/all_wf_summary/{all,pass}/runtime_violin.pdf`

### `plot_parallelism.py` — GPU parallelism analysis

Analyses effective GPU parallelism (M = T_GPU / N_evals / τ_CPU) across waveforms and samplers. Also decomposes the speedup relative to dynesty into an evaluation-count ratio and a per-evaluation cost ratio.

```bash
python plot_parallelism.py
```

**Output:** `plots/parallelism/`
- `parallelism_by_waveform.pdf` — violin of M grouped by waveform
- `speedup_decomposition_wf_{XAS,Pv2PM,Pv2,XPHM}.pdf` — per-waveform decomposition scatter
- `speedup_decomposition_smp_{flowmc,ns-aw,smc,nss}.pdf` — per-sampler decomposition scatter
- `speedup_decomposition_medians.pdf` — per-(waveform, sampler) medians with interquartile ranges over all events (paper figure)

### `summarize_wf.py` — Per-waveform sampler statistics CSV

Computes median summary statistics (relative to dynesty) for each sampler and waveform and writes CSV files.

```bash
python summarize_wf.py

python summarize_wf.py -w IMRPhenomXAS IMRPhenomXPHM
```

**Output:**
- `plots/{waveform}/summary/sampler_stats.csv` — one file per waveform
- `plots/sampler_stats_all_wf.csv` — combined across all waveforms

Columns: `sampler`, `runtime_ratio_median`, `n_likelihood_ratio_median`, `per_eval_runtime_ratio_median`, `ess_ratio_median`, `n_pass_events`

### `plot_diagnostics.py` — Sampler config comparison

Compare multiple sampler configurations by plotting median runtime vs median max JSD. Produces a Pareto-frontier plot to identify the best accuracy/speed trade-off across different batch runs.

```bash
# Default (IMRPhenomXPHM, blackjax-smc)
python plot_diagnostics.py

python plot_diagnostics.py -w IMRPhenomXAS -s blackjax-ns-aw
```

**Output:** `plots/{waveform}/{sampler}/summary/config_comparison_{all,common}.pdf`

### `plot_jim.py` — Jim samplers vs Bilby corner plots

Compare Jim samplers (flowMC, Blackjax NS, Blackjax SMC, Blackjax NSS) against Bilby runs with full posterior corner plots.

```bash
python plot_jim.py flowmc
python plot_jim.py blackjax-ns-aw
python plot_jim.py flowmc -e GW150914_095045
python plot_jim.py flowmc -r batch_NTL-20
```

**Output:**
- Corner plots (pass): `plots/{waveform}/{sampler}/{run_id}/pass/{event}.jpg`
- Corner plots (fail): `plots/{waveform}/{sampler}/{run_id}/fail/{event}.jpg`
- JSD CSV: `plots/{waveform}/{sampler}/{run_id}/js_divergences.csv`

Events pass if all parameter JS divergences are ≤ 0.1.

**SLURM submission:**
```bash
sbatch submit_plot.sh flowmc
sbatch submit_plot.sh blackjax-ns-aw
sbatch submit_plot.sh flowmc --event GW150914_095045
```

### `plot_bilby.py` — Bilby vs LVK PE

Compare Bilby runs against official LVK parameter estimation results.

```bash
python plot_bilby.py
python plot_bilby.py -e GW191129_134029
```

**Output:** `plots/IMRPhenomXPHM/bilby/{event}.jpg`

## Shared Utilities

### `common.py`

Shared constants (`WAVEFORMS`, `SAMPLER_RUN_IDS`, `BASE_DIR`, `COLORS`, `SAMPLER_NAMES`, etc.), the `SamplerData` dataclass, and all data-loading functions (`load_sampler_data`, `load_bilby_data`, `load_bilby_single_eval_times`, `get_common_events`, `get_pass_events`, etc.). All scripts in this directory import from here.

### `kde_utils.py`

KDE helper utilities used by the corner plot scripts.

## Notes

- All sampler run IDs are configured in `common.py` (`SAMPLER_RUN_IDS`)
- Bilby reference data is cached to `plots/{waveform}/summary/bilby_stats.json` after the first load
- Single-CPU likelihood evaluation times (τ) are cached to `plots/{waveform}/bilby_single_eval_times.json`
- JSD pass threshold: 0.1 (must match `JSD_FLAGGING_THRESHOLD` in `common.py` and `plot_diagnostics.py`)
- Fixed settings: 150 DPI, up to 5000 samples for corner plots
- SLURM jobs (via `submit_plot.sh`): `rome` partition, 16 cores, 28 GB, 2 h time limit
