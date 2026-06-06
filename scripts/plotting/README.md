# Plotting Scripts

Generate posterior comparison plots for jim-catalogue.

## Scripts

### `plot_diagnostics.py` - Sampler Config Comparison

Compare multiple sampler configurations by plotting median runtime vs median max JSD. Produces a Pareto-frontier plot to identify the best accuracy/speed trade-off across different batch runs.

```bash
# Default (IMRPhenomXPHM, blackjax-smc)
python plot_diagnostics.py

# Custom waveform and sampler
python plot_diagnostics.py -w IMRPhenomXAS -s blackjax-ns-aw
```

**Output:** `plots/{waveform}/{sampler}/summary/config_comparison_{all,common}.pdf`

### `plot_summary.py` - Cross-Sampler Summary

Generates a suite of summary plots comparing all samplers against Bilby reference results. Edit the `WAVEFORM` and `SAMPLER_RUN_IDS` variables at the top of the file to select the waveform and run IDs.

```bash
python plot_summary.py

# Exclude specific events from all plots
python plot_summary.py -e GW150914_095045 GW151012_095443
```

**Output:** `plots/{waveform}/summary/` — multiple PDFs including runtime vs SNR, runtime vs likelihood evaluations, and accuracy comparisons.

### `plot_bilby.py` - Bilby vs LVK PE

Compare Bilby runs against official LVK parameter estimation results.
Note that the waveform used in the two analyses are different, which means the results are not directly comparable.

```bash
# Plot all events
python plot_bilby.py

# Plot specific event
python plot_bilby.py -e GW191129_134029
```

**Output:** `plots/IMRPhenomXPHM/bilby/{event}.jpg`

### `plot_jim.py` - Jim samplers vs Bilby

Compare Jim samplers (flowMC, Blackjax NS, Blackjax SMC, Blackjax NSS) against Bilby runs.

```bash
# Plot all events with most recent run
python plot_jim.py flowmc

# Plot specific event
python plot_jim.py flowmc -e GW150914_095045

# Use specific run ID
python plot_jim.py flowmc -r test_2

# Blackjax NS
python plot_jim.py blackjax-ns-aw
```

**Output:**
- Corner plots (events passing JSD threshold): `plots/IMRPhenomXPHM/{sampler}/{run_id}/pass/{event}.jpg`
- Corner plots (events failing JSD threshold): `plots/IMRPhenomXPHM/{sampler}/{run_id}/fail/{event}.jpg`
- JS divergence CSV: `plots/IMRPhenomXPHM/{sampler}/{run_id}/js_divergences.csv`

Events are considered to "pass" if all parameter JS divergences are ≤ 0.1 (JSD_THRESHOLD).

**SLURM Submission:**

Use `submit_plot.sh` to submit `plot_jim.py` jobs to SLURM on the "rome" CPU partition with 16 cores:

```bash
# Plot all events for flowmc
sbatch submit_plot.sh flowmc

# Plot all events for blackjax-ns-aw
sbatch submit_plot.sh blackjax-ns-aw

# Plot specific event
sbatch submit_plot.sh flowmc --event GW150914_095045

# Specify run ID
sbatch submit_plot.sh flowmc --run-id 20250101_120000
```

The script uses multiprocessing to parallelize across events, utilizing all 16 allocated cores.

## Arguments

**plot_bilby.py:**
- `-e, --event`: Specific event name (default: all available)
- `--waveform`: Waveform approximant (default: `IMRPhenomXPHM`)
- `--base-dir`: Base directory (default: `~/projects/jim-catalogue`)

**plot_summary.py:**
- `-e, --exclude`: Event names to exclude from all plots (e.g. `--exclude GW150914_095045 GW151012_095443`)

**plot_jim.py:**
- `sampler`: `flowmc`, `blackjax-ns-aw`, `blackjax-smc`, or `blackjax-nss` (positional, required)
- `-e, --event`: Specific event name (default: all available)
- `-r, --run-id`: Run ID (default: most recent)
- `--waveform`: Waveform approximant (default: `IMRPhenomXPHM`)
- `--base-dir`: Base directory (default: `~/projects/jim-catalogue`)

## Notes

- Plots 16 parameters: 15 physical parameters (M_c, q, a_1, a_2, tilt_1, tilt_2, phi_jl, phi_12, theta_jn, d_L, ra/azimuth, dec/zenith, t_c/t_det, phase_c, psi) + log-likelihood (logL)
- Automatically skips events without matching data
- Fixed settings: 5000 max samples, 150 DPI, 50 bins for JSD calculation
- Parallel processing: Uses multiprocessing with up to 16 concurrent processes
- SLURM jobs: Allocate 28GB memory, 2 hour time limit, logs saved to `logs/plot_<job_id>.{out,err}`
