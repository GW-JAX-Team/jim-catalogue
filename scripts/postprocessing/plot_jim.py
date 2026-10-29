#!/usr/bin/env python3
"""
Plot Jim sampler posteriors against Bilby results.

Output: plots/{waveform}/{sampler}/{run_id}/{event}.jpg
"""

import os

# Must happen before numpy/scipy are imported (BLAS picks up its thread
# count at import time). This script parallelises across *events* with its
# own multiprocessing.Pool (see MAX_PROCESSES below); without this, every
# one of those worker processes also lets OpenBLAS spawn threads of its own
# (this environment's OpenBLAS defaults to up to 64), so N worker processes
# each running M BLAS threads oversubscribe the node by N*M-fold. Measured
# directly: a single event's JSD recomputation (~18 real parameters, the
# vendored reference JSD method) took 110s wall-clock with default BLAS
# threading on a loaded node, 18s with OMP_NUM_THREADS=1 -- oversubscription
# was the actual cost, not the KDE computation itself.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import corner
from seaborn import color_palette
from bilby.gw.result import CBCResult
from multiprocessing import Pool
from kde_utils import jsd_1d, DEFAULT_UNBOUNDED_OVERRIDE, JSD_UNIT
from common import JSD_FLAGGING_THRESHOLD

# Fixed settings
MAX_SAMPLES = 5000
DPI = 150
MAX_PROCESSES = 16
JSD_THRESHOLD = JSD_FLAGGING_THRESHOLD  # single source of truth: common.py

# JSD computation settings (defaults match the settings that produced
# SMC-GW's real BBH JSD figure -- see kde_utils.py's module docstring)
JSD_N_TESTS = 10
JSD_N_SAMPLES = 5000
JSD_XSTEPS = 100
JSD_SEED = 1234  # matches gw-smc's own compute_js.py CLI default

# logL has no bilby Prior object (it's a derived quantity, not a sampled
# parameter), so it can't go through kde_utils.jsd_1d's normal
# prior.minimum/.maximum/.boundary lookup. Stand-in with minimum=maximum=None,
# which jsd_1d's own defensive fallback already treats as boundary_type="none"
# (fully unbounded) -- the only sensible treatment for an unbounded real value.
LOGL_PRIOR = SimpleNamespace(minimum=None, maximum=None, boundary=None)

# Must match the waveforms that scripts/analysis/jim/common_config.py setup_waveform() samples with
# aligned spins (s1_z, s2_z, iota); otherwise their spins and inclination drop out of the JSDs.
ALIGNED_SPIN_WAVEFORMS = {'IMRPhenomXHM', 'IMRPhenomXAS'}

# Base physical parameters (12 params) - excludes time and sky which are reference-dependent
# Jim names
PARAMS_JIM_BASE = ['M_c', 'q', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_jl', 'phi_12',
                   'theta_jn', 'd_L', 'phase_c', 'psi']

# Corresponding Bilby names
PARAMS_BILBY_BASE = ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2',
                     'phi_jl', 'phi_12', 'theta_jn', 'luminosity_distance', 'phase', 'psi']

# Base parameter mapping (time and sky params are added dynamically based on reference frames)
JIM_TO_BILBY_BASE = dict(zip(PARAMS_JIM_BASE, PARAMS_BILBY_BASE))

# Aligned spin (8 params) - s1_z, s2_z, iota replace the 7 precessing spin params
PARAMS_JIM_BASE_ALIGNED = ['M_c', 'q', 's1_z', 's2_z', 'iota', 'd_L', 'phase_c', 'psi']
PARAMS_BILBY_BASE_ALIGNED = ['chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'theta_jn',
                              'luminosity_distance', 'phase', 'psi']
JIM_TO_BILBY_BASE_ALIGNED = dict(zip(PARAMS_JIM_BASE_ALIGNED, PARAMS_BILBY_BASE_ALIGNED))

LABELS = {
    'chirp_mass': r'$\mathcal{M}_c$ [M$_\odot$]',
    'mass_ratio': r'$q$',
    'a_1': r'$a_1$',
    'a_2': r'$a_2$',
    'chi_1': r'$\chi_1$',
    'chi_2': r'$\chi_2$',
    'tilt_1': r'$\theta_1$ [rad]',
    'tilt_2': r'$\theta_2$ [rad]',
    'phi_jl': r'$\phi_{JL}$ [rad]',
    'phi_12': r'$\phi_{12}$ [rad]',
    'theta_jn': r'$\theta_{JN}$ [rad]',
    'luminosity_distance': r'$d_L$ [Mpc]',
    'ra': r'$\alpha$ [rad]',
    'dec': r'$\delta$ [rad]',
    'azimuth': r'$\epsilon$ [rad]',
    'zenith': r'$\kappa$ [rad]',
    'geocent_time': r'$t_c$ [s]',
    'H1_time': r'$t_{H1}$ [s]',
    'L1_time': r'$t_{L1}$ [s]',
    'V1_time': r'$t_{V1}$ [s]',
    'phase': r'$\phi_c$ [rad]',
    'psi': r'$\psi$ [rad]',
    'logL': r'$\log \mathcal{L}$',
}

# Consistent colors from seaborn colorblind palette
palette = color_palette("colorblind", n_colors=7)
COLORS = {
    'flowmc': palette[5],      # Brown
    'blackjax-ns-aw': palette[6],  # Pink
    'blackjax-smc': palette[1],   # Orange
    'blackjax-nss': palette[3],   # Red
    'bilby': palette[0]        # Blue
}
NAMES = {'flowmc': 'flowMC', 'blackjax-ns-aw': 'NS AW', 'blackjax-smc': 'SMC', 'blackjax-nss': 'NSS'}


def load_jim(path):
    """Load Jim samples."""
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c not in ['logL_birth', 'nlive']]
    return {col: df[col].values for col in cols}


def load_bilby(path):
    """Load Bilby result and adjust for reference frames."""
    res = CBCResult.from_hdf5(str(path))
    df = res.posterior.copy()
    
    # Rename log_likelihood to logL for consistency
    if 'log_likelihood' in df.columns:
        df['logL'] = df['log_likelihood']
    
    # Get reference frames from metadata
    time_reference = res.meta_data['command_line_args'].get('time_reference', 'geocent')
    reference_frame = res.meta_data['command_line_args'].get('reference_frame', 'sky')
    trigger_time = float(res.meta_data['command_line_args']['trigger_time'])
    
    # Adjust time parameter by subtracting trigger time
    time_col = "geocent_time" if time_reference == "geocent" else f"{time_reference}_time"
    if time_col in df.columns:
        df[time_col] -= trigger_time
        # The prior's bounds are still in absolute GPS time; shift them to
        # match, or the JSD boundary/reflection machinery ends up comparing
        # trigger-time-relative samples (~0) against absolute-GPS-time
        # bounds (~1.19e9) -- every sample then reads as "out of bounds",
        # both KDEs come out all-zero, and jensenshannon(0,0) silently
        # becomes JSD=0.0 via np.nan_to_num rather than erroring loudly.
        # (Found via the Stage-3 sanity check: GW150914_095045's
        # geocent_time gave exactly 0.0 median with exactly 0.0 variance
        # across all 10 repeats -- a strong tell, not real agreement.)
        if time_col in res.priors:
            res.priors[time_col].minimum -= trigger_time
            res.priors[time_col].maximum -= trigger_time

    return df, time_reference, reference_frame, res.priors


def get_param_mapping(time_reference, reference_frame, aligned_spin=False):
    """Get parameter mapping based on reference frames.

    Creates a mapping dict from Jim parameter names to Bilby parameter names.
    Adds time parameter (t_c/t_det) and sky parameters (ra,dec/azimuth,zenith)
    based on the reference frames used in the analysis.

    Args:
        time_reference: 'geocent' or detector name (e.g., 'H1', 'L1')
        reference_frame: 'sky' or detector pair (e.g., 'H1L1')
        aligned_spin: if True, use aligned-spin parameter mapping

    Returns:
        dict: Mapping from Jim parameter names to Bilby parameter names
    """
    # Start with base parameters
    if aligned_spin:
        jim_to_bilby = JIM_TO_BILBY_BASE_ALIGNED.copy()
    else:
        jim_to_bilby = JIM_TO_BILBY_BASE.copy()
    
    # Add time parameter
    if time_reference == 'geocent':
        jim_to_bilby['t_c'] = 'geocent_time'
    else:
        jim_to_bilby['t_det'] = f'{time_reference}_time'
    
    # Add sky parameters
    if reference_frame == 'sky':
        jim_to_bilby['ra'] = 'ra'
        jim_to_bilby['dec'] = 'dec'
    else:
        jim_to_bilby['azimuth'] = 'azimuth'
        jim_to_bilby['zenith'] = 'zenith'

    # Note: log-likelihood is deliberately not included in this mapping.
    # SMC-GW's own real-BBH JSD comparison never includes it (confirmed
    # from their actual PARAMETERS list in compute_js.py) -- it measures a
    # numerical/implementation artifact of the likelihood evaluation, not
    # posterior agreement, and isn't part of the reference methodology this
    # module ports.

    return jim_to_bilby


def get_common_params(jim_samples, bilby_samples, jim_to_bilby, aligned_spin=False):
    """Get common parameters in preferred order.

    Returns list of Bilby parameter names that exist in both Jim and Bilby samples,
    in a consistent order: base params + time (1) + sky (2).

    Args:
        jim_samples: dict of Jim parameter arrays
        bilby_samples: dict of Bilby parameter arrays
        jim_to_bilby: dict mapping Jim names to Bilby names
        aligned_spin: if True, use aligned-spin parameter ordering

    Returns:
        list: Bilby parameter names that are common to both samples
    """
    # Build ordered list - start with base params, then add time and sky
    ordered_jim = list(PARAMS_JIM_BASE_ALIGNED if aligned_spin else PARAMS_JIM_BASE)
    
    # Add time param (t_c or t_det)
    if 't_c' in jim_to_bilby:
        ordered_jim.append('t_c')
    elif 't_det' in jim_to_bilby:
        ordered_jim.append('t_det')
    
    # Add sky params (ra/dec or azimuth/zenith)
    if 'ra' in jim_to_bilby:
        ordered_jim.extend(['ra', 'dec'])
    elif 'azimuth' in jim_to_bilby:
        ordered_jim.extend(['azimuth', 'zenith'])

    # Check which params are available and return corresponding Bilby names
    common_bilby = []
    for jim_p in ordered_jim:
        bilby_p = jim_to_bilby.get(jim_p)
        if bilby_p and jim_p in jim_samples and bilby_p in bilby_samples:
            common_bilby.append(bilby_p)
    
    return common_bilby


def prepare_data(samples, params, jim_to_bilby=None):
    """Prepare data array.
    
    Args:
        samples: dict of parameter arrays
        params: list of Bilby parameter names to extract
        jim_to_bilby: dict mapping Jim names to Bilby names (if samples are from Jim)
    """
    data = []
    
    if jim_to_bilby is not None:
        # Map from Bilby params to Jim params
        bilby_to_jim = {v: k for k, v in jim_to_bilby.items()}
        for bilby_p in params:
            jim_p = bilby_to_jim.get(bilby_p)
            if jim_p and jim_p in samples:
                data.append(samples[jim_p])
            else:
                raise ValueError(f"Parameter {bilby_p} (Jim: {jim_p}) not found in samples")
    else:
        # Direct access for Bilby samples
        data = [samples[p] for p in params]
    
    arr = np.column_stack(data)
    if len(arr) > MAX_SAMPLES:
        idx = np.random.choice(len(arr), MAX_SAMPLES, replace=False)
        arr = arr[idx]
    return arr


def calculate_js_divergence(bilby_samples, jim_samples, params, jim_to_bilby, priors, rng,
                             *, n_tests, n_samples, xsteps, unbounded_override):
    """Calculate Jensen-Shannon divergence for each parameter's 1D marginal.

    Args:
        bilby_samples: dict of Bilby parameter arrays
        jim_samples: dict of Jim parameter arrays
        params: list of Bilby parameter names to compare
        jim_to_bilby: dict mapping Jim names to Bilby names
        priors: bilby PriorDict for this event, supplying each parameter's
            actual bounds/boundary type (see kde_utils.jsd_1d)
        rng: numpy.random.Generator, shared across all parameters for this
            event so the whole event's JSD computation is reproducible
        n_tests, n_samples, xsteps, unbounded_override: passed straight
            through to kde_utils.jsd_1d

    Returns:
        dict: kde_utils.JSDResult for each parameter
    """
    bilby_to_jim = {v: k for k, v in jim_to_bilby.items()}
    return {
        bilby_p: jsd_1d(
            bilby_samples[bilby_p], jim_samples[jim_p], bilby_p, priors[bilby_p], rng,
            n_tests=n_tests, n_samples=n_samples, xsteps=xsteps,
            unbounded_override=unbounded_override,
        )
        for bilby_p in params
        if (jim_p := bilby_to_jim.get(bilby_p)) and jim_p in jim_samples and bilby_p in priors
    }


def plot(args_tuple):
    """Generate plot for one event."""
    (event, sampler, run_id, waveform, base_dir, aligned_spin,
     n_tests, n_samples, xsteps, seed, unbounded_override) = args_tuple
    base = Path(base_dir)
    try:
        return _plot_impl(event, sampler, run_id, waveform, base, aligned_spin,
                           n_tests, n_samples, xsteps, seed, unbounded_override)
    except Exception as e:
        print(f"✗ {event}: Unexpected error — {e}")
        return (False, event, {})


def _plot_impl(event, sampler, run_id, waveform, base, aligned_spin,
                n_tests, n_samples, xsteps, seed, unbounded_override):

    # Load Jim
    jim_file = base / "outdir" / waveform / sampler / run_id / event / "samples.csv"
    if not jim_file.exists():
        print(f"✗ {event}: No Jim result")
        return (False, None, None)

    jim_samples = load_jim(jim_file)

    # Load Bilby
    bilby_dir = base / "outdir" / waveform / "bilby" / event
    result_file = list(bilby_dir.glob("result/*_result.hdf5"))
    if not result_file:
        print(f"✗ {event}: No Bilby result")
        return (False, None, None)

    bilby_df, time_reference, reference_frame, priors = load_bilby(result_file[0])
    bilby_samples = {col: bilby_df[col].values for col in bilby_df.columns}

    # Get parameter mapping for this event's reference frames
    jim_to_bilby = get_param_mapping(time_reference, reference_frame, aligned_spin=aligned_spin)

    # Get common parameters
    common = get_common_params(jim_samples, bilby_samples, jim_to_bilby, aligned_spin=aligned_spin)
    if not common:
        print(f"✗ {event}: No common parameters")
        return (False, None, None)

    # Deterministic per-event RNG (not one shared process-global RNG), so
    # results are reproducible regardless of --n-pool / process scheduling.
    event_seed = int(hashlib.sha256(event.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(np.random.SeedSequence([seed, event_seed]))

    # Calculate JS divergences
    js_divergences = calculate_js_divergence(
        bilby_samples, jim_samples, common, jim_to_bilby, priors, rng,
        n_tests=n_tests, n_samples=n_samples, xsteps=xsteps,
        unbounded_override=unbounded_override,
    )

    # Determine output path before rendering — skip corner plot if already saved
    passes_threshold = all(jsd.median <= JSD_THRESHOLD for jsd in js_divergences.values())
    subdir = "pass" if passes_threshold else "fail"
    output = base / "plots" / waveform / sampler / run_id / subdir / f"{event}.jpg"
    existing_plot = next(
        (base / "plots" / waveform / sampler / run_id / s / f"{event}.jpg"
         for s in ["pass", "fail"]
         if (base / "plots" / waveform / sampler / run_id / s / f"{event}.jpg").exists()),
        None
    )
    if existing_plot is not None:
        print(f"✓ {existing_plot} (JSD only)")
        return (True, event, js_divergences)

    # logL is shown on the corner plot as a visual/diagnostic panel, but
    # deliberately excluded from `common` above -- and therefore from
    # js_divergences, passes_threshold, and the CSV -- because it isn't part
    # of the reference (SMC-GW) methodology's parameter list (see
    # get_param_mapping's docstring note) and comparing two different
    # likelihood implementations' raw values is a different question from
    # posterior agreement. Computed here, plot-only, with its own JSD title
    # for visual consistency with the other panels.
    plot_common = list(common)
    plot_jim_to_bilby = dict(jim_to_bilby)
    plot_titles_by_param = {p: f"JSD = {js_divergences[p].median:.2f} {JSD_UNIT}" for p in common}
    if 'logL' in jim_samples and 'logL' in bilby_samples:
        plot_common.append('logL')
        plot_jim_to_bilby['logL'] = 'logL'
        logl_jsd = jsd_1d(
            bilby_samples['logL'], jim_samples['logL'], 'logL', LOGL_PRIOR, rng,
            n_tests=n_tests, n_samples=n_samples, xsteps=xsteps,
        )
        plot_titles_by_param['logL'] = f"JSD = {logl_jsd.median:.2f} {JSD_UNIT}"

    # Prepare data
    jim_data = prepare_data(jim_samples, plot_common, jim_to_bilby=plot_jim_to_bilby)
    bilby_data = prepare_data(bilby_samples, plot_common)

    # Plot
    labels = [LABELS[p] for p in plot_common]
    titles = [plot_titles_by_param[p] for p in plot_common]

    fig = corner.corner(
        bilby_data, color=COLORS['bilby'], alpha=0.6,
        plot_density=False, plot_datapoints=False,
        fill_contours=True, plot_contours=True,
        levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-4.5)),
        hist_kwargs={'alpha': 0.6, 'density': True, 'histtype': 'step'},
        contour_kwargs={'alpha': 0.4}
    )

    corner.corner(
        jim_data, fig=fig, labels=labels, color=COLORS[sampler],
        titles=titles, show_titles=True, title_fmt=None,
        levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-4.5)),
        plot_density=True, plot_datapoints=True, fill_contours=True,
        hist_kwargs={'alpha': 0.8, 'density': True},
        contour_kwargs={'alpha': 0.8}
    )

    legend = [
        Patch(facecolor=COLORS[sampler], alpha=0.8, label=NAMES[sampler]),
        Patch(facecolor=COLORS['bilby'], alpha=0.6, label='Bilby')
    ]
    fig.legend(handles=legend, loc='upper right')
    plt.suptitle(f'{event}: {NAMES[sampler]} vs Bilby', y=0.98)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=DPI, bbox_inches='tight')
    plt.close(fig)

    print(f"✓ {output}")
    
    # Return success status and JS divergences
    return (True, event, js_divergences)


def main():
    parser = argparse.ArgumentParser(description="Plot Jim samplers vs Bilby")
    parser.add_argument('sampler', choices=['flowmc', 'blackjax-ns-aw', 'blackjax-smc', 'blackjax-nss'])
    parser.add_argument('-e', '--event', help='Specific event (default: all)')
    parser.add_argument('-r', '--run-id', help='Run ID (default: most recent)')
    parser.add_argument('-w', '--waveform', default='IMRPhenomXPHM')
    parser.add_argument('-l', '--likelihood-type', type=int, default=0, choices=[0, 1],
                        help='Likelihood type: 0=base, 1=phase marginalized (default: 0)')
    parser.add_argument('--base-dir', default=str(Path.home() / 'projects/jim-catalogue'))
    parser.add_argument('--recompute-jsd', action='store_true',
                        help='Recompute JSD for all events, skipping re-saving plots that already exist')
    parser.add_argument('--n-tests', type=int, default=JSD_N_TESTS,
                        help=f'Number of independent JSD repeats to median over (default: {JSD_N_TESTS})')
    parser.add_argument('--n-samples', type=int, default=JSD_N_SAMPLES,
                        help=f'Samples per JSD repeat (default: {JSD_N_SAMPLES})')
    parser.add_argument('--xsteps', type=int, default=JSD_XSTEPS,
                        help=f'KDE evaluation grid size (default: {JSD_XSTEPS})')
    parser.add_argument('--seed', type=int, default=JSD_SEED,
                        help=f'Base RNG seed for JSD subsampling (default: {JSD_SEED})')
    parser.add_argument('--unbounded-params', type=str, default=','.join(DEFAULT_UNBOUNDED_OVERRIDE),
                        help='Comma-separated parameter names to treat as fully unbounded '
                             f'(no reflection); default matches SMC-GW: {",".join(DEFAULT_UNBOUNDED_OVERRIDE)}')
    args = parser.parse_args()
    unbounded_override = tuple(p.strip() for p in args.unbounded_params.split(',') if p.strip())
    base = Path(args.base_dir)
    
    # Adjust waveform for phase marginalization
    waveform = args.waveform
    if args.likelihood_type == 1:
        waveform = f"{args.waveform}_PM"
    
    # Get run_id
    if args.run_id:
        run_id = args.run_id
    else:
        runs = [d for d in (base / "outdir" / waveform / args.sampler).iterdir() if d.is_dir()]
        if not runs:
            print(f"No runs found for {args.sampler}")
            return
        run_id = sorted(runs, key=lambda x: x.stat().st_mtime)[-1].name
    
    aligned_spin = args.waveform in ALIGNED_SPIN_WAVEFORMS

    print(f"Using run: {run_id}")
    print(f"Using waveform directory: {waveform}")
    if aligned_spin:
        print("Aligned spin waveform detected: using chi_1/chi_2/theta_jn parameters")

    # Get events
    if args.event:
        events = [args.event]
    else:
        run_dir = base / "outdir" / waveform / args.sampler / run_id
        events = [d.name for d in run_dir.iterdir() if d.is_dir() and d.name != 'slurm_logs']
    
    # Skip events that already have plots (unless recomputing JSD)
    plot_dir = base / "plots" / waveform / args.sampler / run_id
    if args.recompute_jsd:
        print(f"--recompute-jsd: processing all {len(events)} events (plots will not be re-saved)")
    else:
        already_plotted = set()
        for subdir in ["pass", "fail"]:
            d = plot_dir / subdir
            if d.exists():
                already_plotted.update(p.stem for p in d.glob("*.jpg"))
        before = len(events)
        events = [e for e in events if e not in already_plotted]
        skipped = before - len(events)
        if skipped:
            print(f"Skipping {skipped} events with existing plots ({len(events)} remaining)")

        if not events:
            print("No events to process.")
            return

    # Load existing JS divergences so skipped events are preserved
    plot_dir = base / "plots" / waveform / args.sampler / run_id
    js_csv = plot_dir / "js_divergences.csv"
    existing_js = {}
    if js_csv.exists():
        existing_df = pd.read_csv(js_csv)
        for _, row in existing_df.iterrows():
            existing_js[row['event']] = row.to_dict()

    # Prepare arguments for multiprocessing
    plot_args = [
        (event, args.sampler, run_id, waveform, args.base_dir, aligned_spin,
         args.n_tests, args.n_samples, args.xsteps, args.seed, unbounded_override)
        for event in events
    ]
    
    # Determine number of processes
    n_processes = min(MAX_PROCESSES, len(events))
    
    print(f"Processing {len(events)} events with {n_processes} parallel processes...")
    
    # Process with multiprocessing
    success = 0
    failed = 0
    all_js_divergences = []
    
    with Pool(processes=n_processes) as pool:
        results = pool.map(plot, plot_args)
    
    for result in results:
        status, event_name, js_divs = result
        if status:
            success += 1
            if js_divs:
                # Create row with event name and all parameter JS divergences.
                # Each value is a kde_utils.JSDResult; the parameter column
                # itself stays the median (backward compatible with every
                # existing reader), with the 16th/84th-percentile band and
                # the actual sample count used surfaced in companion columns.
                row = {'event': event_name}
                for param, jsd in js_divs.items():
                    row[param] = jsd.median
                    row[f'{param}_jsd_upper'] = jsd.upper
                    row[f'{param}_jsd_lower'] = jsd.lower
                    row[f'{param}_n_eff'] = jsd.n_samples_used
                # Add flag if any parameter's median JSD exceeds threshold
                row['flagged'] = any(jsd.median > JSD_THRESHOLD for jsd in js_divs.values())
                all_js_divergences.append(row)
        else:
            failed += 1
    
    print(f"\nSummary: {success} success, {failed} failed")
    
    # Save all JS divergences to CSV with flagging column
    if all_js_divergences:
        # Merge new results into existing_js (new results overwrite any previous entry)
        for row in all_js_divergences:
            existing_js[row['event']] = row
        
        # Create DataFrame from merged dict and reorder columns: flagged, event, then parameters
        js_df = pd.DataFrame(list(existing_js.values()))
        param_cols = [col for col in js_df.columns if col not in ['event', 'flagged']]
        js_df = js_df[['flagged', 'event'] + param_cols]
        
        js_df.to_csv(js_csv, index=False)
        
        n_flagged = js_df['flagged'].sum()
        print(f"\nSaved JS divergences for {len(all_js_divergences)} events to: {js_csv}")
        if n_flagged > 0:
            print(f"Flagged {n_flagged} events with at least one parameter JSD > {JSD_THRESHOLD} {JSD_UNIT}")
        else:
            print(f"No events flagged (all JS divergences < {JSD_THRESHOLD} {JSD_UNIT})")
    else:
        if existing_js:
            print(f"\nNo new JS divergences computed, but {len(existing_js)} existing entries preserved in {js_csv}")
        else:
            print(f"\nNo JS divergences to save.")


if __name__ == "__main__":
    main()
