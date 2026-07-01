#!/usr/bin/env python3
"""
Plot Jim sampler posteriors against Bilby results.

Output: plots/{waveform}/{sampler}/{run_id}/{event}.jpg
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import corner
from seaborn import color_palette
from bilby.gw.result import CBCResult
from multiprocessing import Pool
from kde_utils import jsd_1d

# Fixed settings
MAX_SAMPLES = 5000
DPI = 150
MAX_PROCESSES = 16
JSD_THRESHOLD = 0.1  # Threshold for flagging significant differences

ALIGNED_SPIN_WAVEFORMS = {'IMRPhenomXHM'}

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
NAMES = {'flowmc': 'flowMC', 'blackjax-ns-aw': 'BlackJAX NS AW', 'blackjax-smc': 'BlackJAX SMC', 'blackjax-nss': 'BlackJAX NSS'}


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
    if time_reference == 'geocent':
        if "geocent_time" in df.columns:
            df["geocent_time"] -= trigger_time
    else:
        # Detector time
        time_col = f"{time_reference}_time"
        if time_col in df.columns:
            df[time_col] -= trigger_time
    
    return df, time_reference, reference_frame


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
    
    # Add log-likelihood
    jim_to_bilby['logL'] = 'logL'
    
    return jim_to_bilby


def get_common_params(jim_samples, bilby_samples, jim_to_bilby, aligned_spin=False):
    """Get common parameters in preferred order.

    Returns list of Bilby parameter names that exist in both Jim and Bilby samples,
    in a consistent order: base params + time (1) + sky (2) + logL (1).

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
    
    # Add log-likelihood at the end
    ordered_jim.append('logL')
    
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


def calculate_js_divergence(bilby_samples, jim_samples, params, jim_to_bilby):
    """Calculate Jensen-Shannon divergence for each parameter's 1D marginal.
    
    Args:
        bilby_samples: dict of Bilby parameter arrays
        jim_samples: dict of Jim parameter arrays
        params: list of Bilby parameter names to compare
        jim_to_bilby: dict mapping Jim names to Bilby names
        
    Returns:
        dict: JS divergence for each parameter
    """
    bilby_to_jim = {v: k for k, v in jim_to_bilby.items()}
    return {
        bilby_p: jsd_1d(bilby_samples[bilby_p], jim_samples[jim_p], bilby_p)
        for bilby_p in params
        if (jim_p := bilby_to_jim.get(bilby_p)) and jim_p in jim_samples
    }


def plot(args_tuple):
    """Generate plot for one event."""
    event, sampler, run_id, waveform, base_dir, aligned_spin = args_tuple
    base = Path(base_dir)
    try:
        return _plot_impl(event, sampler, run_id, waveform, base, aligned_spin)
    except Exception as e:
        print(f"✗ {event}: Unexpected error — {e}")
        return (False, event, {})


def _plot_impl(event, sampler, run_id, waveform, base, aligned_spin):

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

    bilby_df, time_reference, reference_frame = load_bilby(result_file[0])
    bilby_samples = {col: bilby_df[col].values for col in bilby_df.columns}

    # Get parameter mapping for this event's reference frames
    jim_to_bilby = get_param_mapping(time_reference, reference_frame, aligned_spin=aligned_spin)

    # Get common parameters
    common = get_common_params(jim_samples, bilby_samples, jim_to_bilby, aligned_spin=aligned_spin)
    if not common:
        print(f"✗ {event}: No common parameters")
        return (False, None, None)
    
    # Calculate JS divergences
    js_divergences = calculate_js_divergence(bilby_samples, jim_samples, common, jim_to_bilby)

    # Determine output path before rendering — skip corner plot if already saved
    passes_threshold = all(jsd <= JSD_THRESHOLD for jsd in js_divergences.values())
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

    # Prepare data
    jim_data = prepare_data(jim_samples, common, jim_to_bilby=jim_to_bilby)
    bilby_data = prepare_data(bilby_samples, common)

    # Plot
    labels = [LABELS[p] for p in common]
    titles = [f"JSD = {js_divergences[p]:.3f}" for p in common]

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
    args = parser.parse_args()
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
    plot_args = [(event, args.sampler, run_id, waveform, args.base_dir, aligned_spin) for event in events]
    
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
                # Create row with event name and all parameter JS divergences
                row = {'event': event_name}
                row.update(js_divs)
                # Add flag if any parameter exceeds threshold
                row['flagged'] = any(jsd > JSD_THRESHOLD for jsd in js_divs.values())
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
            print(f"Flagged {n_flagged} events with at least one parameter JSD > {JSD_THRESHOLD}")
        else:
            print(f"No events flagged (all JS divergences < {JSD_THRESHOLD})")
    else:
        if existing_js:
            print(f"\nNo new JS divergences computed, but {len(existing_js)} existing entries preserved in {js_csv}")
        else:
            print(f"\nNo JS divergences to save.")


if __name__ == "__main__":
    main()
