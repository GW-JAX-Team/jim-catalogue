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
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import corner
from seaborn import color_palette
from bilby.gw.result import CBCResult

# Fixed settings
MAX_SAMPLES = 5000
DPI = 150

# 15 physical parameters - Jim names
PARAMS_JIM = ['M_c', 'q', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_jl', 'phi_12',
              'theta_jn', 'd_L', 'ra', 'dec', 't_c', 'phase_c', 'psi']

# Corresponding Bilby names
PARAMS_BILBY = ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2',
                'phi_jl', 'phi_12', 'theta_jn', 'luminosity_distance',
                'ra', 'dec', 'geocent_time', 'phase', 'psi']

JIM_TO_BILBY = dict(zip(PARAMS_JIM, PARAMS_BILBY))

LABELS = {
    'chirp_mass': r'$\mathcal{M}_c$ [M$_\odot$]',
    'mass_ratio': r'$q$',
    'a_1': r'$a_1$',
    'a_2': r'$a_2$',
    'tilt_1': r'$\theta_1$ [rad]',
    'tilt_2': r'$\theta_2$ [rad]',
    'phi_jl': r'$\phi_{JL}$ [rad]',
    'phi_12': r'$\phi_{12}$ [rad]',
    'theta_jn': r'$\theta_{JN}$ [rad]',
    'luminosity_distance': r'$d_L$ [Mpc]',
    'ra': r'$\alpha$ [rad]',
    'dec': r'$\delta$ [rad]',
    'geocent_time': r'$t_c$ [s]',
    'phase': r'$\phi_c$ [rad]',
    'psi': r'$\psi$ [rad]',
}

# Consistent colors from seaborn colorblind palette
palette = color_palette("colorblind", n_colors=6)
COLORS = {
    'flowmc': mcolors.to_hex(palette[0]),      # Blue
    'blackjax-ns-aw': mcolors.to_hex(palette[2]),  # Green
    'bilby': mcolors.to_hex(palette[1])        # Orange
}
NAMES = {'flowmc': 'FlowMC', 'blackjax-ns-aw': 'Blackjax NS'}


def load_jim(path):
    """Load Jim samples."""
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c not in ['logL', 'logL_birth', 'nlive']]
    return {col: df[col].values for col in cols}


def load_bilby(path):
    """Load Bilby result."""
    res = CBCResult.from_hdf5(str(path))
    df = res.posterior.copy()
    
    # Adjust geocent_time by subtracting trigger time
    if "geocent_time" in df.columns:
        trigger_time = float(res.meta_data['command_line_args']['trigger_time'])
        df["geocent_time"] -= trigger_time
    
    return {col: df[col].values for col in df.columns}


def get_common_params(jim_samples, bilby_samples):
    """Get common parameters in preferred order."""
    # Check which Jim params have corresponding Bilby params
    common_bilby = []
    for jim_p, bilby_p in zip(PARAMS_JIM, PARAMS_BILBY):
        if jim_p in jim_samples and bilby_p in bilby_samples:
            common_bilby.append(bilby_p)
    return common_bilby


def prepare_data(samples, params, is_jim=False):
    """Prepare data array."""
    data = []
    if is_jim:
        # Map from Bilby params to Jim params
        for bilby_p in params:
            for jim_p, b in JIM_TO_BILBY.items():
                if b == bilby_p:
                    data.append(samples[jim_p])
                    break
    else:
        data = [samples[p] for p in params]
    
    arr = np.column_stack(data)
    if len(arr) > MAX_SAMPLES:
        idx = np.random.choice(len(arr), MAX_SAMPLES, replace=False)
        arr = arr[idx]
    return arr


def plot(event, sampler, run_id, waveform, base_dir):
    """Generate plot for one event."""
    base = Path(base_dir)
    
    # Load Jim
    jim_file = base / "outdir" / waveform / sampler / run_id / event / "samples.csv"
    if not jim_file.exists():
        print(f"✗ {event}: No Jim result")
        return False
    
    jim_samples = load_jim(jim_file)
    
    # Load Bilby
    bilby_dir = base / "outdir" / waveform / "bilby" / event
    result_file = list(bilby_dir.glob("result/*_result.hdf5"))
    if not result_file:
        print(f"✗ {event}: No Bilby result")
        return False
    
    bilby_samples = load_bilby(result_file[0])
    
    # Get common parameters
    common = get_common_params(jim_samples, bilby_samples)
    if not common:
        print(f"✗ {event}: No common parameters")
        return False
    
    # Prepare data
    jim_data = prepare_data(jim_samples, common, is_jim=True)
    bilby_data = prepare_data(bilby_samples, common)
    
    # Plot
    labels = [LABELS[p] for p in common]
    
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
        show_titles=True, quantiles=[0.16, 0.5, 0.84],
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
    
    # Save
    output = base / "plots" / waveform / sampler / run_id / f"{event}.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    
    print(f"✓ {output}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Plot Jim samplers vs Bilby")
    parser.add_argument('sampler', choices=['flowmc', 'blackjax-ns-aw'])
    parser.add_argument('-e', '--event', help='Specific event (default: all)')
    parser.add_argument('-r', '--run-id', help='Run ID (default: most recent)')
    parser.add_argument('--waveform', default='IMRPhenomPv2')
    parser.add_argument('--base-dir', default='/home/tng/projects/jim-catalogue')
    
    args = parser.parse_args()
    base = Path(args.base_dir)
    
    # Get run_id
    if args.run_id:
        run_id = args.run_id
    else:
        runs = [d for d in (base / "outdir" / args.waveform / args.sampler).iterdir() if d.is_dir()]
        if not runs:
            print(f"No runs found for {args.sampler}")
            return
        run_id = sorted(runs, key=lambda x: x.stat().st_mtime)[-1].name
    
    print(f"Using run: {run_id}")
    
    # Get events
    if args.event:
        events = [args.event]
    else:
        run_dir = base / "outdir" / args.waveform / args.sampler / run_id
        events = [d.name for d in run_dir.iterdir() if d.is_dir()]
    
    # Process
    success = 0
    failed = 0
    
    for event in events:
        try:
            if plot(event, args.sampler, run_id, args.waveform, args.base_dir):
                success += 1
            else:
                failed += 1
        except Exception as e:
            print(f"✗ {event}: {e}")
            failed += 1
    
    print(f"\nSummary: {success} success, {failed} failed")


if __name__ == "__main__":
    main()
