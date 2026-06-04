#!/usr/bin/env python3
"""
Plot Bilby posteriors against official LVK PE results.

Output: plots/{waveform}/bilby/{event}.jpg
"""

import argparse
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import corner
from seaborn import color_palette
import h5py
from bilby.gw.result import CBCResult
from multiprocessing import Pool

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# Fixed settings
MAX_SAMPLES = 5000
DPI = 150

# 15 physical parameters in exact order
PARAMS = ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2',
          'phi_jl', 'phi_12', 'theta_jn', 'luminosity_distance',
          'ra', 'dec', 'geocent_time', 'phase', 'psi']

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
palette = color_palette("colorblind", n_colors=7)
COLORS = {
    'bilby': palette[0],  # Blue
    'lvk': palette[2]     # Green
}


def load_bilby(path):
    """Load Bilby result."""
    res = CBCResult.from_hdf5(str(path))
    return {col: res.posterior[col].values for col in res.posterior.columns}


def load_lvk(event_name, lvk_dir):
    """Load LVK PE result."""
    # Different patterns for different catalogs
    catalog_patterns = {
        'GWTC-2.1': f"*{event_name}*_PEDataRelease_mixed_nocosmo.h5",
        'GWTC-3': f"*{event_name}*_PEDataRelease_mixed_nocosmo.h5",
        'GWTC-4.0': f"*{event_name}*-combined_PEDataRelease.hdf5"
    }
    
    for catalog, pattern in catalog_patterns.items():
        matches = list((lvk_dir / catalog).glob(pattern))
        if matches:
            with h5py.File(matches[0], 'r') as f:
                # Use first key
                keys = [k for k in f.keys() if 'posterior_samples' in f[k] and 'Mixed' not in k and 'mixed' not in k]
                if keys:
                    dataset = f[keys[0]]['posterior_samples']
                    return {name: dataset[name][()] for name in dataset.dtype.names}, keys[0]
    return None, None


def get_common_params(samples1, samples2):
    """Get common parameters in preferred order."""
    common = set(samples1.keys()) & set(samples2.keys()) & set(PARAMS)
    return [p for p in PARAMS if p in common]


def prepare_data(samples, params):
    """Prepare data array."""
    data = np.column_stack([samples[p] for p in params])
    if len(data) > MAX_SAMPLES:
        idx = np.random.choice(len(data), MAX_SAMPLES, replace=False)
        data = data[idx]
    return data


def plot(args_tuple):
    """Generate plot for one event."""
    event, waveform, base_dir = args_tuple
    base = Path(base_dir)
    
    # Load Bilby
    bilby_dir = base / "outdir" / waveform / "bilby" / event
    result_file = list(bilby_dir.glob("result/*_result.hdf5"))
    if not result_file:
        logger.warning(f"{event}: No Bilby result")
        return False
    
    bilby_samples = load_bilby(result_file[0])
    
    # Load LVK
    lvk_samples, lvk_key = load_lvk(event, base / "LVK_PE_results")
    if not lvk_samples:
        logger.warning(f"{event}: No LVK result")
        return False
    
    # Get common parameters
    common = get_common_params(bilby_samples, lvk_samples)
    if not common:
        logger.warning(f"{event}: No common parameters")
        return False
    
    # Prepare data
    bilby_data = prepare_data(bilby_samples, common)
    lvk_data = prepare_data(lvk_samples, common)
    
    # Plot
    labels = [LABELS[p] for p in common]
    
    fig = corner.corner(
        bilby_data, labels=labels, color=COLORS['bilby'],
        show_titles=True, quantiles=[0.16, 0.5, 0.84],
        levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-4.5)),
        plot_density=True, plot_datapoints=True, fill_contours=True,
        hist_kwargs={'alpha': 0.8, 'density': True},
        contour_kwargs={'alpha': 0.8}
    )
    
    corner.corner(
        lvk_data, fig=fig, color=COLORS['lvk'], alpha=0.6,
        plot_density=False, plot_datapoints=False,
        fill_contours=True, plot_contours=True,
        levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-4.5)),
        hist_kwargs={'alpha': 0.6, 'density': True, 'histtype': 'step'},
        contour_kwargs={'alpha': 0.4}
    )
    
    # Remove prefix like "C01:" from lvk_key
    lvk_label = lvk_key.split(':')[-1] if ':' in lvk_key else lvk_key
    
    legend = [
        Patch(facecolor=COLORS['bilby'], alpha=0.8, label=waveform),
        Patch(facecolor=COLORS['lvk'], alpha=0.6, label=lvk_label)
    ]
    fig.legend(handles=legend, loc='upper right')
    plt.suptitle(f'{event}: {waveform} vs {lvk_label}', y=0.98)
    
    # Save
    output = base / "plots" / waveform / "bilby" / f"{event}.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=DPI, bbox_inches='tight')
    plt.close(fig)

    logger.info(f"Saved: {output}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Plot Bilby vs LVK PE results")
    parser.add_argument('-e', '--event', help='Specific event (default: all)')
    parser.add_argument('--waveform', default='IMRPhenomXPHM')
    parser.add_argument('-l', '--likelihood-type', type=int, default=0, choices=[0, 1],
                        help='Likelihood type: 0=base, 1=phase marginalized (default: 0)')
    parser.add_argument('--base-dir', default=str(Path.home() / 'projects/jim-catalogue'))
    
    args = parser.parse_args()
    base = Path(args.base_dir)
    
    # Adjust waveform for phase marginalization
    waveform = args.waveform
    if args.likelihood_type == 1:
        waveform = f"{args.waveform}_PM"

    logger.info(f"Using waveform directory: {waveform}")
    
    # Get events
    if args.event:
        events = [args.event]
    else:
        bilby_dir = base / "outdir" / waveform / "bilby"
        events = [d.name for d in bilby_dir.iterdir() if d.is_dir()]
    
    # Prepare arguments for multiprocessing
    plot_args = [(event, waveform, args.base_dir) for event in events]
    
    # Determine number of processes
    n_processes = min(10, len(events))

    logger.info(f"Processing {len(events)} events with {n_processes} parallel processes...")
    
    # Process with multiprocessing
    success = 0
    failed = 0
    
    with Pool(processes=n_processes) as pool:
        results = pool.map(plot, plot_args)
    
    for result in results:
        if result:
            success += 1
        else:
            failed += 1

    logger.info(f"Summary: {success} success, {failed} failed")


if __name__ == "__main__":
    main()
