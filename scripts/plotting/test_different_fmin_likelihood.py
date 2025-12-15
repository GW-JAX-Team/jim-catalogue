#!/usr/bin/env python3
from pathlib import Path
import pickle
import argparse

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

jax.config.update("jax_enable_x64", True)

from jimgw.core.single_event.detector import get_detector_preset
from jimgw.core.single_event.likelihood import BaseTransientLikelihoodFD
from jimgw.core.single_event.waveform import RippleIMRPhenomPv2
from jimgw.core.single_event.data import Data, PowerSpectrum

from bilby.gw.result import CBCResult


# Mapping between Jim and Bilby parameter names
JIM_KEYS = ["M_c", "eta", "s1_x", "s1_y", "s1_z", "s2_x", "s2_y", "s2_z", "iota", "d_L", "phase_c", "psi", "ra", "dec"]
BILBY_KEYS = ["chirp_mass", "symmetric_mass_ratio", "spin_1x", "spin_1y", "spin_1z", "spin_2x", "spin_2y", "spin_2z", "iota", "luminosity_distance", "phase", "psi", "ra", "dec"]
JIM_TO_BILBY_MAP = dict(zip(JIM_KEYS, BILBY_KEYS))

# Control event (same f_min across detectors)
CONTROL_EVENT = "GW150914_095045"


def load_excluded_events(excluded_file):
    events = []
    with open(excluded_file, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip empty lines and comments
            if line and not line.startswith('#'):
                events.append(line)
    return events


def load_bilby_data(event_id, bilby_outdir):
    event_dir = bilby_outdir / event_id
    data_dir = event_dir / "data"
    result_dir = event_dir / "final_result"
    
    # Load data dump
    pickle_files = list(data_dir.glob("*data_dump.pickle"))
    if not pickle_files:
        raise FileNotFoundError(f"No data dump found for {event_id} in {data_dir}")
    
    with open(pickle_files[0], "rb") as f:
        data_dump = pickle.load(f)
    
    # Load posterior results
    result_files = list(result_dir.glob("*result.hdf5"))
    if not result_files:
        raise FileNotFoundError(f"No result file found for {event_id} in {result_dir}")
    
    result = CBCResult.from_hdf5(result_files[0])
    
    return data_dump, result


def setup_jim_ifos(bilby_ifos):
    f_min_dict = {}
    f_max_dict = {}
    
    for ifo in bilby_ifos:
        f_min_dict[ifo.name] = ifo.minimum_frequency
        f_max_dict[ifo.name] = ifo.maximum_frequency
    
    detector_preset = get_detector_preset()
    jim_ifos = [detector_preset[ifo.name] for ifo in bilby_ifos]
    
    print(f"Setting up detectors: {[ifo.name for ifo in jim_ifos]}")
    
    for jim_ifo, bilby_ifo in zip(jim_ifos, bilby_ifos):
        ifo_name = jim_ifo.name
        print(f"  {ifo_name}: f_min = {f_min_dict[ifo_name]:.2f} Hz, f_max = {f_max_dict[ifo_name]:.2f} Hz")
        
        _ = bilby_ifo.frequency_domain_strain
        
        jim_psd = PowerSpectrum(
            values=bilby_ifo.power_spectral_density_array,
            frequencies=bilby_ifo.frequency_array,
            name=ifo_name + "_psd",
        )
        jim_ifo.set_psd(jim_psd)
        
        jim_data = Data.from_fd(
            fd_strain=bilby_ifo.frequency_domain_strain,
            frequencies=bilby_ifo.frequency_array,
            epoch=bilby_ifo.start_time,
            name=ifo_name + "_fd_data",
        )
        jim_ifo.set_data(jim_data)
    
    return jim_ifos, f_min_dict, f_max_dict


def compare_likelihoods(event_id, bilby_outdir, n_samples=100):
    print(f"\nProcessing {event_id}...")
    
    data_dump, bilby_result = load_bilby_data(event_id, bilby_outdir)
    bilby_ifos = data_dump.interferometers
    
    reference_frequency = float(data_dump.meta_data['command_line_args']['reference_frequency'])
    trigger_time = data_dump.trigger_time
    
    jim_ifos, f_min_dict, f_max_dict = setup_jim_ifos(bilby_ifos)
    
    waveform = RippleIMRPhenomPv2(f_ref=reference_frequency)
    likelihood_jim = BaseTransientLikelihoodFD(
        jim_ifos, 
        waveform=waveform, 
        trigger_time=trigger_time,
        f_min=f_min_dict,
        f_max=f_max_dict,
    )
    
    bilby_posterior = bilby_result.posterior
    samples_bilby = bilby_posterior.sample(n_samples, random_state=42)
    
    # Prepare all samples as jnp arrays in a dict
    params_dict = {}
    for key in JIM_KEYS + ["t_c"]:
        if key == "t_c":
            params_dict[key] = jnp.array([samples_bilby.iloc[i].to_dict()["geocent_time"] - trigger_time for i in range(n_samples)])
        else:
            params_dict[key] = jnp.array([samples_bilby.iloc[i].to_dict()[JIM_TO_BILBY_MAP[key]] for i in range(n_samples)])
    
    logL_bilby_array = jnp.array([samples_bilby.iloc[i].to_dict()['log_likelihood'] for i in range(n_samples)])
    
    # Vectorized likelihood evaluation
    evaluate_vmap = jax.jit(jax.vmap(likelihood_jim.evaluate))
    logL_jim_array = evaluate_vmap(params_dict, None)
    
    param_list = []
    for i in range(n_samples):
        sample = samples_bilby.iloc[i].to_dict()
        jim_params = {}
        for key in JIM_KEYS:
            jim_params[key] = sample[JIM_TO_BILBY_MAP[key]]
        jim_params["t_c"] = sample["geocent_time"] - trigger_time
        
        jim_params.pop("gmst", None)
        row = list(jim_params.values())
        row.append(float(logL_jim_array[i]))
        row.append(float(logL_bilby_array[i]))
        param_list.append(tuple(row))
    
    # Convert to structured array
    dtype = [(key, "f8") for key in JIM_KEYS + ["t_c", "logL_jim", "logL_bilby"]]
    results_array = np.array(param_list, dtype=dtype)
    
    # Calculate statistics
    diff_logL = results_array["logL_bilby"] - results_array["logL_jim"]
    max_abs_diff = np.max(np.abs(diff_logL))
    mean_diff = np.mean(diff_logL)
    std_diff = np.std(diff_logL)
    
    print(f"  Max |ΔlogL| = {max_abs_diff:.6f}")
    print(f"  Mean ΔlogL = {mean_diff:.6f} ± {std_diff:.6f}")
    
    results = {
        'event_id': event_id,
        'results_array': results_array,
        'diff_logL': diff_logL,
        'max_abs_diff': max_abs_diff,
        'mean_diff': mean_diff,
        'std_diff': std_diff,
        'f_min_dict': f_min_dict,
        'f_max_dict': f_max_dict,
    }
    
    return results


def plot_comparison(results, output_dir):
    event_id = results['event_id']
    results_array = results['results_array']
    diff_logL = results['diff_logL']
    max_abs_diff = results['max_abs_diff']
    f_min_dict = results['f_min_dict']
    
    logL_jim = results_array["logL_jim"]
    logL_bilby = results_array["logL_bilby"]
    
    logL_min = min(np.min(logL_jim), np.min(logL_bilby))
    logL_max = max(np.max(logL_jim), np.max(logL_bilby))
    logL_range = (logL_min, logL_max)
    
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    
    ax.set_xlabel(r'$\ln \mathcal{L}_{\rm Bilby}$', fontsize=12)
    ax.set_ylabel(r'$\ln \mathcal{L}_{\rm Jim}$', fontsize=12)
    
    ax.plot(logL_range, logL_range, color="black", linestyle="--", lw=1.5, label="1:1", zorder=1)
    
    scat = ax.scatter(
        logL_bilby, logL_jim,
        c=diff_logL, cmap='RdBu_r', s=30, alpha=0.8,
        vmin=-max_abs_diff, vmax=max_abs_diff,
        edgecolors='black', linewidths=0.5,
        zorder=2
    )
    
    ax.set_xlim(*logL_range)
    ax.set_ylim(*logL_range)
    ax.grid(True, alpha=0.3)
    
    cbar = fig.colorbar(scat, ax=ax)
    cbar.set_label(r'$\Delta \ln \mathcal{L} = \ln \mathcal{L}_{\rm Bilby} - \ln \mathcal{L}_{\rm Jim}$', fontsize=11)
    
    f_min_str = ", ".join([f"{ifo}: {f:.1f} Hz" for ifo, f in f_min_dict.items()])
    title = f'{event_id}\nf_min: {f_min_str}\n'
    title += f'Max |ΔlogL| = {results["max_abs_diff"]:.6f}, Mean = {results["mean_diff"]:.6f} ± {results["std_diff"]:.6f}'
    ax.set_title(title, fontsize=10)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f'{event_id}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def create_summary_table(all_results, output_file):
    data = []
    for results in all_results:
        f_min_str = ", ".join([f"{ifo}: {f:.1f}" for ifo, f in results['f_min_dict'].items()])
        data.append({
            'Event': results['event_id'],
            'f_min (Hz)': f_min_str,
            'Max |ΔlogL|': f"{results['max_abs_diff']:.6f}",
            'Mean ΔlogL': f"{results['mean_diff']:.6f}",
            'Std ΔlogL': f"{results['std_diff']:.6f}",
        })
    
    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    print(f"\nSummary table saved to {output_file}")
    print(df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(
        description="Test Jim likelihood with different f_min across detectors",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        '--bilby-outdir',
        type=str,
        default='/home/tng/projects/jim-catalogue/outdir/IMRPhenomPv2/bilby',
        help='Path to Bilby output directory'
    )
    
    parser.add_argument(
        '--excluded-events-file',
        type=str,
        default='/home/tng/projects/jim-catalogue/scripts/analysis/jim/temp_excluded_events.txt',
        help='Path to file with events that have different f_min across detectors'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='/home/tng/projects/jim-catalogue/scripts/plotting/likelihood_test_results',
        help='Output directory for plots and results'
    )
    
    parser.add_argument(
        '--n-samples',
        type=int,
        default=100,
        help='Number of posterior samples to test per event'
    )
    
    parser.add_argument(
        '--events',
        type=str,
        nargs='*',
        default=None,
        help='Specific events to test (default: control + all excluded events)'
    )
    
    args = parser.parse_args()
    
    bilby_outdir = Path(args.bilby_outdir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load events to test
    if args.events:
        test_events = args.events
    else:
        # Load excluded events
        excluded_events = load_excluded_events(args.excluded_events_file)
        test_events = [CONTROL_EVENT] + excluded_events
    
    print("=" * 80)
    print("Testing Jim Likelihood with Different f_min Implementation")
    print("=" * 80)
    print(f"Events to test: {', '.join(test_events)}")
    print(f"Number of samples per event: {args.n_samples}")
    print(f"Output directory: {output_dir}")
    print("=" * 80)
    
    # Run tests
    all_results = []
    for event_id in test_events:
        try:
            results = compare_likelihoods(
                event_id, 
                bilby_outdir, 
                n_samples=args.n_samples
            )
            all_results.append(results)
            plot_comparison(results, output_dir)
            
        except Exception as e:
            print(f"Error processing {event_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if all_results:
        summary_file = output_dir / 'summary.csv'
        create_summary_table(all_results, summary_file)
    
    print("\n" + "=" * 80)
    print("Testing complete!")
    print(f"Results saved to {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
