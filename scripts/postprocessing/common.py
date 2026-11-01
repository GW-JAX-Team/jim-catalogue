#!/usr/bin/env python3
"""
Shared constants, data classes, and data-loading utilities for all plotting scripts.
"""

import json
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from seaborn import color_palette

# =============================================================================
# Plot style
# =============================================================================

# Single-column width of the revtex4-2 twocolumn draft, in inches (the
# standard APS/PRD column width, 246pt).
COLUMN_WIDTH_IN = 3.4

# Figures meant for a single \linewidth \includegraphics (i.e. most figures
# in this paper) are saved at this many times COLUMN_WIDTH_IN, so
# \includegraphics shrinks them back down by the same factor. Every
# font/marker/linewidth size below is likewise multiplied by FIGSIZE_SCALE,
# so the *final*, post-shrink on-page appearance stays fixed (matching the
# 10pt body font — see the _BASE_* sizes) no matter what FIGSIZE_SCALE is.
# Two figures saved at the same FIGSIZE_SCALE, using this same scaling for
# every size value, always end up with the same final appearance — that's
# the point of routing everything through one shared knob instead of
# re-tuning each figure's numbers by hand. Raise it to shrink the final
# on-page text/markers relative to the plotted data (or lower it to grow
# them) without touching anything else.
FIGSIZE_SCALE = 2.0

# Shared figure size (in inches, before FIGSIZE_SCALE) for the paper's
# single-\linewidth figures — same dimensions for every script, so their
# final on-page size (width *and* height) matches exactly.
FIGSIZE = (COLUMN_WIDTH_IN * FIGSIZE_SCALE, COLUMN_WIDTH_IN * FIGSIZE_SCALE * 5 / 6)

# Base sizes (points, or points for linewidths), tuned for FIGSIZE_SCALE==1
# (figures saved at exactly COLUMN_WIDTH_IN, i.e. no \includegraphics
# shrinking) to match the revtex4-2 draft's 10pt body font. apply_prd_style
# multiplies these by FIGSIZE_SCALE — see the module-level comment above.
_BASE_FONT_SIZE = 10
_BASE_TICK_LABEL_SIZE = 9
_BASE_LEGEND_SIZE = 6
_BASE_AXES_LINEWIDTH = 0.6
_BASE_TICK_MINOR_WIDTH = 0.4
_BASE_LINE_LINEWIDTH = 0.9
_BASE_MARKEREDGEWIDTH = 0.4


def apply_prd_style() -> None:
    """RevTeX/PRD-like plot appearance: LaTeX-rendered Computer Modern,
    matching a revtex4-2/PRD draft's body font (10pt) rather than
    matplotlib's default sans-serif/DejaVu look. Call once, before creating
    any figures.

    main.tex loads no font-substitution package (no mathptmx/newtxtext/etc),
    so the compiled draft is plain Computer Modern throughout, text and
    math alike (verified by inspecting the embedded /BaseFont names in a
    local compile: CMR/CMBX/CMTI/CMSY/CMMI/CMEX/CMCSC/CMTT, no Times).
    Earlier versions of this function loaded mathptmx to mimic APS's
    Times/Nimbus Roman *published* house style, but that doesn't match this
    draft's own compiled appearance, so the plots ended up on a different
    font (in particular a Zapf-Chancery-style \\mathcal) than the paper's
    own equations. Leaving text.usetex on with no extra font package makes
    matplotlib's LaTeX pipeline fall back to the same plain Computer Modern
    the draft itself uses.
    """
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": _BASE_FONT_SIZE * FIGSIZE_SCALE,
        "axes.labelsize": _BASE_FONT_SIZE * FIGSIZE_SCALE,
        "axes.titlesize": _BASE_FONT_SIZE * FIGSIZE_SCALE,
        "xtick.labelsize": _BASE_TICK_LABEL_SIZE * FIGSIZE_SCALE,
        "ytick.labelsize": _BASE_TICK_LABEL_SIZE * FIGSIZE_SCALE,
        "legend.fontsize": _BASE_LEGEND_SIZE * FIGSIZE_SCALE,
        "axes.linewidth": _BASE_AXES_LINEWIDTH * FIGSIZE_SCALE,
        "xtick.major.width": _BASE_AXES_LINEWIDTH * FIGSIZE_SCALE,
        "ytick.major.width": _BASE_AXES_LINEWIDTH * FIGSIZE_SCALE,
        "xtick.minor.width": _BASE_TICK_MINOR_WIDTH * FIGSIZE_SCALE,
        "ytick.minor.width": _BASE_TICK_MINOR_WIDTH * FIGSIZE_SCALE,
        "lines.linewidth": _BASE_LINE_LINEWIDTH * FIGSIZE_SCALE,
        "lines.markeredgewidth": _BASE_MARKEREDGEWIDTH * FIGSIZE_SCALE,
    })


# =============================================================================
# Configuration
# =============================================================================

WAVEFORMS = [
    "IMRPhenomXPHM",
    "IMRPhenomPv2",
    "IMRPhenomPv2_PM",
    "IMRPhenomXAS",
]

SAMPLER_RUN_IDS = {
    'flowmc': 'batch_NTL-20_flowfix',
    'blackjax-ns-aw': 'batch_Nlive-1k_awfix',
    'blackjax-smc': 'batch_tpCN_Nparti-5k_TESS-15k',
    'blackjax-nss': 'batch_Nlive-1k',
}

BASE_DIR = Path.home() / "projects/jim-catalogue"

DPI = 150

# Single source of truth for the JSD pass/fail cutoff, in millibits (mbits
# -- see kde_utils.JSD_UNIT/JSDResult; JSD is computed in bits internally,
# rescaled x1000 for human-scale numbers everywhere it's stored/displayed).
# plot_jim.py imports this rather than keeping its own copy.
#
# Recalibrated for the vendored SMC-GW JSD methodology (see kde_utils.py),
# replacing the old flat 0.1-bit (100 mbit) cutoff picked for the previous,
# differently-scaled one-shot method. Derivation, in two steps:
#
# 1. Same-distribution noise floor, synthetic: at our real settings
#    (n_tests=10, n_samples=5000, xsteps=100), the JSD between two
#    *same-distribution* 6000-sample draws (zero real disagreement) measured
#    0.5-1.1 mbits across representative reflective/periodic/
#    unbounded-override parameters, using real per-event bilby priors.
# 2. Same-distribution noise floor, real data: Bilby posteriors compared
#    against themselves (same pipeline, same settings, real per-event
#    priors), taking the max over all ~19 simultaneous parameter
#    comparisons per event (since that's what actually drives the flag)
#    across 12 real events: median 0.4 mbits, 95th percentile 5.8 mbits,
#    worst observed 9.2 mbits.
#
# 50 mbits (comfortably above both noise-floor estimates above, ~5-10x the
# worst real-data self-comparison observed) was the first recalibrated
# value. Raised to 100 mbits per explicit user direction on 2026-08-18, to
# give more margin above marginal/eye-invisible cross-sampler differences
# -- still ~10x the worst observed real-data self-comparison noise floor
# (9.2 mbits), so it stays well clear of pure resampling noise.
JSD_FLAGGING_THRESHOLD = 100

_palette = color_palette("colorblind")
COLORS = {
    'flowmc':         _palette[0],
    'blackjax-ns-aw': _palette[2],
    'blackjax-smc':   _palette[1],
    'blackjax-nss':   _palette[4],
    'bilby':          _palette[7],
}

SAMPLER_NAMES = {
    'flowmc':         r'\textsc{flowMC}',
    'blackjax-ns-aw': r'NS AW',
    'blackjax-smc':   r'SMC',
    'blackjax-nss':   r'NSS',
    'bilby':          r'\textsc{dynesty}',
}

MARKERS = {
    1: 'o',
    2: '^',
    3: 's',
}

PARAM_LABELS = {
    'chirp_mass':         r'$\mathcal{M}$',
    'mass_ratio':         r'$q$',
    'a_1':                r'$a_1$',
    'a_2':                r'$a_2$',
    'tilt_1':             r'$\theta_1$',
    'tilt_2':             r'$\theta_2$',
    'phi_jl':             r'$\phi_{JL}$',
    'phi_12':             r'$\phi_{12}$',
    'theta_jn':           r'$\theta_{JN}$',
    'luminosity_distance': r'$d_L$',
    'ra_or_azimuth':      r'$\alpha / \epsilon$',
    'dec_or_zenith':      r'$\delta / \kappa$',
    'time':               r'$t_c/t_\mathrm{IFO}$',
    'phase':              r'$\phi$',
    'psi':                r'$\psi$',
    'logL':               r'$\log\mathcal{L}$',
}

WF_LABELS = {
    "IMRPhenomXAS":    "XAS",
    "IMRPhenomPv2":    "Pv2",
    "IMRPhenomPv2_PM": "Pv2 (PM)",
    "IMRPhenomXPHM":   "XPHM",
}

WF_ORDER = ["IMRPhenomXAS", "IMRPhenomPv2_PM", "IMRPhenomPv2", "IMRPhenomXPHM"]

WF_FNAME = {
    "IMRPhenomXAS":    "XAS",
    "IMRPhenomPv2":    "Pv2",
    "IMRPhenomPv2_PM": "Pv2PM",
    "IMRPhenomXPHM":   "XPHM",
}

# =============================================================================
# Data class
# =============================================================================


def normalize_param_name(param_name: str) -> str:
    if param_name in ['geocent_time', 'H1_time', 'L1_time', 'V1_time']:
        return 'time'
    if param_name in ['ra', 'azimuth']:
        return 'ra_or_azimuth'
    if param_name in ['dec', 'zenith']:
        return 'dec_or_zenith'
    return param_name


@dataclass
class SamplerData:
    """Container for sampler run data."""
    sampler: str
    run_id: str
    events: list = field(default_factory=list)
    runtime_minutes: dict = field(default_factory=dict)
    n_likelihood_evals: dict = field(default_factory=dict)
    ess: dict = field(default_factory=dict)
    ess_per_param: dict = field(default_factory=dict)
    log_evidence: dict = field(default_factory=dict)
    log_evidence_err: dict = field(default_factory=dict)
    js_divergences: dict = field(default_factory=dict)
    n_detectors: dict = field(default_factory=dict)
    network_snr: dict = field(default_factory=dict)
    passed: dict = field(default_factory=dict)
    single_eval_time: dict = field(default_factory=dict)


# =============================================================================
# Data loading
# =============================================================================


def load_sampler_data(sampler: str, run_id: str, waveform: str, base_dir: Path) -> Optional[SamplerData]:
    """Load all available data for a sampler run."""
    run_dir = base_dir / "outdir" / waveform / sampler / run_id
    if not run_dir.exists():
        print(f"  Warning: Run directory not found: {run_dir}")
        return None

    data = SamplerData(sampler=sampler, run_id=run_id)

    event_dirs = [d for d in run_dir.iterdir() if d.is_dir() and d.name != 'slurm_logs']

    for event_dir in event_dirs:
        event = event_dir.name
        metadata_file = event_dir / "metadata.json"

        if not metadata_file.exists():
            print(f"  Warning: No metadata for {sampler}/{run_id}/{event}")
            continue

        data.events.append(event)

        with open(metadata_file) as f:
            meta = json.load(f)

        if 'sampling_time_minutes' in meta:
            data.runtime_minutes[event] = meta['sampling_time_minutes']
        else:
            print(f"  Warning: Missing 'sampling_time_minutes' for {sampler}/{run_id}/{event}")

        if 'n_likelihood_evaluations' in meta:
            data.n_likelihood_evals[event] = meta['n_likelihood_evaluations']
        else:
            print(f"  Warning: Missing 'n_likelihood_evaluations' for {sampler}/{run_id}/{event}")

        if 'effective_sample_size' in meta:
            ess = meta['effective_sample_size']
            if isinstance(ess, dict):
                normalized_ess = {normalize_param_name(k): v for k, v in ess.items()}
                data.ess_per_param[event] = normalized_ess
                data.ess[event] = min(normalized_ess.values())
            else:
                data.ess[event] = ess
        elif 'kish_ess' in meta:
            data.ess[event] = meta['kish_ess']
        else:
            print(f"  Warning: Missing ESS for {sampler}/{run_id}/{event}")

        if 'logZ' in meta:
            data.log_evidence[event] = meta['logZ']
        if 'logZ_err' in meta:
            data.log_evidence_err[event] = meta['logZ_err']

    js_file = base_dir / "plots" / waveform / sampler / run_id / "js_divergences.csv"
    if js_file.exists():
        js_df = pd.read_csv(js_file)
        for _, row in js_df.iterrows():
            event = row['event']
            if 'flagged' in js_df.columns:
                data.passed[event] = not bool(row['flagged'])
            # Parameter columns are the median JSD only; skip the
            # companion _jsd_upper/_jsd_lower/_n_eff columns written
            # alongside each parameter (see plot_jim.py's CSV writer) so
            # they don't get treated as fake extra "parameters" here.
            param_cols = [
                c for c in js_df.columns
                if c not in ('event', 'flagged')
                and not c.endswith(('_jsd_upper', '_jsd_lower', '_n_eff'))
            ]
            js_dict = {normalize_param_name(p): row[p] for p in param_cols if pd.notna(row[p])}
            data.js_divergences[event] = js_dict

    return data


def load_bilby_data(waveform: str, base_dir: Path) -> SamplerData:
    """Load Bilby reference data, using a cache if available."""
    from bilby.gw.result import CBCResult

    bilby_dir = base_dir / "outdir" / waveform / "bilby"
    data = SamplerData(sampler='bilby', run_id='reference')

    if not bilby_dir.exists():
        return data

    cache_file = base_dir / "plots" / waveform / "summary" / "bilby_stats.json"

    if cache_file.exists():
        try:
            cache_mtime = cache_file.stat().st_mtime
            result_files = list(bilby_dir.glob("*/result/*_result.hdf5"))
            cache_valid = all(f.stat().st_mtime < cache_mtime for f in result_files)

            if cache_valid:
                print("  Loading from cache...")
                with open(cache_file, 'r') as f:
                    cache = json.load(f)

                data.events = cache['events']
                data.runtime_minutes = cache['runtime_minutes']
                data.n_likelihood_evals = cache['n_likelihood_evals']
                data.ess = cache['ess']
                data.log_evidence = cache['log_evidence']
                data.log_evidence_err = cache['log_evidence_err']
                data.n_detectors = cache['n_detectors']
                data.network_snr = cache.get('network_snr', {})
                return data
        except Exception as e:
            print(f"  Warning: Failed to load cache: {e}")
            print("  Reloading from HDF5 files...")

    event_dirs = [d for d in bilby_dir.iterdir() if d.is_dir() and d.name != 'slurm_logs']

    for event_dir in event_dirs:
        event = event_dir.name
        result_files = list((event_dir / "result").glob("*_result.hdf5"))

        if not result_files:
            continue

        data.events.append(event)

        try:
            res = CBCResult.from_hdf5(str(result_files[0]))

            if hasattr(res, 'log_bayes_factor') and res.log_bayes_factor is not None:
                data.log_evidence[event] = res.log_bayes_factor
            if hasattr(res, 'log_evidence_err') and res.log_evidence_err is not None:
                data.log_evidence_err[event] = res.log_evidence_err

            if hasattr(res, 'sampling_time') and res.sampling_time is not None:
                data.runtime_minutes[event] = res.sampling_time.total_seconds() / 60.0

            if hasattr(res, 'num_likelihood_evaluations') and res.num_likelihood_evaluations is not None:
                data.n_likelihood_evals[event] = res.num_likelihood_evaluations

            if 'command_line_args' in res.meta_data:
                if 'detectors' in res.meta_data['command_line_args']:
                    data.n_detectors[event] = len(res.meta_data['command_line_args']['detectors'])

            if hasattr(res, 'posterior') and res.posterior is not None:
                data.ess[event] = len(res.posterior)

                mf_snr_cols = [c for c in res.posterior.columns if c.endswith('_matched_filter_snr')]
                if mf_snr_cols:
                    snr_sq = sum(np.abs(res.posterior[c].values) ** 2 for c in mf_snr_cols)
                    data.network_snr[event] = float(np.median(np.sqrt(snr_sq)))

        except Exception as e:
            print(f"  Warning: Failed to load Bilby result for {event}: {e}")
            continue

    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache = {
            'events':            data.events,
            'runtime_minutes':   {k: float(v) for k, v in data.runtime_minutes.items()},
            'n_likelihood_evals': {k: int(v) for k, v in data.n_likelihood_evals.items()},
            'ess':               {k: float(v) for k, v in data.ess.items()},
            'log_evidence':      {k: float(v) for k, v in data.log_evidence.items()},
            'log_evidence_err':  {k: float(v) for k, v in data.log_evidence_err.items()},
            'n_detectors':       {k: int(v) for k, v in data.n_detectors.items()},
            'network_snr':       {k: float(v) for k, v in data.network_snr.items()},
        }
        with open(cache_file, 'w') as f:
            json.dump(cache, f, indent=2)
        print(f"  Saved cache to: {cache_file}")
    except Exception as e:
        print(f"  Warning: Failed to save cache: {e}")

    return data


_SINGLE_EVAL_RE = re.compile(r"Single likelihood evaluation took\s+([0-9.eE+-]+)\s*s")


def load_bilby_single_eval_times(waveform: str, base_dir: Path) -> dict:
    """Parse single-CPU likelihood-evaluation time (seconds) from bilby logs per event."""
    bilby_dir = base_dir / "outdir" / waveform / "bilby"
    times: dict = {}
    if not bilby_dir.exists():
        return times

    cache_file = base_dir / "plots" / waveform / "bilby_single_eval_times.json"
    if cache_file.exists():
        try:
            with open(cache_file) as f:
                return json.load(f)
        except Exception as e:
            print(f"  Warning: Failed to load single-eval-time cache: {e}")

    for err_file in bilby_dir.glob("*/log_data_analysis/*.err"):
        event = err_file.parent.parent.name
        if event in times:
            continue
        try:
            text = err_file.read_text(errors="ignore")
        except Exception:
            continue
        m = _SINGLE_EVAL_RE.search(text)
        if m:
            try:
                times[event] = float(m.group(1))
            except ValueError:
                continue

    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w") as f:
            json.dump(times, f, indent=2)
    except Exception as e:
        print(f"  Warning: Failed to save single-eval-time cache: {e}")

    return times


def get_common_events(sampler_data: dict, bilby_data: SamplerData) -> list:
    """Get events common across all samplers and Bilby."""
    common = set(bilby_data.events)
    for data in sampler_data.values():
        if data is not None:
            common &= set(data.events)
    return sorted(common)


def get_pass_events(sampler_data: dict, common_events: list) -> list:
    """Events where every sampler's run was not flagged (intersection)."""
    return [
        e for e in common_events
        if all(
            data is None or data.passed.get(e, True)
            for data in sampler_data.values()
        )
    ]


def get_pass_events_per_sampler(sampler_data: dict, common_events: list) -> dict:
    """Per-sampler set of passing events within common_events."""
    return {
        sampler: {e for e in common_events if data is None or data.passed.get(e, True)}
        for sampler, data in sampler_data.items()
    }


def fill_missing_n_detectors(sampler_data: dict, bilby_data: SamplerData):
    """Fill missing n_detectors for Jim samplers from Bilby data."""
    for sampler, data in sampler_data.items():
        if data is None:
            continue
        for event in data.events:
            if event not in data.n_detectors and event in bilby_data.n_detectors:
                data.n_detectors[event] = bilby_data.n_detectors[event]
