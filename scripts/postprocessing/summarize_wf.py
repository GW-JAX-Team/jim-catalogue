#!/usr/bin/env python3
"""
Compute per-waveform, per-sampler summary statistics and write TeX table rows.

Output: plots/summary/results_main_xphm_rows.tex
        plots/summary/results_main_smc_rows.tex
        plots/summary/results_full_rows.tex

The generated TeX files intentionally contain only table rows with values. Keep
the table environment, tabular header, caption, label, and formatting macros in
the paper's main TeX file.

For each metric, three values are written for use in A^{+b}_{-c} notation:
median (A), upper (b = Q75-A), lower (-c = Q25-A).
Metrics:
  runtime_speedup          T_bilby / T_sampler
  n_likelihood_ratio       N_sampler / N_bilby
  per_eval_speedup         (T/N)_bilby / (T/N)_sampler
  ess_ratio                ESS_sampler / ESS_bilby
Plus:
  n_pass_events            events that passed the JSD check

Usage:
    python summarize_wf.py
    python summarize_wf.py -w IMRPhenomXAS IMRPhenomXPHM
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from common import (
    SAMPLER_RUN_IDS,
    BASE_DIR,
    WF_FNAME,
    load_sampler_data,
    load_bilby_data,
    get_common_events,
    get_pass_events_per_sampler,
)


SAMPLER_ORDER = (
    'flowmc',
    'blackjax-ns-aw',
    'blackjax-nss',
    'blackjax-smc',
)

MAIN_WAVEFORM = "IMRPhenomXPHM"
MAIN_SMC_WAVEFORMS = (
    "IMRPhenomPv2",
    "IMRPhenomXAS",
)
FULL_TABLE_WAVEFORMS = (
    "IMRPhenomXAS",
    "IMRPhenomPv2",
    "IMRPhenomXPHM",
)
TABLE_WAVEFORMS = tuple(dict.fromkeys((MAIN_WAVEFORM, *MAIN_SMC_WAVEFORMS, *FULL_TABLE_WAVEFORMS)))

METRIC_DIRECTIONS = {
    'runtime_speedup': 'max',
    'per_eval_speedup': 'max',
    'n_likelihood_ratio': 'min',
    'ess_ratio': 'max',
    'n_pass_events': 'max',
}


def _stats(arr: list) -> tuple[float, float, float]:
    """Return (median, upper, lower) for A^{+upper}_{lower} notation.

    upper = Q75 - median  (positive)
    lower = Q25 - median  (negative)
    """
    if not arr:
        nan = float('nan')
        return nan, nan, nan
    a = np.asarray(arr)
    med = float(np.median(a))
    return med, float(np.percentile(a, 75)) - med, float(np.percentile(a, 25)) - med


def _is_finite_triplet(values: tuple[float, float, float]) -> bool:
    return all(np.isfinite(v) for v in values)


def _metric_command(values: tuple[float, float, float], bold: bool) -> str:
    if not _is_finite_triplet(values):
        return r"\text{--}"

    command = "bestmetric" if bold else "metric"
    med, up, lo = values
    return rf"\{command}{{{med:.4f}}}{{{up:.4f}}}{{{lo:.4f}}}"


def _best_flags(rows: list[dict]) -> dict[tuple[int, str], bool]:
    flags: dict[tuple[int, str], bool] = {}

    for metric, direction in METRIC_DIRECTIONS.items():
        values = []
        for row in rows:
            value = row[metric]
            if isinstance(value, tuple):
                value = value[0]
            if np.isfinite(value):
                values.append((id(row), float(value)))

        if not values:
            continue

        best_value = max(v for _, v in values) if direction == 'max' else min(v for _, v in values)
        for row_id, value in values:
            if np.isclose(value, best_value, rtol=0, atol=1e-12):
                flags[(row_id, metric)] = True

    return flags


def _format_row(row: dict, flags: dict[tuple[int, str], bool]) -> str:
    row_id = id(row)
    runtime = _metric_command(row['runtime_speedup'], flags.get((row_id, 'runtime_speedup'), False))
    per_eval = _metric_command(row['per_eval_speedup'], flags.get((row_id, 'per_eval_speedup'), False))
    n_likelihood = _metric_command(row['n_likelihood_ratio'], flags.get((row_id, 'n_likelihood_ratio'), False))
    ess = _metric_command(row['ess_ratio'], flags.get((row_id, 'ess_ratio'), False))
    n_pass = str(row['n_pass_events'])
    if flags.get((row_id, 'n_pass_events'), False):
        n_pass = rf"\best{{{n_pass}}}"

    return (
        rf"\waveformname{{{WF_FNAME[row['waveform']]}}} & "
        rf"\samplername{{{row['sampler']}}} "
        rf"& ${runtime}$ "
        rf"& ${per_eval}$ "
        rf"& ${n_likelihood}$ "
        rf"& ${ess}$ "
        rf"& {n_pass} \\"
    )


def _write_rows(path: Path, rows: list[dict], flags: dict[tuple[int, str], bool]) -> None:
    text = "\n".join(_format_row(row, flags) for row in rows)
    path.write_text(text + "\n")
    print(f"Saved: {path}")


def compute_waveform_stats(waveform: str, base_dir: Path) -> list[dict]:
    """Compute per-sampler summary stats for one waveform.

    Returns a list of row dicts (one per sampler) or [] if no common events.
    """
    print(f"\nProcessing {waveform}...")

    bilby_data = load_bilby_data(waveform, base_dir)

    sampler_data = {}
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        sampler_data[sampler] = load_sampler_data(sampler, run_id, waveform, base_dir)

    common_events = get_common_events(sampler_data, bilby_data)
    if not common_events:
        print(f"  No common events — skipping")
        return []

    pass_per_sampler = get_pass_events_per_sampler(sampler_data, common_events)

    bilby_times = bilby_data.runtime_minutes
    bilby_evals = bilby_data.n_likelihood_evals
    bilby_ess   = bilby_data.ess

    rows = []
    for sampler, data in sampler_data.items():
        if data is None:
            continue

        rt_speedups: list      = []
        nl_ratios: list        = []
        per_eval_speedups: list = []
        ess_ratios: list       = []

        for event in common_events:
            bt = bilby_times[event]
            be = bilby_evals[event]
            st = data.runtime_minutes[event]
            se = data.n_likelihood_evals[event]
            bess = bilby_ess[event]
            sess = data.ess[event]

            rt_speedups.append(bt / st)
            nl_ratios.append(se / be)
            per_eval_speedups.append((bt / be) / (st / se))
            ess_ratios.append(sess / bess)

        n_pass = len(pass_per_sampler.get(sampler, set()))

        rt_med,  rt_up,  rt_lo  = _stats(rt_speedups)
        nl_med,  nl_up,  nl_lo  = _stats(nl_ratios)
        pe_med,  pe_up,  pe_lo  = _stats(per_eval_speedups)
        ess_med, ess_up, ess_lo = _stats(ess_ratios)

        row = {
            'waveform':                       waveform,
            'sampler':                        sampler,
            'runtime_speedup':                (rt_med, rt_up, rt_lo),
            'n_likelihood_ratio':             (nl_med, nl_up, nl_lo),
            'per_eval_speedup':               (pe_med, pe_up, pe_lo),
            'ess_ratio':                      (ess_med, ess_up, ess_lo),
            'n_pass_events':                  n_pass,
        }
        rows.append(row)

        print(f"  {sampler}: N_common={len(common_events)}, N_pass={n_pass}, "
              f"speedup={rt_med:.3f}+{rt_up:.3f}{rt_lo:.3f}, "
              f"nl={nl_med:.3f}+{nl_up:.3f}{nl_lo:.3f}, "
              f"per-eval speedup={pe_med:.3f}+{pe_up:.3f}{pe_lo:.3f}, "
              f"ess={ess_med:.3f}+{ess_up:.3f}{ess_lo:.3f}")

    return rows


def _select_rows(rows_by_waveform: dict[str, list[dict]], waveform: str, sampler: Optional[str] = None) -> list[dict]:
    rows = rows_by_waveform.get(waveform, [])
    if sampler is None:
        sampler_rank = {name: idx for idx, name in enumerate(SAMPLER_ORDER)}
        return sorted(rows, key=lambda row: sampler_rank.get(row['sampler'], len(sampler_rank)))
    return [row for row in rows if row['sampler'] == sampler]


def write_table_rows(rows_by_waveform: dict[str, list[dict]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    main_xphm_rows = _select_rows(rows_by_waveform, MAIN_WAVEFORM)
    main_smc_rows = []
    for waveform in MAIN_SMC_WAVEFORMS:
        main_smc_rows.extend(_select_rows(rows_by_waveform, waveform, sampler='blackjax-smc'))
    main_rows = main_xphm_rows + main_smc_rows
    main_flags = _best_flags(main_rows)

    full_rows = []
    for waveform in FULL_TABLE_WAVEFORMS:
        full_rows.extend(_select_rows(rows_by_waveform, waveform))
    full_flags = _best_flags(full_rows)

    _write_rows(out_dir / 'results_main_xphm_rows.tex', main_xphm_rows, main_flags)
    _write_rows(out_dir / 'results_main_smc_rows.tex', main_smc_rows, main_flags)
    _write_rows(out_dir / 'results_full_rows.tex', full_rows, full_flags)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-waveform per-sampler summary stats and write TeX table rows."
    )
    parser.add_argument(
        '-w', '--waveforms', nargs='+', metavar='WAVEFORM', default=TABLE_WAVEFORMS,
        help="Waveforms to process (default: waveforms used by the paper tables)"
    )
    parser.add_argument(
        '--tex-dir', type=Path, default=None,
        help="Directory for generated TeX row files (default: BASE_DIR/plots/summary)"
    )
    args = parser.parse_args()

    base_dir = BASE_DIR
    rows_by_waveform: dict[str, list[dict]] = {}

    for wf in args.waveforms:
        rows = compute_waveform_stats(wf, base_dir)
        if not rows:
            continue
        rows_by_waveform[wf] = rows

    out_dir = args.tex_dir if args.tex_dir is not None else base_dir / 'plots' / 'summary'
    write_table_rows(rows_by_waveform, out_dir)


if __name__ == '__main__':
    main()
