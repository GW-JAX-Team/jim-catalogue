#!/usr/bin/env python3
r"""
Compute per-waveform, per-sampler summary statistics and write minimal TeX row
fragments for the paper tables.

Output: plots/tables/results-main-xphm-rows.tex
        plots/tables/results-main-smc-rows.tex
        plots/tables/results-full-rows.tex

Each generated TeX file contains table rows only. The surrounding table,
tabular layout, rules, caption, label, and display macros should stay in the
main LaTeX file.

For each ratio metric, the row fragments pass three values to \metric{A}{b}{c}
for use in A^{+b}_{c} notation: median (A), upper (b = Q75-A), lower
(c = Q25-A).
Metrics:
  runtime_speedup          T_bilby / T_sampler
  n_likelihood_ratio       N_sampler / N_bilby
  per_eval_speedup         (T/N)_bilby / (T/N)_sampler
  ess_ratio                ESS_sampler / ESS_bilby
Plus:
  n_pass_events            events that passed the JSD check

All ratio metrics are summarized over the events that pass the JSD check for
the corresponding sampler.  The pass sets are obtained with the shared
``get_pass_events_per_sampler`` helper used by the per-waveform plot script.

Usage:
    python summarize_wf.py
    python summarize_wf.py -w IMRPhenomXAS IMRPhenomXPHM
    python summarize_wf.py --write-csv
"""

from __future__ import annotations

import argparse
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import NamedTuple

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from common import (
    SAMPLER_RUN_IDS,
    BASE_DIR,
    WF_LABELS,
    load_sampler_data,
    load_bilby_data,
    get_common_events,
    get_pass_events_per_sampler,
)


# Waveform labels as they should appear in the LaTeX table (the "(PM)"
# suffix sits outside \textsc{} so it isn't rendered in small caps).
WF_TEX_LABELS = {
    "IMRPhenomPv2_PM": r'\textsc{Pv2} (PM)',
}


class TableBlock(NamedTuple):
    waveform: str
    samplers: tuple[str, ...] | None = None


class TableOutput(NamedTuple):
    filename: str
    blocks: tuple[TableBlock, ...]
    separate_blocks: bool = False


SAMPLER_ORDER = (
    'flowmc',
    'blackjax-ns-aw',
    'blackjax-nss',
    'blackjax-smc',
)

TABLE_SPECS: dict[str, tuple[TableBlock, ...]] = {
    'results-main': (
        TableBlock('IMRPhenomXPHM'),
        TableBlock('IMRPhenomPv2', ('blackjax-smc',)),
        TableBlock('IMRPhenomPv2_PM', ('blackjax-smc',)),
        TableBlock('IMRPhenomXAS', ('blackjax-smc',)),
    ),
    'results-full': (
        TableBlock('IMRPhenomXAS'),
        TableBlock('IMRPhenomPv2_PM'),
        TableBlock('IMRPhenomPv2'),
        TableBlock('IMRPhenomXPHM'),
    ),
}

TABLE_OUTPUTS: dict[str, tuple[TableOutput, ...]] = {
    'results-main': (
        TableOutput('results-main-xphm-rows.tex', (TableBlock('IMRPhenomXPHM'),)),
        TableOutput(
            'results-main-smc-rows.tex',
            (
                TableBlock('IMRPhenomPv2', ('blackjax-smc',)),
                TableBlock('IMRPhenomPv2_PM', ('blackjax-smc',)),
                TableBlock('IMRPhenomXAS', ('blackjax-smc',)),
            ),
        ),
    ),
    'results-full': (
        TableOutput(
            'results-full-rows.tex',
            TABLE_SPECS['results-full'],
            separate_blocks=True,
        ),
    ),
}

TABLE_BOLD_GROUPS: dict[str, tuple[tuple[TableBlock, ...], ...]] = {
    'results-main': (
        (TableBlock('IMRPhenomXPHM'),),
    ),
    'results-full': (
        (TableBlock('IMRPhenomXAS'),),
        (TableBlock('IMRPhenomPv2_PM'),),
        (TableBlock('IMRPhenomPv2'),),
        (TableBlock('IMRPhenomXPHM'),),
    ),
}

TABLE_WAVEFORMS = tuple(
    dict.fromkeys(block.waveform for blocks in TABLE_SPECS.values() for block in blocks)
)

TABLE_METRICS: tuple[tuple[str, str], ...] = (
    ('runtime_speedup', 'max'),
    ('per_eval_speedup', 'max'),
    ('n_likelihood_ratio', 'min'),
    ('ess_ratio', 'max'),
    ('n_pass_events', 'max'),
)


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
    return all(np.isfinite(value) for value in values)


def _sort_rows(rows: list[dict], sampler_order: tuple[str, ...]) -> list[dict]:
    sampler_rank = {name: idx for idx, name in enumerate(sampler_order)}
    return sorted(
        rows,
        key=lambda row: (
            sampler_rank.get(row['sampler'], len(sampler_rank)),
            row['sampler'],
        ),
    )


def compute_waveform_stats(waveform: str, base_dir: Path) -> list[dict]:
    """Compute per-sampler summary stats for one waveform.

    Returns a list of row dicts (one per sampler) or [] if no common events.
    Each sampler's ratio statistics use only its own validation-passing events.
    """
    print(f'\nProcessing {waveform}...')

    bilby_data = load_bilby_data(waveform, base_dir)

    sampler_data = {}
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        sampler_data[sampler] = load_sampler_data(sampler, run_id, waveform, base_dir)

    common_events = get_common_events(sampler_data, bilby_data)
    if not common_events:
        print('  No common events - skipping')
        return []

    pass_per_sampler = get_pass_events_per_sampler(sampler_data, common_events)

    bilby_times = bilby_data.runtime_minutes
    bilby_evals = bilby_data.n_likelihood_evals
    bilby_ess = bilby_data.ess

    rows = []
    for sampler, data in sampler_data.items():
        if data is None:
            continue

        pass_events = sorted(pass_per_sampler.get(sampler, set()))

        rt_speedups: list = []
        nl_ratios: list = []
        per_eval_speedups: list = []
        ess_ratios: list = []

        for event in pass_events:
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

        n_pass = len(pass_events)

        rt_med, rt_up, rt_lo = _stats(rt_speedups)
        nl_med, nl_up, nl_lo = _stats(nl_ratios)
        pe_med, pe_up, pe_lo = _stats(per_eval_speedups)
        ess_med, ess_up, ess_lo = _stats(ess_ratios)

        row = {
            'sampler': sampler,
            'runtime_speedup_median': rt_med,
            'runtime_speedup_upper': rt_up,
            'runtime_speedup_lower': rt_lo,
            'n_likelihood_ratio_median': nl_med,
            'n_likelihood_ratio_upper': nl_up,
            'n_likelihood_ratio_lower': nl_lo,
            'per_eval_speedup_median': pe_med,
            'per_eval_speedup_upper': pe_up,
            'per_eval_speedup_lower': pe_lo,
            'ess_ratio_median': ess_med,
            'ess_ratio_upper': ess_up,
            'ess_ratio_lower': ess_lo,
            'n_pass_events': n_pass,
        }
        rows.append(row)

        print(
            f'  {sampler}: N_common={len(common_events)}, N_pass={n_pass}, '
            f'speedup={rt_med:.3f}+{rt_up:.3f}{rt_lo:.3f}, '
            f'nl={nl_med:.3f}+{nl_up:.3f}{nl_lo:.3f}, '
            f'per-eval speedup={pe_med:.3f}+{pe_up:.3f}{pe_lo:.3f}, '
            f'ess={ess_med:.3f}+{ess_up:.3f}{ess_lo:.3f}'
        )

    return rows


def _format_float(value: float) -> str:
    return f'{value:.4f}'


def _metric_triplet(row: dict, metric: str) -> tuple[float, float, float]:
    return (
        row[f'{metric}_median'],
        row[f'{metric}_upper'],
        row[f'{metric}_lower'],
    )


def _int_digit_count(value: float) -> int:
    """Digit count of the integer part after rounding to 2 dp (matches \\rnd)."""
    rounded = Decimal(repr(value)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
    return len(str(abs(int(rounded))))


def _hphantom(width: int) -> str:
    return r'\hphantom{' + '0' * width + '}' if width > 0 else ''


def _table_column_widths(
    table_rows: list[tuple[str, dict]],
) -> dict[str, dict[str, int]]:
    """Max integer-digit width per (metric, median/upper/lower), so table rows
    can pad with \\hphantom{} and line up decimal points down each column."""
    widths: dict[str, dict[str, int]] = {}
    for metric, _ in TABLE_METRICS:
        if metric == 'n_pass_events':
            continue
        digits = {'median': 0, 'upper': 0, 'lower': 0}
        for _, row in table_rows:
            values = _metric_triplet(row, metric)
            if not _is_finite_triplet(values):
                continue
            median, upper, lower = values
            digits['median'] = max(digits['median'], _int_digit_count(median))
            digits['upper'] = max(digits['upper'], _int_digit_count(upper))
            digits['lower'] = max(digits['lower'], _int_digit_count(lower))
        widths[metric] = digits
    return widths


def _format_stat(
    row: dict, metric: str, is_best: bool, widths: dict[str, int]
) -> str:
    values = _metric_triplet(row, metric)
    if not _is_finite_triplet(values):
        return r'\text{--}'

    median, upper, lower = values
    pad_median = _hphantom(widths['median'] - _int_digit_count(median))
    pad_upper = _hphantom(widths['upper'] - _int_digit_count(upper))
    pad_lower = _hphantom(widths['lower'] - _int_digit_count(lower))
    median_s, upper_s, lower_s = (_format_float(value) for value in values)
    command = 'bestmetric' if is_best else 'metric'
    return (
        f'\\{command}'
        f'{{{pad_median}}}{{{median_s}}}'
        f'{{{pad_upper}}}{{{upper_s}}}'
        f'{{{pad_lower}}}{{{lower_s}}}'
    )


def _format_n_pass(row: dict) -> str:
    return str(int(row['n_pass_events']))


def _select_table_rows(
    rows_by_waveform: dict[str, list[dict]],
    blocks: tuple[TableBlock, ...],
) -> list[tuple[str, dict]]:
    table_rows: list[tuple[str, dict]] = []
    for block in blocks:
        rows = rows_by_waveform.get(block.waveform, [])
        if block.samplers is None:
            block_rows = _sort_rows(rows, SAMPLER_ORDER)
        else:
            sampler_filter = set(block.samplers)
            block_rows = _sort_rows(
                [row for row in rows if row['sampler'] in sampler_filter],
                block.samplers,
            )

        for row in block_rows:
            table_rows.append((block.waveform, row))

    return table_rows


def _best_flags(table_rows: list[tuple[str, dict]]) -> dict[tuple[str, str, str], bool]:
    flags: dict[tuple[str, str, str], bool] = {}

    for metric, direction in TABLE_METRICS:
        raw_values = []
        for waveform, row in table_rows:
            if metric == 'n_pass_events':
                value = row['n_pass_events']
            else:
                value = row[f'{metric}_median']
            if np.isfinite(value):
                raw_values.append((waveform, row['sampler'], float(value)))

        if not raw_values:
            continue

        values = [value for _, _, value in raw_values]
        best = max(values) if direction == 'max' else min(values)
        for waveform, sampler, value in raw_values:
            if np.isclose(value, best, rtol=0, atol=1e-12):
                flags[(waveform, sampler, metric)] = True

    return flags


def _table_best_flags(
    rows_by_waveform: dict[str, list[dict]],
    groups: tuple[tuple[TableBlock, ...], ...],
) -> dict[tuple[str, str, str], bool]:
    flags: dict[tuple[str, str, str], bool] = {}
    for group in groups:
        flags.update(_best_flags(_select_table_rows(rows_by_waveform, group)))
    return flags


def _format_tex_row(
    waveform: str,
    row: dict,
    flags: dict[tuple[str, str, str], bool],
    widths: dict[str, dict[str, int]],
) -> str:
    sampler = row['sampler']
    runtime = _format_stat(
        row,
        'runtime_speedup',
        flags.get((waveform, sampler, 'runtime_speedup'), False),
        widths['runtime_speedup'],
    )
    per_eval = _format_stat(
        row,
        'per_eval_speedup',
        flags.get((waveform, sampler, 'per_eval_speedup'), False),
        widths['per_eval_speedup'],
    )
    n_like = _format_stat(
        row,
        'n_likelihood_ratio',
        flags.get((waveform, sampler, 'n_likelihood_ratio'), False),
        widths['n_likelihood_ratio'],
    )
    ess = _format_stat(
        row,
        'ess_ratio',
        flags.get((waveform, sampler, 'ess_ratio'), False),
        widths['ess_ratio'],
    )
    n_pass = _format_n_pass(row)
    if flags.get((waveform, sampler, 'n_pass_events'), False):
        n_pass = f'\\best{{{n_pass}}}'
    wf_tex = WF_TEX_LABELS.get(
        waveform, f'\\textsc{{{WF_LABELS.get(waveform, waveform)}}}'
    )

    return (
        f'{wf_tex} & \\samplername{{{sampler}}}'
        f' & ${runtime}$'
        f' & ${per_eval}$'
        f' & ${n_like}$'
        f' & ${ess}$'
        f' & {n_pass}'
    )


def _format_output_lines(
    rows_by_waveform: dict[str, list[dict]],
    output: TableOutput,
    flags: dict[tuple[str, str, str], bool],
    widths: dict[str, dict[str, int]],
) -> list[str]:
    lines: list[str] = []

    for block in output.blocks:
        block_rows = _select_table_rows(rows_by_waveform, (block,))
        if not block_rows:
            continue

        if output.separate_blocks and lines:
            lines[-1] += r' \\'
            lines.append(r'\midrule')

        for waveform, row in block_rows:
            if lines and lines[-1] != r'\midrule':
                lines[-1] += r' \\'
            lines.append(_format_tex_row(waveform, row, flags, widths))

    return lines


def write_tex_fragments(rows_by_waveform: dict[str, list[dict]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    for table_name, blocks in TABLE_SPECS.items():
        table_rows = _select_table_rows(rows_by_waveform, blocks)
        if not table_rows:
            print(f'No rows for {table_name} TeX fragments - skipping')
            continue

        flags = _table_best_flags(rows_by_waveform, TABLE_BOLD_GROUPS[table_name])
        # Column widths (for decimal-point alignment) are computed once over
        # every row that shares a tabular environment, spanning all of the
        # table's output fragments.
        widths = _table_column_widths(table_rows)

        for output in TABLE_OUTPUTS[table_name]:
            lines = _format_output_lines(rows_by_waveform, output, flags, widths)
            if not lines:
                print(f'No rows for {output.filename} - skipping')
                continue

            out = out_dir / output.filename
            out.write_text('\n'.join(lines) + '\n')
            print(f'Saved: {out}')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Compute per-waveform per-sampler summary stats and write TeX row fragments.'
    )
    parser.add_argument(
        '-w', '--waveforms', nargs='+', metavar='WAVEFORM', default=TABLE_WAVEFORMS,
        help='Waveforms to process (default: waveforms used by the paper tables)'
    )
    parser.add_argument(
        '--tex-dir', type=Path, default=BASE_DIR / 'plots' / 'tables',
        help='Directory for generated TeX row fragments (default: plots/tables)'
    )
    parser.add_argument(
        '--write-csv', action='store_true',
        help='Also write legacy plots/{waveform}/summary/sampler_stats.csv files'
    )
    args = parser.parse_args()

    base_dir = BASE_DIR
    rows_by_waveform: dict[str, list[dict]] = {}

    for wf in args.waveforms:
        rows = compute_waveform_stats(wf, base_dir)
        if not rows:
            continue

        rows_by_waveform[wf] = rows

        if args.write_csv:
            import pandas as pd

            out_dir = base_dir / 'plots' / wf / 'summary'
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / 'sampler_stats.csv'
            pd.DataFrame(rows).to_csv(out, index=False, float_format='%.4f')
            print(f'Saved: {out}')

    if rows_by_waveform:
        write_tex_fragments(rows_by_waveform, args.tex_dir)


if __name__ == '__main__':
    main()
