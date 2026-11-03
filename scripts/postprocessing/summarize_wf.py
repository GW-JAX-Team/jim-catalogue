#!/usr/bin/env python3
r"""
Compute per-waveform, per-sampler summary statistics and write a single TeX
file of \newcommand macros for the paper.

Output: plots/tables/values.tex

The generated file defines three kinds of macro so every number that appears
anywhere in the paper - table cells and prose alike - is sourced from the
same computation:

  \val<Waveform><Sampler><Metric><Role>
      Raw value (4-decimal string) for one metric's median/upper/lower.
      Intended for prose, e.g. via \quantity{\valXphmNsAwRuntimeSpeedupMedian}
      {\valXphmNsAwRuntimeSpeedupUpper}{\valXphmNsAwRuntimeSpeedupLower} or a
      bare \rnd{\valXphmNssRuntimeSpeedupMedian}.

  \npass<Waveform><Sampler>
      Raw pass-event count.

  \cell<Table><Waveform><Sampler><Metric>
      A ready-to-use \metric{...}/\bestmetric{...} call (bold flag resolved,
      and the median padded so its decimal point aligns down that table's
      column), referencing the \val macros above. Intended for table cells.

  \npasscell<Table><Waveform><Sampler>
      Ready-to-use $N_\mathrm{pass}$ table-cell content (bold flag resolved).

<Table> is 'Main' (\Cref{tab:results-main}), 'Full' (\Cref{tab:results-full}),
or '' (\Cref{tab:results-allpass}).
Table layout - which rows, in what order, with what \textsc{} labels - is
written by hand directly in main.tex using these macros; this script only
computes and names the numbers.

The 'results-allpass' table is a variant of 'results-full': for each
waveform, every sampler's row is summarised over the INTERSECTION of all
four samplers' passing events for that waveform, rather than each sampler's
own passing events (so $N_\mathrm{pass}$ is identical across the four rows
in a waveform block). Its waveform key carries an '#allpass' suffix
internally (see ALL_PASS_SUFFIX) so its \val.../\npass... macros - e.g.
\valXphmAllPassNsAwRuntimeSpeedupMedian, \npassXphmAllPassNsAw - don't
collide with the regular per-sampler-pass ones for the same waveform.

For each ratio metric, upper = Q75 - median (positive) and lower = Q25 -
median (negative), matching the \metric{median}{upper}{lower} convention
used by \metric's A^{+upper}_{lower} display.
Metrics used in the results tables (\cell... macros too, see TABLE_METRICS):
  runtime_speedup          T_bilby / T_sampler
  n_likelihood_ratio       N_sampler / N_bilby
  per_eval_speedup         (T/N)_bilby / (T/N)_sampler
  ess_ratio                ESS_sampler / ESS_bilby
Metrics used only in running prose, never in a table (\val... macros only,
see PROSE_METRICS) -- for samplers that report an evidence estimate, i.e.
not flowMC, whose rows simply get no evidence \val... macros at all:
  evidence_delta_logz      lnZ_sampler - lnZ_bilby (plus a Min role: the
                            single worst event, and a FracNegative role: the
                            percent of passing events with a negative delta
                            -- median/IQR alone can't tell a systematic
                            one-sided bias from a wide-but-balanced spread --
                            both quoted in the Evidence-validation section)
  evidence_delta_sigma     sigma_sampler - sigma_bilby, the two methods'
                            own reported evidence uncertainty (also gets a
                            FracNegative role, same reason as above)
Plus:
  n_pass_events            events that passed the JSD check

The performance metrics (runtime_speedup, n_likelihood_ratio,
per_eval_speedup, ess_ratio) and the single-event highlights are summarized
over every event common to all samplers and Bilby, independent of posterior
validation. The evidence metrics are summarized over the events that pass the
JSD check for the corresponding sampler -- a failed posterior gives no reason
to trust that event's evidence estimate. The pass sets are obtained with the
shared ``get_pass_events_per_sampler`` helper used by the per-waveform plot
script. The 'results-allpass' variant summarizes everything over the
all-samplers-pass intersection.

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
    load_sampler_data,
    load_bilby_data,
    get_common_events,
    get_pass_events,
    get_pass_events_per_sampler,
)

# Suffix marking the "all-samplers-pass" waveform variant (see module
# docstring). Appended to a real waveform name to make a distinct key into
# rows_by_waveform / WF_MACRO_KEY.
ALL_PASS_SUFFIX = '#allpass'

ALL_PASS_WAVEFORMS = (
    "IMRPhenomXAS",
    "IMRPhenomPv2_PM",
    "IMRPhenomPv2",
    "IMRPhenomXPHM",
)

# Letters-only identifiers for building \newcommand-safe macro names.
WF_MACRO_KEY = {
    "IMRPhenomXAS": "Xas",
    "IMRPhenomPv2": "PvTwo",
    "IMRPhenomPv2_PM": "PvTwoPm",
    "IMRPhenomXPHM": "Xphm",
    "IMRPhenomXAS" + ALL_PASS_SUFFIX: "XasAllPass",
    "IMRPhenomPv2" + ALL_PASS_SUFFIX: "PvTwoAllPass",
    "IMRPhenomPv2_PM" + ALL_PASS_SUFFIX: "PvTwoPmAllPass",
    "IMRPhenomXPHM" + ALL_PASS_SUFFIX: "XphmAllPass",
}

SAMPLER_MACRO_KEY = {
    "flowmc": "Flowmc",
    "blackjax-ns-aw": "NsAw",
    "blackjax-nss": "Nss",
    "blackjax-smc": "Smc",
}

METRIC_MACRO_KEY = {
    "runtime_speedup": "RuntimeSpeedup",
    "per_eval_speedup": "PerEvalSpeedup",
    "n_likelihood_ratio": "NLikelihoodRatio",
    "ess_ratio": "EssRatio",
    "evidence_delta_logz": "EvidenceDeltaLogz",
    "evidence_delta_sigma": "EvidenceDeltaSigma",
}

ROLE_MACRO_KEY = {
    "median": "Median",
    "upper": "Upper",
    "lower": "Lower",
    "min": "Min",
    "frac_negative": "FracNegative",
}

# Metrics that only ever appear in running prose (via \quantity{}{}{} /
# \rnd), never in a results table -- so, unlike TABLE_METRICS, these get
# \val... macros but no \cell.../best-flag/table-column-width handling.
# Each is summarised, like every other per-sampler metric here, over that
# sampler's own passing events for the waveform in question (a failed
# posterior gives no reason to trust that event's evidence estimate either).
PROSE_METRICS: tuple[str, ...] = (
    "evidence_delta_logz",
    "evidence_delta_sigma",
)

# Two single-event "highlights" quoted directly in the Results prose (the
# slowest Bilby--dynesty run among a sampler's passing events, and that
# sampler's single largest-speedup event), each needing both an event-name
# macro and raw hour/ratio \val... macros -- unlike every other metric above,
# these aren't a median/upper/lower triplet over the full pass set, just one
# specific event's numbers, so they get their own macro-key tables and
# emission logic rather than going through _val_macro/TABLE_METRICS.
EVENT_METRIC_MACRO_KEY = {
    "slowest_event_bilby_hours": "SlowestBilbyHours",
    "slowest_event_sampler_hours": "SlowestSamplerHours",
    "max_speedup_event_bilby_hours": "MaxSpeedupBilbyHours",
    "max_speedup_event_sampler_hours": "MaxSpeedupSamplerHours",
    "max_speedup_event_ratio": "MaxSpeedupRatio",
}

EVENT_NAME_MACRO_KEY = {
    "slowest_event_name": "SlowestName",
    "max_speedup_event_name": "MaxSpeedupName",
}

TABLE_MACRO_KEY = {
    "results-main": "Main",
    "results-full": "Full",
    "results-allpass": "",
}


class TableBlock(NamedTuple):
    waveform: str
    samplers: tuple[str, ...] | None = None


SAMPLER_ORDER = (
    'flowmc',
    'blackjax-ns-aw',
    'blackjax-nss',
    'blackjax-smc',
)

# Which (waveform, sampler) rows feed into each table's decimal-alignment
# padding and per-metric bold-best computation. Table layout itself (row
# order, labels) is written by hand in main.tex - this only scopes the
# numbers.
TABLE_SPECS: dict[str, tuple[TableBlock, ...]] = {
    'results-main': (
        TableBlock('IMRPhenomXPHM'),
        TableBlock('IMRPhenomPv2', ('blackjax-smc',)),
        TableBlock('IMRPhenomXAS', ('blackjax-smc',)),
    ),
    'results-full': (
        TableBlock('IMRPhenomXAS'),
        TableBlock('IMRPhenomPv2_PM'),
        TableBlock('IMRPhenomPv2'),
        TableBlock('IMRPhenomXPHM'),
    ),
    'results-allpass': (
        TableBlock('IMRPhenomXAS' + ALL_PASS_SUFFIX),
        TableBlock('IMRPhenomPv2_PM' + ALL_PASS_SUFFIX),
        TableBlock('IMRPhenomPv2' + ALL_PASS_SUFFIX),
        TableBlock('IMRPhenomXPHM' + ALL_PASS_SUFFIX),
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
    'results-allpass': (
        (TableBlock('IMRPhenomXAS' + ALL_PASS_SUFFIX),),
        (TableBlock('IMRPhenomPv2_PM' + ALL_PASS_SUFFIX),),
        (TableBlock('IMRPhenomPv2' + ALL_PASS_SUFFIX),),
        (TableBlock('IMRPhenomXPHM' + ALL_PASS_SUFFIX),),
    ),
}

# Real waveform names only - the '#allpass' variants are computed separately
# (see ALL_PASS_WAVEFORMS / compute_waveform_stats_all_pass) and are not a
# valid --waveforms argument on their own.
TABLE_WAVEFORMS = tuple(
    dict.fromkeys(
        block.waveform
        for blocks in TABLE_SPECS.values()
        for block in blocks
        if not block.waveform.endswith(ALL_PASS_SUFFIX)
    )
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


def _rows_from_pass_events(
    sampler_data: dict,
    bilby_data,
    pass_events_by_sampler: dict[str, list],
    n_common: int,
    perf_events_by_sampler: dict[str, list] | None = None,
) -> list[dict]:
    """Build one summary row per sampler from an already-chosen pass-event
    list for each sampler (shared logic for both per-sampler-pass and
    all-samplers-pass summaries).

    perf_events_by_sampler: events for the performance metrics and the
    single-event highlights; defaults to pass_events_by_sampler. The pass
    count and evidence metrics always use pass_events_by_sampler.
    """
    bilby_times = bilby_data.runtime_minutes
    bilby_evals = bilby_data.n_likelihood_evals
    bilby_ess = bilby_data.ess
    bilby_logz = bilby_data.log_evidence
    bilby_logz_err = bilby_data.log_evidence_err

    rows = []
    for sampler, data in sampler_data.items():
        if data is None:
            continue

        pass_events = pass_events_by_sampler.get(sampler, [])
        perf_events = (pass_events if perf_events_by_sampler is None
                       else perf_events_by_sampler.get(sampler, []))

        rt_speedups: list = []
        nl_ratios: list = []
        per_eval_speedups: list = []
        ess_ratios: list = []

        for event in perf_events:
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

        # Evidence comparison (only for samplers that report log Z, e.g. not
        # flowMC -- data.log_evidence is then empty and both lists stay
        # empty, giving the NaN triplet _stats([]) returns, which
        # _is_finite_triplet then skips when emitting \val macros).
        # Restricted to this same sampler's own pass_events, for the same
        # reason as every other metric here: a failed posterior gives no
        # reason to trust that event's evidence estimate either.
        delta_logz: list = []
        delta_sigma: list = []
        for event in pass_events:
            if event not in data.log_evidence or event not in bilby_logz:
                continue
            delta_logz.append(data.log_evidence[event] - bilby_logz[event])
            berr = bilby_logz_err.get(event)
            serr = data.log_evidence_err.get(event)
            if berr is not None and serr is not None:
                delta_sigma.append(serr - berr)

        n_pass = len(pass_events)

        # Two single-event highlights quoted in the Results prose: the
        # slowest Bilby--dynesty run among this sampler's perf_events,
        # and the event with this sampler's largest single-event speedup.
        # rt_speedups is already in perf_events order (built in the loop
        # above), so zip gives each event its matching speedup for free.
        if perf_events:
            slowest_event_name = max(perf_events, key=lambda e: bilby_times[e])
            slowest_event_bilby_hours = bilby_times[slowest_event_name] / 60.0
            slowest_event_sampler_hours = data.runtime_minutes[slowest_event_name] / 60.0

            max_speedup_event_name, max_speedup_event_ratio = max(
                zip(perf_events, rt_speedups), key=lambda pair: pair[1]
            )
            max_speedup_event_bilby_hours = bilby_times[max_speedup_event_name] / 60.0
            max_speedup_event_sampler_hours = data.runtime_minutes[max_speedup_event_name] / 60.0
        else:
            slowest_event_name = None
            slowest_event_bilby_hours = float('nan')
            slowest_event_sampler_hours = float('nan')
            max_speedup_event_name = None
            max_speedup_event_bilby_hours = float('nan')
            max_speedup_event_sampler_hours = float('nan')
            max_speedup_event_ratio = float('nan')

        rt_med, rt_up, rt_lo = _stats(rt_speedups)
        nl_med, nl_up, nl_lo = _stats(nl_ratios)
        pe_med, pe_up, pe_lo = _stats(per_eval_speedups)
        ess_med, ess_up, ess_lo = _stats(ess_ratios)
        dlz_med, dlz_up, dlz_lo = _stats(delta_logz)
        dlz_min = float(np.min(delta_logz)) if delta_logz else float('nan')
        dsig_med, dsig_up, dsig_lo = _stats(delta_sigma)
        # Fraction of events under-estimating (< 0), as a percentage -- the
        # median/IQR alone doesn't distinguish a systematic one-sided bias
        # (e.g. SMC: negative almost every time) from a wide-but-balanced
        # spread (e.g. NS AW: negative about half the time).
        dlz_frac_neg = 100.0 * float(np.mean(np.asarray(delta_logz) < 0)) if delta_logz else float('nan')
        dsig_frac_neg = 100.0 * float(np.mean(np.asarray(delta_sigma) < 0)) if delta_sigma else float('nan')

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
            'evidence_delta_logz_median': dlz_med,
            'evidence_delta_logz_upper': dlz_up,
            'evidence_delta_logz_lower': dlz_lo,
            'evidence_delta_logz_min': dlz_min,
            'evidence_delta_logz_frac_negative': dlz_frac_neg,
            'evidence_delta_sigma_median': dsig_med,
            'evidence_delta_sigma_upper': dsig_up,
            'evidence_delta_sigma_lower': dsig_lo,
            'evidence_delta_sigma_frac_negative': dsig_frac_neg,
            'n_pass_events': n_pass,
            'slowest_event_name': slowest_event_name,
            'slowest_event_bilby_hours': slowest_event_bilby_hours,
            'slowest_event_sampler_hours': slowest_event_sampler_hours,
            'max_speedup_event_name': max_speedup_event_name,
            'max_speedup_event_bilby_hours': max_speedup_event_bilby_hours,
            'max_speedup_event_sampler_hours': max_speedup_event_sampler_hours,
            'max_speedup_event_ratio': max_speedup_event_ratio,
        }
        rows.append(row)

        print(
            f'  {sampler}: N_common={n_common}, N_perf={len(perf_events)}, N_pass={n_pass}, '
            f'speedup={rt_med:.3f}+{rt_up:.3f}{rt_lo:.3f}, '
            f'nl={nl_med:.3f}+{nl_up:.3f}{nl_lo:.3f}, '
            f'per-eval speedup={pe_med:.3f}+{pe_up:.3f}{pe_lo:.3f}, '
            f'ess={ess_med:.3f}+{ess_up:.3f}{ess_lo:.3f}, '
            f'd(lnZ)={dlz_med:.3f}+{dlz_up:.3f}{dlz_lo:.3f} (min={dlz_min:.3f}, '
            f'{dlz_frac_neg:.0f}% negative), '
            f'd(sigma)={dsig_med:.3f}+{dsig_up:.3f}{dsig_lo:.3f} '
            f'({dsig_frac_neg:.0f}% negative)'
        )

    return rows


def compute_waveform_stats(waveform: str, base_dir: Path) -> list[dict]:
    """Compute per-sampler summary stats for one waveform.

    Returns a list of row dicts (one per sampler) or [] if no common events.
    Performance statistics use every common event; the pass count and
    evidence statistics use each sampler's own validation-passing events.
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
    pass_events_by_sampler = {
        sampler: sorted(pass_per_sampler.get(sampler, set())) for sampler in sampler_data
    }

    perf_events_by_sampler = {sampler: list(common_events) for sampler in sampler_data}

    return _rows_from_pass_events(sampler_data, bilby_data, pass_events_by_sampler, len(common_events),
                                  perf_events_by_sampler)


def compute_waveform_stats_all_pass(waveform: str, base_dir: Path) -> list[dict]:
    """Compute per-sampler summary stats for one waveform, restricted to the
    INTERSECTION of all four samplers' validation-passing events.

    Unlike compute_waveform_stats, every sampler's row is summarised over the
    same shared event subset, so N_pass is identical across the four rows.
    Returns a list of row dicts (one per sampler), or [] if no common events
    or no event passes for every sampler.
    """
    print(f'\nProcessing {waveform} (all-samplers-pass subset)...')

    bilby_data = load_bilby_data(waveform, base_dir)

    sampler_data = {}
    for sampler, run_id in SAMPLER_RUN_IDS.items():
        sampler_data[sampler] = load_sampler_data(sampler, run_id, waveform, base_dir)

    common_events = get_common_events(sampler_data, bilby_data)
    if not common_events:
        print('  No common events - skipping')
        return []

    all_pass_events = sorted(get_pass_events(sampler_data, common_events))
    if not all_pass_events:
        print('  No events pass for every sampler - skipping')
        return []

    pass_events_by_sampler = {sampler: all_pass_events for sampler in sampler_data}

    return _rows_from_pass_events(sampler_data, bilby_data, pass_events_by_sampler, len(common_events))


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
    """Max integer-digit width per (metric, median), so median cells can pad
    with \\hphantom{} and line up decimal points down each column."""
    widths: dict[str, dict[str, int]] = {}
    for metric, _ in TABLE_METRICS:
        if metric == 'n_pass_events':
            continue
        digits = {'median': 0}
        for _, row in table_rows:
            values = _metric_triplet(row, metric)
            if not _is_finite_triplet(values):
                continue
            median, _upper, _lower = values
            digits['median'] = max(digits['median'], _int_digit_count(median))
        widths[metric] = digits
    return widths


def _val_macro(waveform: str, sampler: str, metric: str, role: str) -> str:
    return (
        r'\val'
        + WF_MACRO_KEY[waveform]
        + SAMPLER_MACRO_KEY[sampler]
        + METRIC_MACRO_KEY[metric]
        + ROLE_MACRO_KEY[role]
    )


def _npass_macro(waveform: str, sampler: str) -> str:
    return r'\npass' + WF_MACRO_KEY[waveform] + SAMPLER_MACRO_KEY[sampler]


def _event_val_macro(waveform: str, sampler: str, field: str) -> str:
    return (
        r'\val'
        + WF_MACRO_KEY[waveform]
        + SAMPLER_MACRO_KEY[sampler]
        + EVENT_METRIC_MACRO_KEY[field]
    )


def _event_name_macro(waveform: str, sampler: str, field: str) -> str:
    return (
        r'\event'
        + WF_MACRO_KEY[waveform]
        + SAMPLER_MACRO_KEY[sampler]
        + EVENT_NAME_MACRO_KEY[field]
    )


def _escape_tex_event_name(name: str) -> str:
    return name.replace('_', r'\_')


def _cell_macro(table_name: str, waveform: str, sampler: str, metric: str) -> str:
    return (
        r'\cell'
        + TABLE_MACRO_KEY[table_name]
        + WF_MACRO_KEY[waveform]
        + SAMPLER_MACRO_KEY[sampler]
        + METRIC_MACRO_KEY[metric]
    )


def _npass_cell_macro(table_name: str, waveform: str, sampler: str) -> str:
    return (
        r'\npasscell'
        + TABLE_MACRO_KEY[table_name]
        + WF_MACRO_KEY[waveform]
        + SAMPLER_MACRO_KEY[sampler]
    )


def _newcommand(name: str, body: str) -> str:
    return f'\\newcommand{{{name}}}{{{body}}}'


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


def _value_macro_lines(rows_by_waveform: dict[str, list[dict]]) -> list[str]:
    """\\val... and \\npass... macros: the raw numbers, for prose and cells."""
    lines: list[str] = []
    for waveform, rows in rows_by_waveform.items():
        if waveform not in WF_MACRO_KEY:
            continue
        for row in rows:
            sampler = row['sampler']
            if sampler not in SAMPLER_MACRO_KEY:
                continue

            lines.append(
                _newcommand(
                    _npass_macro(waveform, sampler), str(int(row['n_pass_events']))
                )
            )

            for metric, _ in TABLE_METRICS:
                if metric == 'n_pass_events':
                    continue
                values = _metric_triplet(row, metric)
                if not _is_finite_triplet(values):
                    continue
                for role, value in zip(('median', 'upper', 'lower'), values):
                    lines.append(
                        _newcommand(
                            _val_macro(waveform, sampler, metric, role),
                            _format_float(value),
                        )
                    )

            for metric in PROSE_METRICS:
                values = _metric_triplet(row, metric)
                if not _is_finite_triplet(values):
                    continue
                for role, value in zip(('median', 'upper', 'lower'), values):
                    lines.append(
                        _newcommand(
                            _val_macro(waveform, sampler, metric, role),
                            _format_float(value),
                        )
                    )

            # evidence_delta_logz also gets a \...Min macro (the worst single
            # event, quoted directly in the Evidence-validation prose) -- not
            # a role any other metric here needs, so it isn't part of the
            # median/upper/lower triplet loop above.
            min_val = row.get('evidence_delta_logz_min')
            if min_val is not None and np.isfinite(min_val):
                lines.append(
                    _newcommand(
                        _val_macro(waveform, sampler, 'evidence_delta_logz', 'min'),
                        _format_float(min_val),
                    )
                )

            # Both evidence metrics also get a \...FracNegative macro (percent
            # of this sampler's passing events with a negative delta): the
            # median/IQR alone can't distinguish a systematic one-sided bias
            # from a wide-but-balanced spread, so this is quoted alongside
            # them in the Evidence-validation prose.
            for metric in PROSE_METRICS:
                frac_val = row.get(f'{metric}_frac_negative')
                if frac_val is not None and np.isfinite(frac_val):
                    lines.append(
                        _newcommand(
                            _val_macro(waveform, sampler, metric, 'frac_negative'),
                            _format_float(frac_val),
                        )
                    )

            # Two single-event highlights (see EVENT_METRIC_MACRO_KEY comment
            # above): an \event...Name macro (LaTeX-escaped, for direct use
            # in prose) plus \val... macros for that event's raw numbers.
            for name_field, hour_fields, ratio_field in (
                (
                    'slowest_event_name',
                    ('slowest_event_bilby_hours', 'slowest_event_sampler_hours'),
                    None,
                ),
                (
                    'max_speedup_event_name',
                    ('max_speedup_event_bilby_hours', 'max_speedup_event_sampler_hours'),
                    'max_speedup_event_ratio',
                ),
            ):
                event_name = row.get(name_field)
                if event_name is None:
                    continue
                lines.append(
                    _newcommand(
                        _event_name_macro(waveform, sampler, name_field),
                        _escape_tex_event_name(event_name),
                    )
                )
                for hour_field in hour_fields:
                    lines.append(
                        _newcommand(
                            _event_val_macro(waveform, sampler, hour_field),
                            _format_float(row[hour_field]),
                        )
                    )
                if ratio_field is not None:
                    lines.append(
                        _newcommand(
                            _event_val_macro(waveform, sampler, ratio_field),
                            _format_float(row[ratio_field]),
                        )
                    )
    return lines


def _cell_macro_lines(
    table_name: str,
    table_rows: list[tuple[str, dict]],
    flags: dict[tuple[str, str, str], bool],
    widths: dict[str, dict[str, int]],
) -> list[str]:
    """\\cell...  and \\npasscell... macros: ready-to-use table-cell content."""
    lines: list[str] = []
    for waveform, row in table_rows:
        sampler = row['sampler']

        for metric, _ in TABLE_METRICS:
            if metric == 'n_pass_events':
                continue

            values = _metric_triplet(row, metric)
            name = _cell_macro(table_name, waveform, sampler, metric)
            if not _is_finite_triplet(values):
                lines.append(_newcommand(name, r'\text{--}'))
                continue

            median, _upper, _lower = values
            pad_median = _hphantom(widths[metric]['median'] - _int_digit_count(median))
            command = 'bestmetric' if flags.get((waveform, sampler, metric), False) else 'metric'
            body = (
                f'\\{command}'
                f'{{{pad_median}}}{{{_val_macro(waveform, sampler, metric, "median")}}}'
                f'{{{_val_macro(waveform, sampler, metric, "upper")}}}'
                f'{{{_val_macro(waveform, sampler, metric, "lower")}}}'
            )
            lines.append(_newcommand(name, body))

        n_pass = str(int(row['n_pass_events']))
        if flags.get((waveform, sampler, 'n_pass_events'), False):
            n_pass = f'\\best{{{n_pass}}}'
        lines.append(_newcommand(_npass_cell_macro(table_name, waveform, sampler), n_pass))

    return lines


def write_value_macros(rows_by_waveform: dict[str, list[dict]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        '% Auto-generated by summarize_wf.py. Do not edit by hand.',
        '% \\val.../\\npass... hold raw numbers (for prose, via \\quantity{}{}{} or \\rnd).',
        '% \\cell.../\\npasscell... hold ready-to-use table-cell content.',
    ]
    lines.extend(_value_macro_lines(rows_by_waveform))

    for table_name, blocks in TABLE_SPECS.items():
        table_rows = _select_table_rows(rows_by_waveform, blocks)
        if not table_rows:
            print(f'No rows for {table_name} - skipping its cell macros')
            continue

        flags = _table_best_flags(rows_by_waveform, TABLE_BOLD_GROUPS[table_name])
        # Column widths (for median decimal-point alignment) are computed once
        # over every row assigned to this table, regardless of where in
        # main.tex each row's cell macros end up being used.
        widths = _table_column_widths(table_rows)
        lines.extend(_cell_macro_lines(table_name, table_rows, flags, widths))

    out = out_dir / 'values.tex'
    out.write_text('\n'.join(lines) + '\n')
    print(f'Saved: {out}')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Compute per-waveform per-sampler summary stats and write TeX value macros.'
    )
    parser.add_argument(
        '-w', '--waveforms', nargs='+', metavar='WAVEFORM', default=TABLE_WAVEFORMS,
        help='Waveforms to process (default: waveforms used by the paper tables)'
    )
    parser.add_argument(
        '--tex-dir', type=Path, default=BASE_DIR / 'plots' / 'tables',
        help='Directory for the generated values.tex (default: plots/tables)'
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

    for wf in ALL_PASS_WAVEFORMS:
        if wf not in args.waveforms:
            continue
        rows = compute_waveform_stats_all_pass(wf, base_dir)
        if not rows:
            continue
        rows_by_waveform[wf + ALL_PASS_SUFFIX] = rows

    if rows_by_waveform:
        write_value_macros(rows_by_waveform, args.tex_dir)


if __name__ == '__main__':
    main()
