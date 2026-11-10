#!/usr/bin/env python3
"""Calculate performance statistics and format the paper table macros."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.shared.results import (
    get_common_events,
    load_bilby_data,
    load_sampler_data,
)
from scripts.shared.settings import SAMPLER_RUN_IDS, SEED_PAIR_JSD_FILE, SEED_VALIDATION_WAVEFORM
from scripts.shared.validation import seed_validation_passed

# Letters-only identifiers for building \newcommand-safe macro names.
WF_MACRO_KEY = {
    "IMRPhenomXAS": "Xas",
    "IMRPhenomPv2": "PvTwo",
    "IMRPhenomPv2_PM": "PvTwoPm",
    "IMRPhenomXPHM": "Xphm",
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
    "ess_speedup": "EssSpeedup",
}

# Samplers whose ESS uses the same Kish estimator as Bilby, so a speedup per effective sample
# compares like with like.
ESS_SPEEDUP_SAMPLERS = ("blackjax-ns-aw", "blackjax-nss")

ROLE_MACRO_KEY = {
    "median": "Median",
    "upper": "Upper",
    "lower": "Lower",
}

# Single-event runtime highlights quoted in the results.
EVENT_METRIC_MACRO_KEY = {
    "slowest_event_bilby_hours": "SlowestBilbyHours",
    "slowest_event_bilby_days": "SlowestBilbyDays",
    "slowest_event_sampler_hours": "SlowestSamplerHours",
    "max_speedup_event_bilby_hours": "MaxSpeedupBilbyHours",
    "max_speedup_event_sampler_hours": "MaxSpeedupSamplerHours",
    "max_speedup_event_ratio": "MaxSpeedupRatio",
}

EVENT_NAME_MACRO_KEY = {
    "slowest_event_name": "SlowestName",
    "max_speedup_event_name": "MaxSpeedupName",
}

TABLE_MACRO_KEY = {"results-main": "Main", "results-full": "Full"}

SAMPLER_ORDER = ("flowmc", "blackjax-ns-aw", "blackjax-nss", "blackjax-smc")

TABLE_SPECS = {
    "results-main": ("IMRPhenomXPHM",),
    "results-full": ("IMRPhenomXAS", "IMRPhenomPv2_PM", "IMRPhenomPv2", "IMRPhenomXPHM"),
}
TABLE_WAVEFORMS = tuple(dict.fromkeys(wf for waveforms in TABLE_SPECS.values() for wf in waveforms))

TABLE_METRICS: tuple[tuple[str, str], ...] = (
    ("runtime_speedup", "max"),
    ("per_eval_speedup", "max"),
    ("n_likelihood_ratio", "min"),
    ("ess_ratio", "max"),
    ("ess_speedup", "max"),
)


def _stats(arr: list) -> tuple[float, float, float]:
    """Return (median, upper, lower) for A^{+upper}_{lower} notation."""
    if not arr:
        nan = float("nan")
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
            sampler_rank.get(row["sampler"], len(sampler_rank)),
            row["sampler"],
        ),
    )


def _summary_rows(sampler_data: dict, bilby_data, events: list) -> list[dict]:
    """Summarise performance over the same events for every sampler."""
    bilby_times = bilby_data.runtime_minutes
    bilby_evals = bilby_data.n_likelihood_evals
    bilby_ess = bilby_data.ess

    rows = []
    for sampler, data in sampler_data.items():
        if data is None:
            continue

        rt_speedups: list = []
        nl_ratios: list = []
        per_eval_speedups: list = []
        ess_ratios: list = []
        ess_speedups: list = []

        for event in events:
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
            if sampler in ESS_SPEEDUP_SAMPLERS:
                ess_speedups.append((bt / bess) / (st / sess))

        # Runtime highlights: the slowest reference event and the largest sampler speedup.
        slowest_event_name = max(events, key=lambda e: bilby_times[e])
        slowest_event_bilby_hours = bilby_times[slowest_event_name] / 60.0
        slowest_event_sampler_hours = data.runtime_minutes[slowest_event_name] / 60.0
        max_speedup_event_name, max_speedup_event_ratio = max(
            zip(events, rt_speedups), key=lambda pair: pair[1]
        )
        max_speedup_event_bilby_hours = bilby_times[max_speedup_event_name] / 60.0
        max_speedup_event_sampler_hours = data.runtime_minutes[max_speedup_event_name] / 60.0

        rt_med, rt_up, rt_lo = _stats(rt_speedups)
        nl_med, nl_up, nl_lo = _stats(nl_ratios)
        pe_med, pe_up, pe_lo = _stats(per_eval_speedups)
        ess_med, ess_up, ess_lo = _stats(ess_ratios)
        es_med, es_up, es_lo = _stats(ess_speedups)
        row = {
            "sampler": sampler,
            "runtime_speedup_median": rt_med,
            "runtime_speedup_upper": rt_up,
            "runtime_speedup_lower": rt_lo,
            "n_likelihood_ratio_median": nl_med,
            "n_likelihood_ratio_upper": nl_up,
            "n_likelihood_ratio_lower": nl_lo,
            "per_eval_speedup_median": pe_med,
            "per_eval_speedup_upper": pe_up,
            "per_eval_speedup_lower": pe_lo,
            "ess_ratio_median": ess_med,
            "ess_ratio_upper": ess_up,
            "ess_ratio_lower": ess_lo,
            "ess_speedup_median": es_med,
            "ess_speedup_upper": es_up,
            "ess_speedup_lower": es_lo,
            "slowest_event_name": slowest_event_name,
            "slowest_event_bilby_hours": slowest_event_bilby_hours,
            "slowest_event_bilby_days": slowest_event_bilby_hours / 24.0,
            "slowest_event_sampler_hours": slowest_event_sampler_hours,
            "max_speedup_event_name": max_speedup_event_name,
            "max_speedup_event_bilby_hours": max_speedup_event_bilby_hours,
            "max_speedup_event_sampler_hours": max_speedup_event_sampler_hours,
            "max_speedup_event_ratio": max_speedup_event_ratio,
        }
        rows.append(row)

        print(
            f"  {sampler}: N_events={len(events)}, "
            f"speedup={rt_med:.3f}+{rt_up:.3f}{rt_lo:.3f}, "
            f"nl={nl_med:.3f}+{nl_up:.3f}{nl_lo:.3f}, "
            f"per-eval speedup={pe_med:.3f}+{pe_up:.3f}{pe_lo:.3f}, "
            f"ess={ess_med:.3f}+{ess_up:.3f}{ess_lo:.3f}"
        )

    return rows


def compute_waveform_stats(waveform: str, base_dir: Path) -> list[dict]:
    """Compute all-event performance summaries and the XPHM validation counts."""
    print(f"\nProcessing {waveform}...")
    bilby_data = load_bilby_data(waveform, base_dir)
    sampler_data = {
        sampler: load_sampler_data(sampler, run_id, waveform, base_dir)
        for sampler, run_id in SAMPLER_RUN_IDS.items()
    }
    events = get_common_events(sampler_data, bilby_data)
    if not events:
        print("  No common events - skipping")
        return []

    rows = _summary_rows(sampler_data, bilby_data, events)
    if waveform == SEED_VALIDATION_WAVEFORM:
        pairs = pd.read_csv(SEED_PAIR_JSD_FILE)
        for row in rows:
            sampler = row["sampler"]
            passed = seed_validation_passed(sampler, pairs)
            missing = sorted(set(events) - set(passed))
            if missing:
                print(
                    f"  Warning: {sampler}: no Bilby seed pairs for {missing}; keeping existing flags"
                )
            row["n_pass_events"] = sum(
                passed.get(event, sampler_data[sampler].passed.get(event, True)) for event in events
            )
    return rows


def _format_float(value: float) -> str:
    return f"{value:.4f}"


def _metric_triplet(row: dict, metric: str) -> tuple[float, float, float]:
    return (
        row[f"{metric}_median"],
        row[f"{metric}_upper"],
        row[f"{metric}_lower"],
    )


def _int_digit_count(value: float) -> int:
    """Digit count of the integer part after rounding to 2 dp (matches \\rnd)."""
    rounded = Decimal(repr(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return len(str(abs(int(rounded))))


def _hphantom(width: int) -> str:
    return r"\hphantom{" + "0" * width + "}" if width > 0 else ""


def _table_column_widths(
    table_rows: list[tuple[str, dict]],
) -> dict[str, dict[str, int]]:
    """Integer widths for aligning each metric's median column."""
    widths: dict[str, dict[str, int]] = {}
    for metric, _ in TABLE_METRICS:
        digits = {"median": 0}
        for _, row in table_rows:
            values = _metric_triplet(row, metric)
            if not _is_finite_triplet(values):
                continue
            median, _upper, _lower = values
            digits["median"] = max(digits["median"], _int_digit_count(median))
        widths[metric] = digits
    return widths


def _val_macro(waveform: str, sampler: str, metric: str, role: str) -> str:
    return (
        r"\val"
        + WF_MACRO_KEY[waveform]
        + SAMPLER_MACRO_KEY[sampler]
        + METRIC_MACRO_KEY[metric]
        + ROLE_MACRO_KEY[role]
    )


def _npass_macro(waveform: str, sampler: str) -> str:
    return r"\npass" + WF_MACRO_KEY[waveform] + SAMPLER_MACRO_KEY[sampler]


def _event_val_macro(waveform: str, sampler: str, field: str) -> str:
    return (
        r"\val"
        + WF_MACRO_KEY[waveform]
        + SAMPLER_MACRO_KEY[sampler]
        + EVENT_METRIC_MACRO_KEY[field]
    )


def _event_name_macro(waveform: str, sampler: str, field: str) -> str:
    return (
        r"\event"
        + WF_MACRO_KEY[waveform]
        + SAMPLER_MACRO_KEY[sampler]
        + EVENT_NAME_MACRO_KEY[field]
    )


def _escape_tex_event_name(name: str) -> str:
    return name.replace("_", r"\_")


def _cell_macro(table_name: str, waveform: str, sampler: str, metric: str) -> str:
    return (
        r"\cell"
        + TABLE_MACRO_KEY[table_name]
        + WF_MACRO_KEY[waveform]
        + SAMPLER_MACRO_KEY[sampler]
        + METRIC_MACRO_KEY[metric]
    )


def _newcommand(name: str, body: str) -> str:
    return f"\\newcommand{{{name}}}{{{body}}}"


def _select_table_rows(
    rows_by_waveform: dict[str, list[dict]], waveforms: tuple[str, ...]
) -> list[tuple[str, dict]]:
    return [
        (waveform, row)
        for waveform in waveforms
        for row in _sort_rows(rows_by_waveform.get(waveform, []), SAMPLER_ORDER)
    ]


def _best_flags(table_rows: list[tuple[str, dict]]) -> dict[tuple[str, str, str], bool]:
    flags: dict[tuple[str, str, str], bool] = {}

    for metric, direction in TABLE_METRICS:
        raw_values = []
        for waveform, row in table_rows:
            value = row[f"{metric}_median"]
            if np.isfinite(value):
                raw_values.append((waveform, row["sampler"], float(value)))

        if not raw_values:
            continue

        values = [value for _, _, value in raw_values]
        best = max(values) if direction == "max" else min(values)
        for waveform, sampler, value in raw_values:
            if np.isclose(value, best, rtol=0, atol=1e-12):
                flags[(waveform, sampler, metric)] = True

    return flags


def _value_macro_lines(rows_by_waveform: dict[str, list[dict]]) -> list[str]:
    """\\val..."""
    lines: list[str] = []
    for waveform, rows in rows_by_waveform.items():
        if waveform not in WF_MACRO_KEY:
            continue
        for row in rows:
            sampler = row["sampler"]
            if sampler not in SAMPLER_MACRO_KEY:
                continue

            if "n_pass_events" in row:
                lines.append(
                    _newcommand(_npass_macro(waveform, sampler), str(int(row["n_pass_events"])))
                )

            for metric, _ in TABLE_METRICS:
                values = _metric_triplet(row, metric)
                if not _is_finite_triplet(values):
                    continue
                for role, value in zip(("median", "upper", "lower"), values):
                    lines.append(
                        _newcommand(
                            _val_macro(waveform, sampler, metric, role),
                            _format_float(value),
                        )
                    )

            # Event names and timings for the runtime highlights.
            for name_field, hour_fields, ratio_field in (
                (
                    "slowest_event_name",
                    (
                        "slowest_event_bilby_hours",
                        "slowest_event_bilby_days",
                        "slowest_event_sampler_hours",
                    ),
                    None,
                ),
                (
                    "max_speedup_event_name",
                    ("max_speedup_event_bilby_hours", "max_speedup_event_sampler_hours"),
                    "max_speedup_event_ratio",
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
    """\\cell..."""
    lines: list[str] = []
    for waveform, row in table_rows:
        sampler = row["sampler"]

        for metric, _ in TABLE_METRICS:
            values = _metric_triplet(row, metric)
            name = _cell_macro(table_name, waveform, sampler, metric)
            if not _is_finite_triplet(values):
                lines.append(_newcommand(name, r"\text{--}"))
                continue

            median, _upper, _lower = values
            pad_median = _hphantom(widths[metric]["median"] - _int_digit_count(median))
            command = "bestmetric" if flags.get((waveform, sampler, metric), False) else "metric"
            body = (
                f"\\{command}"
                f"{{{pad_median}}}{{{_val_macro(waveform, sampler, metric, 'median')}}}"
                f"{{{_val_macro(waveform, sampler, metric, 'upper')}}}"
                f"{{{_val_macro(waveform, sampler, metric, 'lower')}}}"
            )
            lines.append(_newcommand(name, body))

    return lines


def write_value_macros(rows_by_waveform: dict[str, list[dict]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "% Auto-generated by generate_performance_macros.py. Do not edit by hand.",
        "% \\val.../\\npass... hold raw numbers (for prose, via \\quantity{}{}{} or \\rnd).",
        "% \\cell... hold ready-to-use table-cell content.",
    ]
    lines.extend(_value_macro_lines(rows_by_waveform))

    for table_name, blocks in TABLE_SPECS.items():
        table_rows = _select_table_rows(rows_by_waveform, blocks)
        if not table_rows:
            print(f"No rows for {table_name} - skipping its cell macros")
            continue

        flags = {}
        for waveform in blocks:
            flags.update(_best_flags(_select_table_rows(rows_by_waveform, (waveform,))))
        # Align decimal points across all rows of each table.
        widths = _table_column_widths(table_rows)
        lines.extend(_cell_macro_lines(table_name, table_rows, flags, widths))

    out = out_dir / "performance.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"Saved: {out}")
