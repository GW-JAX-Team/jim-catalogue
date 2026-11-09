#!/usr/bin/env python3
"""Calculate catalogue validation, evidence summaries, and supporting diagnostics."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.shared.comparison import (
    JSD_N_SAMPLES,
    JSD_N_TESTS,
    JSD_XSTEPS,
    calculate_js_divergence,
    load_jim,
)
from scripts.shared.kde import DEFAULT_UNBOUNDED_OVERRIDE
from scripts.shared.paths import BASE_DIR
from scripts.shared.performance import SAMPLER_MACRO_KEY, _escape_tex_event_name, _newcommand
from scripts.shared.plot_style import PARAM_LABELS, SAMPLER_NAMES
from scripts.shared.reference_runs import (
    REFERENCE_SEED,
    SEEDS,
    event_rng,
    load_runs,
    mean_log_likelihood,
    seed_evidence,
)
from scripts.shared.results import load_bilby_data, load_sampler_data
from scripts.shared.settings import (
    JSD_FIXED_PERCENTILE,
    JSD_NOISE_FACTOR,
    SAMPLER_RUN_IDS,
    SEED_PAIR_JSD_FILE,
    SEED_VALIDATION_WAVEFORM,
)
from scripts.shared.validation import (
    any_seed_pass,
    load_seed_jsds,
    seed_fixed_threshold,
    seed_noise_thresholds,
    seed_validation,
    seed_validation_passed,
)

WAVEFORM = SEED_VALIDATION_WAVEFORM
SAMPLERS = ("blackjax-ns-aw", "blackjax-nss", "flowmc", "blackjax-smc")
EVIDENCE_SAMPLERS = ("blackjax-ns-aw", "blackjax-nss", "blackjax-smc")
N_LABEL_MACRO_KEY = {"default": "Default", "blackjax-ns-aw": "NsAw", "blackjax-nss": "Nss"}
# Labels for the event-specific parameter names of the pair table.
RAW_PARAM_LABELS = {
    "azimuth": r"$\epsilon$",
    "zenith": r"$\kappa$",
    "ra": r"$\alpha$",
    "dec": r"$\delta$",
    "geocent_time": r"$t_c$",
    "H1_time": r"$t_\mathrm{H1}$",
    "L1_time": r"$t_\mathrm{L1}$",
    "V1_time": r"$t_\mathrm{V1}$",
}


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _n_label(sampler: str) -> str:
    return sampler if sampler in N_LABEL_MACRO_KEY else "default"


def _nested(series: pd.Series) -> dict:
    """{event: {parameter: value}} from a Series indexed by (event, parameter)."""
    return {event: values.droplevel(0).to_dict() for event, values in series.groupby(level=0)}


def held_out_pass(
    pairs: pd.DataFrame, n_label: str, percentile: float = JSD_FIXED_PERCENTILE
) -> pd.Series:
    """Check each held-out Bilby run against the other four, with thresholds from their pairs."""
    p = pairs[pairs.n_label == n_label]
    results = {}
    for seed in SEEDS:
        rest = p[(p.seed_a != seed) & (p.seed_b != seed)]
        noise = rest.groupby(["event", "parameter"]).jsd_mbits.max()
        x = float(np.percentile(rest.jsd_mbits, percentile))
        trials = {}
        for other in SEEDS:
            if other != seed:
                pair = p[(p.seed_a == min(seed, other)) & (p.seed_b == max(seed, other))]
                trials[other] = _nested(pair.set_index(["event", "parameter"]).jsd_mbits)
        for event, (passed, *_) in any_seed_pass(
            trials, _nested(noise), x, JSD_NOISE_FACTOR
        ).items():
            results[(seed, event)] = passed
    return pd.Series(results)


def validation(pairs: pd.DataFrame, events: list) -> tuple[dict, list]:
    """Per sampler: (X, {event: (passed, closest seed, worst, ratio)}); and the failure rows,
    against each failing event's closest seed.
    """
    raw_names = (
        pairs.drop_duplicates(["event", "parameter"])
        .set_index(["event", "parameter"])
        .parameter_raw
    )
    by_sampler, failures = {}, []
    for sampler in SAMPLERS:
        seed_jsds = load_seed_jsds(sampler)
        missing = sorted(set(events) - set(seed_jsds[REFERENCE_SEED]))
        if missing:
            raise RuntimeError(
                f"{sampler}: no sampler-vs-seed JSDs for {missing}; rerun sampler_seed_jsd.py"
            )
        noise = seed_noise_thresholds(pairs, sampler)
        x = seed_fixed_threshold(pairs, sampler)
        results = {e: r for e, r in seed_validation(sampler, pairs).items() if e in events}
        by_sampler[sampler] = (x, results)
        for event, (passed, seed, _, _) in results.items():
            if passed:
                continue
            bad = []
            for param, value in seed_jsds[seed][event].items():
                threshold = max(x, JSD_NOISE_FACTOR * noise[event][param])
                if value > threshold:
                    bad.append(
                        dict(
                            parameter=param,
                            raw=raw_names[(event, param)],
                            jsd=value,
                            noise=noise[event][param],
                            threshold=threshold,
                            ratio=value / threshold,
                            binding="X" if threshold == x else "kN",
                        )
                    )
            bad.sort(key=lambda b: b["ratio"], reverse=True)
            failures.append(dict(sampler=sampler, event=event, seed=seed, params=bad))
    return by_sampler, failures


def bilby_evidence(events: list) -> pd.DataFrame:
    """bilby_seed_jsd.seed_evidence, checked against load_bilby_data for the selected baseline."""
    table = seed_evidence(events)

    reference = load_bilby_data(WAVEFORM, BASE_DIR).log_evidence
    baseline = table[table.seed == REFERENCE_SEED].set_index("event").ln_b
    worst = max(abs(baseline[e] - reference[e]) for e in events)
    if worst > 1e-8:
        raise RuntimeError(
            f"selected baseline log_bayes_factor differs from load_bilby_data by up to {worst}"
        )
    print(f"Selected baseline ln B agrees with load_bilby_data to {worst:.1e}")
    return table


def smc_first_step(event: str) -> float:
    path = (
        BASE_DIR
        / "outdir"
        / WAVEFORM
        / "blackjax-smc"
        / SAMPLER_RUN_IDS["blackjax-smc"]
        / event
        / "smc_diagnostics.csv"
    )
    temperatures = pd.read_csv(path).temperature
    return float(temperatures[temperatures > 0].iloc[0])


def smc_first_step_table(events: list) -> pd.DataFrame:
    """SMC offset from the five-run mean ln Z and first-step size beta_1 <ln L>, for the events
    within the validation criterion."""
    sampler = "blackjax-smc"
    passed = seed_validation_passed(sampler, pd.read_csv(SEED_PAIR_JSD_FILE))
    events = [e for e in events if passed[e]]
    reference = bilby_evidence(events).groupby("event").ln_b.mean()
    data = load_sampler_data(sampler, SAMPLER_RUN_IDS[sampler], WAVEFORM, BASE_DIR)
    return pd.DataFrame(
        {
            "first_step": [smc_first_step(e) * mean_log_likelihood(e) for e in events],
            "offset": [data.log_evidence[e] - reference[e] for e in events],
        },
        index=events,
    )


def evidence_lines(events: list) -> list[str]:
    bilby = bilby_evidence(events).groupby("event")
    mean, scatter = bilby.ln_b.mean(), bilby.ln_b.std(ddof=1)
    reported = bilby.ln_b_err.mean()
    lines = [
        _newcommand(r"\valBilbyLogzReportedErrMedian", _fmt(reported.median())),
        _newcommand(r"\valBilbyLogzSeedStdMedian", _fmt(scatter.median())),
        _newcommand(r"\valBilbyLogzScatterToReportedMedian", _fmt((scatter / reported).median())),
    ]
    for sampler in EVIDENCE_SAMPLERS:
        data = load_sampler_data(sampler, SAMPLER_RUN_IDS[sampler], WAVEFORM, BASE_DIR)
        have = [e for e in events if e in data.log_evidence]
        if len(have) != len(events):
            print(f"  Warning: {sampler}: no logZ for {sorted(set(events) - set(have))}")
        offset = pd.Series({e: data.log_evidence[e] - mean[e] for e in have})
        median, q25, q75 = offset.median(), offset.quantile(0.25), offset.quantile(0.75)
        prefix = r"\valXphm" + SAMPLER_MACRO_KEY[sampler] + "LogzOffset"
        lines += [
            _newcommand(prefix + "Median", _fmt(median)),
            _newcommand(prefix + "Upper", _fmt(q75 - median)),
            _newcommand(prefix + "Lower", _fmt(q25 - median)),
        ]
        err = pd.Series({e: data.log_evidence_err[e] for e in have})
        within = (offset.abs() <= 3 * reported[offset.index]).mean()
        key = SAMPLER_MACRO_KEY[sampler]
        lines += [
            _newcommand(rf"\valXphm{key}LogzWithinThreeSigmaPercent", _fmt(100 * within)),
            _newcommand(
                rf"\valXphm{key}LogzErrToBilbyErrMedian", _fmt((err / reported[err.index]).median())
            ),
            _newcommand(rf"\valXphm{key}LogzFracNegative", _fmt(100 * (offset < 0).mean())),
        ]
        if sampler == "blackjax-smc":
            steps = smc_first_step_table(have)
            quartile = pd.qcut(steps.first_step, 4, labels=False)
            lines += [
                _newcommand(r"\valXphmSmcLogzOffsetMinAbs", _fmt(abs(offset.min()))),
                _newcommand(
                    r"\valXphmSmcLogzFirstStepSpearman",
                    _fmt(spearmanr(steps.offset, steps.first_step).statistic),
                ),
                _newcommand(
                    r"\valXphmSmcLogzOffsetFirstStepLowQuartile",
                    _fmt(steps.offset[quartile == 0].median()),
                ),
                _newcommand(
                    r"\valXphmSmcLogzOffsetFirstStepHighQuartile",
                    _fmt(steps.offset[quartile == 3].median()),
                ),
            ]
    return lines


def failure_group_lines(failures: list) -> list[str]:
    """Counts for the diagnostic groups discussed separately in the main text."""
    groups = (
        ("blackjax-nss", {"GW231123_135430"}, "NssOtherNFail"),
        (
            "blackjax-smc",
            {"GW231123_135430", "GW191103_012549", "GW200202_154313"},
            "SmcOtherNFail",
        ),
    )
    lines = []
    for sampler, separate, suffix in groups:
        events = {f["event"] for f in failures if f["sampler"] == sampler}
        lines.append(_newcommand(r"\valXphm" + suffix, str(len(events - separate))))
    time_only = sum(
        f["sampler"] == "flowmc" and {p["parameter"] for p in f["params"]} == {"time"}
        for f in failures
    )
    lines.append(_newcommand(r"\valXphmFlowmcTimeOnlyNFail", str(time_only)))
    other_flowmc = sum(
        f["sampler"] == "flowmc"
        and f["event"] not in {"GW191103_012549", "GW200202_154313"}
        and {p["parameter"] for p in f["params"]} != {"time"}
        for f in failures
    )
    lines.append(_newcommand(r"\valXphmFlowmcOtherNFail", str(other_flowmc)))
    return lines


def failure_diagnostic_lines(failures: list) -> tuple[list[str], list[dict]]:
    """Calculate sample-removal and likelihood diagnostics from saved posteriors."""
    lines, rows = [], []
    references = {}

    def reference(event):
        if event not in references:
            references[event] = load_runs(event)
        return references[event]

    def samples(sampler, event):
        path = (
            BASE_DIR
            / "outdir"
            / WAVEFORM
            / sampler
            / SAMPLER_RUN_IDS[sampler]
            / event
            / "samples.csv"
        )
        return load_jim(path)

    def marginal_jsd(event, seed, candidate, jim_parameter, n):
        runs, priors, mapping = reference(event)
        parameter = mapping[jim_parameter]
        result = calculate_js_divergence(
            runs[seed],
            candidate,
            [parameter],
            mapping,
            priors,
            event_rng(event),
            n_tests=JSD_N_TESTS,
            n_samples=n,
            xsteps=JSD_XSTEPS,
            unbounded_override=DEFAULT_UNBOUNDED_OVERRIDE,
        )
        return result[parameter].median

    time_failures = [
        f
        for f in failures
        if f["sampler"] == "flowmc" and {p["parameter"] for p in f["params"]} == {"time"}
    ]
    fractions, outlier_counts, trimmed_jsds = [], [], []
    for failure in time_failures:
        event, seed = failure["event"], failure["seed"]
        runs, _, mapping = reference(event)
        key = "t_c" if "t_c" in mapping else "t_det"
        times = np.concatenate([r[mapping[key]] for r in runs.values()])
        logls = np.concatenate([r["logL"] for r in runs.values()])
        q25, q75 = np.quantile(times, [0.25, 0.75])
        iqr = q75 - q25
        candidate = samples("flowmc", event)
        low = candidate["logL"] < logls.min()
        masks = [
            (low & ((candidate[key] < q25 - k * iqr) | (candidate[key] > q75 + k * iqr)))
            for k in (5, 10, 20)
        ]
        if not all(np.array_equal(masks[1], m) for m in masks):
            raise RuntimeError(f"{event}: time-outlier cut is not stable over 5–20 IQRs")
        out = masks[1]
        if not out.any() or out.all():
            raise RuntimeError(f"{event}: expected a small distant-sample population")
        trimmed = {key: values[~out] for key, values in candidate.items()}
        before = marginal_jsd(event, seed, candidate, key, JSD_N_SAMPLES)
        after = marginal_jsd(event, seed, trimmed, key, JSD_N_SAMPLES)
        percent = 100 * out.mean()
        rows.append(
            dict(
                diagnostic="time_outliers",
                event=event,
                sampler="flowmc",
                seed=seed,
                n=len(out),
                n_outliers=int(out.sum()),
                outlier_percent=percent,
                reference_time_iqr=iqr,
                reference_logl_min=logls.min(),
                outlier_logl_max=candidate["logL"][out].max(),
                jsd_before_mbits=before,
                jsd_after_mbits=after,
            )
        )
        fractions.append(percent)
        outlier_counts.append(int(out.sum()))
        trimmed_jsds.append(after)
        print(
            f"  {event}: {percent:.2f}% distant time samples; diagnostic JSD {before:.2f} -> {after:.2f} mbits"
        )
    lines += [
        _newcommand(r"\valXphmFlowmcTimeOutlierMaxPercent", _fmt(max(fractions))),
        _newcommand(r"\valXphmFlowmcTimeOutlierMaxCount", str(max(outlier_counts))),
        _newcommand(r"\valXphmFlowmcTrimmedTimeJsdMax", _fmt(max(trimmed_jsds))),
    ]

    for event in ("GW191103_012549", "GW200202_154313"):
        runs, _, _ = reference(event)
        logls = np.concatenate([r["logL"] for r in runs.values()])
        cutoff = np.percentile(logls, 0.5)
        for sampler in ("flowmc", "blackjax-smc"):
            candidate = samples(sampler, event)
            rows.append(
                dict(
                    diagnostic="low_likelihood",
                    event=event,
                    sampler=sampler,
                    reference_logl_percentile=0.5,
                    reference_logl_cutoff=cutoff,
                    fraction_below_cutoff=(candidate["logL"] < cutoff).mean(),
                    logl_median=np.median(candidate["logL"]),
                    logl_max=candidate["logL"].max(),
                )
            )

    event = "GW231123_135430"
    runs, _, _ = reference(event)
    for sampler, run, candidate, distance_key in [
        ("bilby", seed, runs[seed], "luminosity_distance") for seed in SEEDS
    ] + [(sampler, "", samples(sampler, event), "d_L") for sampler in SAMPLERS]:
        for cutoff in (1500, 2000, 2500):
            rows.append(
                dict(
                    diagnostic="distance_region",
                    event=event,
                    sampler=sampler,
                    seed=run,
                    distance_cut_mpc=cutoff,
                    fraction_below_cutoff=(candidate[distance_key] < cutoff).mean(),
                    logl_median=np.median(candidate["logL"]),
                    logl_max=candidate["logL"].max(),
                )
            )
    return lines, rows


def criterion_lines(pairs: pd.DataFrame, events: list, by_sampler: dict) -> list[str]:
    lines = [
        _newcommand(r"\valValidationPercentile", f"{JSD_FIXED_PERCENTILE:g}"),
        _newcommand(r"\valValidationNoiseFactor", f"{JSD_NOISE_FACTOR:g}"),
    ]
    for n_label, key in N_LABEL_MACRO_KEY.items():
        lines.append(
            _newcommand(r"\valValidationFloor" + key, _fmt(seed_fixed_threshold(pairs, n_label)))
        )

    floors = [seed_fixed_threshold(pairs, label) for label in N_LABEL_MACRO_KEY]
    lines += [
        _newcommand(r"\valValidationFloorMin", _fmt(min(floors))),
        _newcommand(r"\valValidationFloorMax", _fmt(max(floors))),
    ]

    ideal = {n_label: held_out_pass(pairs, n_label) for n_label in N_LABEL_MACRO_KEY}
    lines.append(_newcommand(r"\valValidationIdealTrials", str(len(ideal["default"]))))
    for n_label, key in N_LABEL_MACRO_KEY.items():
        suffix = "" if n_label == "default" else key
        lines.append(
            _newcommand(
                r"\valValidationIdealPassPercent" + suffix, _fmt(100 * ideal[n_label].mean())
            )
        )
    lines.append(
        _newcommand(
            r"\valValidationIdealExpectedFailures",
            _fmt((1 - ideal["default"].mean()) * len(events)),
        )
    )

    default = pairs[pairs.n_label == "default"]
    pair_max = default.groupby(["event", "seed_a", "seed_b"]).jsd_mbits.max()
    half_width = (pairs.jsd_upper + pairs.jsd_lower) / 2
    lines += [
        _newcommand(r"\valBilbyPairJsdMedian", _fmt(default.jsd_mbits.median())),
        _newcommand(r"\valBilbyPairJsdMax", _fmt(default.jsd_mbits.max())),
        _newcommand(r"\valBilbyPairPercentAboveTwo", _fmt(100 * (pair_max > 2).mean())),
        _newcommand(
            r"\valBilbyEventsAboveHundred",
            str(pair_max[pair_max > 100].index.get_level_values("event").nunique()),
        ),
        _newcommand(
            r"\valJsdSubsampleErrorDefault", _fmt(half_width[pairs.n_label == "default"].median())
        ),
        _newcommand(
            r"\valJsdSubsampleErrorSmallN", _fmt(half_width[pairs.n_label != "default"].median())
        ),
        _newcommand(
            r"\valJsdPairScatterDefault",
            _fmt(default.groupby(["event", "parameter"]).jsd_mbits.std(ddof=1).median()),
        ),
    ]

    for sampler in SAMPLERS:
        n_fail = sum(not result[0] for result in by_sampler[sampler][1].values())
        lines.append(_newcommand(r"\valXphm" + SAMPLER_MACRO_KEY[sampler] + "NFail", str(n_fail)))

    return lines


def failure_table(failures: list) -> list[str]:
    lines = [
        "% Auto-generated by generate_validation_macros.py. Do not edit by hand.",
        "% Columns: sampler & event & failing parameters, JSD / threshold [mbits] & largest ratio "
        "& threshold term of the worst parameter",
    ]
    order = {sampler: i for i, sampler in enumerate(SAMPLERS)}
    for failure in sorted(failures, key=lambda f: (order[f["sampler"]], -f["params"][0]["ratio"])):
        params = ", ".join(
            f"{RAW_PARAM_LABELS.get(p['raw'], PARAM_LABELS[p['parameter']])} "
            f"({p['jsd']:.0f}/{p['threshold']:.0f})"
            for p in failure["params"]
        )
        worst = failure["params"][0]
        binding = "$X$" if worst["binding"] == "X" else ("$N$" if JSD_NOISE_FACTOR == 1 else "$kN$")
        lines.append(
            f"{SAMPLER_NAMES[failure['sampler']]} & {_escape_tex_event_name(failure['event'])} & "
            f"{params} & {worst['ratio']:.2f} & {binding} \\\\"
        )
    return lines
