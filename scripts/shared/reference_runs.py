#!/usr/bin/env python3
"""Load the paper reference ensemble and compare inference configurations."""

import os

from scripts.shared.paths import BASE_DIR, comparison_directory, run_directory
from scripts.shared.settings import BILBY_SEEDS, BILBY_TIMING_RUN

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib

import h5py
import numpy as np
import pandas as pd
from bilby.gw.result import CBCResult

from scripts.shared.comparison import (
    JSD_N_SAMPLES,
    JSD_N_TESTS,
    JSD_SEED,
    JSD_XSTEPS,
    calculate_js_divergence,
    get_common_params,
    get_param_mapping,
    load_bilby,
)
from scripts.shared.kde import DEFAULT_UNBOUNDED_OVERRIDE
from scripts.shared.settings import SAMPLER_RUN_IDS, SEED_PAIR_JSD_FILE

WAVEFORM = "IMRPhenomXPHM"
REFERENCE_SEED = BILBY_SEEDS[0]
SEEDS = BILBY_SEEDS
# Samplers with fewer posterior samples than JSD_N_SAMPLES on some events.
MATCHED_N_SAMPLERS = ("blackjax-ns-aw", "blackjax-nss")
CONTROL_SAMPLER = "blackjax-ns-aw"
CONTROL_TOLERANCE = 1e-7  # mbits

OUTPUT = SEED_PAIR_JSD_FILE
CACHE_DIR = SEED_PAIR_JSD_FILE.parent / "seed_pair_jsd_cache"

# Dynesty settings that define the inference; must equal the selected baseline run.
INFERENCE_SETTINGS = (
    "nlive",
    "bound",
    "sample",
    "update_interval",
    "queue_size",
    "walks",
    "facc",
    "dlogz",
    "periodic",
    "reflective",
    "enlarge",
    "bootstrap",
    "add_live",
    "maxiter",
    "maxcall",
    "logl_max",
    "first_update",
    "slices",
    "ncdim",
    "blob",
    "use_pool",
)
# bilby_pipe arguments allowed to differ from the selected baseline run: the seed, where the run is written
# and how its jobs were submitted. Distance-marginalised runs keep a copy of the same lookup table
# (it depends only on the distance prior, which check_run compares) in their own run directory.
RUN_ARGUMENTS = {
    "ini",
    "outdir",
    "distance_marginalization_lookup_table",
    "sampling_seed",
    "submit",
    "scheduler_args",
    "scheduler_analysis_time",
}


# Reference ensembles: the main runs and the repeats with distance marginalisation (a subset of events).
REFERENCE_PREFIXES = {"full": "", "distmarg": "distmarg_"}


def run_dir(event, seed, waveform=WAVEFORM, base_dir=BASE_DIR, run_id=None, reference="full"):
    run_id = run_id or f"{REFERENCE_PREFIXES[reference]}seed_{seed}"
    return run_directory(waveform, "bilby", run_id, base_dir) / event


def result_file(event, seed, waveform=WAVEFORM, base_dir=BASE_DIR, run_id=None, reference="full"):
    """The run's result file, or None if the run has not finished."""
    directory = run_dir(event, seed, waveform, base_dir, run_id, reference)
    if not list((directory / "final_result").glob("*.hdf5")):
        return None
    files = list((directory / "result").glob("*_result.hdf5"))
    return files[0] if len(files) == 1 else None


def evidence_file(event, seed, waveform=WAVEFORM, base_dir=BASE_DIR, run_id=None, reference="full"):
    """The run's final result file, or its result file when it has none."""
    directory = run_dir(event, seed, waveform, base_dir, run_id, reference)
    files = sorted((directory / "final_result").glob("*.hdf5")) or sorted(
        (directory / "result").glob("*_result.hdf5")
    )
    if len(files) != 1:
        raise RuntimeError(f"{event} seed {seed}: expected one result file, found {files}")
    return files[0]


def reference_evidence(events):
    """Evidence and reported uncertainty from the run selected for performance comparisons."""
    rows = []
    for event in events:
        with h5py.File(evidence_file(event, REFERENCE_SEED, run_id=BILBY_TIMING_RUN), "r") as f:
            rows.append(
                {
                    "event": event,
                    "ln_b": float(f["log_bayes_factor"][()]),
                    "ln_b_err": float(f["log_evidence_err"][()]),
                }
            )
    return pd.DataFrame(rows).set_index("event")


def mean_log_likelihood(event):
    """Posterior mean log-likelihood ratio from the selected reference run."""
    with h5py.File(evidence_file(event, REFERENCE_SEED, run_id=BILBY_TIMING_RUN), "r") as f:
        return float(f["posterior"]["log_likelihood"][()].mean())


def comparable(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value).tolist()
    return value.item() if isinstance(value, np.generic) else value


def check_run(result, reference, seed):
    """Raise unless the run repeats the selected baseline analysis with only its seed changed."""
    problems = [
        key
        for key in INFERENCE_SETTINGS
        if comparable(result.sampler_kwargs[key]) != comparable(reference.sampler_kwargs[key])
    ]
    if result.sampler_kwargs["seed"] != seed:
        problems.append(f"seed {result.sampler_kwargs['seed']}")
    if list(result.search_parameter_keys) != list(reference.search_parameter_keys):
        problems.append("search parameters")
    if set(result.priors) != set(reference.priors) or any(
        repr(result.priors[key]) != repr(reference.priors[key]) for key in reference.priors
    ):
        problems.append("priors")
    args, reference_args = (
        result.meta_data["command_line_args"],
        reference.meta_data["command_line_args"],
    )
    problems += [
        key
        for key in set(args) | set(reference_args)
        if key not in RUN_ARGUMENTS and repr(args.get(key)) != repr(reference_args.get(key))
    ]
    if problems:
        raise RuntimeError(f"seed {seed} differs from the selected baseline in: {problems}")


def event_rng(event):
    """The per-event RNG of plot_jim.py, fresh for every comparison."""
    event_seed = int(hashlib.sha256(event.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(np.random.SeedSequence([JSD_SEED, event_seed]))


def jsd(reference, candidate, mapping, priors, event, n_samples):
    """JSDs of a candidate (Jim parameter names) against a reference (Bilby names)."""
    common = get_common_params(candidate, reference, mapping)
    if len(common) != 15:
        raise RuntimeError(f"{event}: expected 15 common parameters, found {len(common)}")
    return calculate_js_divergence(
        reference,
        candidate,
        common,
        mapping,
        priors,
        event_rng(event),
        n_tests=JSD_N_TESTS,
        n_samples=n_samples,
        xsteps=JSD_XSTEPS,
        unbounded_override=DEFAULT_UNBOUNDED_OVERRIDE,
    )


def sampler_jsd_table(sampler):
    path = comparison_directory(WAVEFORM, sampler, SAMPLER_RUN_IDS[sampler]) / "js_divergences.csv"
    return pd.read_csv(path).set_index("event")


def sample_sizes(events):
    """{event: {n_label: n}} with the default n and each matched-n sampler's n_eff."""
    sizes = {event: {"default": JSD_N_SAMPLES} for event in events}
    for sampler in MATCHED_N_SAMPLERS:
        table = sampler_jsd_table(sampler)
        n_eff = table[[c for c in table.columns if c.endswith("_n_eff")]].min(axis=1)
        for event in events:
            sizes[event][sampler] = int(n_eff[event])
    return sizes


def load_runs(event, seeds=SEEDS, waveform=WAVEFORM, base_dir=BASE_DIR, reference="full"):
    """Posterior samples of the five runs, plus the selected baseline priors and parameter
    mapping.
    """
    baseline_seed = seeds[0]
    baseline = CBCResult.from_hdf5(
        str(result_file(event, baseline_seed, waveform, base_dir, reference=reference))
    )
    runs = {}
    for seed in seeds:
        path = result_file(event, seed, waveform, base_dir, reference=reference)
        if seed != baseline_seed:
            check_run(CBCResult.from_hdf5(str(path)), baseline, seed)
        df, time_reference, reference_frame, priors = load_bilby(path)
        runs[seed] = {column: df[column].to_numpy() for column in df.columns}
        if seed == baseline_seed:
            reference_priors = priors
            mapping = get_param_mapping(time_reference, reference_frame)
    return runs, reference_priors, mapping
