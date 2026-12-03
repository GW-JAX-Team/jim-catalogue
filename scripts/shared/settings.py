"""Run selections and validation settings used by the paper."""

import json
import os
from pathlib import Path

from scripts.shared.paths import BASE_DIR, POSTPROCESSING_DIR

CONFIG_FILE = Path(os.environ.get("JIM_CATALOGUE_CONFIG", BASE_DIR / "configs" / "paper.json"))

with CONFIG_FILE.open() as stream:
    PAPER = json.load(stream)

WAVEFORMS = PAPER["waveforms"]
SAMPLER_RUN_IDS = PAPER["sampler_runs"]
BILBY_TIMING_RUN = PAPER["bilby_timing_run"]
# Timing run of one XPHM event repeated with a higher acceptance-walk limit
LONG_WALK_BILBY_RUN = PAPER["long_walk_bilby_run"]
BILBY_SEEDS = tuple(PAPER["bilby_validation_seeds"])
SEED_VALIDATION_WAVEFORM = PAPER["validation_waveform"]
JSD_FLAGGING_THRESHOLD = PAPER["single_reference_jsd_threshold_mbits"]
# Expected false rejections of held-out Bilby runs allowed by the threshold floor
JSD_FLOOR_MAX_FALSE_REJECTIONS = PAPER["jsd_floor_max_false_rejections"]
JSD_NOISE_FACTOR = PAPER["jsd_noise_factor"]
SEED_PAIR_JSD_FILE = POSTPROCESSING_DIR / SEED_VALIDATION_WAVEFORM / "bilby" / "seed_pair_jsd.csv"
# Pair JSDs of each reference ensemble: the main runs and the distance-marginalised repeats
SEED_PAIR_JSD_FILES = {
    "full": SEED_PAIR_JSD_FILE,
    "distmarg": SEED_PAIR_JSD_FILE.with_name("distmarg_seed_pair_jsd.csv"),
}
