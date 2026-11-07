"""Repository paths and the common analysis-run layout."""

import os
from pathlib import Path

BASE_DIR = Path(os.environ.get("JIM_CATALOGUE_ROOT", Path(__file__).resolve().parents[2])).resolve()
POSTPROCESSING_DIR = BASE_DIR / "outdir" / "postprocessing"
PAPER_PLOTS_DIR = BASE_DIR / "plots" / "paper"
TABLES_DIR = POSTPROCESSING_DIR / "tables"


def run_directory(waveform: str, sampler: str, run_id: str, base_dir: Path = BASE_DIR) -> Path:
    return Path(base_dir) / "outdir" / waveform / sampler / run_id


def comparison_directory(
    waveform: str, sampler: str, run_id: str, base_dir: Path = BASE_DIR
) -> Path:
    return Path(base_dir) / "outdir" / "postprocessing" / waveform / sampler / run_id
