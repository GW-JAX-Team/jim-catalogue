"""Generate the paper performance TeX files."""

import argparse
from pathlib import Path

from scripts.shared.paths import BASE_DIR, TABLES_DIR
from scripts.shared.performance import (
    TABLE_WAVEFORMS,
    compute_waveform_stats,
    write_value_macros,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-waveform per-sampler summary stats and write TeX value macros."
    )
    parser.add_argument(
        "-w",
        "--waveforms",
        nargs="+",
        metavar="WAVEFORM",
        default=TABLE_WAVEFORMS,
        help="Waveforms to process (default: waveforms used by the paper tables)",
    )
    parser.add_argument(
        "--tex-dir",
        type=Path,
        default=TABLES_DIR,
        help="Directory for the generated performance.tex (default: outdir/postprocessing/tables)",
    )
    args = parser.parse_args()

    base_dir = BASE_DIR
    rows_by_waveform: dict[str, list[dict]] = {}

    for wf in args.waveforms:
        rows = compute_waveform_stats(wf, base_dir)
        if not rows:
            continue

        rows_by_waveform[wf] = rows

    if rows_by_waveform:
        write_value_macros(rows_by_waveform, args.tex_dir)


if __name__ == "__main__":
    main()
