"""Runs eeg_extract_v7_ica.py (put it in this folder) with marker-based blocks.
Usage: python run_pipeline.py --input EDF_FOLDER --output NEW_RESULTS_FOLDER"""
import sys
from pathlib import Path

import mne
import pandas as pd

import blocks
import eeg_extract_v7_ica as core

_current = {}
_process, _settings = core.process_file, core.current_settings


def _out_dir():
    return Path(sys.argv[sys.argv.index("--output") + 1])


def plan_segments(total_s, group="Control"):
    segs, report, unmatched = blocks.find_blocks(_current["markers"], total_s)
    folder = _out_dir() / "block_reports"
    folder.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(report)
    df.insert(0, "File", _current["fid"])
    df["Unmatched_markers"] = "; ".join(unmatched)
    df.to_csv(folder / f"{_current['fid']}.csv", index=False)
    return segs


def process_file(path, fid, group):
    raw = mne.io.read_raw_edf(str(path), preload=False, verbose=False)
    _current.update(fid=fid, markers=[(a["onset"], str(a["description"]))
                                      for a in raw.annotations])
    raw.close()
    return _process(path, fid, group)


def current_settings():
    return dict(_settings(), SEGMENTATION="event markers", MARKERS=blocks.MARKERS,
                ARTIFACT=blocks.ARTIFACT, TRIM_S=blocks.TRIM_S,
                MIN_BLOCK_S=blocks.MIN_BLOCK_S, MIN_COVER=blocks.MIN_COVER)


core.plan_segments, core.process_file = plan_segments, process_file
core.current_settings = current_settings
core.MED_END, core.PRE_END = 0, 0      # fixed time windows are not used
core.MEDITATOR_EXTRA_WINDOWS = []

if __name__ == "__main__":
    if "--output" not in sys.argv or "--input" not in sys.argv:
        sys.exit(__doc__)
    core.main()
