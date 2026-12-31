"""Writes a SYNTHETIC recording with markers (random noise plus alpha; not real EEG)."""
from pathlib import Path

import mne
import numpy as np

ch = "Fp1 Fp2 F3 F4 F7 F8 Fz C3 C4 Cz P3 P4 Pz T3 T4 T5 T6 O1 O2".split()
fs, secs = 512, 1500
rng = np.random.default_rng(1)
t = np.arange(fs * secs) / fs
data = (rng.normal(0, 8, (len(ch), t.size)) + 10 * np.sin(2 * np.pi * 10 * t)) * 1e-6
raw = mne.io.RawArray(data, mne.create_info(ch, fs, "eeg"), verbose=False)
raw.set_annotations(mne.Annotations(
    [0, 90, 180, 1200, 1290, 1380], [0] * 6,
    ["Eyes Open", "Eyes Closed", "Meditation Start", "Meditation End",
     "Eyes Closed", "Eyes Open"]))
Path("sample_data").mkdir(exist_ok=True)
mne.export.export_raw("sample_data/C01.edf", raw, overwrite=True)
