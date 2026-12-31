"""Usage: python list_markers.py FILE.edf  (check output for personal details)"""
import sys

import mne

from blocks import kind_of

for a in mne.io.read_raw_edf(sys.argv[1], preload=False, verbose=False).annotations:
    print(round(a["onset"], 1), a["description"], "->", kind_of(str(a["description"])))
