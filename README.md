
# Meditation EEG Analysis Pipeline

Code for the manuscript "Methodology for EEG-Based Analysis of Meditation-Induced Brain Activity".

## Processing steps (as described in the paper)

1. 0.3 Hz zero-phase high-pass filter, then 50 Hz and 100 Hz notch filters (Q = 30). No re-referencing or resampling.
2. FastICA artifact removal (ocular, cardiac, muscular).
3. Condition blocks from EDF event markers: eyes-open baseline, eyes-closed baseline, meditation, post-meditation eyes-closed and eyes-open, plus meditation windows Med_P1 to Med_P3. Block edges are trimmed by 5 s.
4. 4 s epochs with 50% overlap and epoch-level artifact rejection.
5. Welch PSD (Hann window) and band power: delta 0.5–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–130 Hz.
6. Statistics on log relative band power: mixed-design ANOVA, post-hoc tests and Benjamini–Hochberg FDR correction.

## Software versions reported in the paper

Python 3.12.6, MNE-Python 1.10.1, NumPy 1.26.4, SciPy 1.11.4, pandas 2.3.0 and scikit-learn.

The code was tested with newer library versions than these. Re-test after installing.

## Setup

    pip install -r requirements.txt

## Test with synthetic data

    pytest test_blocks.py
    python make_sample_edf.py
    python run_pipeline.py --input sample_data --output results

Statistics need at least 3 participants in each of 2 groups.

## Real data

    python list_markers.py FILE.edf
    python run_pipeline.py --input EDF_FOLDER --output NEW_RESULTS_FOLDER
    python statistics_analysis.py NEW_RESULTS_FOLDER/eeg_features.xlsx stats

Always start runs with `run_pipeline.py`. Running the main script directly uses fixed time windows, which does not match the paper.

## Implementation notes

- Marker names and the repeated-block rule are set in `blocks.py`.
- FDR families: one per ANOVA effect, and one each for within-group and between-group post-hoc tests.
- Post-hoc tests are run for all channels, not only after a significant ANOVA.
- Mauchly's test is pooled across groups.
- Regional statistics are not included.

## Not included

- Participant data. The paper states that it is available from the corresponding author on reasonable request, subject to institutional restrictions.
- The paper's synthetic validation scripts.
