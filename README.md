

## Setup1. `pip install -r requirements.txt`

## Test with synthetic data
    pytest test_blocks.py
    python make_sample_edf.py
    python run_pipeline.py --input sample_data --output results
    (statistics need at least 3 participants in each of 2 groups)

## Real data
    python list_markers.py FILE.edf
    python run_pipeline.py --input EDF_FOLDER --output NEW_RESULTS_FOLDER
    python statistics_analysis.py NEW_RESULTS_FOLDER/eeg_features.xlsx stats

Always start runs with `run_pipeline.py`. Running the main script directly uses fixed time windows.

- Marker names and the repeated-block rule in `blocks.py`.
- FDR families: one per ANOVA effect; one each for within and between post-hoc tests.
- Post-hoc tests are run for all channels, not only after a significant ANOVA.
- Mauchly's test is pooled across groups. Regional statistics are not included.
- The paper's synthetic validation scripts are NOT included; add your originals.

Participant data are not included.
Tested with newer library versions than the pins above; re-test after installing.
