"""
EEG band-power extraction  -  VERSION v7-ica  -  FULLY AUTOMATIC BATCH (with ICA)

WHAT YOU DO
  Run the script. Choose ONE folder that contains your EDF files (sub-folders are
  searched too) and ONE NEW/EMPTY folder where results should be saved. That is all.

WHAT IT DOES BY ITSELF
  * Finds every .edf file (skips *ICA_cleaned* copies) and processes them ONE BY ONE.
  * One bad file can NEVER stop the batch: the error is logged, the file is skipped,
    and the next file starts. Failed files are retried on the next run.
  * Participant ID (C01 / K12 / S05) is read from the file name or the parent folder
    name. Group: C = Control, K = Kriya_Meditator, S = Sadh_Meditator.
  * Day 2 recordings ("Day2" in the file/folder name) go to separate *_Day2 sheets.
    A second file for the same person and same day goes to *_Extra sheets.
  * Zero-phase filtering (0.3 Hz high-pass, 50/100 Hz notch) with padding so there are
    no edge artifacts at the segment boundaries.
  * NEW - ICA ARTIFACT REMOVAL (once per file, applied to every segment):
        eye (EOG), heart (ECG) and muscle (EMG) components are found automatically
        and removed, so that only EEG remains. Details in the ICA section below.
  * Automatic artifact rejection per channel on 4-s epochs (after ICA). Noisy channels
    are NOT blanked: their cleanest epochs are used and they are flagged LOW_QUALITY.
  * Saves a checkpoint and updates the Excel after every file. If the PC stops, run again
    with the same folders: finished files are skipped.
  * Low memory: one channel at a time is read from disk (ICA segments: all channels as
    float32, one segment at a time).

ICA (what happens inside each file)
  1. About ICA_FIT_SECONDS (10 min) of data is sampled in 60-s chunks spread over the
     WHOLE recording (so Pre, Med and Post all contribute), filtered 1-45 Hz.
     Gross jumps (> ICA_GROSS_UV) are left out of the fit. Flat channels are left out.
  2. ICA is fitted on the EEG channels (the EOG / ECG / EMG channels are never fitted).
  3. Every component is tested:
        EOG  - correlates with the E1 / E2 (EOG) channel(s); if the file has no EOG
               channel, a frontal (Fp1/Fp2) low-frequency component is used instead.
        ECG  - correlates with the ECG channel if present; otherwise a spiky,
               regularly repeating (heart-rate) component.
        EMG  - mostly 30-45 Hz power (and correlates with the chin EMG channel if present).
  4. ALL components flagged as EOG / ECG / EMG are removed (at most half of all
     components, strongest first). The cleaned signal is then used for band power.
  5. Everything is written to the sheets ICA_Summary (one row per file) and
     ICA_Components (one row per component: scores, flag, removed yes/no).
  If ICA fails for a file, the file is still processed WITHOUT ICA and this is shown in
  the Checks and ICA_Summary sheets (set ICA_REQUIRED = True to skip such files instead).
  Channel names are recognised by name: E1/E2/EOG/LOC/ROC = eye, ECG/EKG = heart,
  EMG/chin = muscle. Edit ref_kind() if yours are named differently.

OUTPUT FOLDER CONTAINS
  eeg_features.xlsx   Summary, Lobe, Hemisphere, Channel (+ _Day2 / _Extra versions),
                      Segments_Used, Rejection, ICA_Summary, ICA_Components, Settings, Checks
  eeg_run_log.txt     full log of everything that happened (errors included)
  eeg_checkpoint.pkl  resume file (do not delete unless you want to start over)

SEGMENTS (time from the start of the recording; no event markers are used)
  Pre  = 0-900 s | Med = 900-1800 s | Post = 1800 s - end of recording   (everyone)
  Meditators only (if the recording is long enough to contain the whole window):
  Min30_45 = 1800-2700 s | Min45_60 = 2700-3600 s.   Blank = recording too short.
  (These two assume meditation starts at 15 min; edit MEDITATOR_EXTRA_WINDOWS if not.)

OPTIONAL COMMAND LINE (no windows at all):
  python eeg_extract_v7_ica.py --input "D:/EDF" --output "D:/Results"

REQUIRES:  pip install mne numpy scipy pandas openpyxl scikit-learn
           (optional, only for ICA_METHOD = "picard": pip install python-picard)
"""
import argparse
import gc
import logging
import os
import pickle
import re
import sys
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import welch, iirnotch, butter, sosfiltfilt, tf2sos, hilbert
from scipy.stats import kurtosis
from scipy.integrate import trapezoid

VERSION = "v7-ica"

# ---------------- SETTINGS ----------------
# Use the SAME settings for every participant you will compare.
FILTER_ON = True      # master switch; False = no filtering at all
HIGHPASS_HZ = 0.3     # below Delta start (0.5 Hz) so Delta is not attenuated; None = off
LOWPASS_HZ = None     # e.g. 100. Keep None to preserve Gamma_High (60-130 Hz)
NOTCH_50HZ = True     # mains 50 Hz (India) + 100 Hz harmonic; False = off
NOTCH_Q = 30          # notch quality factor
FILTER_ORDER = 4      # Butterworth order (applied forward+backward)
FILTER_PAD_S = 20     # seconds read each side of a segment, filtered, then trimmed

# ---- ICA (removes EOG / ECG / EMG components; only EEG remains) ----
ICA_ON = True              # master switch; False = no ICA (behaves like v6)
ICA_REQUIRED = False       # True = a file whose ICA fails is skipped (retried next run)
ICA_METHOD = "fastica"     # "fastica", "infomax" or "picard" (picard needs python-picard)
ICA_MAX_COMPONENTS = 15    # at most this many (and always fewer than the channel count)
ICA_MIN_CHANNELS = 6       # fewer good EEG channels than this -> no ICA for that file
ICA_FIT_SECONDS = 600      # total data used to fit the ICA (spread over the recording)
ICA_FIT_CHUNK_S = 60       # length of each sampled chunk
ICA_HIGHPASS_HZ = 1.0      # ICA is fitted on 1-45 Hz data (slow drifts hurt ICA)
ICA_LOWPASS_HZ = 45.0
ICA_DECIM = 2              # use every 2nd sample while fitting (speed)
ICA_SEED = 97              # fixed seed so the same file always gives the same result
ICA_GROSS_UV = 500         # 1-s windows with peak-to-peak above this are left out of the fit
ICA_REMOVE_TYPES = ("EOG", "ECG", "EMG")   # which artifact types are removed
# --- detection thresholds ---
ICA_EOG_CORR = 0.5         # |correlation| with an EOG channel (1-10 Hz) => eye component
ICA_FRONTAL_RATIO = 2.0    # NO EOG channel: Fp1/Fp2 weight / other channels' weight ...
ICA_LOWFREQ_SHARE = 0.4    # ... and share of 1-4 Hz power => eye component
ICA_ECG_CORR = 0.4         # |correlation| with an ECG channel (5-30 Hz) => heart component
ICA_ECG_KURTOSIS = 8.0     # NO ECG channel: spiky (excess kurtosis >= this) ...
ICA_ECG_PERIODICITY = 0.3  # ... and repeating at 40-150 beats/min (autocorrelation) => heart
ICA_EMG_HF_RATIO = 0.5     # share of 30-45 Hz power (of 1-45 Hz) >= this => muscle
ICA_EMG_ENV_CORR = 0.4     # correlation of 30-45 Hz envelope with a chin EMG channel => muscle

# ---- AUTOMATIC ARTIFACT REJECTION (per channel, per 4-s epoch, 50% overlap) ----
REJECT_ON = True       # master switch; False = keep every epoch (like v4)
AMP_PTP_UV = 250       # reject epoch if peak-to-peak > this many uV (blinks, jumps, movement)
STAT_Z = 3.5           # reject epoch whose amplitude is a robust outlier for that channel
MUSCLE_Z = 4.0         # reject epoch whose 30-45 Hz power is a robust outlier (muscle)
MUSCLE_BAND = (30, 45)
FLAT_UV = 0.5          # epoch std below this = flat / disconnected electrode
MIN_CLEAN_FRAC = 0.30  # a channel needs >= this fraction of clean epochs per segment,
MIN_CLEAN_EPOCHS = 5   # ...and at least this many.
# If a channel has fewer clean epochs than that, DO NOT blank it: keep the cleanest epochs
# (the lowest-amplitude ones) so the channel still gets numbers, and mark it
# "LOW_QUALITY_cleanest_epochs_kept" in the Rejection sheet.  Only a truly flat/dead
# channel stays empty.  Set False to go back to leaving noisy channels empty.
KEEP_CLEANEST_IF_TOO_NOISY = True

WELCH_SEC = 4         # 0.25 Hz resolution
PRE_END = 900         # Pre  = 0    -> 900 s
MED_END = 1800        # Med  = 900  -> 1800 s ; Post = 1800 s -> end of recording
SEARCH_SUBFOLDERS = True

# Extra windows for MEDITATOR groups only (tag, start_s, end_s), added only when the
# recording is long enough to contain the whole window. Use [] to switch off.
MEDITATOR_EXTRA_WINDOWS = [("Min30_45", 1800, 2700), ("Min45_60", 2700, 3600)]

# Group is decided from the first letter of the participant ID (C01, K12, S05 ...)
GROUP_BY_PREFIX = {"C": "Control", "K": "Kriya_Meditator", "S": "Sadh_Meditator"}

# Files whose NAME contains any of these (lower case) are skipped completely
SKIP_NAME_PARTS = ("ica_cleaned",)

BANDS = {  # half-open [low, high): a frequency bin is never counted twice
    "Delta": (0.5, 4), "Delta_Low": (0.5, 2), "Delta_High": (2, 4),
    "Theta": (4, 8), "Theta_Low": (4, 6), "Theta_High": (6, 8),
    "Alpha": (8, 13), "Alpha_Low": (8, 10), "Alpha_High": (10, 13),
    "Beta": (13, 30), "Beta_Low": (13, 20), "Beta_High": (20, 30),
    "Gamma": (30, 130), "Gamma_Low": (30, 60), "Gamma_High": (60, 130),
}
PARENTS = {"Delta": ("Delta_Low", "Delta_High"), "Theta": ("Theta_Low", "Theta_High"),
           "Alpha": ("Alpha_Low", "Alpha_High"), "Beta": ("Beta_Low", "Beta_High"),
           "Gamma": ("Gamma_Low", "Gamma_High")}
LEFT_CH = ["FP1", "F3", "C3", "P3", "O1", "F7", "T3", "T5"]
RIGHT_CH = ["FP2", "F4", "C4", "P4", "O2", "F8", "T4", "T6"]
LOBE_MAP = {
    "Frontal": ["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"],
    "Central": ["C3", "C4", "CZ"],
    "Parietal": ["P3", "P4", "PZ"],
    "Temporal": ["T3", "T4", "T5", "T6"],
    "Occipital": ["O1", "O2"],
}
KNOWN_CH = {c for l in LOBE_MAP.values() for c in l}
NON_REF = {"REF", "A1", "A2", "M1", "M2", "LE", "AV", "AVG", "CAR", "RE", "LM"}

EXCEL_NAME = "eeg_features.xlsx"
CHECKPOINT_NAME = "eeg_checkpoint.pkl"
LOG_NAME = "eeg_run_log.txt"

log = logging.getLogger("eeg")           # console + log file
logf = logging.getLogger("eeg.file")     # log file only (long error details)
logf.propagate = False


def current_settings():
    """Everything that changes the numbers; stored in the checkpoint."""
    return dict(VERSION=VERSION, PRE_END=PRE_END, MED_END=MED_END, WELCH_SEC=WELCH_SEC,
                EXTRA_WINDOWS=MEDITATOR_EXTRA_WINDOWS,
                FILTER=FILTER_ON, HP=HIGHPASS_HZ, LP=LOWPASS_HZ, NOTCH=NOTCH_50HZ,
                NOTCH_Q=NOTCH_Q, ORDER=FILTER_ORDER, PAD=FILTER_PAD_S,
                ICA_ON=ICA_ON, ICA_REQUIRED=ICA_REQUIRED, ICA_METHOD=ICA_METHOD,
                ICA_MAX_COMPONENTS=ICA_MAX_COMPONENTS, ICA_MIN_CHANNELS=ICA_MIN_CHANNELS,
                ICA_FIT_SECONDS=ICA_FIT_SECONDS, ICA_FIT_CHUNK_S=ICA_FIT_CHUNK_S,
                ICA_FIT_BAND=(ICA_HIGHPASS_HZ, ICA_LOWPASS_HZ), ICA_DECIM=ICA_DECIM,
                ICA_SEED=ICA_SEED, ICA_GROSS_UV=ICA_GROSS_UV,
                ICA_REMOVE_TYPES=ICA_REMOVE_TYPES, ICA_EOG_CORR=ICA_EOG_CORR,
                ICA_FRONTAL_RATIO=ICA_FRONTAL_RATIO, ICA_LOWFREQ_SHARE=ICA_LOWFREQ_SHARE,
                ICA_ECG_CORR=ICA_ECG_CORR, ICA_ECG_KURTOSIS=ICA_ECG_KURTOSIS,
                ICA_ECG_PERIODICITY=ICA_ECG_PERIODICITY, ICA_EMG_HF_RATIO=ICA_EMG_HF_RATIO,
                ICA_EMG_ENV_CORR=ICA_EMG_ENV_CORR,
                REJECT=REJECT_ON, AMP=AMP_PTP_UV, STAT_Z=STAT_Z, MUSCLE_Z=MUSCLE_Z,
                MUSCLE_BAND=MUSCLE_BAND, FLAT=FLAT_UV, MIN_FRAC=MIN_CLEAN_FRAC,
                MIN_EP=MIN_CLEAN_EPOCHS, KEEP_CLEANEST=KEEP_CLEANEST_IF_TOO_NOISY,
                GROUPS=GROUP_BY_PREFIX, BANDS=BANDS)


# ================= CORE MATHS (no MNE / no GUI) =================
def clean_name(name):
    """'EEG Fp1-REF' -> 'FP1'; T7/T8/P7/P8 -> T3/T4/T5/T6"""
    n = name.upper().replace("EEG", "")
    toks = [t for t in re.split(r"[-_ .]+", n) if t]
    n = toks[0] if toks else name.upper()
    return {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}.get(n, n)


def map_channels(names):
    """Return (keep, dropped, bipolar). keep = {original_name: clean_name}, unique, 10-20 only."""
    keep, dropped, bipolar = {}, [], []
    for n in names:
        c = clean_name(n)
        parts = [t for t in re.split(r"[-_ .]+", n.upper().replace("EEG", "")) if t]
        if len(parts) > 1 and clean_name(parts[1]) in KNOWN_CH and parts[1] not in NON_REF:
            bipolar.append(n)
        if c in KNOWN_CH and c not in keep.values():
            keep[n] = c
        else:
            dropped.append((n, c))
    return keep, dropped, bipolar


def ref_kind(name):
    """Reference (non-EEG) channel type from its NAME: 'EOG', 'ECG', 'EMG' or None.
    Edit the patterns here if your channels are named differently."""
    n = name.lower().strip()
    if "emg" in n or "chin" in n:
        return "EMG"
    if "ecg" in n or "ekg" in n:
        return "ECG"
    core = re.sub(r"^eeg[\s_\-.]*", "", n).strip(" -_.")
    if "eog" in n or core in ("loc", "roc"):
        return "EOG"
    if re.search(r"(^|[^a-z0-9])e[12]($|[^a-z0-9])", n):
        return "EOG"
    return None


def preprocess(x, fs):
    """Zero-phase filtering. Order: high-pass -> optional low-pass -> notch."""
    if not FILTER_ON:
        return x
    x = np.asarray(x, dtype=float)
    if HIGHPASS_HZ:
        x = sosfiltfilt(butter(FILTER_ORDER, HIGHPASS_HZ, "highpass", fs=fs, output="sos"), x)
    if LOWPASS_HZ and LOWPASS_HZ < fs / 2:
        x = sosfiltfilt(butter(FILTER_ORDER, LOWPASS_HZ, "lowpass", fs=fs, output="sos"), x)
    if NOTCH_50HZ:
        for f0 in (50, 100):
            if f0 < fs / 2 - 1:
                b, a = iirnotch(f0, NOTCH_Q, fs)
                x = sosfiltfilt(tf2sos(b, a), x)
    return x


def psd_to_bands(f, p):
    """Band powers from a PSD. Main band = Low + High exactly."""
    df = f[1] - f[0]
    out = {}
    for b, (lo, hi) in BANDS.items():
        if b not in PARENTS:
            out[b] = float(p[(f >= lo) & (f < hi)].sum() * df)
    for parent, (a_, b_) in PARENTS.items():
        out[parent] = out[a_] + out[b_]
    return {b: out[b] for b in BANDS}


def robust_high(v, z):
    """True where v is a robust high outlier (median + z * 1.4826 * MAD)."""
    out = np.zeros(len(v), bool)
    ok = np.isfinite(v)
    if ok.sum() < 10:
        return out
    med = np.median(v[ok])
    mad = 1.4826 * np.median(np.abs(v[ok] - med))
    if mad <= 0:
        return out
    with np.errstate(invalid="ignore"):
        out = (v - med) / mad > z
    return out


def analyze_channel(x, fs):
    """ONE filtered channel (uV): split into 4-s epochs (50% overlap = exactly Welch's
    segments), reject artifact epochs, average the PSD of the clean epochs.
    Returns (band_powers, stats)."""
    n = int(round(WELCH_SEC * fs))
    step = max(1, n // 2)
    nan_bp = {b: np.nan for b in BANDS}
    st = dict(Epochs_total=0, Epochs_rejected=0, Pct_rejected=np.nan, Epochs_used=0,
              By_amplitude=0, By_variance=0, By_muscle=0, By_flat=0, Status="ok")
    if not np.all(np.isfinite(x)):
        st["Status"] = "nonfinite_data"
        return nan_bp, st
    view = sliding_window_view(x, n)[::step]            # no copy: windows are views
    n_ep = view.shape[0]
    st["Epochs_total"] = n_ep
    fmax = max(hi for _, hi in BANDS.values())
    sd, ptp, Ps, f = np.empty(n_ep), np.empty(n_ep), [], None
    for a in range(0, n_ep, 128):                        # 128 epochs at a time = low memory
        w = np.ascontiguousarray(view[a:a + 128])
        sd[a:a + 128] = w.std(axis=1)
        ptp[a:a + 128] = w.max(axis=1) - w.min(axis=1)
        f_all, Pc = welch(w, fs=fs, nperseg=n, noverlap=0, axis=-1)   # one PSD per epoch
        keep = f_all <= fmax                              # only bins up to 130 Hz are needed
        f = f_all[keep]
        Ps.append(Pc[:, keep])
        del w, Pc
    P = np.vstack(Ps)
    del Ps
    flat = sd < FLAT_UV
    amp = np.zeros(n_ep, bool)
    var = np.zeros(n_ep, bool)
    mus = np.zeros(n_ep, bool)
    if REJECT_ON:
        amp = ptp > AMP_PTP_UV
        lsd = np.log10(np.maximum(sd, 1e-12))
        lsd[flat] = np.nan
        var = robust_high(lsd, STAT_Z)
        m = (f >= MUSCLE_BAND[0]) & (f < MUSCLE_BAND[1])
        lmus = np.log10(np.maximum(P[:, m].sum(axis=1) * (f[1] - f[0]), 1e-18))
        lmus[flat] = np.nan
        mus = robust_high(lmus, MUSCLE_Z)
    bad = flat | amp | var | mus if REJECT_ON else flat
    n_clean = int((~bad).sum())
    st.update(Epochs_rejected=int(bad.sum()), Pct_rejected=round(100.0 * bad.sum() / n_ep, 1),
              By_amplitude=int(amp.sum()), By_variance=int(var.sum()),
              By_muscle=int(mus.sum()), By_flat=int(flat.sum()))
    need = max(MIN_CLEAN_EPOCHS if REJECT_ON else 1, int(np.ceil(MIN_CLEAN_FRAC * n_ep)))
    if n_clean < need or n_clean == 0:
        usable = ~flat
        if KEEP_CLEANEST_IF_TOO_NOISY and REJECT_ON and usable.sum() >= need:
            idx = np.argsort(np.where(usable, ptp, np.inf))[:need]      # cleanest epochs
            st["Status"] = "LOW_QUALITY_cleanest_epochs_kept"
            st["Epochs_used"] = int(need)
            return psd_to_bands(f, P[idx].mean(axis=0)), st
        st["Status"] = "FLAT" if flat.all() else "EXCLUDED_too_noisy"
        return nan_bp, st
    st["Epochs_used"] = n_clean
    return psd_to_bands(f, P[~bad].mean(axis=0)), st


# ================= ICA =================
def _bandpass(x, lo, hi, fs):
    hi = min(hi, 0.45 * fs)
    sos = butter(FILTER_ORDER, [lo, hi], "bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def _read_filtered(raw, idx_list, i0, i1, fs, lo, hi):
    """Read channels idx_list for samples i0..i1 (with padding), band-pass, trim. uV."""
    pad = int(round(10 * fs))
    p0, p1 = max(0, i0 - pad), min(raw.n_times, i1 + pad)
    out = np.empty((len(idx_list), i1 - i0))
    for r, i in enumerate(idx_list):
        x = raw.get_data(picks=[i], start=p0, stop=p1)[0] * 1e6
        out[r] = _bandpass(x, lo, hi, fs)[i0 - p0: i1 - p0]
    return out


def collect_fit_data(raw, refs, n_eeg, fs, total_s):
    """Sample ICA_FIT_SECONDS of data in chunks spread over the whole recording.
    Returns X (EEG, uV) and dict of reference signals {'EOG': array, 'ECG': ..., 'EMG': ...}
    (all 1-45 Hz filtered, same time points). 1-s windows with gross jumps are dropped."""
    chunk = float(ICA_FIT_CHUNK_S)
    if total_s <= ICA_FIT_SECONDS + chunk:
        starts, chunk = [0.0], float(int(total_s) - 1)
    else:
        n_chunks = int(np.ceil(ICA_FIT_SECONDS / chunk))
        starts = list(np.round(np.linspace(0, total_s - chunk - 1, n_chunks)))
    Xs, Rs = [], {k: [] for k in refs}
    for s in starts:
        i0 = int(round(s * fs))
        i1 = min(raw["eeg"].n_times, i0 + int(round(chunk * fs)))
        Xs.append(_read_filtered(raw["eeg"], list(range(n_eeg)), i0, i1,
                                 fs, ICA_HIGHPASS_HZ, ICA_LOWPASS_HZ))
        for kind, names in refs.items():
            Rs[kind].append(_read_filtered(raw["ref"], [raw["ref"].ch_names.index(n) for n in names],
                                           i0, i1, fs, ICA_HIGHPASS_HZ, ICA_LOWPASS_HZ))
    X = np.concatenate(Xs, axis=1)
    R = {k: np.concatenate(v, axis=1) for k, v in Rs.items()}
    # drop gross-artifact 1-s windows
    w = int(round(fs))
    n_w = X.shape[1] // w
    Xw = X[:, :n_w * w].reshape(X.shape[0], n_w, w)
    ptp = (Xw.max(axis=2) - Xw.min(axis=2)).max(axis=0)
    good = ptp <= ICA_GROSS_UV
    if good.mean() < 0.5:                       # nearly everything flagged: keep all
        good[:] = True
    mask = np.repeat(good, w)
    X = X[:, :n_w * w][:, mask]
    R = {k: v[:, :n_w * w][:, mask] for k, v in R.items()}
    return X, R, float(100 * (1 - good.mean()))


def _autocorr_peak(env, fs, lo_bpm=40, hi_bpm=150):
    """Highest normalised autocorrelation of a signal at lags of a plausible heartbeat."""
    e = env - env.mean()
    n = len(e)
    nfft = 1 << (2 * n - 1).bit_length()
    F = np.fft.rfft(e, nfft)
    ac = np.fft.irfft(F * np.conj(F))[:n]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    l0, l1 = int(60.0 / hi_bpm * fs), int(60.0 / lo_bpm * fs)
    return float(ac[l0:l1].max()) if l1 < n else 0.0


def fit_ica_and_flag(X, R, ch_names, fs):
    """Fit ICA on X (EEG, uV; n_ch x T) and flag artifact components.
    Returns (ica, names_used, comp_rows, summary, flagged{k: type})."""
    import mne
    from mne.preprocessing import ICA
    keep = [i for i, s in enumerate(X.std(axis=1)) if s >= FLAT_UV]
    names = [ch_names[i] for i in keep]
    if len(names) < ICA_MIN_CHANNELS:
        raise ValueError(f"only {len(names)} non-flat EEG channels (need {ICA_MIN_CHANNELS})")
    n_comp = max(2, min(ICA_MAX_COMPONENTS, len(names) - 1))
    info = mne.create_info(names, fs, "eeg")
    rawf = mne.io.RawArray(X[keep] * 1e-6, info, verbose=False)
    ica = ICA(n_components=n_comp, method=ICA_METHOD,
              fit_params=dict(extended=True) if ICA_METHOD == "infomax" else None,
              max_iter="auto", random_state=ICA_SEED)
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        ica.fit(rawf, decim=ICA_DECIM, verbose=False)
    converged = not any("converge" in str(w.message).lower() for w in wlist)
    n = ica.n_components_
    S = ica.get_sources(rawf).get_data()
    maps = np.abs(ica.get_components())

    # relative variance (approximate)
    contrib = (maps ** 2).sum(axis=0) * S.var(axis=1)
    var_pct = contrib / contrib.sum() * 100 if contrib.sum() > 0 else np.zeros(n)

    # spectra of the sources
    f, P = welch(S, fs=fs, nperseg=min(S.shape[1], int(fs * 4)), axis=1)

    def bp(lo, hi):
        m = (f >= lo) & (f <= hi)
        return trapezoid(P[:, m], f[m], axis=1) if m.sum() >= 2 else np.zeros(n)

    tot = bp(ICA_HIGHPASS_HZ, ICA_LOWPASS_HZ)
    hf_ratio = np.divide(bp(30, ICA_LOWPASS_HZ), tot, out=np.zeros(n), where=tot > 0)
    low_share = np.divide(bp(1, 4), tot, out=np.zeros(n), where=tot > 0)

    # frontal weight ratio (Fp1/Fp2 versus all other channels)
    fp = [i for i, nm in enumerate(names) if nm in ("FP1", "FP2")]
    oth = [i for i in range(len(names)) if i not in fp]
    frontal = (maps[fp].mean(axis=0) / np.maximum(maps[oth].mean(axis=0), 1e-12)
               if fp and oth else np.zeros(n))

    def usable(kind):
        return kind in R and R[kind].shape[0] > 0 and np.any(R[kind].std(axis=1) > FLAT_UV)

    def corr_with(kind, lo, hi):
        c = np.zeros(n)
        Sb = _bandpass(S, lo, hi, fs)
        for e in _bandpass(R[kind], lo, hi, fs):
            if e.std() <= 0:
                continue
            for k in range(n):
                if Sb[k].std() > 0:
                    c[k] = max(c[k], abs(np.corrcoef(Sb[k], e)[0, 1]))
        return c

    # ---- EOG
    has_eog = usable("EOG")
    eog_corr = corr_with("EOG", 1, 10) if has_eog else np.full(n, np.nan)
    if has_eog:
        eye = eog_corr >= ICA_EOG_CORR
        eye_score = eog_corr
        eye_method = "EOG-channel correlation"
    else:
        eye = (frontal >= ICA_FRONTAL_RATIO) & (low_share >= ICA_LOWFREQ_SHARE)
        eye_score = frontal
        eye_method = "frontal topography (no EOG channel)"

    # ---- ECG
    Sb = _bandpass(S, 5, 30, fs)
    kurt = kurtosis(Sb, axis=1)
    has_ecg = usable("ECG")
    if has_ecg:
        ecg_corr = corr_with("ECG", 5, 30)
        ecg = ecg_corr >= ICA_ECG_CORR
        ecg_score = ecg_corr
        ecg_method = "ECG-channel correlation"
        period = np.full(n, np.nan)
    else:
        sm = int(max(1, round(0.05 * fs)))
        period = np.zeros(n)
        for k in range(n):
            env = np.convolve(np.abs(Sb[k]), np.ones(sm) / sm, mode="same")
            period[k] = _autocorr_peak(env, fs)
        ecg_corr = np.full(n, np.nan)
        ecg = (kurt >= ICA_ECG_KURTOSIS) & (period >= ICA_ECG_PERIODICITY)
        ecg_score = period
        ecg_method = "spiky + periodic (no ECG channel)"

    # ---- EMG
    emg = hf_ratio >= ICA_EMG_HF_RATIO
    emg_env = np.full(n, np.nan)
    has_emg = usable("EMG")
    if has_emg:
        env_s = np.abs(hilbert(_bandpass(S, 30, ICA_LOWPASS_HZ, fs), axis=1))
        env_e = np.abs(hilbert(_bandpass(R["EMG"], 30, ICA_LOWPASS_HZ, fs), axis=1))
        emg_env = np.zeros(n)
        for e in env_e:
            if e.std() <= 0:
                continue
            for k in range(n):
                if env_s[k].std() > 0:
                    emg_env[k] = max(emg_env[k], abs(np.corrcoef(env_s[k], e)[0, 1]))
        emg = emg | (emg_env >= ICA_EMG_ENV_CORR)

    # ---- one type per component (eye > heart > muscle), then pick what to remove
    ctype = {}
    for k in range(n):
        if eye[k]:
            ctype[k] = "EOG"
        elif ecg[k]:
            ctype[k] = "ECG"
        elif emg[k]:
            ctype[k] = "EMG"
    score = {"EOG": eye_score, "ECG": ecg_score, "EMG": np.where(np.isnan(emg_env), hf_ratio,
                                                                 np.maximum(hf_ratio, emg_env))}
    order = {"EOG": 0, "ECG": 1, "EMG": 2}
    wanted = sorted((k for k, t in ctype.items() if t in ICA_REMOVE_TYPES),
                    key=lambda k: (order[ctype[k]], -float(score[ctype[k]][k])))
    cap = max(1, n // 2)
    removed = wanted[:cap]

    rows = []
    for k in range(n):
        rows.append(dict(Component=f"IC{k:02d}", Rel_Variance_pct=round(float(var_pct[k]), 2),
                         EOG_corr=round(float(eog_corr[k]), 3) if has_eog else np.nan,
                         Frontal_weight_ratio=round(float(frontal[k]), 2),
                         LowFreq_share_1_4Hz=round(float(low_share[k]), 3),
                         ECG_corr=round(float(ecg_corr[k]), 3) if has_ecg else np.nan,
                         Kurtosis_5_30Hz=round(float(kurt[k]), 1),
                         Periodicity=round(float(period[k]), 3) if not has_ecg else np.nan,
                         HF_ratio_30_45Hz=round(float(hf_ratio[k]), 3),
                         EMG_env_corr=round(float(emg_env[k]), 3) if has_emg else np.nan,
                         Flag=ctype.get(k, ""), Removed=k in removed))
    summary = dict(N_channels_in_ICA=len(names), Channels_left_out=",".join(
        c for c in ch_names if c not in names), N_components=n,
        Method=ICA_METHOD, Converged=converged,
        Fit_seconds_used=round(X.shape[1] / fs, 1),
        EOG_channels=int(R["EOG"].shape[0]) if "EOG" in R else 0,
        ECG_channels=int(R["ECG"].shape[0]) if "ECG" in R else 0,
        EMG_channels=int(R["EMG"].shape[0]) if "EMG" in R else 0,
        EOG_detection=eye_method, ECG_detection=ecg_method,
        EMG_detection="30-45 Hz power share" + (" + chin EMG envelope" if has_emg else ""),
        Flagged=" ".join(f"IC{k:02d}:{ctype[k]}" for k in sorted(ctype)),
        Removed=" ".join(f"IC{k:02d}:{ctype[k]}" for k in sorted(removed)),
        N_removed=len(removed), Cap_hit=len(wanted) > cap)
    return ica, names, rows, summary, sorted(removed)


def removal_matrix(ica, exclude, all_names):
    """Linear map P (n_all x n_all) so that  cleaned = P @ (x - mean) + mean  removes the
    excluded components (identity for channels that were not in the ICA)."""
    import mne
    names = list(ica.ch_names)
    n, k = len(names), 1e-5
    data = np.zeros((n, n + 1))
    data[:, 1:] = np.eye(n) * k
    inst = mne.io.RawArray(data, mne.create_info(names, ica.info["sfreq"], "eeg"),
                           verbose=False)
    ica.apply(inst, exclude=list(exclude), verbose=False)
    out = inst.get_data()
    Pg = (out[:, 1:] - out[:, [0]]) / k
    P = np.eye(len(all_names))
    idx = [all_names.index(nm) for nm in names]
    P[np.ix_(idx, idx)] = Pg
    return P


def run_ica(raw, ref_raw, ref_names, chs, fs, total_s):
    """Fit + flag + build the removal matrix for ONE file.
    Returns (P or None, summary, comp_rows, notes)."""
    refs = {}
    for nm in ref_names:
        refs.setdefault(ref_kind(nm), []).append(nm)
    handles = {"eeg": raw, "ref": ref_raw}
    X, R, pct_gross = collect_fit_data(handles, refs, len(chs), fs, total_s) \
        if refs else collect_fit_data_no_ref(raw, chs, fs, total_s)
    ica, names, rows, summary, removed = fit_ica_and_flag(X, R, chs, fs)
    summary["Gross_windows_left_out_pct"] = round(pct_gross, 1)
    notes = []
    if not summary["Converged"]:
        notes.append("ICA did not fully converge (components may be less stable)")
    if summary["EOG_channels"] == 0:
        notes.append("no EOG channel found: eye components chosen by frontal topography "
                     "(less reliable)")
    if summary["Cap_hit"]:
        notes.append("more artifact components flagged than the allowed maximum "
                     f"({max(1, summary['N_components'] // 2)}); only the strongest removed - "
                     "check the ICA_Components sheet")
    if not removed:
        summary["Status"] = "nothing_to_remove"
        return None, summary, rows, notes
    summary["Status"] = "applied"
    return removal_matrix(ica, removed, chs), summary, rows, notes


def collect_fit_data_no_ref(raw, chs, fs, total_s):
    """Same as collect_fit_data when the file has no EOG / ECG / EMG channel."""
    class _Dummy:
        ch_names = []
    return collect_fit_data({"eeg": raw, "ref": _Dummy()}, {}, len(chs), fs, total_s)


def segment_features(raw, start_s, end_s, ch_names, fs, tag, ica_P=None):
    """Read ONE segment (+padding) from disk, filter, (ICA-clean), trim.
    Returns dict of 3 levels."""
    i0, i1 = int(round(start_s * fs)), int(round(end_s * fs))
    if abs(i1 - raw.n_times) <= 1:
        i1 = min(i1, raw.n_times)                      # rounding safety at end of file
    if i1 > raw.n_times:
        raise ValueError(f"{tag}: end {end_s:.0f}s beyond recording ({raw.n_times / fs:.0f}s)")
    if (i1 - i0) < WELCH_SEC * fs:
        raise ValueError(f"{tag}: segment shorter than {WELCH_SEC}s")

    pad = int(round(FILTER_PAD_S * fs)) if FILTER_ON else 0
    p0, p1 = max(0, i0 - pad), min(raw.n_times, i1 + pad)

    per_ch, rej = {}, []
    if ica_P is None:
        for i, ch in enumerate(ch_names):              # one channel in RAM at a time
            x = raw.get_data(picks=[i], start=p0, stop=p1)[0] * 1e6      # volts -> uV
            x = preprocess(x, fs)[i0 - p0: i1 - p0]                      # filter, trim padding
            per_ch[ch], st = analyze_channel(x, fs)
            rej.append(dict(Segment=tag, Channel=ch, **st))
            del x
    else:
        # ICA needs all channels at once: filter each, store as float32, then clean in blocks
        n_i = i1 - i0
        Xs = np.empty((len(ch_names), n_i), dtype=np.float32)
        for i, ch in enumerate(ch_names):
            x = raw.get_data(picks=[i], start=p0, stop=p1)[0] * 1e6
            Xs[i] = preprocess(x, fs)[i0 - p0: i1 - p0]
            del x
        mu = Xs.mean(axis=1, keepdims=True, dtype=np.float64)
        step = max(1, int(round(60 * fs)))
        for a in range(0, n_i, step):
            blk = Xs[:, a:a + step].astype(np.float64)
            Xs[:, a:a + step] = ica_P @ (blk - mu) + mu
        for i, ch in enumerate(ch_names):
            per_ch[ch], st = analyze_channel(Xs[i].astype(np.float64), fs)
            rej.append(dict(Segment=tag, Channel=ch, **st))
        del Xs
    res = {"Channel": {}, "Lobe": {}, "Hemisphere": {}}
    for ch, bp in per_ch.items():
        for b, v in bp.items():
            res["Channel"][f"{tag}_{ch}_{b}"] = v

    def avg(chs, b):
        v = [per_ch[c][b] for c in chs if c in per_ch]
        return float(np.nanmean(v)) if v and not np.all(np.isnan(v)) else np.nan

    for lobe, chs in LOBE_MAP.items():
        for b in BANDS:
            res["Lobe"][f"{tag}_{lobe}_{b}"] = avg(chs, b)
    for side, chs in (("Left", LEFT_CH), ("Right", RIGHT_CH)):
        for b in BANDS:
            res["Hemisphere"][f"{tag}_{side}_{b}"] = avg(chs, b)
    res["_rejection"] = rej
    return res


def plan_segments(total_s, group="Control"):
    """Windows as (tag, start_s, end_s). Pre/Med/Post for everyone; extra windows for
    meditator groups only, and only if the recording contains the whole window."""
    segs = [("Pre", 0.0, float(PRE_END)), ("Med", float(PRE_END), float(MED_END)),
            ("Post", float(MED_END), float(total_s))]
    if group not in ("Control", "Unknown"):
        for tag, a, b in MEDITATOR_EXTRA_WINDOWS:
            if total_s >= b:
                segs.append((tag, float(a), float(b)))
    return segs


def run_checks(wide, name):
    problems = []
    for c in wide.columns:
        if c.split("_")[-1] in PARENTS:
            lo, hi = c + "_Low", c + "_High"
            if lo in wide and hi in wide:
                d = (wide[c] - (wide[lo] + wide[hi])).abs()
                bad = wide.index[d > 1e-6 * wide[c].abs().clip(lower=1e-9)].tolist()
                if bad:
                    problems.append(f"[{name}] {c}: Total != Low+High for {bad}")
    if len(wide) > 2:
        same = [c for c in wide.columns if wide[c].nunique(dropna=False) == 1]
        if same:      # ONE summary line instead of hundreds of lines
            problems.append(f"[{name}] {len(same)} columns have identical values for all "
                            f"participants (e.g. {same[:3]}) - normal if only copies of the same "
                            "recording were processed; otherwise check the source files")
    return problems


# ================= ONE FILE =================
def process_file(path, fid, group):
    """Process one EDF. Returns (rows, meta, problems, rej_rows, ica_summary, ica_rows).
    Raises on a real failure; the caller catches it, so the batch continues."""
    import mne
    problems, rows, meta, rej_rows = [], {"Channel": {}, "Lobe": {}, "Hemisphere": {}}, [], []
    ica_sum, ica_rows = {}, []

    raw = mne.io.read_raw_edf(str(path), preload=False, verbose=False)
    ref_names = [n for n in raw.ch_names if ref_kind(n)]       # EOG / ECG / EMG channels
    ref_raw = raw.copy().pick(ref_names) if ref_names else None
    try:
        try:
            raw.pick("eeg")
        except Exception:
            try:
                raw.pick_types(eeg=True)
            except Exception:
                pass
        log.info("  channels in file: %s", raw.ch_names)
        keep, dropped, bipolar = map_channels(raw.ch_names)
        if bipolar:
            problems.append(f"{fid}: looks like a BIPOLAR montage {bipolar[:4]}... "
                            "band power is NOT comparable with referential recordings")
        if dropped:
            problems.append(f"{fid}: channels dropped {dropped}")
            log.info("  dropped (duplicate/unknown): %s", dropped)
        if not keep:
            problems.append(f"{fid}: no usable 10-20 channels, file skipped")
            return rows, meta, problems, rej_rows, ica_sum, ica_rows

        raw.pick(list(keep))
        raw.rename_channels(keep)
        fs, chs = float(raw.info["sfreq"]), list(raw.ch_names)
        total = raw.n_times / fs
        if total < MED_END + WELCH_SEC:
            problems.append(f"{fid}: recording only {total:.0f}s, shorter than Med end {MED_END}s")
        if fs / 2 < 130:
            problems.append(f"{fid}: fs={fs:g} Hz, Nyquist {fs / 2:g} Hz < 130 Hz -> Gamma_High "
                            "only partly covered (not comparable across different fs)")
        if FILTER_ON and LOWPASS_HZ and LOWPASS_HZ >= fs / 2:
            problems.append(f"{fid}: low-pass {LOWPASS_HZ} Hz >= Nyquist, low-pass skipped")
        missing = sorted(KNOWN_CH - set(chs))
        if missing:
            problems.append(f"{fid}: channels missing {missing}")

        # ---------- ICA (once per file) ----------
        ica_P = None
        if ICA_ON:
            t_ica = time.time()
            try:
                ica_P, ica_sum, ica_rows, notes = run_ica(raw, ref_raw, ref_names, chs, fs, total)
                for nt in notes:
                    problems.append(f"{fid}: ICA: {nt}")
                if ica_sum.get("Status") == "applied":
                    log.info("  ICA removed %s (%d of %d components) in %.0f s",
                             ica_sum["Removed"], ica_sum["N_removed"], ica_sum["N_components"],
                             time.time() - t_ica)
                    problems.append(f"{fid}: ICA removed {ica_sum['Removed']}")
                else:
                    log.info("  ICA: no artifact component found to remove")
                    problems.append(f"{fid}: ICA found no EOG/ECG/EMG component to remove")
            except KeyboardInterrupt:
                raise
            except Exception as e:
                if ICA_REQUIRED:
                    raise
                msg = f"{type(e).__name__}: {e}"
                log.warning("  ICA FAILED (%s) -> this file is processed WITHOUT ICA", msg)
                logf.error(traceback.format_exc())
                ica_P, ica_rows = None, []
                ica_sum = dict(Status="FAILED_not_applied", Error=msg, N_removed=0, Removed="")
                problems.append(f"{fid}: ICA FAILED ({msg}) - values for this file are NOT "
                                "ICA-cleaned and are not comparable with the others")
        else:
            ica_sum = dict(Status="off", N_removed=0, Removed="")

        for tag, s0, s1 in plan_segments(total, group):
            try:
                res = segment_features(raw, s0, s1, chs, fs, tag, ica_P)
            except ValueError as e:
                problems.append(f"{fid}: {e}")
                log.warning("  SKIP segment: %s", e)
                continue
            rej = res.pop("_rejection")
            for lvl in res:
                rows[lvl].update(res[lvl])
            for r in rej:
                r["File"] = fid
            rej_rows += rej
            excl = [r["Channel"] for r in rej if r["Status"] not in ("ok",)
                    and not r["Status"].startswith("LOW_QUALITY")]
            lowq = [r["Channel"] for r in rej if r["Status"].startswith("LOW_QUALITY")]
            heavy = [r["Channel"] for r in rej if r["Status"] == "ok" and r["Pct_rejected"] > 50]
            if excl:
                problems.append(f"{fid}: {tag}: channels EMPTY (flat / no usable data) {excl}")
            if lowq:
                problems.append(f"{fid}: {tag}: LOW QUALITY channels (only cleanest epochs used, "
                                f"treat with caution) {lowq}")
            if heavy:
                problems.append(f"{fid}: {tag}: >50% of epochs rejected in {heavy}")
            pcts = [r["Pct_rejected"] for r in rej if np.isfinite(r["Pct_rejected"])]
            meta.append(dict(File=fid, Source_file=str(path), Group=group, Segment=tag,
                             Start_s=s0, End_s=s1, Duration_s=s1 - s0, Fs=fs,
                             Filter=FILTER_ON, HighPass_Hz=HIGHPASS_HZ, LowPass_Hz=LOWPASS_HZ,
                             Notch50=NOTCH_50HZ, Pad_s=FILTER_PAD_S,
                             ICA_Status=ica_sum.get("Status", ""),
                             ICA_Applied=bool(ica_P is not None),
                             ICA_Removed=ica_sum.get("Removed", ""),
                             Missing_channels=",".join(missing),
                             Reject_on=REJECT_ON,
                             Mean_pct_epochs_rejected=round(float(np.mean(pcts)), 1) if pcts else np.nan,
                             Channels_empty=len(excl), Channels_low_quality=len(lowq)))
            log.info("  %-5s %7.0f-%7.0fs ok", tag, s0, s1)
            gc.collect()
        return rows, meta, problems, rej_rows, ica_sum, ica_rows
    finally:
        for h in (raw, ref_raw):
            try:
                if h is not None:
                    h.close()
            except Exception:
                pass
        del raw
        gc.collect()


# ================= SAVING =================
def save_checkpoint(done, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(done, fh)
    os.replace(tmp, path)                      # atomic: a crash can't corrupt the checkpoint


def write_excel(done, out_dir, allow_fallback):
    """Write the Excel from everything done so far. Returns the path written (or None)."""
    target = Path(out_dir) / EXCEL_NAME
    problems = []
    for fid, plist in done["problems"].items():
        problems += plist
    for fid, err in done["errors"].items():
        problems.append(f"{fid}: FAILED and will be retried on next run -> {err}")

    def _front(df, cols):
        if len(df):
            front = [c for c in cols if c in df.columns]
            df = df[front + [c for c in df.columns if c not in front]]
        return df

    def _write(path):
        info = done.get("info", {})
        sheets = []                                           # (order, sheet_name, dataframe)
        lvl_order = {"Lobe": 0, "Hemisphere": 1, "Channel": 2}
        for lvl, d in done["rows"].items():
            cats = {}
            for key, row in d.items():
                cats.setdefault(info.get(key, {}).get("Category", "main"), {})[key] = row
            for cat in ["main"] + sorted(c for c in cats if c not in ("main", "Extra")) + ["Extra"]:
                rows = cats.get(cat, {})
                if not rows and cat != "main":
                    continue
                sheet = lvl if cat == "main" else f"{lvl}_{cat}"
                wide = pd.DataFrame.from_dict(rows, orient="index")
                if len(wide):
                    keys = sorted(wide.index, key=lambda k: (info.get(k, {}).get("Group", ""),
                                                             id_sort_key(info.get(k, {}).get("ID", k))))
                    wide = wide.loc[keys]
                    for e in run_checks(wide, sheet):
                        if e not in problems:
                            problems.append(e)
                    meta_df = pd.DataFrame([dict(File=k, ID=info.get(k, {}).get("ID", k),
                                                 Group=info.get(k, {}).get("Group", ""),
                                                 Day=info.get(k, {}).get("Day", ""),
                                                 Source_file=info.get(k, {}).get("Source_file", ""))
                                            for k in wide.index])
                    out = pd.concat([meta_df, wide.reset_index(drop=True)], axis=1)
                else:
                    out = pd.DataFrame(columns=["File", "ID", "Group", "Day", "Source_file"])
                order = 0 if cat == "main" else (2 if cat == "Extra" else 1)
                sheets.append(((order, cat, lvl_order.get(lvl, 9)), sheet, out))
        with pd.ExcelWriter(path) as w:
            if info:
                summ = pd.DataFrame(list(info.values())).groupby(["Group", "Category"]).size()
                summ.reset_index(name="Recordings").to_excel(w, sheet_name="Summary", index=False)
            for _, sheet, out in sorted(sheets, key=lambda t: t[0]):
                out.to_excel(w, sheet_name=sheet, index=False)
            md = pd.DataFrame(done["meta"])
            md = _front(md, ["File", "ID", "Group", "Day", "Category"])
            md.to_excel(w, sheet_name="Segments_Used", index=False)
            rj = pd.DataFrame(done["rejection"])
            if len(rj):
                want = ["File", "ID", "Group", "Day", "Segment", "Channel", "Epochs_total",
                        "Epochs_rejected", "Pct_rejected", "Epochs_used", "By_amplitude",
                        "By_variance", "By_muscle", "By_flat", "Status"]
                rj = rj[[c for c in want if c in rj.columns]]
            rj.to_excel(w, sheet_name="Rejection", index=False)
            _front(pd.DataFrame(done.get("ica_summary", [])),
                   ["File", "ID", "Group", "Day", "Status", "Removed", "N_removed"]
                   ).to_excel(w, sheet_name="ICA_Summary", index=False)
            _front(pd.DataFrame(done.get("ica_components", [])),
                   ["File", "ID", "Group", "Day", "Component", "Flag", "Removed"]
                   ).to_excel(w, sheet_name="ICA_Components", index=False)
            pd.DataFrame([(k, str(v)) for k, v in done["settings"].items() if k != "BANDS"],
                         columns=["Setting", "Value"]).to_excel(w, sheet_name="Settings", index=False)
            pd.DataFrame({"Problems": problems or ["none"]}).to_excel(
                w, sheet_name="Checks", index=False)

    try:
        _write(target)
        return target
    except PermissionError:
        if not allow_fallback:
            log.warning("Excel is open in another program - will retry after the next file.")
            return None
        alt = Path(out_dir) / f"eeg_features_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
        problems.clear()
        for fid, plist in done["problems"].items():
            problems += plist
        for fid, err in done["errors"].items():
            problems.append(f"{fid}: FAILED and will be retried on next run -> {err}")
        _write(alt)
        log.warning("%s was locked (open in Excel?). Saved instead as %s", EXCEL_NAME, alt.name)
        return alt


# ================= FOLDERS / UI =================
def pick_dir(title):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        d = filedialog.askdirectory(title=title)
        root.destroy()
        return d
    except Exception:
        return input(f"{title}\n  type or paste the folder path: ").strip().strip('"')


SKIP_DIRS = {"$recycle.bin", "system volume information", "recycler"}


def find_edfs(folder):
    """os.walk never crashes on locked system folders. Skips ICA-cleaned copies.
    Returns (files, number_of_skipped_ica_files)."""
    files, skipped = [], 0
    for dp, dn, fn in os.walk(folder, onerror=lambda e: None):
        dn[:] = [d for d in dn if d.lower() not in SKIP_DIRS]
        for f in fn:
            if not f.lower().endswith(".edf") or f.startswith(("~", ".", "._")):
                continue
            if any(part in f.lower() for part in SKIP_NAME_PARTS):
                skipped += 1
                continue
            files.append(Path(dp) / f)
        if not SEARCH_SUBFOLDERS:
            break
    files.sort(key=lambda p: [int(t) if t.isdigit() else t.lower()
                              for t in re.split(r"(\d+)", str(p))])
    return files, skipped


def id_sort_key(i):
    m = re.match(r"([A-Za-z]+)(\d+)", str(i))
    return (m.group(1), int(m.group(2))) if m else (str(i), 0)


def make_id(path, used, root):
    """Work out who this recording belongs to.
    * ID    = C01 / K12 / S05 ... (letter must be one of GROUP_BY_PREFIX). Looked for at the
              START of the file name first, then at the START of each parent folder name
              (going up, never above the selected folder).
    * Day   = 'Day2' / 'day 2' found anywhere in the file or folder names, else Day 1.
    * Group = from the ID letter.
    * Category: 'main' (Day 1), 'Day2' (Day 2 -> separate sheets) or 'Extra'
              (a 2nd file for the same person and same day -> separate sheets, you decide).
    Returns a dict with key (unique row name), ID, Group, Day, Category, note."""
    try:
        rel = path.relative_to(root)
        parts = [path.stem] + [q.name for q in rel.parents if q.name] + [Path(root).name]
    except ValueError:
        parts = [path.stem] + [q.name for q in path.parents][:3]
    prefixes = "".join(GROUP_BY_PREFIX)
    pid = None
    for c in parts:
        m = re.match(r"\s*([%s])\s?0*(\d+)(?!\d)" % prefixes, c, re.I)
        if m:
            pid = f"{m.group(1).upper()}{int(m.group(2)):02d}"
            break
    text = " ".join(parts[:-1])
    dm = re.search(r"(?<![A-Za-z])day[\s_\-]*(\d+)", text, re.I)
    day = int(dm.group(1)) if dm else 1
    note = None
    if pid is None:
        base = path.stem
        group = "Unknown"
        note = (f"NO ID like C01/K01/S01 found for {path.name} -> group Unknown, "
                "please check the folder/file name")
        log.warning("  %s", note)
    else:
        base = pid
        group = GROUP_BY_PREFIX[pid[0]]
    key = base if day == 1 else f"{base}_Day{day}"
    category = "main" if day == 1 else f"Day{day}"
    if key in used and used[key] != str(path):            # 2nd file, same person, same day
        n = 2
        while f"{key}_extra{n}" in used and used[f"{key}_extra{n}"] != str(path):
            n += 1
        key = f"{key}_extra{n}"
        category = "Extra"
        note = (f"EXTRA recording: another file already used {base} (Day {day}). Saved in the "
                "*_Extra sheets - decide whether it is a repeat/copy.")
    used[key] = str(path)
    return dict(key=key, ID=base, Group=group, Day=day, Category=category, note=note)


def setup_logging(out_dir):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(Path(out_dir) / LOG_NAME, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    logf.handlers.clear()
    logf.setLevel(logging.INFO)
    logf.addHandler(fh)
    log.addHandler(sh)


def keep_pc_awake(on=True):
    """Windows only: stop the PC from going to sleep while the batch runs
    (the screen may still turn off - that is fine). Harmless on other systems."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS)
    except Exception:
        pass


# ================= MAIN =================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="folder containing EDF files")
    ap.add_argument("--output", help="folder where results are saved")
    args = ap.parse_args()

    in_dir = args.input or pick_dir("Select the FOLDER that contains your EDF files")
    if not in_dir or not Path(in_dir).is_dir():
        print("No valid input folder selected. Nothing to do.")
        return
    out_dir = args.output or pick_dir("Select the FOLDER where results should be saved")
    if not out_dir:
        print("No output folder selected. Nothing to do.")
        return
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir)
    keep_pc_awake(True)

    try:
        import mne  # noqa: F401
    except ImportError:
        log.error("The 'mne' package is missing. Install it with:  pip install mne")
        return
    try:
        import mne
        mne.set_log_level("ERROR")
    except Exception:
        pass
    if ICA_ON:
        try:
            import sklearn  # noqa: F401
        except ImportError:
            log.error("ICA needs scikit-learn. Install it with:  pip install scikit-learn")
            return

    files, n_ica = find_edfs(in_dir)
    log.info("=" * 60)
    log.info("EEG extraction script %s", VERSION)
    log.info("Run started %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    log.info("Input : %s", in_dir)
    log.info("Output: %s", out_dir)
    log.info("ICA   : %s", "ON (removes EOG / ECG / EMG components)" if ICA_ON else "OFF")
    log.info("Found %d EDF files (%d ICA-cleaned copies skipped)", len(files), n_ica)
    if not files:
        log.info("No .edf files found. Nothing to do.")
        return

    ckpt = Path(out_dir) / CHECKPOINT_NAME
    settings = current_settings()
    done = {"rows": {"Channel": {}, "Lobe": {}, "Hemisphere": {}}, "meta": [],
            "problems": {}, "errors": {}, "status": {}, "rejection": [], "info": {},
            "ica_summary": [], "ica_components": [], "settings": settings}
    if ckpt.exists():
        try:
            with open(ckpt, "rb") as fh:
                old = pickle.load(fh)
            if old.get("settings") == settings:
                done = old
                done.setdefault("errors", {})
                done.setdefault("rejection", [])
                done.setdefault("info", {})
                done.setdefault("ica_summary", [])
                done.setdefault("ica_components", [])
                log.info("Resuming: %d files already finished", len(done["status"]))
            else:
                log.info("Old checkpoint used DIFFERENT settings -> ignored (starting fresh)")
        except Exception as e:
            log.warning("Checkpoint unreadable (%s) -> starting fresh", e)

    used_ids, n_ok, n_fail, n_skip = {}, 0, 0, 0
    t_all = time.time()
    try:
        for k, path in enumerate(files, 1):
            info = make_id(path, used_ids, Path(in_dir))
            fid, group, id_note = info["key"], info["Group"], info["note"]
            if fid in done["status"]:
                log.info("[%d/%d] %s: already done, skipping", k, len(files), fid)
                n_skip += 1
                continue
            log.info("")
            log.info("[%d/%d] %s | %s | Day %s | %s", k, len(files), fid, group,
                     info["Day"], path.name)
            t0 = time.time()
            try:
                rows, meta, problems, rej_rows, ica_sum, ica_rows = process_file(path, fid, group)
            except KeyboardInterrupt:
                raise
            except BaseException as e:               # MemoryError, corrupt EDF, anything
                err = f"{type(e).__name__}: {e}"
                log.error("  FAILED: %s", err)
                logf.error(traceback.format_exc())   # details go to the log file only
                done["errors"][fid] = err
                n_fail += 1
                gc.collect()
                continue

            if id_note:
                problems.append(f"{fid}: {id_note}")
            for m_ in meta:
                m_.update(ID=info["ID"], Day=info["Day"], Category=info["Category"])
            for r_ in rej_rows:
                r_.update(ID=info["ID"], Group=group, Day=info["Day"])
            ident = dict(File=fid, ID=info["ID"], Group=group, Day=info["Day"])
            ica_sum_row = dict(ident, **ica_sum) if ica_sum else None
            ica_comp_rows = [dict(ident, **r_) for r_ in ica_rows]
            done["info"][fid] = dict(ID=info["ID"], Group=group, Day=info["Day"],
                                     Category=info["Category"], Source_file=str(path))
            # commit only a fully processed file (no half-written participants)
            for lvl in rows:
                if rows[lvl]:
                    done["rows"][lvl][fid] = rows[lvl]
            done["meta"] = [m for m in done["meta"] if m["File"] != fid] + meta
            done["problems"][fid] = problems
            done["rejection"] = [r for r in done["rejection"] if r["File"] != fid] + rej_rows
            done["ica_summary"] = ([r for r in done["ica_summary"] if r["File"] != fid]
                                   + ([ica_sum_row] if ica_sum_row else []))
            done["ica_components"] = ([r for r in done["ica_components"] if r["File"] != fid]
                                      + ica_comp_rows)
            done["errors"].pop(fid, None)
            done["status"][fid] = "ok" if meta else "no_data"
            n_ok += 1
            try:
                save_checkpoint(done, ckpt)
                write_excel(done, out_dir, allow_fallback=False)
            except Exception as e:
                log.warning("  could not update saved files this round: %s", e)
            log.info("  finished %s in %.0f s", fid, time.time() - t0)
    except KeyboardInterrupt:
        log.warning("Stopped by user. Saving what is finished so far...")

    # final save (always runs)
    try:
        save_checkpoint(done, ckpt)
        saved = write_excel(done, out_dir, allow_fallback=True)
    except Exception as e:
        log.error("FINAL SAVE FAILED: %s", e)
        logf.error(traceback.format_exc())
        saved = None

    keep_pc_awake(False)
    log.info("")
    log.info("=" * 60)
    log.info("DONE in %.1f min | processed now: %d | failed: %d | skipped (already done): %d",
             (time.time() - t_all) / 60, n_ok, n_fail, n_skip)
    if saved:
        log.info("Results : %s", saved)
    log.info("Log     : %s", Path(out_dir) / LOG_NAME)
    if n_fail:
        log.info("Failed files are listed in the Checks sheet. Run again to retry them.")
    try:
        from tkinter import messagebox
        import tkinter as tk
        r = tk.Tk(); r.withdraw(); r.attributes("-topmost", True)
        messagebox.showinfo("Done", f"Finished.\nProcessed: {n_ok}  Failed: {n_fail}\n"
                                    f"Results in: {out_dir}")
        r.destroy()
    except Exception:
        pass


if __name__ == "__main__":
    main()
