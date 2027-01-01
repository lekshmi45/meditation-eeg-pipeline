"""Synthetic validation of the pipeline (Results, sections 3.1-3.4).


    python validate_synthetic.py                  # tests 3.1-3.3
    python validate_synthetic.py --edf FILE.edf   # also 3.4, on your synthetic EDF
Writes validation_output/results.csv and the figures for sections 3.1-3.3.


import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, freqz, iirnotch, sosfiltfilt, welch
from sklearn.decomposition import FastICA

import eeg_extract_v7_ica as pipe

FS, SEED = 512, 97
BANDS = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]
FREQS = [2, 6, 10, 20, 40]
AMPS = np.array([20, 14, 18, 8, 5], float)   # uV
OUT = Path("validation_output")
results = []


def report(name, value):
    results.append(f"{name},{value:.7g}")
    print(f"{name}: {value:.7g}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)


def synth(seconds, rng):
    t = np.arange(seconds * FS) / FS
    x = sum(a * np.sin(2 * np.pi * f * t) for a, f in zip(AMPS, FREQS))
    return x + 10 * np.sin(2 * np.pi * 50 * t) + rng.normal(0, 0.5, t.size)


def relative(x):
    bp, _ = pipe.analyze_channel(x, FS)
    p = np.array([bp[b] for b in BANDS])
    return 100 * p / p.sum()


def spectral_recovery(rng):
    x = synth(60, rng)
    y = pipe.preprocess(x, FS)
    est = relative(y)
    true = 100 * AMPS**2 / np.sum(AMPS**2)
    report("spectral_r", np.corrcoef(true, est)[0, 1])
    report("spectral_max_error_pct_points", np.abs(true - est).max())
    f, before = welch(x, FS, nperseg=4 * FS)
    _, after = welch(y, FS, nperseg=4 * FS)
    i = np.argmin(np.abs(f - 50))
    report("psd_reduction_50Hz_dB", 10 * np.log10(before[i] / after[i]))

    freqs = np.linspace(30, 130, 200001)
    total = np.ones_like(freqs)
    for f0 in (50, 100):
        b, a = iirnotch(f0, pipe.NOTCH_Q, FS)
        gain = np.abs(freqz(b, a, worN=freqs, fs=FS)[1]) ** 4  # forward + backward
        total *= gain
        stop = freqs[(np.abs(freqs - f0) < 10) & (gain < 0.5)]
        report(f"notch_{f0}_low_-3dB_Hz", stop.min())
        report(f"notch_{f0}_high_-3dB_Hz", stop.max())
    report("flat_power_removed_30_130_pct", 100 * (1 - total.mean()))

    fig, ax = plt.subplots()
    k = np.arange(5)
    ax.bar(k - 0.2, true, 0.4, label="Ground truth")
    ax.bar(k + 0.2, est, 0.4, label="Estimated")
    ax.set_xticks(k, BANDS)
    ax.set_ylabel("Relative band power (%)")
    ax.legend()
    save(fig, "fig_validation_spectral_recovery.png")


def artifact_removal(rng):
    n, n_src = 60 * FS, 10
    t = np.arange(n) / FS
    sos = butter(4, [4, 30], "bandpass", fs=FS, output="sos")
    src = sosfiltfilt(sos, rng.normal(size=(n_src, n)))
    src /= src.std(axis=1, keepdims=True)
    clean = rng.normal(0, 2, (19, n_src)) @ src
    blink = sum(np.exp(-0.5 * ((t - c) / 0.08) ** 2) for c in np.arange(1.0, 60, 2.7))
    # channel order starts Fp1, Fp2, F3, F4, F7, F8, Fz ... O1, O2
    weights = np.array([150, 150, 60, 60, 70, 70, 60, 20, 20, 20,
                        8, 8, 8, 15, 15, 6, 6, 3, 3], float)
    observed = clean + np.outer(weights, blink)
    observed += rng.normal(0, 0.05, observed.shape)

    ica = FastICA(n_components=n_src + 1, random_state=SEED, max_iter=1000)
    comps = ica.fit_transform(observed.T)
    corr = [abs(np.corrcoef(c, blink)[0, 1]) for c in comps.T]
    k = int(np.argmax(corr))          # chosen with the KNOWN blink waveform
    report("blink_component_r", corr[k])
    cleaned = observed - np.outer(ica.mixing_[:, k], comps[:, k] - comps[:, k].mean())

    truth = clean - clean.mean(axis=1, keepdims=True)
    for name, i in (("Fp1", 0), ("O1", 17)):
        report(f"{name}_r_before", np.corrcoef(observed[i], clean[i])[0, 1])
        report(f"{name}_r_after", np.corrcoef(cleaned[i], clean[i])[0, 1])
        c = cleaned[i] - cleaned[i].mean()
        report(f"{name}_rmse_after_uV", np.sqrt(np.mean((c - truth[i]) ** 2)))

    fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(8, 6))
    keep = t < 10
    for ax, y, title in zip(axes, (observed[0], cleaned[0], clean[0]),
                            ("Observed, Fp1", "After ICA, Fp1", "Ground truth, Fp1")):
        ax.plot(t[keep], y[keep], "k", lw=0.6)
        ax.set_title(title)
        ax.set_ylabel("uV")
    axes[-1].set_xlabel("Time (s)")
    save(fig, "fig_validation_artifact_removal.png")


def split_half(rng):
    y = pipe.preprocess(synth(120, rng) + rng.normal(0, 5, 120 * FS), FS)
    a, b = relative(y[:60 * FS]), relative(y[60 * FS:])
    report("split_half_r", np.corrcoef(a, b)[0, 1])
    report("split_half_max_diff_pct_points", np.abs(a - b).max())
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, u, v in zip(BANDS, a, b):
        ax.scatter(u, v, label=name)
    top = max(a.max(), b.max()) * 1.15
    ax.plot([0, top], [0, top], "--", color="grey")
    ax.set_xlabel("First half: relative power (%)")
    ax.set_ylabel("Second half: relative power (%)")
    ax.legend()
    save(fig, "fig_validation_split_half.png")


def gamma_notch(path):
    import mne
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    keep, _, _ = pipe.map_channels(raw.ch_names)
    data = raw.get_data(picks=list(keep)) * 1e6
    fs = raw.info["sfreq"]
    n = int(4 * fs)
    ranges = {"30_60": (30, 60), "60_130": (60, 130), "30_130": (30, 130)}
    sos = butter(pipe.FILTER_ORDER, pipe.HIGHPASS_HZ, "highpass", fs=fs, output="sos")
    unnotched = sosfiltfilt(sos, data)
    notched = pipe.preprocess(data, fs)
    ann = raw.annotations
    ends = list(ann.onset[1:]) + [raw.times[-1] + 1 / fs]
    # each annotation starts a block that runs to the next annotation
    for label, start, end in zip(ann.description, ann.onset, ends):
        i0, i1 = int((start + 5) * fs), int((end - 5) * fs)
        if i1 - i0 < n:
            continue
        f, p0 = welch(unnotched[:, i0:i1], fs, nperseg=n)
        _, p1 = welch(notched[:, i0:i1], fs, nperseg=n)
        for band, (lo, hi) in ranges.items():
            m = (f >= lo) & (f < hi)
            b0 = p0[:, m].sum(axis=1) * (f[1] - f[0])
            b1 = p1[:, m].sum(axis=1) * (f[1] - f[0])
            tag = f"{label.replace(',', ' ')}_{start:.0f}s_{band}"
            report(f"{tag}_before_uV2", b0.mean())
            report(f"{tag}_after_uV2", b1.mean())
            report(f"{tag}_reduction_pct", np.mean(100 * (1 - b1 / b0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--edf", help="synthetic EDF used for the gamma analysis")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    spectral_recovery(rng)
    artifact_removal(rng)
    split_half(rng)
    if args.edf:
        gamma_notch(args.edf)
    (OUT / "results.csv").write_text("metric,value\n" + "\n".join(results) + "\n")
