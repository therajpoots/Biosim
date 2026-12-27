# 🌟 BioSignal Simulator (BSS)

[![PyPI version](https://img.shields.io/pypi/v/biosignal-simulator.svg)](https://pypi.org/project/biosignal-simulator/)
[![Python support](https://img.shields.io/pypi/pyversions/biosignal-simulator.svg)](https://pypi.org/project/biosignal-simulator/)
[![Tests](https://github.com/therajpoots/Biosim/actions/workflows/ci.yml/badge.svg)](https://github.com/therajpoots/Biosim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Interactive Colab Demo](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/therajpoots/Biosim/blob/main/demo.ipynb)

**Stress-test biomedical ML models and digital signal processing (DSP) filters under controlled, parameterized noise.**

Algorithms evaluated only on clean recordings can fail under motion, interference, sensor-contact changes, and acquisition faults. BSS generates simplified clean biosignals (ECG, EEG, EMG, PPG, EDA, and respiration), adds 14 kinds of noise and artifacts at a known signal-to-noise ratio, and keeps the clean signal, every noise component and all settings together. These simulations are not clinically validated recordings and do not replace evaluation on representative patient data.

---

## ⚡ Quick Start

```bash
pip install biosignal-simulator
```

```python
import biosignal_simulator as bss

# 1. A clean ECG: 10 s at 500 Hz, in mV
ecg = bss.ECGGenerator(bss.ECGConfig(fs=500, duration_s=10, heart_rate=72, seed=1))

# 2. Add movement and mains interference at exactly 8 dB SNR
record = bss.SignalMixer(ecg, [bss.MotionArtifact(seed=2), bss.PowerlineNoise(seed=3)], target_snr_db=8).mix()
print(record)

# 3. Look at the signal and its components, save and load it
bss.plot_record(record)
record.save("ecg.edf")                       # The extension selects the format
record = bss.load_record("ecg.edf")
```
```text
SignalRecord(type=ecg, fs=500.0, samples=5000, channels=1, snr=8.00 dB)
```

![A clean ECG, the noisy version and the noise components](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/quick_start.png)

The same from the command line:

```bash
biosignal-sim generate --type ecg --hr 72 --noise motion powerline --snr 8 --seed 1 --output ecg.edf
biosignal-sim plot ecg.edf --style dashboard --output ecg.html
```

> The same seed gives the same signal, but a new version of the library can change it. State the version you used, and see the [changelog](https://github.com/therajpoots/Biosim/blob/main/CHANGELOG.md).

---

## 📚 Tutorial

The chapters show every public function with code that you can copy, its output and its plot.

| Signals | Noise and mixing | Analysis | Tools |
| :--- | :--- | :--- | :--- |
| [1. ECG](#1-ecg) | [7. What every generator can do](#7-what-every-generator-can-do) | [11. Quality metrics](#11-quality-metrics) | [14. Experiments](#14-experiments) |
| [2. EEG](#2-eeg) | [8. Noise and artifacts](#8-noise-and-artifacts) | [12. Checking signals](#12-checking-signals) | [15. Signal-processing tools](#15-signal-processing-tools) |
| [3. EMG](#3-emg) | [9. Mixing signal and noise](#9-mixing-signal-and-noise) | [13. Plots and dashboards](#13-plots-and-dashboards) | [16. Your own models](#16-your-own-models) |
| [4. PPG](#4-ppg) | [10. Records and files](#10-records-and-files) | [18. Function index](#18-function-index) | [17. Command line](#17-command-line) |
| [5. EDA](#5-eda) | | | |
| [6. Respiration](#6-respiration) | | | |

### Setup

All examples below start with these lines. `show()` is a small helper of this tutorial that draws signals below each other:

```python
import numpy as np
import matplotlib.pyplot as plt
import biosignal_simulator as bss

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 0.9})


def show(fs, signals, title="", columns=1):
    """Draw every signal of the dictionary {label: samples} in a panel of its own."""
    rows = -(-len(signals) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(10, 0.85 * rows + 0.9), sharex=True, squeeze=False)
    for ax, (label, samples) in zip(axes.flat, signals.items()):
        ax.plot(np.arange(len(samples)) / fs, samples)
        ax.set_title(label, fontsize=9, loc="left", pad=3)
    for ax in axes.flat:
        ax.margins(x=0)
    for ax in axes.flat[len(signals):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    plt.show()
```

## 1. ECG

A beat is a sum of Gaussian P, Q, R, S and T waves that move a heart vector in space. The leads are projections of this vector, in millivolts.

### 1.1 First signal

```python
ecg = bss.ECGGenerator(bss.ECGConfig(fs=500, duration_s=10, heart_rate=72, seed=1))
signal = ecg.generate()                # Lead II, 5000 samples
r_peaks = ecg.detect_peaks()           # Sample numbers of the R-peaks
hrv = ecg.compute_hrv()                # Heart rate and its variability

print(len(r_peaks), "beats, the first three at", np.round(ecg.t[r_peaks[:3]], 2), "s")
print({name: round(value, 1) for name, value in hrv.items()})

fig, ax = plt.subplots(figsize=(10, 2.6))
ax.plot(ecg.t, signal)
ax.plot(ecg.t[r_peaks], signal[r_peaks], "v", color="tab:red", label="detected R-peaks")
ax.set(xlabel="Time (s)", ylabel="Lead II (mV)", title="Normal sinus rhythm")
ax.margins(x=0)
ax.legend(loc="upper right", bbox_to_anchor=(1, 1.2), frameon=False)
plt.show()
```
```text
12 beats, the first three at [0.42 1.27 2.14] s
{'mean_rr_ms': 842.7, 'sdnn_ms': 30.9, 'rmssd_ms': 50.1, 'pnn50': 30.0, 'mean_hr_bpm': 71.2, 'min_rr_ms': 770.0, 'max_rr_ms': 878.0}
```

![ECG with detected R-peaks](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/ecg_first.png)

The same `seed` always gives the same signal. The settings of `ECGConfig`:

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `fs`, `duration_s` | 500, 10 | Sampling rate in Hz, length in seconds |
| `heart_rate`, `hr_variability_std` | 75, 0.05 | Beats per minute, standard deviation of the RR intervals in s |
| `rhythm_type` | `"normal"` | One of the 18 rhythms below |
| `lead_type`, `lead_name` | `"single"`, `"II"` | `"single"`, `"12lead"` or `"vcg"`; the lead for `"single"` |
| `p_amplitude`, `qrs_amplitude`, `t_amplitude` | 0.15, 1.0, 0.35 | Size of the waves of the heart vector in mV |
| `qrs_width`, `pr_interval` | 0.08, 0.16 | Durations in s |
| `st_elevation` | 0 | ST shift of the heart vector in mV, negative for a depression |

### 1.2 All 18 rhythms

```python
from biosignal_simulator.signals.ecg import ECGRhythm, batch_generate_rhythms

names = [rhythm.value for rhythm in ECGRhythm]
rhythms = batch_generate_rhythms(names, duration_s=6, fs=250, lead_name="II", seed=4)
show(250, rhythms, "ECG rhythms, lead II (mV)", columns=2)
```

![All ECG rhythms](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/ecg_rhythms.png)

### 1.3 Twelve leads

```python
ecg12 = bss.ECGGenerator(bss.ECGConfig(lead_type="12lead", heart_rate=70, seed=1))
leads = ecg12.generate()                       # Shape (12, 5000)
print(ecg12.get_12lead_labels())
print("R-wave in V5:", round(ecg12.get_lead("V5").max(), 2), "mV")
print(ecg12.to_dataframe().iloc[::1000, :5].round(3))

bss.plot_multi_lead_ecg(ecg12.to_record())     # Drawn on an ECG paper grid
plt.show()
```
```text
['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
R-wave in V5: 0.8 mV
            I     II    III    aVR    aVL
time_s                                   
0.0    -0.013 -0.040 -0.027  0.027  0.007
2.0    -0.013 -0.039 -0.026  0.026  0.007
4.0    -0.013 -0.040 -0.027  0.027  0.007
6.0     0.006  0.021  0.015 -0.014 -0.004
8.0    -0.013 -0.040 -0.027  0.027  0.007
```

![12-lead ECG on ECG paper](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/ecg_12_leads.png)

### 1.4 One function per diagnosis

Shortcuts return the samples directly, by default all 12 leads:

```python
from biosignal_simulator.signals.ecg import (
    make_normal_sinus, make_afib, make_vtach, make_vfib, make_stemi,
    make_complete_av_block, make_wenckebach, make_lbbb, make_rbbb,
)

V1, V6 = 6, 11
settings = dict(duration_s=6, fs=250, seed=2)
show(250, {
    "make_normal_sinus(), V1": make_normal_sinus(**settings)[V1],
    "make_normal_sinus(), V6": make_normal_sinus(**settings)[V6],
    "make_lbbb(), V1: broad and negative": make_lbbb(**settings)[V1],
    "make_lbbb(), V6: broad and positive": make_lbbb(**settings)[V6],
    "make_rbbb(), V1: late positive wave": make_rbbb(**settings)[V1],
    "make_rbbb(), V6: late S-wave": make_rbbb(**settings)[V6],
    "make_stemi(st_elevation=0.4), V4": make_stemi(st_elevation=0.4, **settings)[9],
    "make_afib(mean_heart_rate=100), V1": make_afib(mean_heart_rate=100, **settings)[V1],
    "make_vtach(), V6": make_vtach(**settings)[V6],
    "make_vfib(), V6": make_vfib(**settings)[V6],
    "make_wenckebach(), V6: PR interval grows until a beat is missing": make_wenckebach(**settings)[V6],
    "make_complete_av_block(), V6": make_complete_av_block(**settings)[V6],
}, columns=2)
```

![One function per diagnosis](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/ecg_shortcuts.png)

### 1.5 Analysing beats

These functions work on any ECG lead, also on recordings:

```python
from biosignal_simulator.signals.ecg import (
    detect_r_peaks, compute_hrv_metrics, classify_rhythm_from_hrv, compute_qrs_morphology,
    segment_ecg_beats, average_beat_template, resample_ecg,
)

for name, lead in {
    "sinus rhythm": bss.ECGGenerator(bss.ECGConfig(duration_s=60, hr_variability_std=0.03, seed=5)).generate(),
    "fibrillation": make_afib(duration_s=60, lead_type="single", seed=5),
}.items():
    peaks = detect_r_peaks(lead, fs=500)
    hrv = compute_hrv_metrics(peaks, fs=500)
    print(f"{name}: {hrv['mean_hr_bpm']:.0f} BPM, SDNN {hrv['sdnn_ms']:.0f} ms, "
          f"RMSSD {hrv['rmssd_ms']:.0f} ms -> {classify_rhythm_from_hrv(hrv)}")
    print("   ", {key: round(value, 2) for key, value in compute_qrs_morphology(lead, peaks, fs=500).items()})

noisy = make_normal_sinus(duration_s=60, lead_type="single", seed=5)
noisy += bss.GaussianNoise(std=0.08, seed=1).generate(len(noisy), 500)
beats, r_positions = segment_ecg_beats(noisy, fs=500, pre_r_ms=250, post_r_ms=450)
template = average_beat_template(noisy, fs=500, pre_r_ms=250, post_r_ms=450)
print(len(beats), "beats;", len(resample_ecg(noisy, original_fs=500, target_fs=100)), "samples at 100 Hz")

fig, ax = plt.subplots(figsize=(6, 3))
time_ms = np.arange(beats.shape[1]) / 500 * 1000 - 250
ax.plot(time_ms, beats.T, color="0.8", linewidth=0.5)
ax.plot(time_ms, template, color="tab:red", linewidth=2, label="average beat")
ax.set(xlabel="Time after the R-peak (ms)", ylabel="Lead II (mV)", title="Averaging the beats removes the noise")
ax.legend(frameon=False)
plt.show()
```
```text
sinus rhythm: 75 BPM, SDNN 27 ms, RMSSD 38 ms -> normal
    {'mean_r_amplitude_mv': 0.77, 'std_r_amplitude_mv': 0.0, 'mean_qrs_duration_ms': 62.96}
fibrillation: 86 BPM, SDNN 156 ms, RMSSD 212 ms -> afib
    {'mean_r_amplitude_mv': 0.78, 'std_r_amplitude_mv': 0.03, 'mean_qrs_duration_ms': 54.56}
72 beats; 6000 samples at 100 Hz
```

![Beats and their average](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/ecg_beats.png)

### 1.6 The heart vector

```python
from biosignal_simulator.signals.ecg import (
    calculate_axis_from_vcg, interpolate_vcg_to_frank, vcg_loop_area,
)

heart = bss.ECGGenerator(bss.ECGConfig(lead_type="vcg", seed=1))
vcg = heart.generate()                                    # x (left), y (down), z (back)
axis = calculate_axis_from_vcg(vcg, heart.t)              # Same as heart.get_vcg_axis()
print("Electrical axis:", round(axis["frontal_axis_deg"]), "degrees, the same:", heart.get_vcg_axis() == axis)

leads = heart.dower_matrix @ vcg                          # The 12 leads
estimate = interpolate_vcg_to_frank(leads, fs=500)        # and back to the vector
print("Largest error of the reconstruction:", f"{np.abs(estimate - vcg).max():.1e}", "mV")

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, plane, first, second in zip(axes, ["frontal", "horizontal", "sagittal"], [0, 0, 2], [1, 2, 1]):
    ax.plot(vcg[first, :400], vcg[second, :400])
    ax.set(title=f"{plane}, area {vcg_loop_area(vcg[:, :400], plane):.3f} mV²", xlabel=f"{'xyz'[first]} (mV)", ylabel=f"{'xyz'[second]} (mV)")
    ax.invert_yaxis()
fig.tight_layout()
plt.show()
```
```text
Electrical axis: 66 degrees, the same: True
Largest error of the reconstruction: 5.6e-16 mV
```

![Loops of the heart vector](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/ecg_vector.png)

### 1.7 The sequence of beats

`BeatEventGenerator` creates the beats of a rhythm. Every `BeatEvent` holds the time, type and intervals of one beat, and `VCGWaveComponents` the shape of its waves:

```python
from biosignal_simulator.signals.ecg import BeatEventGenerator, BeatEvent, ECGLeadType, VCGWaveComponents

fig, axes = plt.subplots(1, 4, figsize=(10, 2.4), sharey=True)
for ax, rhythm in zip(axes, ["normal", "afib", "pvc", "wenckebach"]):
    rng = np.random.default_rng(7)
    beats = BeatEventGenerator(rhythm, base_hr_bpm=70, hrv_std_s=0.03, duration_s=40, rng=rng, config=bss.ECGConfig()).generate()
    times = np.array([beat.r_time for beat in beats if beat.beat_type != "dropped"])
    ax.plot(times[1:], 1000 * np.diff(times), ".-", linewidth=0.6)
    ax.set(title=rhythm, xlabel="Time (s)")
axes[0].set_ylabel("RR interval (ms)")
fig.tight_layout()
plt.show()

print("Lead types:", [lead_type.value for lead_type in ECGLeadType])
print(BeatEvent(r_time=0.5, beat_type="normal", qrs_width=0.09))
print("Relative size and width of the R-wave:", VCGWaveComponents().amp_R, "and", VCGWaveComponents().sigma_R, "s")
```
```text
Lead types: ['single', 'vcg', '12lead']
BeatEvent(r_time=0.5, beat_type='normal', pr_interval=0.16, qrs_width=0.09, qt_interval=0.4, st_level=0.0, p_amplitude_scale=1.0, has_p_wave=True, has_delta_wave=False)
Relative size and width of the R-wave: 1.0 and 0.009 s
```

![RR intervals of four rhythms](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/ecg_rr_intervals.png)

## 2. EEG

EEG is a mix of rhythms (delta to gamma) on a 1/f background, in microvolts. Each brain state has its own amplitude, spectrum and typical patterns.

### 2.1 All 12 brain states

```python
from biosignal_simulator.signals.eeg import EEGState, batch_generate_eeg_states

names = [state.value for state in EEGState]
states = batch_generate_eeg_states(names, duration_s=10, n_channels=1, fs=256, seed=3)
show(256, {name: np.ravel(signal) for name, signal in states.items()}, "EEG states (µV)", columns=2)
```

![EEG states](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/eeg_states.png)

### 2.2 Several channels and their spectrum

```python
from biosignal_simulator.signals.eeg import compute_band_power_spectrum, measure_alpha_peak

eeg = bss.EEGGenerator(bss.EEGConfig(state="relaxed", n_channels=4, duration_s=30, alpha_peak_hz=10.5, seed=1))
signals = eeg.generate()                                   # Shape (4, 7680)
print("Shape:", signals.shape, "| RMS:", np.round(signals.std(axis=1), 1), "µV")
print("Band powers in µV²:", {band: round(power) for band, power in eeg.get_band_powers().items()})

print("Alpha peak:", round(measure_alpha_peak(signals, fs=256), 1), "Hz")

spectrum = compute_band_power_spectrum(signals, fs=256)    # The same powers together with the spectrum
print("Spectrum:", len(spectrum["psd"]), "values up to", spectrum["freqs"][-1], "Hz")

bss.plot_eeg_spectrogram_and_bands(eeg.to_record())
plt.show()
```
```text
Shape: (4, 7680) | RMS: [35. 35. 35. 35.] µV
Band powers in µV²: {'infraslow': 54, 'delta': 146, 'theta': 91, 'alpha': 502, 'beta': 167, 'gamma': 89, 'high_gamma': 43}
Alpha peak: 10.7 Hz
Spectrum: 513 values up to 128.0 Hz
```

![EEG spectrogram and band powers](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/eeg_spectrogram.png)

| Setting of `EEGConfig` | Default | Meaning |
| :--- | :--- | :--- |
| `fs`, `duration_s`, `n_channels` | 256, 10, 1 | Sampling rate in Hz, length in seconds, channels |
| `state` | `"relaxed"` | One of the 12 states above |
| `alpha_peak_hz` | 10 | Frequency of the alpha rhythm |
| `amplitude_uv` | `None` | RMS value of the background; `None` uses the value of the state |
| `band_powers`, `background_1f_power` | `None` | Own mix of the bands, e.g. `{"alpha": 1.0, "beta": 0.3}`, and share of the 1/f background |
| `corr_matrix` | `None` | Correlation between the channels |

### 2.3 Correlation between channels

```python
from biosignal_simulator.signals.eeg import (
    EEGBand, build_spatial_correlation_matrix, compute_cholesky_mixing, synthesize_band,
)

target = build_spatial_correlation_matrix(n_channels=8, base_correlation=0.8, decay_rate=0.3)
eeg8 = bss.EEGGenerator(bss.EEGConfig(n_channels=8, duration_s=60, corr_matrix=target.tolist(), seed=2))
measured = np.corrcoef(eeg8.generate())

# The same step by step: independent alpha rhythms, mixed with the Cholesky factor of the matrix
rhythms = synthesize_band(np.random.default_rng(2), "alpha", n_channels=8, n_samples=256 * 60, fs=256)
mixed = compute_cholesky_mixing(target, n_channels=8) @ rhythms
print("Bands:", [band.value for band in EEGBand])
print("Neighbouring channels: target", round(target[0, 1], 2), "| EEG", round(measured[0, 1], 2),
      "| mixed rhythms", round(np.corrcoef(mixed)[0, 1], 2))

fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
for ax, matrix, title in zip(axes, [target, measured], ["target", "measured in the EEG"]):
    picture = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
    ax.set(title=title, xlabel="Channel", ylabel="Channel")
fig.colorbar(picture, ax=axes, label="Correlation")
plt.show()
```
```text
Bands: ['delta', 'theta', 'alpha', 'beta', 'gamma', 'high_gamma', 'infraslow', '1f']
Neighbouring channels: target 0.59 | EEG 0.6 | mixed rhythms 0.62
```

![Channel correlation](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/eeg_correlation.png)

### 2.4 Event-related potentials

```python
from biosignal_simulator.signals.eeg import ERPGenerator

# EEG with a P300 after every event; averaging the epochs brings it out of the background
eeg = bss.EEGGenerator(bss.EEGConfig(state="active", duration_s=120, seed=4))
signal, events = eeg.generate_with_erp("p300", event_times=list(np.arange(1.0, 118.0, 1.5)))
signal = np.ravel(signal)
epochs = np.array([signal[int(256 * (event - 0.1)):][:256] for event in events])
time_ms = np.arange(256) / 256 * 1000 - 100

# The single waveforms
t = np.arange(256) / 256
erp = ERPGenerator(np.random.default_rng(1), fs=256)
waves = {
    "P300": erp.generate_p300(0.1, t, amplitude_uv=8),
    "N400": erp.generate_n400(0.1, t, amplitude_uv=-5),
    "N200": erp.generate_n200(0.1, t, amplitude_uv=-4),
    "Mismatch negativity": erp.generate_mismatch_negativity(0.1, t, amplitude_uv=-3.5),
}

fig, axes = plt.subplots(1, 2, figsize=(10, 3))
axes[0].plot(time_ms, epochs[:20].T, color="0.85", linewidth=0.5)
axes[0].plot(time_ms, epochs.mean(axis=0), color="tab:red", linewidth=2)
axes[0].set(title=f"P300: single epochs and average of {len(epochs)}", xlabel="Time after the event (ms)", ylabel="µV", ylim=(-30, 30))
for name, wave in waves.items():
    axes[1].plot(time_ms, wave, label=name, linewidth=1.5)
axes[1].set(title="ERPGenerator", xlabel="Time after the event (ms)")
axes[1].legend(frameon=False)
fig.tight_layout()
plt.show()
```

![Event-related potentials](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/eeg_erp.png)

`inject_erp()` adds the same potentials to your own recording of shape `(channels, samples)`:

```python
recording = np.zeros((2, 2560))
with_erp = eeg.inject_erp(recording, np.arange(2560) / 256, erp_type="n200", event_times=[2.0, 6.0], erp_channels=[1])
print("Largest deflection per channel:", np.abs(with_erp).max(axis=1).round(1), "µV")
```
```text
Largest deflection per channel: [0. 0.] µV
```

### 2.5 Sleep patterns and seizures

These generators create single patterns, for example to test a spindle or spike detector:

```python
from biosignal_simulator.signals.eeg import SleepTransientGenerator, SeizurePatternGenerator, generate_burst_suppression

fs = 256
t = np.arange(8 * fs) / fs
rng = np.random.default_rng(5)
background = bss.EEGGenerator(bss.EEGConfig(duration_s=8, amplitude_uv=12, seed=6)).generate().reshape(1, -1)

sleep = SleepTransientGenerator(rng, fs)
seizure = SeizurePatternGenerator(rng, fs, n_channels=1)
patterns = {
    "sleep spindle": sleep.generate_sleep_spindle(4, frequency_hz=13, duration_s=1.5, amplitude_uv=40, t=t),
    "K-complex": sleep.generate_k_complex(4, amplitude_uv=100, t=t),
    "vertex wave": sleep.generate_vertex_wave(4, amplitude_uv=80, t=t),
    "positive occipital sharp transient": sleep.generate_pos(4, amplitude_uv=60, t=t),
    "sawtooth waves of REM sleep": sleep.generate_saw_tooth_rem(4, amplitude_uv=40, duration_s=3, t=t),
}
patterns = {name: background[0] + pattern for name, pattern in patterns.items()}
patterns |= {
    "interictal spikes": seizure.inject_interictal_spikes(t, background.copy(), spike_rate_hz=0.5)[0],
    "absence seizure": seizure.generate_absence_seizure(t, background.copy())[0],
    "focal seizure": seizure.generate_focal_seizure(t, background.copy())[0],
    "tonic-clonic seizure": seizure.generate_tonic_clonic(t, duration_s=8, channels=background.copy())[0],
    "burst suppression": generate_burst_suppression(t, 3 * background, rng, fs)[0],
}
show(fs, patterns, "Patterns on an EEG background (µV)", columns=2)
```

![Sleep patterns and seizures](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/eeg_patterns.png)

### 2.6 Shortcuts and features for sleep staging

```python
from biosignal_simulator.signals.eeg import (
    make_eeg_awake_active, make_eeg_relaxed, make_eeg_rem_sleep, make_eeg_n2_sleep, make_eeg_n3_sleep,
    make_eeg_absence, make_eeg_tonic_clonic, compute_sleep_staging_features,
)

settings = dict(duration_s=30, n_channels=1, fs=256, seed=7)
recordings = {
    "active": make_eeg_awake_active(**settings), "relaxed": make_eeg_relaxed(alpha_peak_hz=10, **settings),
    "REM": make_eeg_rem_sleep(**settings), "N2": make_eeg_n2_sleep(**settings), "N3": make_eeg_n3_sleep(**settings),
    "absence": make_eeg_absence(**settings), "tonic-clonic": make_eeg_tonic_clonic(**settings),
}
features = {name: compute_sleep_staging_features(eeg, fs=256)[0] for name, eeg in recordings.items()}   # First 30 s epoch

fig, ax = plt.subplots(figsize=(10, 2.8))
left = np.zeros(len(features))
for band in ["delta", "theta", "alpha", "beta"]:
    share = np.array([epoch[f"{band}_ratio"] for epoch in features.values()])
    ax.barh(list(features), share, left=left, label=band)
    left += share
ax.set(xlabel="Share of the power below 80 Hz", xlim=(0, 1))
ax.invert_yaxis()
ax.legend(ncols=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1))
plt.show()
print({name: round(epoch["spectral_edge_95_hz"], 1) for name, epoch in features.items()})
```
```text
{'active': 93.7, 'relaxed': 67.5, 'REM': 79.3, 'N2': 50.2, 'N3': 24.7, 'absence': 24.7, 'tonic-clonic': 36.5}
```

![Band shares of seven EEG states](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/eeg_staging.png)

## 3. EMG

Surface EMG is band-limited noise that follows a contraction profile. Needle EMG is a sum of motor units, each firing its own action potential (MUAP). Both are in microvolts.

### 3.1 Contraction profiles

```python
profiles = ["constant", "ramp", "trapezoid", "burst", "sinusoidal", "staircase", "random"]
signals = {}
for profile in profiles:
    config = bss.EMGConfig(fs=2000, duration_s=8, envelope_type=profile, contraction_level=0.8, amplitude_uv=300,
                           burst_rate_hz=4 if profile == "staircase" else 1, burst_duration_s=0.4, seed=1)
    signals[profile] = bss.EMGGenerator(config).generate()
show(2000, signals, "Surface EMG (µV)", columns=2)
```

![Contraction profiles](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/emg_profiles.png)

| Setting of `EMGConfig` | Default | Meaning |
| :--- | :--- | :--- |
| `fs`, `duration_s` | 2000, 10 | Sampling rate in Hz (use 10000 for needle EMG), length in seconds |
| `emg_type` | `"surface"` | `"surface"` or `"intramuscular"` |
| `pathology` | `"normal"` | One of the 10 conditions below |
| `envelope_type`, `contraction_level` | `"constant"`, 1.0 | Contraction profile and its peak between 0 and 1 |
| `amplitude_uv` | 500 | RMS value at full contraction |
| `fmin_hz`, `fmax_hz` | 20, 500 | Frequency band of the surface EMG |
| `burst_rate_hz`, `burst_duration_s`, `burst_amplitude`, `ramp_duration_s` | 1, 0.2, 1, 2 | Timing and size of the profiles; `burst_rate_hz` is also the number of steps of `"staircase"` |

### 3.2 Healthy muscle and nine conditions

```python
from biosignal_simulator.signals.emg import EMGPathology, EMGType, batch_generate_emg_pathologies

names = [condition.value for condition in EMGPathology]
print("Types:", [emg_type.value for emg_type in EMGType])
needle = batch_generate_emg_pathologies(names, emg_type="intramuscular", duration_s=1, fs=10000, seed=3)
show(10000, needle, "Needle EMG, 1 s (µV)", columns=2)

surface = batch_generate_emg_pathologies(names, emg_type="surface", duration_s=6, fs=2000, amplitude_uv=300, seed=3)
show(2000, surface, "Surface EMG, 6 s (µV)", columns=2)
```
```text
Types: ['surface', 'intramuscular']
```

![Needle EMG of ten conditions](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/emg_needle.png)

![Surface EMG of ten conditions](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/emg_surface.png)

### 3.3 Shortcuts and features

```python
from biosignal_simulator.signals.emg import (
    make_normal_semg, make_ramp_emg, make_parkinsons_tremor_semg,
    make_neuropathic_iemg, make_myopathic_iemg, make_als_iemg,
)

show(2000, {
    "make_normal_semg(contraction_level=0.3)": make_normal_semg(contraction_level=0.3, seed=1),
    "make_ramp_emg(ramp_duration_s=2)": make_ramp_emg(duration_s=5, ramp_duration_s=2, seed=1),
    "make_parkinsons_tremor_semg()": make_parkinsons_tremor_semg(seed=1),
}, "Surface EMG (µV)")
show(10000, {
    "make_neuropathic_iemg()": make_neuropathic_iemg(duration_s=1, seed=1),
    "make_myopathic_iemg()": make_myopathic_iemg(duration_s=1, seed=1),
    "make_als_iemg()": make_als_iemg(duration_s=1, seed=1),
}, "Needle EMG (µV)")

emg = bss.EMGGenerator(bss.EMGConfig(duration_s=5, amplitude_uv=300, seed=1))
features = emg.compute_features()          # Also available as emg.compute_emg_features()
print({name: round(value, 1) if isinstance(value, float) else value for name, value in features.items()})
```
```text
{'rms_uv': 300.0, 'mean_abs_value_uv': 239.1, 'waveform_length': 1989722.3, 'zero_crossing_rate_hz': 553.4, 'slope_sign_changes_hz': 723.4, 'median_freq_hz': 241.3, 'mean_freq_hz': 245.9, 'pathology': 'normal'}
```

The spectrum of the surface EMG is flat between `fmin_hz` and `fmax_hz`, so its median frequency is higher than in most recordings, where it lies around 100 Hz. `fmax_hz=200` gives 104 Hz.

![Surface EMG shortcuts](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/emg_shortcuts_surface.png)

![Needle EMG shortcuts](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/emg_shortcuts_needle.png)

### 3.4 Muscle fatigue

Amplitude and median frequency fall during a sustained contraction:

```python
tired = bss.EMGGenerator(bss.EMGConfig(pathology="fatigue", duration_s=40, amplitude_uv=300, seed=2))
bss.plot_emg_fatigue_indicators(tired.to_record(), window_size_s=2.0)
plt.show()
```

![EMG fatigue](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/emg_fatigue.png)

### 3.5 High-density grid

```python
grid = bss.EMGGenerator(bss.EMGConfig(duration_s=5, seed=4)).generate_high_density_semg(
    n_channels=64, inter_electrode_distance_mm=8)
print("Electrodes x samples:", grid.shape)

similarity = np.corrcoef(grid)[27].reshape(8, 8)         # Correlation with electrode 27
fig, ax = plt.subplots(figsize=(4, 3.2))
picture = ax.imshow(similarity, cmap="magma", vmin=0, vmax=1)
ax.set(title="Correlation with electrode 27", xlabel="Column", ylabel="Row")
fig.colorbar(picture, ax=ax)
plt.show()
```
```text
Electrodes x samples: (64, 10000)
```

![High-density EMG](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/emg_grid.png)

### 3.6 Motor units

```python
from biosignal_simulator.signals.emg import (
    MUAPShape, MUAPParameters, MotorUnitSpikeTrainGenerator, build_emg_envelope, get_emg_bandpass_params,
    generate_muap, generate_muap_biphasic, generate_muap_triphasic, generate_muap_polyphasic,
    generate_muap_complex_polyphasic, generate_muap_fibrillation,
)

rng = np.random.default_rng(1)
t = np.arange(-0.015, 0.015, 1e-4)                       # Centred at the action potential
potentials = {
    "biphasic": generate_muap_biphasic(t, amplitude=300, duration_ms=8),
    "triphasic": generate_muap_triphasic(t, amplitude=300, duration_ms=8),
    "polyphasic": generate_muap_polyphasic(t, amplitude=300, duration_ms=12, n_phases=5),
    "complex polyphasic": generate_muap_complex_polyphasic(t, amplitude=300, duration_ms=14, rng=rng),
    "fibrillation": generate_muap_fibrillation(t, amplitude=150),
    "giant": generate_muap(t, amplitude=300, duration_ms=14, shape="giant", rng=rng),     # Any shape by its name
}
print("Shapes:", [shape.value for shape in MUAPShape])

fig, axes = plt.subplots(1, 6, figsize=(10, 1.9), sharey=True)
for ax, (name, potential) in zip(axes, potentials.items()):
    ax.plot(1000 * t, potential, linewidth=1.3)
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("ms")
axes[0].set_ylabel("µV")
fig.tight_layout()
plt.show()

# A single motor unit: its firing times and its signal
unit = MotorUnitSpikeTrainGenerator(rng, pathology="normal", base_amplitude_uv=300, duration_s=2, fs=10000)
print("Firing times:", np.round(unit.generate_spike_times(firing_rate_hz=12, jitter_fraction=0.1)[:5], 3), "s")
train = unit.generate_spike_train(MUAPParameters(firing_rate_hz=12, shape="triphasic", jitter_fraction=0.1))

# Contraction profile and frequency band that the surface EMG uses
seconds = np.arange(20000) / 10000
envelope = build_emg_envelope(seconds, "trapezoid", contraction_level=1.0, ramp_duration_s=0.5)
print("Band of a neuropathic EMG:", get_emg_bandpass_params("neuropathic", fmin_hz=20, fmax_hz=500, fs=2000), "Hz")
show(10000, {"motor unit firing at 12 Hz (µV)": train, "the same with a contraction profile": train * envelope})
```
```text
Shapes: ['biphasic', 'triphasic', 'polyphasic', 'complex_polyphasic', 'giant', 'fibrillation']
Firing times: [0.042 0.105 0.174 0.255 0.335] s
Band of a neuropathic EMG: (13.0, 275.0) Hz
```

![Shapes of motor unit action potentials](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/emg_muap.png)

![Spike train of a motor unit](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/emg_motor_unit.png)

## 4. PPG

Every pulse is the sum of a systolic wave and a reflected wave. Breathing modulates its amplitude and baseline. The PPG has no unit; its RMS value is 1.

### 4.1 Pulse wave and derivatives

```python
ppg = bss.PPGGenerator(bss.PPGConfig(fs=125, duration_s=60, heart_rate=68, resp_rate=0.2, seed=1))
pulse = ppg.generate()
print({name: round(value, 2) for name, value in ppg.compute_features().items()})

seconds = 8 * 125
show(125, {
    "PPG": pulse[:seconds],
    "VPG, first derivative: get_vpg()": ppg.get_vpg()[:seconds],
    "APG, second derivative: get_apg()": ppg.get_apg()[:seconds],
})
```
```text
{'peak_amplitude': 2.4, 'trough_amplitude': -0.96, 'pulse_amplitude': 3.36, 'mean_hr_bpm': 68.2, 'perfusion_index': 408.19, 'spectral_entropy': 2.54, 'pth_ratio': 2.49}
```

![PPG and its derivatives](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/ppg_derivatives.png)

| Setting of `PPGConfig` | Default | Meaning |
| :--- | :--- | :--- |
| `fs`, `duration_s` | 100, 10 | Sampling rate in Hz, length in seconds |
| `heart_rate`, `rhythm` | 75, `"normal"` | Pulse rate in BPM; `"normal"` or `"afib"` |
| `resp_rate`, `resp_modulation` | 0.25, 0.15 | Breathing rate in Hz and its effect on the amplitude |
| `stiffness_factor` | 0 | Arterial stiffness from 0 (young) to 1 (elderly) |
| `systolic_fraction`, `dicrotic_fraction` | 0.25, 0.45 | Position of the systolic and the reflected wave within the beat |
| `derivative` | `"none"` | `"vpg"` or `"apg"` make `generate()` return a derivative |

### 4.2 Shape of a beat

```python
from biosignal_simulator.signals.ppg import (
    compute_beat_ppg_waveform, ppg_systolic_peak, ppg_diastolic_peak, ppg_dicrotic_notch,
)

t = np.linspace(0, 1, 500)
fig, axes = plt.subplots(1, 2, figsize=(10, 2.8))
axes[0].plot(t, ppg_systolic_peak(t, peak_time=0.25, amplitude=1.0, rise_sigma=0.06, fall_sigma=0.08), label="ppg_systolic_peak()")
axes[0].plot(t, ppg_diastolic_peak(t, dia_time=0.45, amplitude=0.4, rise_sigma=0.055, fall_sigma=0.16), label="ppg_diastolic_peak()")
axes[0].plot(t, ppg_dicrotic_notch(t, notch_time=0.38, amplitude=0.15, sigma=0.03), label="ppg_dicrotic_notch()")
for stiffness in [0.0, 0.5, 1.0]:
    beat = compute_beat_ppg_waveform(t, rr_interval=1.0, config=bss.PPGConfig(), stiffness_factor=stiffness)
    axes[1].plot(t, beat, label=f"stiffness_factor={stiffness}")
for ax, title in zip(axes, ["Building blocks", "compute_beat_ppg_waveform()"]):
    ax.set(title=title, xlabel="Time (s)")
    ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()
```

![Shape of a PPG beat](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/ppg_beat.png)

### 4.3 Shortcuts

```python
settings = dict(duration_s=12, fs=125, seed=2)
irregular = bss.PPGConfig(rhythm="afib", heart_rate=80, **settings)
show(125, {
    "make_ppg_normal()": bss.make_ppg_normal(**settings),
    "make_ppg_tachycardia()": bss.make_ppg_tachycardia(**settings),
    "make_ppg_bradycardia()": bss.make_ppg_bradycardia(**settings),
    'rhythm="afib"': bss.PPGGenerator(irregular).generate(),
    "make_vpg()": bss.make_vpg(**settings),
    "make_apg()": bss.make_apg(**settings),
    "make_ppg_motion_artifact(snr_db=5)": bss.make_ppg_motion_artifact(snr_db=5, **settings),
    "make_ppg_light_leakage(snr_db=5)": bss.make_ppg_light_leakage(snr_db=5, **settings),
}, columns=2)
```

![PPG shortcuts](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/ppg_shortcuts.png)

### 4.4 Analysing any PPG

```python
from biosignal_simulator.signals.ppg import (
    compute_ppg_features, compute_vpg, compute_apg, extract_respiratory_rate_from_ppg,
)

config = bss.PPGConfig(fs=125, duration_s=60, heart_rate=68, resp_rate=0.2, seed=1)
recording = bss.PPGGenerator(config).generate_fast()           # Same as generate()
print("Pulse rate:", round(compute_ppg_features(recording, fs=125)["mean_hr_bpm"], 1), "BPM")
print("Breathing rate:", round(60 * extract_respiratory_rate_from_ppg(recording, fs=125), 1), "breaths per minute")
print("Steepest rise:", round(compute_vpg(recording, fs=125).max(), 1), "per s,",
      "largest acceleration:", round(compute_apg(recording, fs=125).max()), "per s²")
```
```text
Pulse rate: 68.2 BPM
Breathing rate: 12.0 breaths per minute
Steepest rise: 46.5 per s, largest acceleration: 685 per s²
```

## 5. EDA

Skin conductance in microsiemens: a slow tonic level (SCL) plus responses (SCR) that rise quickly and decay slowly.

### 5.1 Signal and components

```python
eda = bss.EDAGenerator(bss.EDAConfig(fs=32, duration_s=120, scl_amplitude_us=6, event_rate_hz=0.1, seed=3))
signal = eda.generate()
tonic, phasic = eda.decompose()
print({name: round(value, 4) for name, value in eda.compute_features().items()})

bss.plot_eda_decomposition(eda.to_record())
plt.show()
```
```text
{'mean_scl_us': 7.0515, 'std_scl_us': 1.1555, 'n_scr_events': 12, 'mean_scr_amplitude_us': 0.6099, 'scr_rate_per_min': 6.0, 'total_power': 51.1786, 'phasic_power_fraction': 0.0012}
```

![EDA decomposition](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/eda_decomposition.png)

| Setting of `EDAConfig` | Default | Meaning |
| :--- | :--- | :--- |
| `fs`, `duration_s` | 32, 60 | Sampling rate in Hz, length in seconds |
| `scl_amplitude_us`, `scl_drift_rate` | 10, 0.01 | Tonic level in µS and its slope in µS/s |
| `drift_type` | `"random_walk"` | Course of the level: `"random_walk"`, `"linear"`, `"sinusoidal"` or `"constant"` |
| `event_rate_hz` | 0.2 | Mean number of responses per second |
| `scr_rise_s`, `scr_decay_s` | 1, 4 | Time constants of a response |

### 5.2 Rest, stress and sleep

```python
from biosignal_simulator.signals.eda import make_eda_resting, make_eda_stress, make_eda_sleep, compute_eda_features

recordings = {
    "make_eda_resting()": make_eda_resting(duration_s=180, seed=1),
    "make_eda_stress()": make_eda_stress(duration_s=180, seed=1),
    "make_eda_sleep()": make_eda_sleep(duration_s=180, seed=1),
    "generate_high_arousal(event_rate_multiplier=3)": eda.generate_high_arousal(event_rate_multiplier=3),
    "generate_low_arousal()": eda.generate_low_arousal(),
}
for name, recording in recordings.items():
    features = compute_eda_features(recording, fs=32)
    print(f"{name:48s} {features['mean_scl_us']:5.1f} µS, {features['scr_rate_per_min']:4.1f} responses per minute")
show(32, recordings, "Skin conductance (µS)")
```
```text
make_eda_resting()                                 6.0 µS,  1.3 responses per minute
make_eda_stress()                                 13.3 µS,  3.3 responses per minute
make_eda_sleep()                                   2.9 µS,  0.0 responses per minute
generate_high_arousal(event_rate_multiplier=3)    13.3 µS, 10.5 responses per minute
generate_low_arousal()                             3.0 µS,  0.0 responses per minute
```

![EDA at rest, under stress and during sleep](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/eda_states.png)

### 5.3 Building blocks and detection

```python
from biosignal_simulator.signals.eda import (
    generate_tonic_scl, generate_phasic_scr, scr_biexponential, scr_gaussian_derivative,
    decompose_eda, detect_scr_events,
)

fs = 32
t = np.arange(90 * fs) / fs
rng = np.random.default_rng(4)
level = generate_tonic_scl(t, fs, scl_amplitude=5, drift_rate=0.01, rng=rng, drift_type="sinusoidal")
responses = generate_phasic_scr(t, event_times=np.array([10, 30, 38, 60]), amplitudes=np.array([0.8, 0.5, 0.6, 1.0]),
                                tau_rise=0.8, tau_decay=4, rng=rng)
signal = level + responses

tonic, phasic = decompose_eda(signal, fs)
events = detect_scr_events(phasic, fs, min_amplitude=0.05)
print("Responses found at", t[events["onset_indices"]].round(1), "s, amplitudes", events["amplitudes"].round(2), "µS")

fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), width_ratios=[2, 1])
axes[0].plot(t, signal, label="signal")
axes[0].plot(t, tonic, "--", label="estimated tonic level")
axes[0].plot(t[events["peak_indices"]], signal[events["peak_indices"]], "v", color="tab:red", label="responses")
axes[0].set(xlabel="Time (s)", ylabel="µS")
seconds = np.linspace(-1, 15, 400)
axes[1].plot(seconds, scr_biexponential(seconds, amplitude=1, tau_rise=0.8, tau_decay=4), label="scr_biexponential()")
axes[1].plot(seconds, scr_gaussian_derivative(seconds, amplitude=1, peak_time=2, sigma=1), label="scr_gaussian_derivative()")
axes[1].set(xlabel="Time after the event (s)")
for ax in axes:
    ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()
```
```text
Responses found at [ 9.9 29.9 37.9 59.9] s, amplitudes [0.71 0.43 0.53 0.89] µS
```

![EDA building blocks](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/eda_blocks.png)

## 6. Respiration

Breathing movements in arbitrary units with an RMS value of `amplitude`. Inspiration goes up.

### 6.1 All breathing patterns

```python
from biosignal_simulator.signals.resp import BreathingPattern, batch_generate_resp_patterns

names = [pattern.value for pattern in BreathingPattern if pattern.value != "eupnea"]      # Another name for "normal"
patterns = batch_generate_resp_patterns(names, duration_s=120, resp_rate_hz=0.25, fs=50, seed=1)
show(50, patterns, "Breathing patterns", columns=2)
```

![Breathing patterns](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/resp_patterns.png)

| Setting of `RespConfig` | Default | Meaning |
| :--- | :--- | :--- |
| `fs`, `duration_s` | 32, 60 | Sampling rate in Hz, length in seconds |
| `resp_rate_hz`, `amplitude` | 0.25, 1 | Breathing rate in Hz (0.25 = 15 breaths per minute), RMS value |
| `pattern` | `"normal"` | One of the patterns above |
| `harmonic_k`, `phase_noise_std` | 0.3, 0.1 | Asymmetry and irregularity of normal breathing |

### 6.2 Features and pauses

```python
from biosignal_simulator.signals.resp import make_resp_normal, make_resp_cheyne_stokes, make_resp_hyperventilation

breathing = bss.RespGenerator(bss.RespConfig(fs=50, duration_s=180, pattern="cheyne_stokes", seed=2))
signal = breathing.generate()
pauses = breathing.detect_apneas(min_duration_s=8)
print({name: round(value, 2) for name, value in breathing.compute_features().items()})
print("Pauses:", [f"{pause['onset_s']:.0f}-{pause['offset_s']:.0f} s" for pause in pauses])

fig, ax = plt.subplots(figsize=(10, 2.4))
ax.plot(breathing.t, signal)
for pause in pauses:
    ax.axvspan(pause["onset_s"], pause["offset_s"], color="tab:red", alpha=0.15)
ax.set(xlabel="Time (s)", title="Cheyne-Stokes breathing with the detected pauses")
ax.margins(x=0)
plt.show()

# The same tools for arrays, and the shortcuts
from biosignal_simulator.signals.resp import compute_respiratory_features, detect_apnea_events

for name, recording in {
    "make_resp_normal()": make_resp_normal(seed=2),
    "make_resp_hyperventilation()": make_resp_hyperventilation(seed=2),
    "make_resp_cheyne_stokes()": make_resp_cheyne_stokes(seed=2),
}.items():
    features = compute_respiratory_features(recording, fs=50)
    print(f"{name:30s} {features['resp_rate_bpm']:4.1f} breaths per minute, depth varies by {100 * features['amplitude_cv']:.0f} %,",
          len(detect_apnea_events(recording, fs=50)), "pauses of at least 10 s")
```
```text
{'dominant_freq_hz': 0.25, 'resp_rate_bpm': 14.81, 'mean_amplitude': 2.14, 'amplitude_cv': 0.53, 'spectral_entropy': 1.71, 'ie_ratio_estimate': 0.55}
Pauses: ['46-69 s', '98-125 s']
make_resp_normal()             15.1 breaths per minute, depth varies by 0 %, 0 pauses of at least 10 s
make_resp_hyperventilation()   30.8 breaths per minute, depth varies by 13 %, 0 pauses of at least 10 s
make_resp_cheyne_stokes()      14.7 breaths per minute, depth varies by 54 %, 2 pauses of at least 10 s
```

![Detected breathing pauses](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/resp_pauses.png)

### 6.3 Breathing and heart rate

The heart beats faster during inspiration (respiratory sinus arrhythmia):

```python
breathing = bss.RespGenerator(bss.RespConfig(fs=50, duration_s=60, resp_rate_hz=0.2, seed=3))
movement, rr_intervals = breathing.generate_with_heartbeat_coupling(hr_bpm=65)
beats = np.cumsum(rr_intervals)

fig, ax = plt.subplots(figsize=(10, 2.4))
ax.plot(breathing.t, movement, color="0.7", label="breathing")
ax.set(xlabel="Time (s)", ylabel="Breathing")
rate = ax.twinx()
rate.plot(beats, 60 / rr_intervals, "o-", color="tab:red", markersize=3, label="heart rate")
rate.set_ylabel("Heart rate (BPM)", color="tab:red")
ax.margins(x=0)
plt.show()
```

![Breathing and heart rate](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/resp_heart_rate.png)

### 6.4 Single breaths

```python
from biosignal_simulator.signals.resp import BreathCycleGenerator, RespBreath, generate_single_breath_template

cycles = BreathCycleGenerator(np.random.default_rng(1), resp_rate_hz=0.25, duration_s=120)
sequences = {
    "eupnea": cycles.generate_eupnea(ie_ratio=0.35, amplitude_cv=0.1), "tachypnea": cycles.generate_tachypnea(),
    "bradypnea": cycles.generate_bradypnea(), "hypoventilation": cycles.generate_hypoventilation(),
    "hyperventilation": cycles.generate_hyperventilation(), "Kussmaul": cycles.generate_kussmaul(),
    "Biot": cycles.generate_biot(), "Cheyne-Stokes": cycles.generate_cheyne_stokes(),
    "with apneas": cycles.generate_apnea_events(cycles.generate_eupnea(), apnea_rate=0.15),
}
print(sequences["eupnea"][0])

# A sequence of your own: a deep sigh among normal breaths
own = [RespBreath(onset_s=4.0 * k, cycle_duration_s=4.0, ie_ratio=0.35, amplitude=2.5 if k == 6 else 1.0) for k in range(15)]
t = np.arange(200) / 50
volume = np.concatenate([generate_single_breath_template(t, breath.cycle_duration_s, breath.ie_ratio, breath.amplitude, waveform_type="volume")
                         for breath in own])

fig, axes = plt.subplot_mosaic("AAB;AAB;CCC", figsize=(10, 4.8))
for row, (name, breaths) in enumerate(sequences.items()):
    axes["A"].scatter([breath.onset_s for breath in breaths], [row] * len(breaths),
                      s=[20 * breath.amplitude ** 2 for breath in breaths], color="tab:blue")
axes["A"].set_yticks(range(len(sequences)), sequences)
axes["A"].invert_yaxis()
axes["A"].set(xlabel="Start of the breath (s)", title="Depth of every breath (size of the dot)", xlim=(-3, 121))
for shape in ["volume", "harmonic", "sigmoid", "triangular", "sinusoidal"]:
    breath = generate_single_breath_template(t, cycle_duration_s=4, ie_ratio=0.35, amplitude=1, waveform_type=shape)
    axes["B"].plot(t, breath, label=shape)
axes["B"].set(xlabel="Time (s)", title="waveform_type", ylim=(-1.1, 2.6))
axes["B"].legend(frameon=False, fontsize=8, ncols=2, loc="upper center")
axes["C"].plot(np.arange(len(volume)) / 50, volume)
axes["C"].set(xlabel="Time (s)", title="Own sequence with a sigh")
axes["C"].margins(x=0)
fig.tight_layout()
plt.show()
```
```text
RespBreath(onset_s=0.0, cycle_duration_s=4.119746711596817, ie_ratio=0.3971081919494106, amplitude=1.082161814350116, has_pause=True, pause_duration_s=0.2959139975093269)
```

![Breath sequences and templates](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/resp_breaths.png)

## 7. What every generator can do

### 7.1 Repeatable random signals

```python
ecg = bss.ECGGenerator(bss.ECGConfig(fs=250, duration_s=10, seed=1))
first = ecg.generate()
same = ecg.generate_cached()        # The signal that was returned last
other = ecg.generate()              # A new realisation with the same settings
ecg.reset_rng()                     # Restart the random numbers from the seed
print("cached:", np.array_equal(first, same), "| next:", np.array_equal(first, other),
      "| after reset_rng():", np.array_equal(first, ecg.generate()))
ecg.clear_cache()                   # Forget the signal; generate_cached() would now create a new one
```
```text
cached: True | next: False | after reset_rng(): True
```

### 7.2 Properties and settings

```python
print(ecg.n_samples, "samples from", ecg.t[0], "to", ecg.t[-1], "s")
print(f"RMS {ecg.signal_rms:.4f} mV, standard deviation {ecg.standard_deviation:.4f} mV, "
      f"mean {abs(ecg.mean):.4f} mV, energy {ecg.signal_energy:.1f} mV²")
print("Valid settings:", ecg.validate_parameters())
print("Settings:", len(ecg.describe_parameters()), "values, among them", {key: ecg.summary()[key] for key in ["rhythm_type", "heart_rate_bpm", "seed"]})

ecg.plot(show=False, filepath="ecg.png")      # Quick look at the signal, here also saved to a file
```
```text
2500 samples from 0.0 to 9.996 s
RMS 0.1178 mV, standard deviation 0.1178 mV, mean 0.0000 mV, energy 34.7 mV²
Valid settings: (True, '')
Settings: 18 values, among them {'rhythm_type': 'normal', 'heart_rate_bpm': 75.0, 'seed': 1}
```

![Quick plot of a generator](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/generator_plot.png)

### 7.3 Resampling and baseline removal

```python
from biosignal_simulator.core.base import BaselineRemovalMethod, InterpolationMethod

print("resample():", {method.value: ecg.resample(100, method=method).shape for method in InterpolationMethod})

wander = bss.BaselineWander(amplitude=0.3, seed=2).generate(ecg.n_samples, ecg.fs)
drifting = ecg.generate_cached() + wander
corrected = {f"remove_baseline({method.value!r})": ecg.remove_baseline(method, signal=drifting) for method in BaselineRemovalMethod}
show(250, {"ECG with baseline wander (mV)": drifting, **corrected}, columns=2)
```
```text
resample(): {'linear': (1000,), 'cubic': (1000,), 'spline': (1000,), 'nearest': (1000,), 'lanczos': (1000,)}
```

![Baseline removal](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/generator_baseline.png)

### 7.4 Generators by name

```python
for name in bss.list_generators():
    generator_class = bss.get_generator(name)
    config_class = {"resp": bss.RespConfig}.get(name) or getattr(bss, f"{name.upper()}Config")
    record = generator_class(config_class(seed=1)).to_record()       # The clean signal as a record
    print(f"{name:5s} {generator_class.__name__:15s} {record.n_samples:6d} samples at {record.fs:6.0f} Hz in {record.unit}")
```
```text
ecg   ECGGenerator      5000 samples at    500 Hz in mV
eeg   EEGGenerator      2560 samples at    256 Hz in uV
emg   EMGGenerator     20000 samples at   2000 Hz in uV
ppg   PPGGenerator      1000 samples at    100 Hz in a.u.
eda   EDAGenerator      1920 samples at     32 Hz in uS
resp  RespGenerator     1920 samples at     32 Hz in a.u.
```

## 8. Noise and artifacts

There are 14 kinds of noise and artifacts. Amplitudes are in the unit of the signal they are added to.

### 8.1 All models at a glance

```python
fs, n = 500, 5000
ecg = bss.ECGGenerator(bss.ECGConfig(fs=fs, duration_s=10, seed=1)).generate()

additive = {
    "GaussianNoise": bss.GaussianNoise(std=0.1, seed=1),
    "PinkNoise": bss.PinkNoise(std=0.1, seed=1),
    "BrownNoise": bss.BrownNoise(std=0.1, seed=1),
    "BlueNoise": bss.BlueNoise(std=0.1, seed=1),
    "VioletNoise": bss.VioletNoise(std=0.1, seed=1),
    "ColoredNoise(exponent=0.5)": bss.ColoredNoise(exponent=0.5, std=0.1, seed=1),
    "BaselineWander": bss.BaselineWander(amplitude=0.1, seed=1),
    "PowerlineNoise": bss.PowerlineNoise(f_line_hz=50, amplitude=0.1, seed=1),
    "MotionArtifact": bss.MotionArtifact(lf_amplitude=0.1, enable_impacts=True, impact_rate_hz=0.5, seed=1),
    "ElectrodeNoise": bss.ElectrodeNoise(popcorn_amplitude=0.05, popcorn_rate_hz=2, initial_polarization_mv=0.5, seed=1),
    "EMGArtifact": bss.EMGArtifact(burst_rate_hz=0.5, amplitude_fraction=0.1, seed=1),
    "ImpulseNoise": bss.ImpulseNoise(rate_hz=2, amplitude_scale=0.3, seed=1),
    "CrosstalkNoise": bss.CrosstalkNoise(source_type="resp", coupling_factor=0.1, seed=1),
    "ElectrodeDisplacementNoise": bss.ElectrodeDisplacementNoise(displacement_times=[3, 7], shift_amplitudes=[0.5, -0.8], noise_increments=[0.5, 0.5], seed=1),
    "LightLeakageNoise": bss.LightLeakageNoise(leakage_amplitude=0.1, seed=1),
}
show(fs, {name: model.generate(n, fs) for name, model in additive.items()}, "Additive noise", columns=2)

# These change the signal itself instead of adding something to it
acting = {
    "SensorDetachmentNoise": bss.SensorDetachmentNoise(detachment_time_s=6, transient_amplitude=2, seed=1),
    "PacketLossNoise": bss.PacketLossNoise(loss_rate=0.1, burst_length_samples=50, seed=1),
    "QuantizationNoise(n_bits=4)": bss.QuantizationNoise(n_bits=4, v_range=2.0),
}
show(fs, {name: model.apply(ecg, fs)[0] for name, model in acting.items()}, "Faults of the sensor, the wireless link and the converter")
```

![Additive noise models](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/noise_additive.png)

![Faults of sensor, link and converter](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/noise_faults.png)

| Model | Main settings with their defaults |
| :--- | :--- |
| `GaussianNoise` | `std=1`, `mean=0`, `distribution="gaussian"`, `envelope_type=None`, `spatial_correlation=None` |
| `PinkNoise`, `BrownNoise`, `BlueNoise`, `VioletNoise` | `std=1`, `method="fft"` |
| `ColoredNoise` | `exponent=1`, `std=1`, `method="fft"` |
| `BaselineWander` | `amplitude=0.1`, `f_resp_hz=0.25`, `resp_fraction=0.6`, `drift_fraction=0.3`, `trend_fraction=0.1` |
| `PowerlineNoise` | `f_line_hz=50`, `amplitude=0.05`, `n_harmonics=3`, `freq_std_hz=0.1` |
| `MotionArtifact` | `lf_amplitude=0.2`, `lf_fmin_hz=0.1`, `lf_fmax_hz=10`, `enable_impacts=False`, `enable_cable=False` |
| `ElectrodeNoise` | `popcorn_amplitude=0.05`, `popcorn_rate_hz=5`, `impedance_ohms=5000`, `initial_polarization_mv=15`, `settling_time_s=3` |
| `EMGArtifact` | `amplitude_fraction=0.1`, `burst_rate_hz=2`, `burst_duration_s=0.3`, `tonic_amplitude=0.05`, `fatigue_rate=0` |
| `ImpulseNoise` | `rate_hz=1`, `amplitude_scale=2`, `pulse_shape="gaussian"`, `pulse_width_s=0`, `polarity="bipolar"` |
| `CrosstalkNoise` | `source_type="ecg"`, `coupling_factor=0.1`, `source_config=None`, `target_type=None` |
| `QuantizationNoise` | `n_bits=12`, `v_range=5`, `dither=False`, `saturate=False`, `companding=None`, `noise_shaping_order=0` |
| `SensorDetachmentNoise` | `detachment_time_s=5`, `transient_amplitude=5`, `transient_duration_s=0.2` |
| `ElectrodeDisplacementNoise` | `displacement_times`, `shift_amplitudes`, `noise_increments` (one value per jump) |
| `LightLeakageNoise` | `leakage_amplitude=0.2`, `modulation_frequency_hz=0.25`, `f_line_hz=50`, `harmonic_leakage=0.05` |
| `PacketLossNoise` | `loss_rate=0.05`, `burst_length_samples=5`, `interpolation_mode="zero"` |

Every model also takes a `seed`. Its settings can come from a configuration object instead of keywords, for example `bss.MotionArtifact(bss.MotionArtifactConfig(lf_amplitude=0.3, seed=5))`. All of them with their defaults:

```python
for config_class in [
    bss.GaussianNoiseConfig, bss.ColoredNoiseConfig, bss.BaselineWanderConfig, bss.PowerlineNoiseConfig,
    bss.MotionArtifactConfig, bss.ElectrodeNoiseConfig, bss.EMGArtifactConfig, bss.ImpulseNoiseConfig,
    bss.CrosstalkNoiseConfig, bss.QuantizationNoiseConfig, bss.SensorDetachmentConfig,
    bss.ElectrodeDisplacementConfig, bss.LightLeakageConfig, bss.PacketLossConfig,
]:
    print(config_class())
```
```text
GaussianNoiseConfig(std=1.0, mean=0.0, seed=None)
ColoredNoiseConfig(exponent=1.0, std=1.0, method='fft', seed=None)
BaselineWanderConfig(amplitude=0.1, f_resp_hz=0.25, resp_fraction=0.6, drift_fraction=0.3, trend_fraction=0.1, trend_degree=1, f_resp_variation=0.02, seed=None)
PowerlineNoiseConfig(f_line_hz=50.0, n_harmonics=3, amplitude=0.05, harmonic_decay=1.0, freq_std_hz=0.1, amplitude_mod_depth=0.1, phase_drift_std=0.02, seed=None)
MotionArtifactConfig(lf_amplitude=0.2, lf_fmin_hz=0.1, lf_fmax_hz=10.0, impact_rate_hz=0.1, impact_amplitude=1.0, impact_decay_s=0.2, impact_freq_hz=20.0, cable_amplitude=0.1, enable_lf=True, enable_impacts=False, enable_cable=False, seed=None)
ElectrodeNoiseConfig(enable_popcorn=True, popcorn_amplitude=0.05, popcorn_rate_hz=5.0, enable_impedance_noise=True, impedance_ohms=5000.0, temperature_k=310.0, bandwidth_hz=None, seed=None)
EMGArtifactConfig(fmin_hz=20.0, fmax_hz=500.0, burst_rate_hz=2.0, burst_duration_s=0.3, amplitude_fraction=0.1, seed=None)
ImpulseNoiseConfig(rate_hz=1.0, amplitude_scale=2.0, amplitude_shape=0.5, pulse_width_s=0.0, polarity='bipolar', seed=None)
CrosstalkNoiseConfig(coupling_factor=0.1, source_type='ecg', source_config=None, seed=None)
QuantizationNoiseConfig(n_bits=12, v_range=5.0, dither=False, seed=None, saturate=False)
SensorDetachmentConfig(detachment_time_s=5.0, transient_duration_s=0.2, transient_amplitude=5.0, noise_level_uv=10.0, seed=None)
ElectrodeDisplacementConfig(displacement_times=[3.0, 7.0], shift_amplitudes=[0.5, -0.3], noise_increments=[2.0, 1.5], seed=None)
LightLeakageConfig(leakage_amplitude=0.2, modulation_frequency_hz=0.25, f_line_hz=50.0, harmonic_leakage=0.05, seed=None)
PacketLossConfig(loss_rate=0.05, burst_length_samples=5, interpolation_mode='zero', seed=None)
```

### 8.2 White noise: distribution and envelope

```python
distributions = {name: bss.GaussianNoise(std=1, distribution=name, seed=2).generate(n, fs)
                 for name in ["gaussian", "uniform", "laplacian", "student_t", "cauchy"]}
envelopes = {
    "sinusoidal": bss.GaussianNoise(envelope_type="sinusoidal", envelope_params={"freq_hz": 0.3, "depth": 0.8}, seed=2),
    "exponential": bss.GaussianNoise(envelope_type="exponential", envelope_params={"decay_rate": 0.4}, seed=2),
    "random_walk": bss.GaussianNoise(envelope_type="random_walk", envelope_params={"step_std": 0.01}, seed=2),
}
show(fs, {**{f"distribution={name!r}": noise for name, noise in distributions.items()},
          **{f"envelope_type={name!r}": model.generate(n, fs) for name, model in envelopes.items()}}, columns=2)
```

![White noise options](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/noise_white.png)

### 8.3 Coloured noise

The power falls or rises with the frequency as \(1/f^{\alpha}\):

```python
colours = {
    "violet (exponent -2)": bss.VioletNoise(seed=3), "blue (-1)": bss.BlueNoise(seed=3), "white (0)": bss.GaussianNoise(seed=3),
    "pink (1)": bss.PinkNoise(seed=3), "brown (2)": bss.BrownNoise(seed=3),
}
bss.plot_psd_comparison({name: model.generate(100_000, fs) for name, model in colours.items()}, fs=fs, fmin=1, fmax=200)
plt.show()
```

![Spectra of coloured noise](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/noise_colours.png)

### 8.4 Movement, mains and muscle in detail

```python
parts = {
    "MotionArtifact: slow movement": bss.MotionArtifact(lf_amplitude=0.2, lf_fmax_hz=5, seed=4),
    "MotionArtifact: impacts": bss.MotionArtifact(enable_lf=False, enable_impacts=True, impact_rate_hz=0.6, impact_freq_hz=15, seed=4),
    "MotionArtifact: moving cable": bss.MotionArtifact(enable_lf=False, enable_cable=True, cable_amplitude=0.1, seed=4),
    "BaselineWander: breathing only": bss.BaselineWander(resp_fraction=1, drift_fraction=0, trend_fraction=0, seed=4),
    "BaselineWander: drift only": bss.BaselineWander(resp_fraction=0, drift_fraction=1, trend_fraction=0, seed=4),
    "ImpulseNoise: double-exponential pulses": bss.ImpulseNoise(rate_hz=1, pulse_shape="double_exponential", pulse_width_s=0.1, polarity="positive", seed=4),
    "EMGArtifact: bursts and tonic activity": bss.EMGArtifact(burst_rate_hz=0.5, burst_duration_s=0.8, tonic_amplitude=0.1, seed=4),
    "ElectrodeNoise: settling potential": bss.ElectrodeNoise(initial_polarization_mv=5, settling_time_s=2, popcorn_amplitude=0.1, popcorn_rate_hz=1, seed=4),
}
show(fs, {name: model.generate(n, fs) for name, model in parts.items()}, columns=2)
```

![Components of the noise models](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/noise_details.png)

### 8.5 Wearables: lost packets and coarse converters

```python
ppg = bss.PPGGenerator(bss.PPGConfig(fs=100, duration_s=6, seed=3)).generate()
versions = {"original": ppg}
for mode in ["zero", "hold", "linear", "cubic"]:
    link = bss.PacketLossNoise(loss_rate=0.25, burst_length_samples=15, interpolation_mode=mode, seed=1)
    versions[f"25 % lost, interpolation_mode={mode!r}"], error = link.apply(ppg, 100)
versions["4 bits"], error = bss.QuantizationNoise(n_bits=4, v_range=8, saturate=True).apply(ppg)
versions["4 bits with dither"], error = bss.QuantizationNoise(n_bits=4, v_range=8, dither=True, seed=1).apply(ppg)
versions["4 bits, mu-law"], error = bss.QuantizationNoise(n_bits=4, v_range=8, companding="mu_law").apply(ppg)
show(100, versions, "PPG of a wearable", columns=2)
```

![Packet loss and quantization](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/noise_wearable.png)

### 8.6 What every noise model can do

```python
noise = bss.PowerlineNoise(amplitude=0.05, seed=6)

once = noise.generate(n, fs)                                       # Noise alone
noise.reset_rng()                                                  # Back to the start of the random sequence
print("Repeatable:", np.array_equal(once, noise.generate(n, fs)))

noisy, added = noise.apply(ecg, fs)                                # Signal plus noise, and the noise
scaled = noise.generate_scaled(ecg, snr_db=10, fs=fs)              # Noise that gives an SNR of 10 dB
print("SNR:", round(10 * np.log10(np.var(ecg) / np.mean(scaled ** 2)), 2), "dB")

print("Channels:", noise.generate_multichannel(n_channels=3, n_samples=n, fs=fs).shape,
      "| batch:", noise.generate_batch(n_samples=n, fs=fs, batch_size=8).shape)
print({key: value for key, value in noise.describe_parameters().items() if key in ("f_line_hz", "amplitude", "seed")})

# Noise that is correlated between the channels
matrix = np.array([[1.0, 0.8, 0.4], [0.8, 1.0, 0.6], [0.4, 0.6, 1.0]])
correlated = bss.PinkNoise(seed=1, spatial_correlation=matrix).generate_multichannel(3, 100_000, fs)
print("Correlation:", np.corrcoef(correlated)[0].round(2))

noise.plot(1000, fs, show=False)                                   # Quick look
bss.plot_noise_characterization(noise, n_samples=20_000, fs=fs)    # Waveform, distribution, spectrum, autocorrelation
plt.show()
```
```text
Repeatable: True
SNR: 10.0 dB
Channels: (3, 5000) | batch: (8, 5000)
{'seed': 6, 'f_line_hz': 50.0, 'amplitude': 0.05}
Correlation: [1.   0.8  0.42]
```

![Quick plot of a noise model](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/noise_plot.png)

![Characterisation of a noise model](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/noise_characterization.png)

## 9. Mixing signal and noise

### 9.1 One target SNR for all noise

`SignalMixer` adds the noise models, scales their sum to the target SNR and returns a `SignalRecord` with every part:

```python
ecg = bss.ECGGenerator(bss.ECGConfig(fs=500, duration_s=10, heart_rate=72, seed=1))
record = bss.SignalMixer(
    signal_generator=ecg,
    noise_models=[bss.BaselineWander(amplitude=0.2, seed=2), bss.PowerlineNoise(amplitude=0.05, seed=3), bss.EMGArtifact(seed=4)],
    target_snr_db=6.0,
).mix()

print("SNR:", round(record.snr_db, 2), "dB")
for name, noise in record.noise_components.items():
    print(f"{name:15s} {np.std(noise):.3f} mV RMS")

bss.plot_record(record)
plt.show()
```
```text
SNR: 6.0 dB
BaselineWander  0.050 mV RMS
PowerlineNoise  0.012 mV RMS
EMGArtifact     0.025 mV RMS
```

![Mixed record with its components](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/mix_record.png)

Without `target_snr_db`, every model keeps the amplitude of its own settings.

### 9.2 An SNR for every noise model

```python
record = bss.SignalMixer(ecg, [
    (bss.BaselineWander(seed=2), 0.0),        # Baseline wander at 0 dB
    (bss.PowerlineNoise(seed=3), 15.0),       # Mains interference at 15 dB
    (bss.GaussianNoise(seed=5), 25.0),        # White noise at 25 dB
]).mix()

from biosignal_simulator.core.math_utils import compute_snr_components
print({name: round(snr, 1) for name, snr in compute_snr_components(record.clean, record.noise_components).items()})
print("Together:", round(record.snr_db, 2), "dB")
```
```text
{'BaselineWander': 0.0, 'PowerlineNoise': 15.0, 'GaussianNoise': 25.0}
Together: -0.15 dB
```

### 9.3 Schedules: noise that changes over time

```python
t = np.linspace(0, 10, 1000)
ramp = bss.RampSchedule(control_times=[0, 5, 10], levels=[0, 1, 0.3])
schedules = {
    "RampSchedule": ramp,
    "StepSchedule": bss.StepSchedule(breakpoints=[2, 6], levels=[0.2, 1.0, 0.5]),
    "PeriodicSchedule": bss.PeriodicSchedule(base_level=0.5, modulation_amplitude=0.4, frequency_hz=0.3),
    "SigmoidSchedule": bss.SigmoidSchedule(start_level=0.1, end_level=1.0, midpoint_s=5, slope=2),
    "StochasticSchedule": bss.StochasticSchedule(initial_level=0.5, step_std=0.015, seed=2),
    "Arithmetic: 1 - 0.5 * ramp": 1 - 0.5 * ramp,
    "CompositeSchedule: maximum of two": bss.CompositeSchedule(ramp, 0.4, operator="max"),
    "Product of two schedules": ramp * bss.PeriodicSchedule(1.0, 0.5, 1.0),
}
show(100, {name: schedule.get_envelope(t) for name, schedule in schedules.items()}, columns=2)

# A NoiseScheduler is a noise model whose RMS value follows a schedule, here in mV
varying = bss.NoiseScheduler(bss.PinkNoise(seed=1), schedule=0.2 * schedules["StepSchedule"])
noise = varying.generate(5000, 500)
print("Two channels:", varying.generate_multichannel(2, 5000, 500).shape, "| settings:", list(varying.describe_parameters()))
show(500, {"pink noise with a StepSchedule (mV)": noise, "ECG with this noise (mV)": ecg.generate_cached() + noise})
```
```text
Two channels: (2, 5000) | settings: ['seed', 'schedule', 'noise_model', 'noise_model_params']
```

![Schedules](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/mix_schedules.png)

![Noise that follows a schedule](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/mix_scheduled_noise.png)

### 9.4 An SNR that changes over time

A schedule can also be the target SNR itself:

```python
from biosignal_simulator.metrics import compute_snr_segmental

long_ecg = bss.ECGGenerator(bss.ECGConfig(fs=500, duration_s=60, hr_variability_std=0.01, seed=1))
target = bss.RampSchedule(control_times=[0, 60], levels=[25, 0])          # From 25 dB down to 0 dB
record = bss.SignalMixer(long_ecg, [bss.PinkNoise(seed=2)], target_snr_db=target).mix()
measured = compute_snr_segmental(record.clean, record.noisy, fs=500, segment_s=5)

fig, axes = plt.subplots(2, 1, figsize=(10, 3.6), sharex=True)
axes[0].plot(record.t, record.noisy, linewidth=0.5)
axes[0].set_ylabel("mV")
axes[1].plot(record.t, target.get_envelope(record.t), label="target")
axes[1].plot(np.arange(len(measured)) * 5 + 2.5, measured, "o", label="measured in segments of 5 s")
axes[1].set(xlabel="Time (s)", ylabel="SNR (dB)")
axes[1].legend(frameon=False)
fig.tight_layout()
plt.show()
```

![SNR schedule](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/mix_snr_schedule.png)

### 9.5 Scaling noise yourself

The controllers work on plain arrays and return the scaled noise:

```python
from biosignal_simulator.composer.snr_controller import dynamic_snr_gain
from biosignal_simulator.core.base import snr_gain

clean = ecg.generate_cached()


def snr(noise):
    return round(float(10 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2))), 1)


print("SNRController:         ", snr(bss.SNRController(bss.PinkNoise(seed=1), target_snr_db=10).apply(clean, fs=500)), "dB")
print("CompositeSNRController:", snr(bss.CompositeSNRController([(bss.PinkNoise(seed=1), 10), (bss.GaussianNoise(seed=2), 10)]).apply(clean, fs=500)), "dB")
# Keeps the SNR in every window of 0.5 s, so the value of the whole record differs a little
print("DynamicSNRController:  ", snr(bss.DynamicSNRController(bss.PinkNoise(seed=1), snr_schedule=bss.RampSchedule([0, 10], [10, 10])).apply(clean, fs=500)), "dB")

raw = bss.PinkNoise(seed=1).generate(len(clean), 500)
print("snr_gain():            ", snr(raw * snr_gain(raw, clean, snr_db=10)), "dB")
print("dynamic_snr_gain():    ", snr(raw * dynamic_snr_gain(raw, clean, 500, bss.RampSchedule([0, 10], [10, 10]))), "dB")
```
```text
SNRController:          10.0 dB
CompositeSNRController: 7.0 dB
DynamicSNRController:   10.3 dB
snr_gain():             10.0 dB
dynamic_snr_gain():     10.3 dB
```

### 9.6 Artifacts at chosen times and channels

```python
leads = bss.ECGGenerator(bss.ECGConfig(fs=500, duration_s=12, lead_type="12lead", seed=1)).generate()[:3]

injector = bss.ArtifactInjector()
injector.add(bss.MotionArtifact(lf_amplitude=0.4, seed=1), timestamps_s=[2.0], duration_s=2.0)                                  # All channels
injector.add(bss.PowerlineNoise(amplitude=0.15, seed=2), timestamps_s=[6.0], duration_s=3.0, target_channels=[1], fade_in_s=0.5)  # Only lead II
injector.add(bss.ImpulseNoise(rate_hz=5, amplitude_scale=0.3, seed=3), timestamps_s=[5, 10], duration_s=1.0, target_channels=[2], jitter_std_s=0.2)
noisy = injector.apply(leads, fs=500)
show(500, dict(zip(["Lead I: movement at 2 s", "Lead II: also mains at 6 s", "Lead III: also spikes near 5 and 10 s"], noisy)))
```

![Artifacts at chosen times](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/mix_injector.png)

### 9.7 Several signal sources

`composite_signals` adds other generators with a weight, for example breathing and a fetal heartbeat to a maternal ECG:

```python
mother = bss.ECGGenerator(bss.ECGConfig(fs=500, duration_s=6, heart_rate=75, seed=1))
fetus = bss.ECGGenerator(bss.ECGConfig(fs=500, duration_s=6, heart_rate=140, seed=2))
breathing = bss.RespGenerator(bss.RespConfig(fs=500, duration_s=6, seed=3))
record = bss.SignalMixer(mother, [bss.GaussianNoise(seed=4)], target_snr_db=25,
                         composite_signals=[(fetus, 0.2), (breathing, 0.05)], metadata={"subject": "simulated pregnancy"}).mix()
show(500, {"clean: mother + 0.2 x fetus + 0.05 x breathing": record.clean, "noisy": record.noisy})
print(record.metadata["subject"])
```
```text
simulated pregnancy
```

![Maternal and fetal ECG](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/mix_sources.png)

## 10. Records and files

### 10.1 What a record holds

```python
ecg = bss.ECGGenerator(bss.ECGConfig(fs=250, duration_s=10, seed=1))
record = bss.SignalMixer(ecg, [bss.BaselineWander(amplitude=0.2, seed=2), bss.GaussianNoise(std=0.1, seed=3)], target_snr_db=12,
                         metadata={"subject": "demo"}).mix()

print(record)
print(f"{record.n_channels} channel, {record.n_samples} samples, {record.duration_s} s at {record.sampling_rate} Hz in {record.unit}")
print(f"SNR {record.snr_db:.1f} dB, as a ratio {record.snr_linear:.1f}")
print(f"Range {record.dynamic_range:.2f} mV, clean {record.dynamic_range_clean:.2f} mV "
      f"(also as peak_to_peak {record.peak_to_peak:.2f} and peak_to_peak_clean {record.peak_to_peak_clean:.2f})")
print("Valid:", record.is_valid, "| artifact flags:", record.has_artifacts, "|", record.metadata["subject"])
print(record.to_dataframe().iloc[:3].round(4))

record.export_quality_report("report.md")                   # All quality metrics as a Markdown file
print("\n".join(record.summary().splitlines()[11:20]))      # Part of the text summary
record.plot(show=False)
```
```text
SignalRecord(type=ecg, fs=250.0, samples=2500, channels=1, snr=12.00 dB)
1 channel, 2500 samples, 10.0 s at 250.0 Hz in mV
SNR 12.0 dB, as a ratio 15.8
Range 1.02 mV, clean 0.88 mV (also as peak_to_peak 1.02 and peak_to_peak_clean 0.88)
Valid: True | artifact flags: False | demo
         clean   noisy  noise_BaselineWander  noise_GaussianNoise
time_s                                                           
0.000  -0.0418 -0.0136                0.0023               0.0260
0.004  -0.0418 -0.0718                0.0025              -0.0325
0.008  -0.0418 -0.0338                0.0027               0.0053
Signal Amplitude & Statistics:
  Clean RMS:  0.1140
  Noisy RMS:  0.1178
  RMSE Error: 0.0286
  1-D SSIM:   0.3461
  Target SNR: 12 dB
  Actual SNR: 12.00 dB
--------------------------------------------------
Physiological Shape Properties:
```

![Plot of a record](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/record_plot.png)

| Attribute | Content |
| :--- | :--- |
| `clean`, `noisy`, `t`, `fs` | Signals of shape `(samples,)` or `(channels, samples)`, time axis, sampling rate |
| `noise_components` | Every scaled noise signal by its name |
| `snr_db`, `target_snr_db` | Achieved and requested SNR |
| `signal_params`, `noise_params` | All settings, including the seeds |
| `quality_flags`, `quality_metrics`, `metadata` | Automatic checks, statistics, and your own notes |

### 10.2 Seven file formats

The file extension selects the format:

```python
import os

for name in ["ecg.npz", "ecg.h5", "ecg.mat", "ecg.json", "ecg.csv", "ecg.edf", "ecg.hea"]:
    bss.save_record(record, name)            # Same as record.save(name)
    loaded = bss.load_record(name)           # Same as bss.SignalRecord.load(name)
    files = [name, "ecg.dat"] if name == "ecg.hea" else [name]
    size = sum(os.path.getsize(file) for file in files) / 1024
    error = 1000 * np.abs(loaded.noisy - record.noisy).max()
    print(f"{' + '.join(files):18s} {size:5.0f} KB, largest deviation {error:.4f} µV, SNR {loaded.snr_db:.1f} dB")
```
```text
ecg.npz               81 KB, largest deviation 0.0000 µV, SNR 12.0 dB
ecg.h5               105 KB, largest deviation 0.0000 µV, SNR 12.0 dB
ecg.mat              101 KB, largest deviation 0.0000 µV, SNR 12.0 dB
ecg.json             366 KB, largest deviation 0.0000 µV, SNR 12.0 dB
ecg.csv              225 KB, largest deviation 0.0000 µV, SNR 12.0 dB
ecg.edf               21 KB, largest deviation 0.0077 µV, SNR 12.0 dB
ecg.hea + ecg.dat     20 KB, largest deviation 0.0077 µV, SNR 12.0 dB
```

EDF and WFDB (PhysioNet) store 16 bits per sample. The other formats keep the exact values and all settings.

### 10.3 Options of the formats

```python
exporter, importer = bss.BiosignalExporter, bss.BiosignalImporter

exporter.export_edf(record, "patient.edf", patient_id="P001", recording_id="Stress test")
exporter.export_edf_lite(record, "clean_only.edf", use_clean=True)
exporter.export_wfdb(record, "physionet", format_code=212, include_noise=False)
exporter.export_csv(record, "table.csv", delimiter=";")
exporter.export_hdf5(record, "archive.h5", compression="gzip", compression_opts=9)
exporter.export_mat(record, "matlab.mat")
exporter.export_numpy(record, "arrays.npz")
exporter.export_json(record, "compressed.json.gz", compress=True)
table = exporter.export_dataframe(record, column_prefix="ecg_")
print("Columns:", list(table.columns))

for loaded in [
    importer.import_edf("patient.edf"), importer.import_wfdb("physionet"), importer.import_csv("table.csv", delimiter=";"),
    importer.import_hdf5("archive.h5"), importer.import_mat("matlab.mat"), importer.import_numpy("arrays.npz"),
    importer.import_json("compressed.json.gz", compressed=True),
]:
    assert loaded.n_samples == record.n_samples

# Shortcuts of the record itself
record.to_edf_lite("a.edf")
record.to_hdf5("a.h5")
record.to_csv("a.csv")
record.to_numpy("a.npz")
record.to_json("a.json")
copy = bss.SignalRecord.from_json("a.json")
copy = bss.SignalRecord.from_dict(record.to_dict())
print("Copy equals the original:", np.array_equal(copy.noisy, record.noisy))
```
```text
Columns: ['ecg_clean', 'ecg_noisy', 'ecg_noise_BaselineWander', 'ecg_noise_GaussianNoise']
Copy equals the original: True
```

### 10.4 Your own recordings

Add simulated noise to a real recording and keep everything in one record:

```python
from biosignal_simulator.core.record import SignalRecordMetadata, to_serializable

recording = ecg.generate_cached()            # Replace this with your data, e.g. np.loadtxt("my_ecg.txt")
fs = 250
noise = bss.MotionArtifact(seed=7).generate_scaled(recording, snr_db=3, fs=fs)

own = bss.SignalRecord(signal_type="ecg", fs=fs, t=np.arange(len(recording)) / fs, clean=recording, noisy=recording + noise,
                       noise_components={"MotionArtifact": noise}, snr_db=3.0, metadata=to_serializable({"subject": np.int64(17)}))
own.save("own_recording.h5")
show(fs, {"recording (mV)": own.clean, "with motion at 3 dB (mV)": own.noisy})

details = SignalRecordMetadata(signal_type="ecg", fs=fs, signal_duration_s=10, n_channels=1, n_samples=2500, user_notes="resting")
print(SignalRecordMetadata.from_dict(details.to_dict()).user_notes, own.metadata)
```
```text
resting {'subject': 17}
```

![Noise on an own recording](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/record_own.png)

## 11. Quality metrics

All metrics compare a clean reference with a noisy or filtered signal.

### 11.1 Same SNR, different damage

```python
import pandas as pd
from biosignal_simulator.metrics import (
    compute_snr_wideband, compute_psnr, compute_mse, compute_rmse, compute_mae, compute_max_absolute_error,
    compute_prd, compute_prdn, compute_correlation, compute_ssim_1d, compute_ste, compute_qrs_correlation,
)

fs = 500
ecg = bss.ECGGenerator(bss.ECGConfig(fs=fs, duration_s=30, seed=1))
clean = ecg.generate()
noises = {"white": bss.GaussianNoise(seed=2), "baseline": bss.BaselineWander(seed=2), "spikes": bss.ImpulseNoise(seed=2)}

table = {}
for name, model in noises.items():
    noisy = clean + model.generate_scaled(clean, snr_db=10, fs=fs)
    table[name] = {
        "SNR (dB)": compute_snr_wideband(clean, noisy, fs),
        "PSNR (dB)": compute_psnr(clean, noisy),
        "MSE (µV²)": 1e6 * compute_mse(clean, noisy),
        "RMSE (µV)": 1000 * compute_rmse(clean, noisy),
        "PRD (%)": compute_prd(clean, noisy),
        "PRDN (%)": compute_prdn(clean, noisy),
        "correlation": compute_correlation(clean, noisy),
        "MAE (µV)": 1000 * compute_mae(clean, noisy),
        "largest error (µV)": 1000 * compute_max_absolute_error(clean, noisy),
        "SSIM": compute_ssim_1d(clean, noisy),
        "signal to error in the QRS (dB)": compute_ste(clean, noisy, fs),
        "correlation of the QRS": compute_qrs_correlation(clean, noisy, fs)["mean"],
    }
print(pd.DataFrame(table).round(2).to_string())
```
```text
                                   white  baseline   spikes
SNR (dB)                           10.00     10.00    10.00
PSNR (dB)                          26.56     26.56    26.56
MSE (µV²)                        1331.51   1331.51  1331.51
RMSE (µV)                          36.49     36.49    36.49
PRD (%)                            31.62     31.62    31.62
PRDN (%)                           31.62     31.62    31.62
correlation                         0.95      0.95     0.95
MAE (µV)                           29.09     31.21     1.14
largest error (µV)                142.27     69.43  1862.42
SSIM                                0.44      0.59     0.98
signal to error in the QRS (dB)    23.74     23.78    33.10
correlation of the QRS              0.99      1.00     0.98
```

The first seven depend on the noise power only, so they are equal here. The others show how the signal is damaged:

```python
levels = np.arange(-5, 31, 2.5)
fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
for name, model in noises.items():
    versions = [clean + model.generate_scaled(clean, snr_db=level, fs=fs) for level in levels]
    axes[0].plot(levels, [compute_ssim_1d(clean, noisy) for noisy in versions], label=name)
    axes[1].plot(levels, [1000 * compute_mae(clean, noisy) for noisy in versions])
    axes[2].plot(levels, [compute_qrs_correlation(clean, noisy, fs)["mean"] for noisy in versions])
for ax, title in zip(axes, ["SSIM", "MAE (µV)", "Correlation of the QRS complexes"]):
    ax.set(title=title, xlabel="SNR (dB)")
axes[0].legend(frameon=False)
fig.tight_layout()
plt.show()
```

![Metrics against the SNR](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/metrics_curves.png)

### 11.2 SNR in parts

```python
from biosignal_simulator.metrics import (
    compute_snr_segmental, compute_snr_narrowband, compute_snr_spectral, compute_snr_wavelet, compute_snr_adaptive,
)

noisy = clean + bss.GaussianNoise(seed=3).generate_scaled(clean, snr_db=10, fs=fs)
print("Segments of 5 s:          ", compute_snr_segmental(clean, noisy, fs, segment_s=5).round(1), "dB")
print("Only 1 to 40 Hz, filtered:", round(compute_snr_narrowband(clean, noisy, fs, fmin=1, fmax=40), 1), "dB")
print("The same from the spectra:", round(compute_snr_spectral(clean, noisy, fs, fmin=1, fmax=40), 1), "dB")
print("Wavelet bands:            ", {band: round(value, 1) for band, value in compute_snr_wavelet(clean, noisy, fs, level=4).items()}, "dB")
print("Without the clean signal: ", round(compute_snr_adaptive(noisy, fs), 1), "dB")
```
```text
Segments of 5 s:           [ 9.9  9.8 10.4  9.9 10.  10. ] dB
Only 1 to 40 Hz, filtered: 18.4 dB
The same from the spectra: 18.2 dB
Wavelet bands:             {'D1': -8.3, 'D2': 0.4, 'D3': 8.6, 'D4': 15.7, 'A4': 20.3} dB
Without the clean signal:  10.2 dB
```

The last one is a blind estimate for recordings without a clean reference. It needs flat parts in the signal, like those between heartbeats, and fast noise.

### 11.3 Spectral metrics

```python
from biosignal_simulator.metrics import (
    compute_psd, compute_band_power, compute_bandpower_ratio, compute_spectral_flatness, compute_spectral_entropy,
    compute_mean_frequency, compute_median_frequency, compute_spectral_edge_frequency, compute_thd,
)

signals = {
    "EEG, eyes closed": (256, np.ravel(bss.EEGGenerator(bss.EEGConfig(duration_s=60, seed=1)).generate())),
    "Surface EMG": (2000, bss.EMGGenerator(bss.EMGConfig(duration_s=20, seed=1)).generate()),
    "White noise": (500, bss.GaussianNoise(seed=1).generate(20_000, 500)),
}
fig, ax = plt.subplots(figsize=(10, 2.8))
for name, (rate, signal) in signals.items():
    frequencies, power = compute_psd(signal, rate, method="welch")
    ax.semilogy(frequencies, power / power.max(), label=name)
    print(f"{name:17s} median {compute_median_frequency(signal, rate):5.1f} Hz, mean {compute_mean_frequency(signal, rate):5.1f} Hz, "
          f"95 % edge {compute_spectral_edge_frequency(signal, rate, percentile=95):5.1f} Hz, "
          f"flatness {compute_spectral_flatness(signal, rate):.2f}, entropy {compute_spectral_entropy(signal, rate):.2f}")
ax.set(xlabel="Frequency (Hz)", ylabel="PSD / maximum", xlim=(0, 600), ylim=(1e-4, 1.5))
ax.legend(frameon=False)
plt.show()

rate, eeg = signals["EEG, eyes closed"]
print("Alpha power:", round(compute_band_power(eeg, rate, 8, 13)), "µV², alpha/beta:", round(compute_bandpower_ratio(eeg, rate, (8, 13), (13, 30)), 1))
mains = bss.PowerlineNoise(n_harmonics=3, harmonic_decay=1, seed=1).generate(20_000, 1000)
print("Total harmonic distortion of the mains:", round(compute_thd(mains, 1000, fundamental_hz=50, n_harmonics=3), 2))
```
```text
EEG, eyes closed  median  10.2 Hz, mean  17.4 Hz, 95 % edge  71.5 Hz, flatness 0.26, entropy 0.69
Surface EMG       median 244.5 Hz, mean 247.7 Hz, 95 % edge 464.0 Hz, flatness 0.00, entropy 0.86
White noise       median 127.3 Hz, mean 126.5 Hz, 95 % edge 237.1 Hz, flatness 1.00, entropy 1.00
Alpha power: 472 µV², alpha/beta: 2.8
Total harmonic distortion of the mains: 0.36
```

![Spectra of three signals](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/metrics_spectra.png)

## 12. Checking signals

### 12.1 One call for everything

`validate_signal()` looks for technical faults and implausible values. It is a plausibility check, not a clinical assessment.

```python
ecg = bss.ECGGenerator(bss.ECGConfig(fs=500, duration_s=20, heart_rate=72, seed=1)).generate()
report = bss.validate_signal(ecg, fs=500, expected_type="ecg")
print("Passed:", report.is_valid, "| heart rate:", round(report.metrics["heart_rate_bpm"], 1), "BPM")

t = np.arange(len(ecg)) / 500
broken = {
    "lead off": np.where((t > 5) & (t < 8), 0.0, ecg),
    "clipped": np.clip(ecg, -0.05, 0.1),
    "mains": ecg + bss.PowerlineNoise(amplitude=0.1, seed=1).generate(len(ecg), 500),
    "missing samples": np.where(t < 0.01, np.nan, ecg),
}
for name, signal in broken.items():
    print(f"{name}: {bss.validate_signal(signal, 500, 'ecg').warnings}")
```
```text
Passed: True | heart rate: 71.7 BPM
lead off: ['Flatline segments detected: 1 instances found.', 'Abnormal RR variability (SDNN: 553.8 ms) indicates potential arrhythmia (e.g. AFib).']
clipped: ['Signal is clipped (Saturated values ratio: 9.55%).']
mains: ['Significant powerline interference detected at 50 Hz (Spectral ratio: 31.7%).']
missing samples: ['Signal contains NaN values.']
```

### 12.2 Finding the damaged parts

```python
from biosignal_simulator.utils import SignalIntegrityChecker

checker = SignalIntegrityChecker
signal = ecg + 0.05 * np.sin(2 * np.pi * 50 * t)
signal[2500:4000] = signal[2500]                                                       # Lead off for 3 s
signal[6000:6600] += bss.MotionArtifact(lf_amplitude=0.8, seed=2).generate(600, 500)   # Movement

flat = checker.detect_flatline(signal, 500, min_duration_s=0.5)
bursts = checker.detect_motion_bursts(signal, 500, window_s=0.5, threshold_std=4)
print("Flat line from", " and from ".join(f"{start:.1f} to {stop:.1f} s" for start, stop in flat))
print("Movement from", " and from ".join(f"{start:.1f} to {stop:.1f} s" for start, stop in bursts))
print("Mains found, share of the power:", checker.detect_powerline_interference(ecg + 0.05 * np.sin(2 * np.pi * 50 * t), 500, powerline_freq=50))
print("Clipped, share of the samples:", checker.detect_clipping(np.clip(ecg, -0.05, 0.1)))
print("Offset, size:", checker.detect_dc_offset(ecg + 1.0))

fig, ax = plt.subplots(figsize=(10, 2.4))
ax.plot(t, signal, linewidth=0.6)
for start, stop in flat:
    ax.axvspan(start, stop, color="tab:orange", alpha=0.3)
for start, stop in bursts:
    ax.axvspan(start, stop, color="tab:red", alpha=0.2)
ax.set(xlabel="Time (s)", ylabel="mV", title="Flat line (orange) and movement (red)")
ax.margins(x=0)
plt.show()
```
```text
Flat line from 5.0 to 8.0 s
Movement from 12.2 to 13.1 s
Mains found, share of the power: (True, 0.08854396777532088)
Clipped, share of the samples: (True, 0.0955)
Offset, size: (True, 1.0)
```

![Detected faults](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/checks_faults.png)

### 12.3 Checks for every signal type

```python
from biosignal_simulator.utils import PhysiologicalValidator, ValidationReport, validate_config, validate_physiological_bounds

checks = {
    "ecg": PhysiologicalValidator.validate_ecg, "eeg": PhysiologicalValidator.validate_eeg, "emg": PhysiologicalValidator.validate_emg,
    "ppg": PhysiologicalValidator.validate_ppg, "eda": PhysiologicalValidator.validate_eda, "resp": PhysiologicalValidator.validate_resp,
}
for name, check in checks.items():
    config = getattr(bss, "RespConfig" if name == "resp" else f"{name.upper()}Config")(duration_s=60, seed=1)
    generator = bss.get_generator(name)(config)
    warnings, metrics = check(generator.generate(), generator.fs)
    assert (warnings, metrics) == validate_physiological_bounds(generator.generate_cached(), generator.fs, name)
    values = {key: round(value, 2) for key, value in metrics.items() if isinstance(value, float)}
    print(f"{name}: {dict(list(values.items())[:3])}")

print("Beats:", len(PhysiologicalValidator.pan_tompkins_qrs_detector(ecg, 500)))

config = bss.ECGConfig()
config.heart_rate = 500                       # Checked again when a generator uses the settings
try:
    validate_config(config)
except ValueError as error:
    print(error)
```
```text
ecg: {'heart_rate_bpm': 75.33, 'rr_mean_ms': 796.54, 'rr_sdnn_ms': 41.88}
eeg: {'rel_delta': 0.16, 'rel_theta': 0.1, 'rel_alpha': 0.48}
emg: {'mean_frequency_hz': 242.69, 'median_frequency_hz': 240.28}
ppg: {'pulse_rate_bpm': 75.2}
eda: {'eda_mean_microsiemens': 11.33, 'eda_range': 5.35}
resp: {'respiration_rate_cpm': 15.03}
Beats: 24
ECGConfig Validation Errors:
heart_rate must be between 40.0 and 200.0 bpm, got 500
```

### 12.4 Report as a web page

```python
record = bss.SignalMixer(bss.ECGGenerator(bss.ECGConfig(seed=1)), [bss.PowerlineNoise(seed=2)], target_snr_db=5).mix()
report = bss.validate_signal(record.noisy, record.fs, "ecg")
bss.generate_validation_report_html(record, report, "report.html")        # Open it in a browser
print(report.to_json()[:120], "...")
```
```text
{
    "is_valid": false,
    "warnings": [
        "Significant powerline interference detected at 50 Hz (Spectral ratio ...
```

## 13. Plots and dashboards

Every plot function returns the Matplotlib figure, so you can change it or save it with `figure.savefig("name.png")`.

| Function | Shows | Example |
| :--- | :--- | :--- |
| `plot_record()` | Clean signal, noisy signal and noise components | [9.1](#91-one-target-snr-for-all-noise) |
| `plot_multi_lead_ecg()` | Twelve leads on ECG paper | [1.3](#13-twelve-leads) |
| `plot_eeg_spectrogram_and_bands()` | EEG with spectrogram and band powers | [2.2](#22-several-channels-and-their-spectrum) |
| `plot_emg_fatigue_indicators()` | RMS value and falling frequency of an EMG | [3.4](#34-muscle-fatigue) |
| `plot_eda_decomposition()` | Tonic and phasic skin conductance | [5.1](#51-signal-and-components) |
| `plot_psd_comparison()` | Spectra of several signals | [8.3](#83-coloured-noise) |
| `plot_noise_characterization()` | Waveform, distribution, spectrum and autocorrelation of a noise model | [8.6](#86-what-every-noise-model-can-do) |
| `plot_filter_response()` | Magnitude and phase of a filter | below |
| `plot_snr_sweep()` | Results of a sweep | [14.3](#143-benchmark-a-filter) |
| `generate_interactive_html_dashboard()` | Web page with zoomable charts | below |

```python
from scipy import signal as sp_signal

b, a = sp_signal.butter(4, [0.5, 40], btype="bandpass", fs=500)
bss.plot_filter_response(b, a, fs=500, fmax=100, title="Band-pass 0.5 to 40 Hz")
plt.show()

ecg = bss.ECGGenerator(bss.ECGConfig(fs=250, duration_s=20, lead_type="12lead", seed=1))
record = bss.SignalMixer(ecg, [bss.BaselineWander(seed=2), bss.EMGArtifact(seed=3)], target_snr_db=8).mix()
bss.generate_interactive_html_dashboard(record, "dashboard.html")       # Open it in a browser
```

![Filter response](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/plot_filter.png)

The dashboard is a single file without external parts. You can select the channel, zoom, and read off values:

![Interactive dashboard](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial_dashboard.png)

## 14. Experiments

### 14.1 Presets

```python
presets = bss.ClinicalPresets
configs = {
    "get_normal_ecg": presets.get_normal_ecg(duration_s=8), "get_afib_ecg": presets.get_afib_ecg(duration_s=8),
    "get_pvc_ecg": presets.get_pvc_ecg(duration_s=8), "get_vtach_ecg": presets.get_vtach_ecg(duration_s=8),
    "get_sleep_eeg('n3')": presets.get_sleep_eeg("n3", duration_s=8), "get_seizure_eeg": presets.get_seizure_eeg(duration_s=8),
    "get_emg_als": presets.get_emg_als(duration_s=8), "get_emg_myopathy": presets.get_emg_myopathy(duration_s=8),
    "get_resting_resp": presets.get_resting_resp(), "get_tachypnea_resp": presets.get_tachypnea_resp(),
}
generators = {"ECGConfig": bss.ECGGenerator, "EEGConfig": bss.EEGGenerator, "EMGConfig": bss.EMGGenerator, "RespConfig": bss.RespGenerator}

fig, axes = plt.subplots(5, 2, figsize=(10, 5.6))
for ax, (name, config) in zip(axes.flat, configs.items()):
    config.seed = 1
    generator = generators[type(config).__name__](config)
    signal = np.atleast_2d(generator.generate())[0]
    ax.plot(generator.t, signal, linewidth=0.7)
    ax.set_title(name, fontsize=9, loc="left", pad=3)
    ax.margins(x=0)
fig.tight_layout()
plt.show()
```

![Presets](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/experiment_presets.png)

### 14.2 Settings in files

```python
serializer = bss.ConfigSerializer
config = bss.ECGConfig(heart_rate=88, rhythm_type="afib", seed=7)

serializer.save_yaml(config, "ecg.yaml")
serializer.save_json(config, "ecg.json")
print(serializer.load_yaml("ecg.yaml", bss.ECGConfig) == config, serializer.load_json("ecg.json", bss.ECGConfig) == config)

settings = serializer.to_dict(config)                          # Dictionary
text = serializer.to_yaml(config)                              # Text; to_json() works the same way
print(serializer.from_dict(settings, bss.ECGConfig) == serializer.from_yaml(text, bss.ECGConfig)
      == serializer.from_json(serializer.to_json(config), bss.ECGConfig))
print("\n".join(text.splitlines()[:4]))

variants = bss.sweep_config(config, "heart_rate", [60, 90, 120])         # One configuration per value
print([variant.heart_rate for variant in variants])
```
```text
True True
True
duration_s: 10.0
fs: 500.0
heart_rate: 88
hr_variability_std: 0.05
[60, 90, 120]
```

### 14.3 Benchmark a filter

`BenchmarkSuite` runs every combination of settings, applies your filter and measures the result:

```python
from biosignal_simulator.core.math_utils import butter_bandpass

suite = bss.BenchmarkSuite(
    signal_class=bss.ECGGenerator, noise_class=bss.EMGArtifact,
    signal_param_grid={"seed": [1, 2, 3], "duration_s": [20]}, noise_param_grid={"seed": [10]},
    metrics=["snr_wideband", "rmse", "correlation"],
    filter_fn=lambda signal, fs: butter_bandpass(signal, fs, 0.5, 40),
    target_snr_db=[0, 5, 10, 15, 20],
)
results = suite.run()                         # pandas table with one row per run
print(results.groupby("target_snr_db")[["snr_in", "snr_wideband", "rmse", "correlation"]].mean().round(3))

bss.plot_snr_sweep(results)
plt.show()
```
```text
               snr_in  snr_wideband   rmse  correlation
target_snr_db                                          
0                 0.0        12.412  0.028        0.972
5                 5.0        16.992  0.016        0.990
10               10.0        20.879  0.010        0.996
15               15.0        23.538  0.008        0.998
20               20.0        24.888  0.007        0.998
```

![Benchmark of a filter](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/experiment_benchmark.png)

### 14.4 Stress-test your own algorithm

How well does a beat detector work under different noise? The generator knows the true beats:

```python
from biosignal_simulator.signals.ecg import detect_r_peaks


def f1_score(noise_model, snr_db, seed):
    ecg = bss.ECGGenerator(bss.ECGConfig(fs=250, duration_s=60, seed=seed))
    record = bss.SignalMixer(ecg, [noise_model], target_snr_db=snr_db).mix()
    truth = np.array([beat.r_time for beat in ecg.beat_events if 0.1 < beat.r_time < 59.9])
    found = detect_r_peaks(record.noisy, fs=250) / 250            # Put your own detector here
    found = found[(found > 0.1) & (found < 59.9)]
    hits = sum(np.any(np.abs(found - time) < 0.075) for time in truth)
    return 2 * hits / (len(truth) + len(found))


levels = np.arange(-9, 13, 3)
fig, ax = plt.subplots(figsize=(7, 3))
for noise_class in [bss.GaussianNoise, bss.BaselineWander, bss.MotionArtifact, bss.EMGArtifact]:
    scores = [np.mean([f1_score(noise_class(seed=100 + seed), level, seed) for seed in range(5)]) for level in levels]
    ax.plot(levels, scores, "o-", label=noise_class.__name__)
ax.set(xlabel="SNR (dB)", ylabel="F1 score", title="Beat detection under noise", ylim=(0, 1.05))
ax.legend(frameon=False)
plt.show()
```

![Beat detection under noise](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/experiment_detector.png)

This detector looks at 5 to 15 Hz. Baseline wander and muscle activity lie outside this band and do not disturb it (both curves stay at 1), but motion does.

## 15. Signal-processing tools

The functions of `biosignal_simulator.core.math_utils` work on any array.

### 15.1 Filters

All filters are zero-phase: they run forwards and backwards, so they do not shift the signal in time, and their attenuation in dB counts twice.

```python
from biosignal_simulator.core.math_utils import (
    butter_lowpass, butter_highpass, butter_bandpass, butter_notch, bessel_lowpass, bessel_highpass,
    chebyshev1_lowpass, chebyshev1_highpass, chebyshev2_lowpass, chebyshev2_highpass, ellip_lowpass, ellip_highpass,
    detrend_polynomial, moving_average,
)

fs = 500
ecg = bss.ECGGenerator(bss.ECGConfig(fs=fs, duration_s=10, seed=1)).generate()
noisy = ecg + bss.BaselineWander(amplitude=0.2, seed=2).generate(len(ecg), fs) + bss.PowerlineNoise(amplitude=0.1, n_harmonics=1, seed=3).generate(len(ecg), fs)
show(fs, {
    "ECG with baseline wander and mains (mV)": noisy,
    "butter_highpass(0.5 Hz)": butter_highpass(noisy, fs, cutoff=0.5),
    "butter_bandpass(0.5 to 40 Hz)": butter_bandpass(noisy, fs, low=0.5, high=40),
    "butter_notch(50 Hz)": butter_notch(noisy, fs, f_notch=50, q=30),
    "butter_notch() and butter_highpass()": butter_highpass(butter_notch(noisy, fs, 50), fs, 0.5),
    "moving_average(10 samples = one mains period)": moving_average(noisy, window_size=10),
    "detrend_polynomial(degree 6)": detrend_polynomial(noisy, deg=6),
}, columns=2)

# Magnitude response of every filter family, measured with a short pulse
pulse = np.zeros(4096)
pulse[2048] = 1.0
frequencies = np.fft.rfftfreq(4096, 1 / fs)
lowpass = {
    "butter_lowpass": butter_lowpass(pulse, fs, 40), "chebyshev1_lowpass": chebyshev1_lowpass(pulse, fs, 40, rp=1),
    "chebyshev2_lowpass": chebyshev2_lowpass(pulse, fs, 40, rs=40),                 # Here 40 Hz is the edge of the stop band
    "ellip_lowpass": ellip_lowpass(pulse, fs, 40, rp=1, rs=40),
    "bessel_lowpass": bessel_lowpass(pulse, fs, 40),
}
highpass = {
    "butter_highpass": butter_highpass(pulse, fs, 40), "chebyshev1_highpass": chebyshev1_highpass(pulse, fs, 40, rp=1),
    "chebyshev2_highpass": chebyshev2_highpass(pulse, fs, 40, rs=40), "ellip_highpass": ellip_highpass(pulse, fs, 40, rp=1, rs=40),
    "bessel_highpass": bessel_highpass(pulse, fs, 40),
}
fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
for ax, family in zip(axes, [lowpass, highpass]):
    for name, response in family.items():
        ax.plot(frequencies, 20 * np.log10(np.abs(np.fft.rfft(response)) + 1e-9), label=name)
    ax.set(xlabel="Frequency (Hz)", xlim=(0, 120), ylim=(-100, 5))
    ax.legend(frameon=False, fontsize=8)
axes[0].set_ylabel("Gain (dB)")
fig.tight_layout()
plt.show()
```

![Cleaning an ECG](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/tools_filters.png)

![Filter families](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/tools_responses.png)

### 15.2 Levels and statistics

```python
from biosignal_simulator.core.math_utils import (
    compute_rms, normalize_to_rms, db_to_linear, linear_to_db, robust_std, crest_factor, peak_to_average_power_ratio,
    compute_skewness, compute_kurtosis, compute_zcr, compute_shannon_entropy, compute_cross_correlation,
    compute_rmse, compute_ssim_1d,
)

print("Decibels:", round(db_to_linear(3), 3), round(linear_to_db(100), 1), "| scaled to an RMS of 1:", round(compute_rms(normalize_to_rms(ecg, 1.0)), 3))
signals = {
    "ECG": ecg,
    "White noise": bss.GaussianNoise(seed=1).generate(5000, fs),
    "Spikes": bss.ImpulseNoise(rate_hz=5, seed=1).generate(5000, fs),
}
print(f"{'':12s}{'RMS':>8s}{'robust':>8s}{'crest':>8s}{'PAPR':>8s}{'skew':>8s}{'kurt.':>8s}{'ZCR':>8s}{'entropy':>8s}")
for name, x in signals.items():
    values = [compute_rms(x), robust_std(x), crest_factor(x), peak_to_average_power_ratio(x), compute_skewness(x),
              compute_kurtosis(x), compute_zcr(x), compute_shannon_entropy(x, bins=50)]
    print(f"{name:12s}" + "".join(f"{value:8.2f}" for value in values))

filtered = butter_bandpass(noisy, fs, 0.5, 40)
print("Filtered against clean: RMSE", round(compute_rmse(ecg, filtered), 3), "mV, correlation",
      round(compute_cross_correlation(ecg, filtered), 3), ", SSIM", round(compute_ssim_1d(ecg, filtered), 3))
```
```text
Decibels: 1.995 20.0 | scaled to an RMS of 1: 1.0
                 RMS  robust   crest    PAPR    skew   kurt.     ZCR entropy
ECG             0.11    0.02    6.82   16.68    4.65   24.44    0.01    2.43
White noise     1.00    1.00    3.93   11.89    0.06    0.09    0.51    4.78
Spikes          0.44    0.00   38.64   31.74    9.59  615.65    0.01    0.11
Filtered against clean: RMSE 0.023 mV, correlation 0.98 , SSIM 0.767
```

`robust_std()` ignores outliers: for the spikes it is close to 0, while the RMS value is large.

### 15.3 Spectra, correlation and time axes

```python
from biosignal_simulator.core.math_utils import (
    bandpower, spectral_quantile, spectral_shape, autocorrelation, apply_window, interpolate_1d_grid,
    zero_phase_sosfilt, filter_white_noise, slow_fluctuation,
)
from biosignal_simulator.metrics import compute_psd
from scipy import signal as sp_signal

print("Power from 5 to 15 Hz:", f"{bandpower(ecg, fs, fmin=5, fmax=15):.5f}", "mV²")
print("Half of the power lies below", round(spectral_quantile(*compute_psd(ecg, fs), share=0.5), 1), "Hz")

similarity = autocorrelation(ecg, max_lag=2 * fs)
beat = np.argmax(similarity[200:]) + 200
print("The ECG repeats after", beat / fs, "s, i.e.", round(60 * fs / beat), "BPM")

irregular = np.sort(np.random.default_rng(1).uniform(0, 10, 3000))                        # Samples at random times
regular = interpolate_1d_grid(irregular, np.interp(irregular, np.arange(5000) / fs, ecg), np.arange(5000) / fs, method="linear")
print("Resampled from irregular times:", regular.shape)

# Building blocks of the generators
rng = np.random.default_rng(1)
white = rng.normal(size=5000)
sos = sp_signal.butter(2, [8, 13], btype="bandpass", fs=fs, output="sos")
show(fs, {
    "zero_phase_sosfilt(): your own filter, here 8 to 13 Hz": zero_phase_sosfilt(sos, ecg),
    "filter_white_noise(): 8 to 13 Hz noise, even at the edges": filter_white_noise(sos, white),
    "slow_fluctuation(): random course below 0.5 Hz": slow_fluctuation(rng, 5000, fs, cutoff_hz=0.5),
    "spectral_shape(): white noise turned into 1/f noise": np.fft.irfft(np.fft.rfft(white) * spectral_shape(5000, fs, exponent=1.0), 5000),
    "apply_window(): Hann window": apply_window(white, "hann"),
})
```
```text
Power from 5 to 15 Hz: 0.00608 mV²
Half of the power lies below 9.2 Hz
The ECG repeats after 0.818 s, i.e. 73 BPM
Resampled from irregular times: (5000,)
```

![Building blocks](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/tools_blocks.png)

## 16. Your own models

### 16.1 Generator, noise model and schedule

Every class that inherits from `BaseSignal` gets all methods of chapter 7 and works with the mixer, the plots and the files. It only needs `generate()` and `validate_parameters()`. Noise models and schedules work the same way:

```python
from dataclasses import dataclass
from biosignal_simulator.core.base import NoiseConfig, SignalConfig, validate_params
from biosignal_simulator.composer.scheduler import BaseSchedule


@dataclass
class BloodPressureConfig(SignalConfig):                      # Adds to fs, duration_s and seed
    systolic: float = 120.0
    diastolic: float = 80.0
    heart_rate: float = 70.0


class BloodPressureGenerator(bss.BaseSignal):
    """Arterial pressure in mmHg: a pulse wave between the diastolic and the systolic pressure."""

    def __init__(self, config):
        super().__init__(fs=config.fs, duration_s=config.duration_s, seed=config.seed)
        self.config = config                                  # Its fields are stored with every record

    def validate_parameters(self):
        return self.config.systolic > self.config.diastolic, "The systolic pressure must be above the diastolic pressure"

    @validate_params                                          # Checks the parameters before every call
    def generate(self):
        pulse = bss.make_ppg_normal(self.duration_s, self.config.heart_rate, self.fs, seed=int(self.rng.integers(1 << 31)))
        pulse = (pulse - pulse.min()) / np.ptp(pulse)
        return self.config.diastolic + (self.config.systolic - self.config.diastolic) * pulse


@dataclass
class ClickConfig(NoiseConfig):                               # Adds to seed
    interval_s: float = 1.0
    amplitude: float = 1.0


class ClickNoise(bss.BaseNoiseModel):
    """A click every `interval_s` seconds."""

    def __init__(self, config):
        super().__init__(seed=config.seed)
        self.config = config

    def generate(self, n_samples, fs):
        noise = np.zeros(n_samples)
        noise[:: int(self.config.interval_s * fs)] = self.config.amplitude * self.rng.choice([-1, 1])
        return noise


class WalkingSchedule(BaseSchedule):
    """Level 1 while a person walks for 3 s, then 0 during a rest of 2 s."""

    def get_envelope(self, t):
        return np.where(t % 5 < 3, 1.0, 0.0)


pressure = BloodPressureGenerator(BloodPressureConfig(fs=125, duration_s=10, systolic=135, seed=1))
walking = bss.NoiseScheduler(bss.MotionArtifact(seed=3), schedule=4 * WalkingSchedule())
record = bss.SignalMixer(pressure, [ClickNoise(ClickConfig(interval_s=2, amplitude=15, seed=2)), walking]).mix()
print("Registered:", bss.list_generators())
print(bss.get_generator("bloodpressure").__name__, "| SNR:", round(record.snr_db, 1), "dB | settings:", record.signal_params["systolic"])
show(125, {"clean (mmHg)": record.clean, "with clicks and movement while walking (mmHg)": record.noisy})
```
```text
Registered: ['ecg', 'eeg', 'emg', 'ppg', 'eda', 'resp', 'bloodpressure']
BloodPressureGenerator | SNR: 28.5 dB | settings: 135
```

![Own generator and own noise model](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/extend_own.png)

### 16.2 A rhythm of your own

Beat times, types and intervals come from a list of `BeatEvent` objects. Override `generate()` to build your own list:

```python
from biosignal_simulator.signals.ecg import BeatEvent, ECGGenerator


class BigeminyGenerator(ECGGenerator):
    """Every sinus beat is followed by a premature ventricular contraction."""

    def generate(self):
        self.beat_events = []
        for time in np.arange(0.4, self.duration_s, 1.6):
            self.beat_events.append(BeatEvent(r_time=time))
            self.beat_events.append(BeatEvent(r_time=time + 0.5, beat_type="pvc", qrs_width=0.16, has_p_wave=False))
        vcg = self._build_vcg_from_events(self.beat_events, self.t)
        return self._select_output(vcg, self.dower_matrix @ vcg)


leads = BigeminyGenerator(bss.ECGConfig(duration_s=8, lead_type="12lead")).generate()
show(500, {"Bigeminy, lead II (mV)": leads[1], "Lead V1 (mV)": leads[6]})
```

![Own ECG rhythm](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/tutorial/extend_rhythm.png)

### 16.3 Errors

Invalid settings raise a `ValueError` with the allowed range. The other errors share the base class `BiosignalError`:

```python
from biosignal_simulator.core.base import (
    BiosignalError, ParameterValidationError, SignalGenerationError, NoiseGenerationError, SignalProcessingError, RegistryError,
    SignalRegistry,
)

try:
    bss.ECGConfig(heart_rate=500)
except ValueError as error:
    print("ValueError:", error)
try:
    BloodPressureGenerator(BloodPressureConfig(fs=125, duration_s=10, systolic=70)).generate()
except ParameterValidationError as error:
    print("ParameterValidationError:", error)
try:
    bss.get_generator("unknown")
except RegistryError as error:
    print("RegistryError:", error)

for error in (SignalGenerationError, NoiseGenerationError, SignalProcessingError):      # For errors in your own models
    assert issubclass(error, BiosignalError)
print("Generators register themselves:", isinstance(BloodPressureGenerator, SignalRegistry))
```
```text
ValueError: ECGConfig Validation Errors:
heart_rate must be between 40.0 and 200.0 bpm, got 500
ParameterValidationError: Validation failed for BloodPressureGenerator: The systolic pressure must be above the diastolic pressure
RegistryError: Unknown signal generator 'unknown'. Registered options: ['ecg', 'eeg', 'emg', 'ppg', 'eda', 'resp', 'bloodpressure', 'bigeminy']
Generators register themselves: True
```

## 17. Command line

The command `biosignal-sim` does the same without any Python code. `biosignal-sim <command> --help` lists all options.

### 17.1 Generate, check and plot

```bash
biosignal-sim generate --type ecg --rhythm afib --hr 90 --lead-type 12lead --noise baseline powerline:20 --snr 12 --seed 42 --output afib.edf
biosignal-sim validate afib.edf --html report.html
biosignal-sim plot afib.edf --style ecg-12 --output afib.png
```
```text
$ biosignal-sim generate
Initializing ECG Signal Generator...
Synthesizing waveforms and injecting noise contamination...
Exporting biopotentials to 'afib.edf'...
SignalRecord(type=ecg, fs=500.0, samples=5000, channels=12, snr=12.00 dB)
Signal generation and export completed successfully.
$ biosignal-sim validate
Loading signal record for verification: 'afib.edf'...
Record loaded successfully. Analyzing waveforms and metrics...

==================================================
            SIGNAL VALIDATION REPORT
==================================================
Signal Class:       ECG
Sampling Frequency: 500 Hz
Channels:           12
Total Duration:     10.00 s
Total Data Points:  5000
Overall Status:     WARNINGS PENDING
--------------------------------------------------
Measured Metrics:
  - clipping_ratio              : 0.0000
  - dc_offset                   : -0.0000
  - flatline_segments           : []
  - powerline_interference_ratio: 0.0096
  - motion_bursts_count         : 0
  - detected_peaks_count        : 15
  - heart_rate_bpm              : 86.2600
  - rr_mean_ms                  : 695.5714
  - rr_sdnn_ms                  : 112.3062
--------------------------------------------------
Active Warnings:
  [!] Abnormal RR variability (SDNN: 112.3 ms) indicates potential arrhythmia (e.g. AFib).
==================================================

Exporting HTML validation report to 'report.html'...
HTML report generated successfully.
$ biosignal-sim plot
Loading 'afib.edf' for visualization...
Rendering graphic using visualization style: 'ecg-12'...
Successfully saved rendered graphic to 'afib.png'
```

| Style of `plot` | Shows |
| :--- | :--- |
| `standard` | Clean signal, noisy signal and noise components |
| `ecg-12` | Leads on ECG paper |
| `eeg-bands`, `emg-fatigue`, `eda-decomp` | The special plots for EEG, EMG and EDA |
| `dashboard` | Interactive web page, with an `.html` file as output |

### 17.2 Settings from a file

`params` accepts all fields of the configuration classes:

```yaml
# record.yaml
signal:
  type: ppg
  params: {fs: 125, duration_s: 30, heart_rate: 66, seed: 1}
noise:
  - type: motion
    params: {lf_amplitude: 0.2, seed: 2}
  - type: gaussian
    params: {seed: 3}
    snr_db: 25            # Optional SNR of this model
mixer:
  target_snr_db: 15       # Optional SNR of all noise together
output:
  path: ppg.h5
```

```bash
biosignal-sim generate --config record.yaml
```
```text
Loading simulation script from 'record.yaml'...
SignalRecord(type=ppg, fs=125.0, samples=3750, channels=1, snr=15.00 dB)
Successfully generated and exported signal to 'ppg.h5'
```

### 17.3 Sweep a setting

```bash
biosignal-sim sweep --type ecg --param snr --values "[0, 10, 20]" --noise motion --seed 1 --output sweep.csv
biosignal-sim sweep --type ecg --param rhythm_type --values normal,afib,pvc --noise gaussian --snr 10 --seed 1 --output rhythms.csv
```
```text
$ biosignal-sim sweep
Initializing Parameter Grid Sweep Experiment...
Sweeping 'snr' over: [0, 10, 20]
Signal: ECG, Noise: motion
  Running simulation step for snr = 0...
  Running simulation step for snr = 10...
  Running simulation step for snr = 20...
Sweep completed. Saving experimental metrics to 'sweep.csv'...

Sweep summary results:
      sweep_value    snr_target_db  snr_achieved_db             rmse      correlation
                0                0                0         0.114047         0.698415
               10               10               10        0.0360648         0.952971
               20               20               20        0.0114047         0.995039

$ biosignal-sim sweep
Initializing Parameter Grid Sweep Experiment...
Sweeping 'rhythm_type' over: ['normal', 'afib', 'pvc']
Signal: ECG, Noise: gaussian
  Running simulation step for rhythm_type = normal...
  Running simulation step for rhythm_type = afib...
  Running simulation step for rhythm_type = pvc...
Sweep completed. Saving experimental metrics to 'rhythms.csv'...

Sweep summary results:
      sweep_value    snr_target_db  snr_achieved_db             rmse      correlation
           normal               10               10        0.0360648         0.953244
             afib               10               10        0.0377336         0.953314
              pvc               10               10        0.0581739         0.953971
```

### 17.4 Overview and wizard

```bash
biosignal-sim list               # All signals, rhythms, noise types and file formats
biosignal-sim interactive        # Asks for the settings step by step
```

<details>
<summary>Output of <code>biosignal-sim list</code></summary>

```text
============================================================
          PLATFORM ALGORITHMS & CAPABILITIES
============================================================
Signal Waveform Generators:
  - ecg                   : ECG cardiac rhythm engine (arrhythmias, 12 leads, VCG)
  - eeg                   : EEG neural oscillations (sleep stages, seizures)
  - emg                   : EMG intramuscular & surface (contractions, pathologies, fatigue)
  - ppg                   : PPG pulse waveforms (dicrotic wave, VPG/APG derivatives)
  - eda                   : EDA electrodermal activity (tonic SCL + phasic SCR)
  - resp                  : Respiration waves (apnea, Biot, Cheyne-Stokes, Kussmaul)
------------------------------------------------------------
Cardiac Rhythms (ECG):
  normal, bradycardia, tachycardia, afib, aflutter, pvc
  pac, vtach, vfib, av_block, wenckebach, complete_av_block
  rbbb, lbbb, wpw, long_qt, stemi, ischemia
------------------------------------------------------------
Noise Contaminations & Artifacts:
  - gaussian              : white Gaussian noise
  - colored               : 1/f^a noise with a selectable exponent
  - pink                  : 1/f noise
  - brown                 : 1/f^2 noise
  - blue                  : noise that rises with f
  - violet                : noise that rises with f^2
  - baseline              : low-frequency baseline drift and respiratory wander
  - powerline             : 50/60 Hz powerline interference + harmonics
  - motion                : cable displacement transients & movement artifacts
  - electrode             : electrode contact noise with popcorn (telegraph) steps
  - emg_artifact          : muscle activity bursts
  - impulse               : random spikes
  - quantization          : analog-to-digital converter resolution
  - crosstalk             : leakage from another biosignal
  - sensor_detachment     : temporary loss of electrode contact
  - electrode_displacement: baseline steps of shifted electrodes
  - light_leakage         : ambient light in optical sensors
  - packet_loss           : wireless packet drops (Markov model)
------------------------------------------------------------
File Formats (validate and plot read them as well):
  - .npz                  : compressed NumPy archive
  - .csv                  : text table with metadata in header comments
  - .h5, .hdf5            : HDF5 with gzip compression
  - .edf                  : European Data Format
  - .hea, .dat            : WFDB (PhysioNet) format 16
  - .mat                  : MATLAB struct
  - .json, .json.gz       : JSON text
============================================================
```

</details>

From Python, the same commands are available as `main()`:

```python
from biosignal_simulator.cli import main

main(["generate", "--type", "eda", "--duration", "60", "--seed", "3", "--output", "eda.csv"])
print(bss.load_record("eda.csv"))
```
```text

========================================================================
   ____  _       _____ _                   _   ____  _
  |  _ \(_)     / ____(_)                 | | |  _ \(_)
  | |_) |_  ___| (___  _  __ _ _ __   __ _| | | |_) |_ _ __ ___
  |  _ <| |/ _ \\___ \| |/ _` | '_ \ / _` | | |  _ <| | '_ ` _ \
  | |_) | | (_) |___) | | (_| | | | | (_| | | | |_) | | | | | | |
  |____/|_|\___/_____/|_|\__, |_| |_|\__,_|_| |____/|_|_| |_| |_|
                          __/ |
                         |___/       BIOPOTENTIAL SIMULATION PLATFORM
========================================================================

Initializing EDA Signal Generator...
Synthesizing waveforms and injecting noise contamination...
Exporting biopotentials to 'eda.csv'...
SignalRecord(type=eda, fs=32.0, samples=1920, channels=1, snr=None)
Signal generation and export completed successfully.
SignalRecord(type=eda, fs=32.0, samples=1920, channels=1, snr=None)
```

## 18. Function index

All public classes and functions with their parameters. The link leads to the first example.

<!-- function index: start -->

<details>
<summary><b>ECG</b>: <code>biosignal_simulator.signals.ecg</code> (26 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `ECGRhythm` | The supported ECG rhythms. Values: `normal`, `bradycardia`, `tachycardia`, `afib`, `aflutter`, `pvc`, `pac`, `vtach`, `vfib`, `av_block`, `wenckebach`, `complete_av_block`, `rbbb`, `lbbb`, `wpw`, `long_qt`, `stemi`, `ischemia` | [1.2](#12-all-18-rhythms) |
| `ECGLeadType` | The supported lead configurations. Values: `single`, `vcg`, `12lead` | [1.7](#17-the-sequence-of-beats) |
| `BeatEvent(r_time=0.0, beat_type='normal', pr_interval=0.16, qrs_width=0.08, qt_interval=0.4, st_level=0.0, p_amplitude_scale=1.0, has_p_wave=True, has_delta_wave=False)` | One heartbeat: time, type, intervals and shape flags. | [1.7](#17-the-sequence-of-beats) |
| `VCGWaveComponents(v_P=array, v_Q=array, v_R=array, v_S=array, v_T=array, v_ST=array, amp_P=0.225, amp_Q=0.18, amp_R=1.0, amp_S=0.35, amp_T=0.3, sigma_P=0.018, sigma_Q=0.004, sigma_R=0.009, sigma_S=0.007, sigma_T=0.038, dt_P=-0.15, dt_Q=-0.015, dt_S=0.018, dt_T=0.22)` | Direction, size, width and timing of the P, Q, R, S and T waves of the heart vector. | [1.7](#17-the-sequence-of-beats) |
| `calculate_axis_from_vcg(vcg, t)` | Compute the cardiac electrical axis from the VCG signal. | [1.6](#16-the-heart-vector) |
| `detect_r_peaks(ecg_lead, fs, min_rr_s=0.2)` | Detect the R-peaks of an ECG lead (simple detector after Pan and Tompkins). | [1.5](#15-analysing-beats) |
| `compute_hrv_metrics(r_peaks, fs)` | Compute the heart rate and time-domain HRV metrics from R-peak positions. | [1.5](#15-analysing-beats) |
| `compute_qrs_morphology(ecg_lead, r_peaks, fs)` | Extract basic QRS morphology statistics from a single ECG lead. | [1.5](#15-analysing-beats) |
| `vcg_loop_area(vcg, plane='frontal')` | Compute the area enclosed by the VCG loop projected onto a 2D plane. | [1.6](#16-the-heart-vector) |
| `BeatEventGenerator(rhythm, base_hr_bpm, hrv_std_s, duration_s, rng, config)` | Generator for the sequence of beats of a rhythm.<br/>Methods: `generate()` | [1.7](#17-the-sequence-of-beats) |
| `ECGGenerator(config)` | ECG generator: a heart vector (VCG) made of Gaussian waves, projected to up to 12 leads.<br/>Methods: `generate()`, `validate_parameters()`, `dower_matrix`, `get_12lead_labels()`, `get_vcg_axis()`, `detect_peaks()`, `compute_hrv()`, `get_lead()`, `to_dataframe()`, `summary()` | [1.1](#11-first-signal) |
| `make_normal_sinus(duration_s=10.0, heart_rate=72.0, fs=500.0, lead_type='12lead', seed=None)` | Generate an ECG with normal sinus rhythm. | [1.4](#14-one-function-per-diagnosis) |
| `make_afib(duration_s=10.0, mean_heart_rate=85.0, fs=500.0, lead_type='12lead', seed=None)` | Generate an ECG with atrial fibrillation. | [1.4](#14-one-function-per-diagnosis) |
| `make_vtach(duration_s=10.0, fs=500.0, lead_type='12lead', seed=None)` | Generate an ECG with ventricular tachycardia. | [1.4](#14-one-function-per-diagnosis) |
| `make_vfib(duration_s=10.0, fs=500.0, lead_type='12lead', seed=None)` | Generate an ECG with ventricular fibrillation. | [1.4](#14-one-function-per-diagnosis) |
| `make_stemi(duration_s=10.0, fs=500.0, st_elevation=0.25, heart_rate=72.0, lead_type='12lead', seed=None)` | Generate an ECG with ST elevation (STEMI). | [1.4](#14-one-function-per-diagnosis) |
| `make_complete_av_block(duration_s=15.0, fs=500.0, lead_type='12lead', seed=None)` | Generate an ECG with third-degree (complete) AV block. | [1.4](#14-one-function-per-diagnosis) |
| `make_wenckebach(duration_s=15.0, fs=500.0, lead_type='12lead', seed=None)` | Generate an ECG with Wenckebach (Mobitz I) AV block. | [1.4](#14-one-function-per-diagnosis) |
| `make_lbbb(duration_s=10.0, fs=500.0, heart_rate=72.0, lead_type='12lead', seed=None)` | Generate an ECG with left bundle branch block (LBBB). | [1.4](#14-one-function-per-diagnosis) |
| `make_rbbb(duration_s=10.0, fs=500.0, heart_rate=72.0, lead_type='12lead', seed=None)` | Generate an ECG with right bundle branch block (RBBB). | [1.4](#14-one-function-per-diagnosis) |
| `batch_generate_rhythms(rhythms, duration_s=10.0, fs=500.0, lead_type='single', lead_name='II', heart_rate=72.0, seed=None)` | Generate one ECG for every rhythm of a list and return them as a dictionary. | [1.2](#12-all-18-rhythms) |
| `interpolate_vcg_to_frank(ecg_12, fs)` | Estimate the heart vector (Frank VCG) from 12 leads with the inverse Dower matrix. | [1.6](#16-the-heart-vector) |
| `resample_ecg(ecg, original_fs, target_fs)` | Resample an ECG signal to a new sampling frequency using polyphase filtering. | [1.5](#15-analysing-beats) |
| `segment_ecg_beats(ecg_lead, fs, pre_r_ms=200.0, post_r_ms=400.0)` | Cut an ECG lead into single beats aligned at the R-peak. | [1.5](#15-analysing-beats) |
| `average_beat_template(ecg_lead, fs, pre_r_ms=200.0, post_r_ms=400.0)` | Compute the average beat template from an ECG signal. | [1.5](#15-analysing-beats) |
| `classify_rhythm_from_hrv(hrv_metrics)` | Classify the rhythm from HRV metrics with simple rules. | [1.5](#15-analysing-beats) |

</details>

<details>
<summary><b>EEG</b>: <code>biosignal_simulator.signals.eeg</code> (21 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `EEGBand` | The EEG frequency bands. Values: `delta`, `theta`, `alpha`, `beta`, `gamma`, `high_gamma`, `infraslow`, `1f` | [2.3](#23-correlation-between-channels) |
| `EEGState` | The supported brain states. Values: `active`, `relaxed`, `n1_sleep`, `n2_sleep`, `n3_sleep`, `rem_sleep`, `tonic_clonic`, `absence`, `focal_seizure`, `epileptiform_spikes`, `anesthesia`, `burst_suppression` | [2.1](#21-all-12-brain-states) |
| `build_spatial_correlation_matrix(n_channels, base_correlation=0.6, decay_rate=0.25)` | Build a correlation matrix whose values fall with the distance of the channels. | [2.3](#23-correlation-between-channels) |
| `compute_cholesky_mixing(corr_matrix, n_channels, base_corr=0.6)` | Compute the Cholesky factor L of a correlation matrix R (L @ L^T = R) to correlate channels. | [2.3](#23-correlation-between-channels) |
| `synthesize_band(rng, band, n_channels, n_samples, fs, alpha_peak_hz=10.0, high_gamma_cutoff=120.0)` | Generate noise in one EEG frequency band. | [2.3](#23-correlation-between-channels) |
| `compute_band_power_spectrum(eeg, fs, window_s=4.0, overlap=0.5)` | Estimate the spectrum and the power of every EEG band with Welch's method. | [2.2](#22-several-channels-and-their-spectrum) |
| `measure_alpha_peak(eeg, fs)` | Measure the frequency of the alpha peak. | [2.2](#22-several-channels-and-their-spectrum) |
| `SleepTransientGenerator(rng, fs)` | Generator for single sleep patterns: spindles, K-complexes, vertex, POSTS and sawtooth waves.<br/>Methods: `generate_sleep_spindle()`, `generate_k_complex()`, `generate_vertex_wave()`, `generate_pos()`, `generate_saw_tooth_rem()` | [2.5](#25-sleep-patterns-and-seizures) |
| `SeizurePatternGenerator(rng, fs, n_channels)` | Generator for seizure patterns and interictal spikes.<br/>Methods: `generate_tonic_clonic()`, `generate_absence_seizure()`, `generate_focal_seizure()`, `inject_interictal_spikes()` | [2.5](#25-sleep-patterns-and-seizures) |
| `ERPGenerator(rng, fs)` | Generator for event-related potentials (ERP).<br/>Methods: `generate_p300()`, `generate_n400()`, `generate_mismatch_negativity()`, `generate_n200()` | [2.4](#24-event-related-potentials) |
| `generate_burst_suppression(t, channels, rng, fs, burst_probability=0.35, burst_duration_s=1.0, suppression_amplitude_scale=0.05)` | Turn an EEG into a burst-suppression pattern. | [2.5](#25-sleep-patterns-and-seizures) |
| `EEGGenerator(config)` | EEG generator: rhythms on a 1/f background in any number of correlated channels.<br/>Methods: `generate()`, `validate_parameters()`, `reset_rng()`, `inject_erp()`, `generate_with_erp()`, `get_band_powers()`, `summary()` | [2.2](#22-several-channels-and-their-spectrum) |
| `make_eeg_awake_active(duration_s=30.0, n_channels=8, fs=256.0, seed=None)` | Generate an awake, active EEG (Beta/Gamma dominant). | [2.6](#26-shortcuts-and-features-for-sleep-staging) |
| `make_eeg_relaxed(duration_s=30.0, n_channels=8, fs=256.0, alpha_peak_hz=10.0, seed=None)` | Generate a relaxed, eyes-closed EEG (Alpha dominant). | [2.6](#26-shortcuts-and-features-for-sleep-staging) |
| `make_eeg_n2_sleep(duration_s=60.0, n_channels=8, fs=256.0, seed=None)` | Generate N2 sleep EEG with spindles and K-complexes. | [2.6](#26-shortcuts-and-features-for-sleep-staging) |
| `make_eeg_n3_sleep(duration_s=60.0, n_channels=8, fs=256.0, seed=None)` | Generate N3 deep sleep EEG (Delta dominant). | [2.6](#26-shortcuts-and-features-for-sleep-staging) |
| `make_eeg_tonic_clonic(duration_s=30.0, n_channels=8, fs=256.0, seed=None)` | Generate a Tonic-Clonic seizure EEG. | [2.6](#26-shortcuts-and-features-for-sleep-staging) |
| `make_eeg_absence(duration_s=15.0, n_channels=8, fs=256.0, seed=None)` | Generate an Absence seizure EEG (3 Hz spike-wave). | [2.6](#26-shortcuts-and-features-for-sleep-staging) |
| `make_eeg_rem_sleep(duration_s=60.0, n_channels=8, fs=256.0, seed=None)` | Generate REM sleep EEG with sawtooth waves. | [2.6](#26-shortcuts-and-features-for-sleep-staging) |
| `batch_generate_eeg_states(states, duration_s=30.0, n_channels=8, fs=256.0, seed=None)` | Generate one EEG for every brain state of a list. | [2.1](#21-all-12-brain-states) |
| `compute_sleep_staging_features(eeg, fs, epoch_s=30.0)` | Compute the band powers, their ratios and the edge frequency of every 30 s epoch. | [2.6](#26-shortcuts-and-features-for-sleep-staging) |

</details>

<details>
<summary><b>EMG</b>: <code>biosignal_simulator.signals.emg</code> (21 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `EMGType` | The recording types: surface or needle (intramuscular) EMG. Values: `surface`, `intramuscular` | [3.2](#32-healthy-muscle-and-nine-conditions) |
| `MUAPShape` | The shapes of motor unit action potentials (MUAP). Values: `biphasic`, `triphasic`, `polyphasic`, `complex_polyphasic`, `giant`, `fibrillation` | [3.6](#36-motor-units) |
| `EMGPathology` | The supported muscle and nerve conditions. Values: `normal`, `neuropathic`, `myopathic`, `als`, `myasthenia_gravis`, `parkinsons_tremor`, `peripheral_neuropathy`, `muscular_dystrophy`, `lambert_eaton`, `fatigue` | [3.2](#32-healthy-muscle-and-nine-conditions) |
| `MUAPParameters(firing_rate_hz=15.0, amplitude_scale=1.0, duration_ms=8.0, shape='triphasic', jitter_fraction=0.12, n_motor_units=8, recruitment_threshold=0.0, fatigue_tau_s=0.0, has_fibrillations=False, has_fasciculations=False)` | Firing rate, size, duration and shape of the motor units of a condition. | [3.6](#36-motor-units) |
| `generate_muap_biphasic(t_local, amplitude, duration_ms)` | Generate a biphasic MUAP waveform. | [3.6](#36-motor-units) |
| `generate_muap_triphasic(t_local, amplitude, duration_ms)` | Generate a triphasic MUAP waveform. | [3.6](#36-motor-units) |
| `generate_muap_polyphasic(t_local, amplitude, duration_ms, n_phases=5)` | Generate a polyphasic MUAP waveform. | [3.6](#36-motor-units) |
| `generate_muap_complex_polyphasic(t_local, amplitude, duration_ms, rng)` | Generate a complex polyphasic MUAP (>5 phases, irregular shape). | [3.6](#36-motor-units) |
| `generate_muap_fibrillation(t_local, amplitude)` | Generate a fibrillation potential waveform. | [3.6](#36-motor-units) |
| `generate_muap(t_local, amplitude, duration_ms, shape, rng=None)` | Generate a MUAP of any shape by its name. | [3.6](#36-motor-units) |
| `MotorUnitSpikeTrainGenerator(rng, pathology, base_amplitude_uv, duration_s, fs)` | Generator for the spike train of a single motor unit.<br/>Methods: `generate_spike_times()`, `generate_spike_train()` | [3.6](#36-motor-units) |
| `build_emg_envelope(t, env_type, contraction_level, ramp_duration_s=1.0, burst_rate_hz=2.0, burst_duration_s=0.2, burst_amplitude=1.0, rng=None)` | Build a contraction profile for surface EMG. | [3.6](#36-motor-units) |
| `get_emg_bandpass_params(pathology, fmin_hz, fmax_hz, fs)` | Return the frequency band of the surface EMG for a condition. | [3.6](#36-motor-units) |
| `EMGGenerator(config)` | EMG generator: shaped noise for surface EMG, motor unit spike trains for needle EMG.<br/>Methods: `generate()`, `validate_parameters()`, `generate_high_density_semg()`, `compute_emg_features()`, `compute_features()`, `summary()` | [3.1](#31-contraction-profiles) |
| `make_normal_semg(duration_s=5.0, amplitude_uv=500.0, fs=2000.0, contraction_level=0.5, seed=None)` | Generate a normal surface EMG signal at constant contraction. | [3.3](#33-shortcuts-and-features) |
| `make_neuropathic_iemg(duration_s=3.0, amplitude_uv=1000.0, fs=10000.0, seed=None)` | Generate a neuropathic intramuscular EMG (giant MUAPs). | [3.3](#33-shortcuts-and-features) |
| `make_myopathic_iemg(duration_s=3.0, amplitude_uv=500.0, fs=10000.0, seed=None)` | Generate a myopathic intramuscular EMG (small, polyphasic MUAPs). | [3.3](#33-shortcuts-and-features) |
| `make_als_iemg(duration_s=3.0, amplitude_uv=1000.0, fs=10000.0, seed=None)` | Generate an ALS-like intramuscular EMG with fasciculations. | [3.3](#33-shortcuts-and-features) |
| `make_parkinsons_tremor_semg(duration_s=5.0, amplitude_uv=500.0, fs=2000.0, seed=None)` | Generate a Parkinson's resting tremor surface EMG (4-6 Hz bursting). | [3.3](#33-shortcuts-and-features) |
| `make_ramp_emg(duration_s=10.0, amplitude_uv=500.0, fs=2000.0, pathology='normal', ramp_duration_s=2.0, seed=None)` | Generate a surface EMG that rises and falls gradually. | [3.3](#33-shortcuts-and-features) |
| `batch_generate_emg_pathologies(pathologies, emg_type='intramuscular', duration_s=3.0, fs=10000.0, amplitude_uv=1000.0, seed=None)` | Generate one EMG for every condition of a list. | [3.2](#32-healthy-muscle-and-nine-conditions) |

</details>

<details>
<summary><b>PPG</b>: <code>biosignal_simulator.signals.ppg</code> (16 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `ppg_systolic_peak(t_local, peak_time, amplitude, rise_sigma, fall_sigma)` | Generate the asymmetric systolic peak of the PPG waveform. | [4.2](#42-shape-of-a-beat) |
| `ppg_dicrotic_notch(t_local, notch_time, amplitude, sigma)` | Generate the dicrotic notch (inverted Gaussian). | [4.2](#42-shape-of-a-beat) |
| `ppg_diastolic_peak(t_local, dia_time, amplitude, rise_sigma, fall_sigma=None)` | Generate the diastolic peak (reflected pressure wave) with optional asymmetry. | [4.2](#42-shape-of-a-beat) |
| `compute_beat_ppg_waveform(t_local, rr_interval, config, amplitude_scale=1.0, stiffness_factor=0.0)` | Compute the PPG waveform for a single cardiac beat. | [4.2](#42-shape-of-a-beat) |
| `compute_vpg(ppg, fs)` | Compute the Velocity Plethysmogram (VPG = dPPG/dt). | [4.4](#44-analysing-any-ppg) |
| `compute_apg(ppg, fs)` | Compute the Acceleration Plethysmogram (APG = d²PPG/dt²). | [4.4](#44-analysing-any-ppg) |
| `compute_ppg_features(ppg, fs)` | Compute the pulse rate and the amplitudes of a PPG. | [4.4](#44-analysing-any-ppg) |
| `PPGGenerator(config)` | PPG generator: a systolic and a reflected wave per beat, modulated by breathing.<br/>Methods: `generate()`, `validate_parameters()`, `generate_fast()`, `get_vpg()`, `get_apg()`, `compute_features()`, `summary()` | [4.1](#41-pulse-wave-and-derivatives) |
| `make_ppg_normal(duration_s=30.0, heart_rate=72.0, fs=125.0, seed=None)` | Generate a normal PPG signal. | [4.3](#43-shortcuts) |
| `make_ppg_tachycardia(duration_s=30.0, heart_rate=110.0, fs=125.0, seed=None)` | Generate a tachycardic PPG signal. | [4.3](#43-shortcuts) |
| `make_ppg_bradycardia(duration_s=30.0, heart_rate=45.0, fs=125.0, seed=None)` | Generate a bradycardic PPG signal. | [4.3](#43-shortcuts) |
| `extract_respiratory_rate_from_ppg(ppg, fs)` | Estimate the breathing rate from the amplitude modulation of a PPG. | [4.4](#44-analysing-any-ppg) |
| `make_vpg(duration_s=30.0, heart_rate=72.0, fs=125.0, seed=None)` | Generate the first derivative (Velocity Plethysmogram, VPG) of a normal PPG signal. | [4.3](#43-shortcuts) |
| `make_apg(duration_s=30.0, heart_rate=72.0, fs=125.0, seed=None)` | Generate the second derivative (Acceleration Plethysmogram, APG) of a normal PPG signal. | [4.3](#43-shortcuts) |
| `make_ppg_motion_artifact(duration_s=30.0, heart_rate=72.0, fs=125.0, snr_db=12.0, seed=None)` | Generate a PPG signal contaminated with motion artifact noise. | [4.3](#43-shortcuts) |
| `make_ppg_light_leakage(duration_s=30.0, heart_rate=72.0, fs=125.0, snr_db=12.0, seed=None)` | Generate a PPG signal contaminated with ambient light leakage noise. | [4.3](#43-shortcuts) |

</details>

<details>
<summary><b>EDA</b>: <code>biosignal_simulator.signals.eda</code> (11 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `scr_biexponential(t_relative, amplitude, tau_rise, tau_decay)` | Skin conductance response with exponential rise and decay. | [5.3](#53-building-blocks-and-detection) |
| `scr_gaussian_derivative(t_relative, amplitude, peak_time, sigma)` | Skin conductance response with a Gaussian shape, faster to compute. | [5.3](#53-building-blocks-and-detection) |
| `generate_tonic_scl(t, fs, scl_amplitude, drift_rate, rng, drift_type='random_walk')` | Generate the tonic level (SCL). | [5.3](#53-building-blocks-and-detection) |
| `generate_phasic_scr(t, event_times, amplitudes, tau_rise, tau_decay, rng, use_biexponential=True)` | Generate the phasic component: one response (SCR) per event. | [5.3](#53-building-blocks-and-detection) |
| `decompose_eda(eda, fs)` | Split an EDA signal into the tonic level (SCL) and the phasic responses (SCR). | [5.3](#53-building-blocks-and-detection) |
| `detect_scr_events(phasic_scr, fs, min_amplitude=0.02, min_rise_time_s=0.3, min_distance_s=1.0)` | Detect the single responses (SCR) in the phasic component. | [5.3](#53-building-blocks-and-detection) |
| `compute_eda_features(eda, fs)` | Compute the level, the response rate and the response amplitude of an EDA signal. | [5.2](#52-rest-stress-and-sleep) |
| `EDAGenerator(config)` | EDA generator: a slow tonic level (SCL) plus random skin conductance responses (SCR).<br/>Methods: `generate()`, `validate_parameters()`, `generate_high_arousal()`, `generate_low_arousal()`, `decompose()`, `compute_features()`, `summary()` | [5.1](#51-signal-and-components) |
| `make_eda_resting(duration_s=120.0, scl_amplitude_us=5.0, event_rate_hz=0.03, fs=32.0, seed=None)` | Generate a resting-state EDA signal. | [5.2](#52-rest-stress-and-sleep) |
| `make_eda_stress(duration_s=60.0, scl_amplitude_us=12.0, event_rate_hz=0.15, fs=32.0, seed=None)` | Generate a stress-response EDA signal. | [5.2](#52-rest-stress-and-sleep) |
| `make_eda_sleep(duration_s=300.0, fs=32.0, seed=None)` | Generate a sleep-state EDA signal (low arousal, minimal SCRs). | [5.2](#52-rest-stress-and-sleep) |

</details>

<details>
<summary><b>Respiration</b>: <code>biosignal_simulator.signals.resp</code> (11 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `BreathingPattern` | The supported breathing patterns. Values: `eupnea`, `normal`, `tachypnea`, `bradypnea`, `hyperventilation`, `hypoventilation`, `cheyne_stokes`, `biot`, `kussmaul`, `apnea` | [6.1](#61-all-breathing-patterns) |
| `RespBreath(onset_s=0.0, cycle_duration_s=4.0, ie_ratio=0.33, amplitude=1.0, has_pause=True, pause_duration_s=0.3)` | One breath: start, duration, share of inspiration, depth and pause. | [6.4](#64-single-breaths) |
| `generate_single_breath_template(t_local, cycle_duration_s, ie_ratio, amplitude, pause_fraction=0.08, waveform_type='harmonic')` | Generate the waveform of one breath. | [6.4](#64-single-breaths) |
| `BreathCycleGenerator(rng, resp_rate_hz, duration_s)` | Generator for the sequence of breaths of a pattern.<br/>Methods: `generate_eupnea()`, `generate_tachypnea()`, `generate_bradypnea()`, `generate_hypoventilation()`, `generate_cheyne_stokes()`, `generate_kussmaul()`, `generate_biot()`, `generate_hyperventilation()`, `generate_apnea_events()` | [6.4](#64-single-breaths) |
| `compute_respiratory_features(resp, fs)` | Compute the rate, depth and regularity of breathing. | [6.2](#62-features-and-pauses) |
| `detect_apnea_events(resp, fs, min_apnea_duration_s=10.0, amplitude_threshold=0.1)` | Detect breathing pauses. | [6.2](#62-features-and-pauses) |
| `RespGenerator(config)` | Respiration generator: normal breathing and eight other patterns.<br/>Methods: `generate()`, `validate_parameters()`, `generate_with_heartbeat_coupling()`, `compute_features()`, `detect_apneas()`, `summary()` | [6.2](#62-features-and-pauses) |
| `make_resp_normal(duration_s=60.0, resp_rate_hz=0.25, fs=50.0, seed=None)` | Generate normal breathing. | [6.2](#62-features-and-pauses) |
| `make_resp_cheyne_stokes(duration_s=120.0, resp_rate_hz=0.25, fs=50.0, seed=None)` | Generate Cheyne-Stokes breathing. | [6.2](#62-features-and-pauses) |
| `make_resp_hyperventilation(duration_s=60.0, resp_rate_hz=0.5, fs=50.0, seed=None)` | Generate hyperventilation. | [6.2](#62-features-and-pauses) |
| `batch_generate_resp_patterns(patterns, duration_s=60.0, resp_rate_hz=0.25, fs=50.0, seed=None)` | Generate one signal for every breathing pattern of a list. | [6.1](#61-all-breathing-patterns) |

</details>

<details>
<summary><b>Base classes, registry and errors</b>: <code>biosignal_simulator.core.base</code> (15 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `BiosignalError` | Base class of all errors of this library. | [16.3](#163-errors) |
| `ParameterValidationError` | Raised when configuration parameters fall outside physiological or physical limits. | [16.3](#163-errors) |
| `SignalGenerationError` | Raised when an error occurs during signal synthesis. | [16.3](#163-errors) |
| `NoiseGenerationError` | Raised when noise synthesis fails. | [16.3](#163-errors) |
| `SignalProcessingError` | Raised during mathematical processing steps. | [16.3](#163-errors) |
| `RegistryError` | Raised when looking up an unregistered generator or duplicate registration conflicts. | [16.3](#163-errors) |
| `SignalRegistry` | Metaclass that registers every subclass of BaseSignal under its name.<br/>Methods: `get_generator()`, `list_generators()` | [16.3](#163-errors) |
| `validate_params(func)` | Decorator that checks the parameters of a generator before its method runs. | [16.1](#161-generator-noise-model-and-schedule) |
| `InterpolationMethod` | The methods of `BaseSignal.resample()`. Values: `linear`, `cubic`, `spline`, `nearest`, `lanczos` | [7.3](#73-resampling-and-baseline-removal) |
| `BaselineRemovalMethod` | The methods of `BaseSignal.remove_baseline()`. Values: `mean`, `linear`, `cubic_spline`, `iir_highpass`, `savitzky_golay`, `double_median` | [7.3](#73-resampling-and-baseline-removal) |
| `SignalConfig(fs, duration_s, seed=None)` | Base class for the settings of a signal generator. | [16.1](#161-generator-noise-model-and-schedule) |
| `NoiseConfig(seed=None)` | Base class for the settings of a noise model. | [16.1](#161-generator-noise-model-and-schedule) |
| `BaseSignal(fs, duration_s, seed=None, multichannel=False, n_channels=1, cache_enabled=True, interpolation_method='cubic')` | Base class of all signal generators.<br/>Methods: `generate()`, `validate_parameters()`, `generate_cached()`, `clear_cache()`, `reset_rng()`, `resample()`, `remove_baseline()`, `t`, `n_samples`, `signal_rms`, `signal_energy`, `standard_deviation`, `mean`, `to_record()`, `describe_parameters()`, `plot()` | [16.1](#161-generator-noise-model-and-schedule) |
| `snr_gain(noise, signal, snr_db)` | Compute the factor that brings noise to a target SNR relative to a signal. | [9.5](#95-scaling-noise-yourself) |
| `BaseNoiseModel(seed=None)` | Base class of all noise models.<br/>Methods: `generate()`, `generate_multichannel()`, `apply()`, `describe_parameters()`, `reset_rng()`, `generate_scaled()`, `generate_batch()`, `plot()` | [16.1](#161-generator-noise-model-and-schedule) |

</details>

<details>
<summary><b>Settings, presets and benchmarks</b>: <code>biosignal_simulator.core.config</code> (24 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `ECGConfig(fs=500.0, duration_s=10.0, heart_rate=75.0, hr_variability_std=0.05, p_amplitude=0.15, qrs_amplitude=1.0, t_amplitude=0.35, qrs_width=0.08, pr_interval=0.16, st_elevation=0.0, lead_type='single', lead_name='II', rhythm_type='normal', seed=None)` | Settings of the ECG generator. | [1.1](#11-first-signal) |
| `EEGConfig(fs=256.0, duration_s=10.0, band_powers=None, background_1f_power=None, alpha_peak_hz=10.0, n_channels=1, corr_matrix=None, amplitude_uv=None, state='relaxed', seed=None)` | Settings of the EEG generator. | [2.2](#22-several-channels-and-their-spectrum) |
| `EMGConfig(fs=2000.0, duration_s=10.0, fmin_hz=20.0, fmax_hz=500.0, envelope_type='constant', contraction_level=1.0, amplitude_uv=500.0, burst_rate_hz=1.0, burst_duration_s=0.2, burst_amplitude=1.0, ramp_duration_s=2.0, emg_type='surface', pathology='normal', seed=None)` | Settings of the EMG generator. | [3.1](#31-contraction-profiles) |
| `PPGConfig(fs=100.0, duration_s=10.0, heart_rate=75.0, systolic_fraction=0.25, dicrotic_fraction=0.45, resp_modulation=0.15, resp_rate=0.25, derivative='none', seed=None, rhythm='normal', stiffness_factor=0.0)` | Settings of the PPG generator. | [4.1](#41-pulse-wave-and-derivatives) |
| `EDAConfig(fs=32.0, duration_s=60.0, scl_amplitude_us=10.0, scl_drift_rate=0.01, event_rate_hz=0.2, scr_rise_s=1.0, scr_decay_s=4.0, seed=None, drift_type='random_walk')` | Settings of the EDA generator. | [5.1](#51-signal-and-components) |
| `RespConfig(fs=32.0, duration_s=60.0, resp_rate_hz=0.25, amplitude=1.0, harmonic_k=0.3, phase_noise_std=0.1, seed=None, pattern='normal')` | Settings of the respiration generator. | [6.2](#62-features-and-pauses) |
| `GaussianNoiseConfig(std=1.0, mean=0.0, seed=None)` | Settings of white noise. | [8.1](#81-all-models-at-a-glance) |
| `ColoredNoiseConfig(exponent=1.0, std=1.0, method='fft', seed=None)` | Settings of noise with a 1/f^exponent spectrum. | [8.1](#81-all-models-at-a-glance) |
| `BaselineWanderConfig(amplitude=0.1, f_resp_hz=0.25, resp_fraction=0.6, drift_fraction=0.3, trend_fraction=0.1, trend_degree=1, f_resp_variation=0.02, seed=None)` | Settings of baseline wander. | [8.1](#81-all-models-at-a-glance) |
| `PowerlineNoiseConfig(f_line_hz=50.0, n_harmonics=3, amplitude=0.05, harmonic_decay=1.0, freq_std_hz=0.1, amplitude_mod_depth=0.1, phase_drift_std=0.02, seed=None)` | Settings of mains interference. | [8.1](#81-all-models-at-a-glance) |
| `MotionArtifactConfig(lf_amplitude=0.2, lf_fmin_hz=0.1, lf_fmax_hz=10.0, impact_rate_hz=0.1, impact_amplitude=1.0, impact_decay_s=0.2, impact_freq_hz=20.0, cable_amplitude=0.1, enable_lf=True, enable_impacts=False, enable_cable=False, seed=None)` | Settings of motion artifacts. | [8.1](#81-all-models-at-a-glance) |
| `ElectrodeNoiseConfig(enable_popcorn=True, popcorn_amplitude=0.05, popcorn_rate_hz=5.0, enable_impedance_noise=True, impedance_ohms=5000.0, temperature_k=310.0, bandwidth_hz=None, seed=None)` | Settings of electrode noise. The model works in millivolts. | [8.1](#81-all-models-at-a-glance) |
| `EMGArtifactConfig(fmin_hz=20.0, fmax_hz=500.0, burst_rate_hz=2.0, burst_duration_s=0.3, amplitude_fraction=0.1, seed=None)` | Settings of muscle activity picked up by another recording. | [8.1](#81-all-models-at-a-glance) |
| `ImpulseNoiseConfig(rate_hz=1.0, amplitude_scale=2.0, amplitude_shape=0.5, pulse_width_s=0.0, polarity='bipolar', seed=None)` | Settings of random spikes. | [8.1](#81-all-models-at-a-glance) |
| `QuantizationNoiseConfig(n_bits=12, v_range=5.0, dither=False, seed=None, saturate=False)` | Settings of an analog-to-digital converter. | [8.1](#81-all-models-at-a-glance) |
| `CrosstalkNoiseConfig(coupling_factor=0.1, source_type='ecg', source_config=None, seed=None)` | Settings of the leakage from another biosignal. | [8.1](#81-all-models-at-a-glance) |
| `SensorDetachmentConfig(detachment_time_s=5.0, transient_duration_s=0.2, transient_amplitude=5.0, noise_level_uv=10.0, seed=None)` | Settings of a sensor that falls off. | [8.1](#81-all-models-at-a-glance) |
| `ElectrodeDisplacementConfig(displacement_times=[3.0, 7.0], shift_amplitudes=[0.5, -0.3], noise_increments=[2.0, 1.5], seed=None)` | Settings of the jumps of a shifted electrode. | [8.1](#81-all-models-at-a-glance) |
| `LightLeakageConfig(leakage_amplitude=0.2, modulation_frequency_hz=0.25, f_line_hz=50.0, harmonic_leakage=0.05, seed=None)` | Settings of ambient light in a PPG sensor. | [8.1](#81-all-models-at-a-glance) |
| `PacketLossConfig(loss_rate=0.05, burst_length_samples=5, interpolation_mode='zero', seed=None)` | Settings of lost samples of a wireless link. | [8.1](#81-all-models-at-a-glance) |
| `sweep_config(config, param_name, values)` | Copy a configuration for every value of one setting. | [14.2](#142-settings-in-files) |
| `ClinicalPresets(*args, **kwargs)` | Ready-made settings for typical recordings.<br/>Methods: `get_normal_ecg()`, `get_afib_ecg()`, `get_pvc_ecg()`, `get_vtach_ecg()`, `get_sleep_eeg()`, `get_seizure_eeg()`, `get_emg_als()`, `get_emg_myopathy()`, `get_resting_resp()`, `get_tachypnea_resp()` | [14.1](#141-presets) |
| `ConfigSerializer(*args, **kwargs)` | Convert configurations to and from dictionaries, JSON and YAML.<br/>Methods: `to_dict()`, `from_dict()`, `to_json()`, `from_json()`, `to_yaml()`, `from_yaml()`, `save_json()`, `load_json()`, `save_yaml()`, `load_yaml()` | [14.2](#142-settings-in-files) |
| `BenchmarkSuite(signal_class, noise_class, signal_param_grid, noise_param_grid, metrics, filter_fn, target_snr_db=None)` | Run all combinations of signal and noise settings through a filter and measure the result.<br/>Methods: `run()` | [14.3](#143-benchmark-a-filter) |

</details>

<details>
<summary><b>Noise and artifacts</b>: <code>biosignal_simulator.noise</code> (18 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `GaussianNoise(config=None, distribution='gaussian', distribution_params=None, envelope_type=None, envelope_params=None, spatial_correlation=None, **kwargs)` | White noise with five distributions and optional envelopes.<br/>Methods: `generate()`, `generate_multichannel()` | [1.5](#15-analysing-beats) |
| `ColoredNoise(config=None, spatial_correlation=None, **kwargs)` | Noise with a 1/f^exponent spectrum.<br/>Methods: `generate()`, `generate_multichannel()` | [8.1](#81-all-models-at-a-glance) |
| `PinkNoise(std=1.0, method='fft', seed=None, config=None, **kwargs)` | Pink noise: the power falls with 1/f. | [8.1](#81-all-models-at-a-glance) |
| `BrownNoise(std=1.0, method='fft', seed=None, config=None, **kwargs)` | Brown noise: the power falls with 1/f^2. | [8.1](#81-all-models-at-a-glance) |
| `BlueNoise(std=1.0, method='fft', seed=None, config=None, **kwargs)` | Blue noise: the power rises with f. | [8.1](#81-all-models-at-a-glance) |
| `VioletNoise(std=1.0, method='fft', seed=None, config=None, **kwargs)` | Violet noise: the power rises with f^2. | [8.1](#81-all-models-at-a-glance) |
| `BaselineWander(config=None, spatial_correlation=None, asymmetric_breathing=True, **kwargs)` | Baseline wander from breathing, electrode drift and a slow trend.<br/>Methods: `generate()`, `generate_multichannel()` | [7.3](#73-resampling-and-baseline-removal) |
| `PowerlineNoise(config=None, channel_phases=None, **kwargs)` | Mains interference at 50 or 60 Hz with harmonics and slow fluctuations.<br/>Methods: `generate()`, `generate_multichannel()` | [8.1](#81-all-models-at-a-glance) |
| `MotionArtifact(config=None, motion_direction_vector=None, **kwargs)` | Motion artifacts: slow movement, impacts and cable noise.<br/>Methods: `generate()`, `generate_multichannel()` | [8.1](#81-all-models-at-a-glance) |
| `ElectrodeNoise(config=None, initial_polarization_mv=15.0, settling_time_s=3.0, **kwargs)` | Electrode noise: popcorn noise, thermal noise and the settling electrode potential.<br/>Methods: `generate()`, `generate_multichannel()` | [8.1](#81-all-models-at-a-glance) |
| `EMGArtifact(config=None, tonic_amplitude=0.05, fatigue_rate=0.0, **kwargs)` | Muscle activity that disturbs another recording.<br/>Methods: `generate()`, `generate_multichannel()` | [8.1](#81-all-models-at-a-glance) |
| `ImpulseNoise(config=None, pulse_shape='gaussian', rise_time_s=0.005, spatial_leakage_factor=0.3, **kwargs)` | Random spikes with heavy-tailed amplitudes.<br/>Methods: `generate()`, `generate_multichannel()` | [8.1](#81-all-models-at-a-glance) |
| `QuantizationNoise(config=None, companding=None, companding_factor=None, noise_shaping_order=0, **kwargs)` | Analog-to-digital converter with rounding, saturation, companding and dither.<br/>Methods: `generate()`, `apply()` | [8.1](#81-all-models-at-a-glance) |
| `CrosstalkNoise(config=None, coupling_matrix=None, enable_volume_conduction=True, conduction_cutoff_hz=30.0, target_type=None, **kwargs)` | Leakage of another biosignal, e.g. of an ECG into an EEG.<br/>Methods: `generate()`, `generate_multichannel()` | [8.1](#81-all-models-at-a-glance) |
| `SensorDetachmentNoise(config=None, **kwargs)` | Sensor that falls off: a transient, then a flat line.<br/>Methods: `generate()`, `apply()` | [8.1](#81-all-models-at-a-glance) |
| `ElectrodeDisplacementNoise(config=None, burst_frequency_hz=40.0, **kwargs)` | Jumps of the baseline when an electrode shifts.<br/>Methods: `generate()` | [8.1](#81-all-models-at-a-glance) |
| `LightLeakageNoise(config=None, **kwargs)` | Ambient light in a PPG sensor.<br/>Methods: `generate()` | [8.1](#81-all-models-at-a-glance) |
| `PacketLossNoise(config=None, **kwargs)` | Lost samples of a wireless link, with four ways to fill the gaps.<br/>Methods: `generate()`, `apply()` | [8.1](#81-all-models-at-a-glance) |

</details>

<details>
<summary><b>Mixing</b>: <code>biosignal_simulator.composer.mixer</code> (1 entry)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `SignalMixer(signal_generator, noise_models, target_snr_db=None, composite_signals=None, metadata=None)` | Adds noise to a signal at a target SNR and returns a record with all parts.<br/>Methods: `mix()` | [9.1](#91-one-target-snr-for-all-noise) |

</details>

<details>
<summary><b>Schedules</b>: <code>biosignal_simulator.composer.scheduler</code> (8 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `BaseSchedule(*args, **kwargs)` | Base class of all schedules, i.e. of levels that change over time.<br/>Methods: `get_envelope()` | [16.1](#161-generator-noise-model-and-schedule) |
| `StepSchedule(breakpoints, levels)` | Level that changes in steps.<br/>Methods: `get_envelope()` | [9.3](#93-schedules-noise-that-changes-over-time) |
| `RampSchedule(control_times, levels)` | Level that changes linearly between control points.<br/>Methods: `get_envelope()` | [9.3](#93-schedules-noise-that-changes-over-time) |
| `PeriodicSchedule(base_level, modulation_amplitude, frequency_hz, phase_rad=0.0)` | Level that oscillates sinusoidally.<br/>Methods: `get_envelope()` | [9.3](#93-schedules-noise-that-changes-over-time) |
| `SigmoidSchedule(start_level, end_level, midpoint_s, slope=1.0)` | Smooth transition between two levels.<br/>Methods: `get_envelope()` | [9.3](#93-schedules-noise-that-changes-over-time) |
| `StochasticSchedule(initial_level, step_std, seed=None, allow_negative=None)` | Level that follows a random walk.<br/>Methods: `get_envelope()` | [9.3](#93-schedules-noise-that-changes-over-time) |
| `CompositeSchedule(schedule1, schedule2, operator='add')` | Combination of two schedules, or of a schedule and a number.<br/>Methods: `get_envelope()` | [9.3](#93-schedules-noise-that-changes-over-time) |
| `NoiseScheduler(noise_model, schedule, seed=None)` | Noise model whose RMS value follows a schedule.<br/>Methods: `generate()`, `generate_multichannel()`, `describe_parameters()` | [9.3](#93-schedules-noise-that-changes-over-time) |

</details>

<details>
<summary><b>SNR control</b>: <code>biosignal_simulator.composer.snr_controller</code> (4 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `SNRController(noise_model, target_snr_db, channel_wise=True)` | Scales a noise model to a constant SNR.<br/>Methods: `apply()` | [9.5](#95-scaling-noise-yourself) |
| `CompositeSNRController(noise_models_with_snr, channel_wise=True)` | Scales several noise models to an SNR each and adds them.<br/>Methods: `apply()` | [9.5](#95-scaling-noise-yourself) |
| `dynamic_snr_gain(noise, clean_signal, fs, snr_schedule, window_duration_s=0.5, channel_wise=True)` | Compute the gain over time that brings noise to an SNR schedule. | [9.5](#95-scaling-noise-yourself) |
| `DynamicSNRController(noise_model, snr_schedule, window_duration_s=0.5, channel_wise=True)` | Scales a noise model to an SNR that changes over time.<br/>Methods: `apply()` | [9.5](#95-scaling-noise-yourself) |

</details>

<details>
<summary><b>Artifacts at chosen times</b>: <code>biosignal_simulator.composer.injector</code> (1 entry)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `ArtifactInjector(spatial_coupling=None)` | Inserts artifacts at chosen times and channels.<br/>Methods: `add()`, `apply()` | [9.6](#96-artifacts-at-chosen-times-and-channels) |

</details>

<details>
<summary><b>Records</b>: <code>biosignal_simulator.core.record</code> (3 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `to_serializable(value)` | Convert parameters and metadata to plain JSON types. | [10.4](#104-your-own-recordings) |
| `SignalRecordMetadata(signal_type, fs, signal_duration_s, n_channels, n_samples, timestamp=..., uuid=..., user_notes='')` | Metadata of a record.<br/>Methods: `to_dict()`, `from_dict()` | [10.4](#104-your-own-recordings) |
| `SignalRecord(signal_type, fs, t, clean, noisy, noise_components={}, signal_params={}, noise_params={}, snr_db=None, target_snr_db=None, metadata={}, quality_flags={}, quality_metrics={})` | A signal with its clean version, noise components, settings and quality metrics.<br/>Methods: `duration_s`, `n_channels`, `n_samples`, `unit`, `is_valid`, `dynamic_range`, `peak_to_peak`, `sampling_rate`, `has_artifacts`, `dynamic_range_clean`, `peak_to_peak_clean`, `snr_linear`, `plot()`, `export_quality_report()`, `summary()`, `to_dataframe()`, `save()`, `load()`, `to_csv()`, `to_hdf5()`, `to_edf_lite()`, `to_numpy()`, `to_dict()`, `from_dict()`, `to_json()`, `from_json()` | [10.2](#102-seven-file-formats) |

</details>

<details>
<summary><b>Files</b>: <code>biosignal_simulator.io.exporters</code> (4 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `BiosignalExporter(*args, **kwargs)` | Writes records in seven file formats.<br/>Methods: `export_numpy()`, `export_dataframe()`, `export_csv()`, `export_hdf5()`, `export_edf()`, `export_edf_lite()`, `export_wfdb()`, `export_mat()`, `export_json()` | [10.3](#103-options-of-the-formats) |
| `BiosignalImporter(*args, **kwargs)` | Reads records from seven file formats.<br/>Methods: `import_numpy()`, `import_csv()`, `import_hdf5()`, `import_edf()`, `import_wfdb()`, `import_mat()`, `import_json()` | [10.3](#103-options-of-the-formats) |
| `save_record(record, path, **options)` | Write a record in the format given by the file extension. | [10.2](#102-seven-file-formats) |
| `load_record(path, **options)` | Read a record in the format given by the file extension. | [10.2](#102-seven-file-formats) |

</details>

<details>
<summary><b>SNR metrics</b>: <code>biosignal_simulator.metrics.snr</code> (6 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `compute_snr_wideband(clean, noisy, fs)` | Compute the SNR over all frequencies in dB. | [11.1](#111-same-snr-different-damage) |
| `compute_snr_segmental(clean, noisy, fs, segment_s=1.0)` | Compute the SNR in dB of consecutive windows. | [9.4](#94-an-snr-that-changes-over-time) |
| `compute_snr_narrowband(clean, noisy, fs, fmin, fmax)` | Compute the SNR of a frequency band with a band-pass filter. | [11.2](#112-snr-in-parts) |
| `compute_snr_spectral(clean, noisy, fs, fmin=None, fmax=None)` | Compute the SNR of a frequency band from the power spectra. | [11.2](#112-snr-in-parts) |
| `compute_snr_adaptive(noisy, fs, window_s=0.1)` | Estimate the SNR from the noisy signal alone without a clean reference (blind estimation). | [11.2](#112-snr-in-parts) |
| `compute_snr_wavelet(clean, noisy, fs, level=3)` | Compute the SNR of every wavelet band. | [11.2](#112-snr-in-parts) |

</details>

<details>
<summary><b>Distortion metrics</b>: <code>biosignal_simulator.metrics.distortion</code> (11 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `compute_mse(reference, filtered)` | Compute Mean Squared Error (MSE). | [11.1](#111-same-snr-different-damage) |
| `compute_rmse(reference, filtered)` | Compute Root Mean Squared Error (RMSE). | [11.1](#111-same-snr-different-damage) |
| `compute_mae(reference, filtered)` | Compute Mean Absolute Error (MAE). | [11.1](#111-same-snr-different-damage) |
| `compute_psnr(reference, filtered)` | Compute Peak Signal-to-Noise Ratio (PSNR) in dB. | [11.1](#111-same-snr-different-damage) |
| `compute_correlation(reference, filtered)` | Compute the Pearson correlation coefficient. | [11.1](#111-same-snr-different-damage) |
| `compute_ste(reference, filtered, fs, threshold_factor=1.5)` | Compute the signal-to-error ratio in dB in high-amplitude parts such as the QRS complex. | [11.1](#111-same-snr-different-damage) |
| `compute_qrs_correlation(clean_ecg, filtered_ecg, fs, pan_tompkins_threshold=0.2)` | Compute the correlation of the QRS complexes with those of the clean ECG. | [11.1](#111-same-snr-different-damage) |
| `compute_prd(reference, filtered)` | Compute the percent root-mean-square difference (PRD). | [11.1](#111-same-snr-different-damage) |
| `compute_prdn(reference, filtered)` | Compute the percent root-mean-square difference without the offset of the reference (PRDN). | [11.1](#111-same-snr-different-damage) |
| `compute_max_absolute_error(reference, filtered)` | Compute the largest absolute error. | [11.1](#111-same-snr-different-damage) |
| `compute_ssim_1d(reference, filtered, window_size=15, c1=None, c2=None)` | Compute the structural similarity index (SSIM) over sliding windows. | [11.1](#111-same-snr-different-damage) |

</details>

<details>
<summary><b>Spectral metrics</b>: <code>biosignal_simulator.metrics.spectral</code> (9 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `compute_psd(signal_arr, fs, method='welch', **kwargs)` | Compute the power spectral density (PSD) with Welch's method or a periodogram. | [11.3](#113-spectral-metrics) |
| `compute_band_power(signal_arr, fs, fmin, fmax)` | Compute the total power of a signal in a specific frequency band. | [11.3](#113-spectral-metrics) |
| `compute_bandpower_ratio(signal_arr, fs, band1, band2)` | Ratio of the power in two frequency bands, e.g. alpha / beta or LF / HF. | [11.3](#113-spectral-metrics) |
| `compute_spectral_flatness(signal_arr, fs)` | Compute the spectral flatness (Wiener entropy) between 0 and 1. | [11.3](#113-spectral-metrics) |
| `compute_thd(signal_arr, fs, fundamental_hz=50.0, n_harmonics=3)` | Compute the Total Harmonic Distortion (THD) of a fundamental frequency component. | [11.3](#113-spectral-metrics) |
| `compute_spectral_entropy(signal_arr, fs)` | Compute the spectral entropy between 0 (one frequency) and 1 (white noise). | [11.3](#113-spectral-metrics) |
| `compute_median_frequency(signal_arr, fs)` | Compute the Median Frequency (MDF) of the Power Spectral Density. | [11.3](#113-spectral-metrics) |
| `compute_mean_frequency(signal_arr, fs)` | Compute the Mean Frequency (MNF) of the Power Spectral Density. | [11.3](#113-spectral-metrics) |
| `compute_spectral_edge_frequency(signal_arr, fs, percentile=95.0)` | Compute the Spectral Edge Frequency (SEF) for a specified percentile. | [11.3](#113-spectral-metrics) |

</details>

<details>
<summary><b>Signal checks</b>: <code>biosignal_simulator.utils.validation</code> (7 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `ValidationReport(is_valid, warnings, metrics)` | Result of a signal check: passed or not, warnings and measured values.<br/>Methods: `to_json()` | [12.3](#123-checks-for-every-signal-type) |
| `SignalIntegrityChecker(*args, **kwargs)` | Checks for technical faults: flat lines, clipping, offset, mains interference, movement.<br/>Methods: `detect_flatline()`, `detect_clipping()`, `detect_dc_offset()`, `detect_powerline_interference()`, `detect_motion_bursts()` | [12.2](#122-finding-the-damaged-parts) |
| `PhysiologicalValidator(*args, **kwargs)` | Checks for implausible physiological values, one method per signal type.<br/>Methods: `pan_tompkins_qrs_detector()`, `validate_ecg()`, `validate_eeg()`, `validate_emg()`, `validate_ppg()`, `validate_eda()`, `validate_resp()` | [12.3](#123-checks-for-every-signal-type) |
| `validate_config(config)` | Check the settings of a configuration object. | [12.3](#123-checks-for-every-signal-type) |
| `validate_physiological_bounds(signal, fs, signal_type)` | Run the physiological check of a signal type given by its name. | [12.3](#123-checks-for-every-signal-type) |
| `validate_signal(signal, fs, expected_type, powerline_freq=None)` | Check a signal for technical faults and implausible values. | [12.1](#121-one-call-for-everything) |
| `generate_validation_report_html(record, report, path)` | Write the result of a signal check as a web page. | [12.4](#124-report-as-a-web-page) |

</details>

<details>
<summary><b>Plots</b>: <code>biosignal_simulator.utils.visualization</code> (10 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `plot_record(record, show_components=True, fig_kwargs=None, channel=0)` | Plot the clean signal, the noisy signal and the noise components. | [9.1](#91-one-target-snr-for-all-noise) |
| `plot_psd_comparison(signals_dict, fs, fmin=0.1, fmax=100.0)` | Plot the spectra of several signals together. | [8.3](#83-coloured-noise) |
| `plot_noise_characterization(noise_model, n_samples, fs)` | Plot the waveform, distribution, spectrum and autocorrelation of a noise model. | [8.6](#86-what-every-noise-model-can-do) |
| `plot_snr_sweep(results)` | Plot the output SNR, RMSE and correlation of a parameter sweep. | [14.3](#143-benchmark-a-filter) |
| `plot_filter_response(b, a, fs, fmax=None, title='Filter Response')` | Plot the magnitude and phase response of a filter. | [13](#13-plots-and-dashboards) |
| `plot_multi_lead_ecg(record, lead_format='12-lead')` | Plot ECG leads on an ECG paper grid. | [1.3](#13-twelve-leads) |
| `plot_eeg_spectrogram_and_bands(record)` | Plot an EEG with its spectrogram and band powers. | [2.2](#22-several-channels-and-their-spectrum) |
| `plot_emg_fatigue_indicators(record, window_size_s=1.0)` | Plot the RMS value and the mean and median frequency of an EMG over time. | [3.4](#34-muscle-fatigue) |
| `plot_eda_decomposition(record)` | Plot an EDA signal with its tonic and phasic components. | [5.1](#51-signal-and-components) |
| `generate_interactive_html_dashboard(record, path)` | Write an interactive web page with zoomable charts. | [13](#13-plots-and-dashboards) |

</details>

<details>
<summary><b>Signal-processing tools</b>: <code>biosignal_simulator.core.math_utils</code> (38 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `zero_phase_sosfilt(sos, x, padlen=None, padtype='trend')` | Zero-phase (forward-backward) filtering with second-order sections. | [15.3](#153-spectra-correlation-and-time-axes) |
| `filter_white_noise(sos, noise)` | Filter white noise with zero phase, stationary up to the edges of the record. | [15.3](#153-spectra-correlation-and-time-axes) |
| `slow_fluctuation(rng, n_samples, fs, cutoff_hz)` | Random fluctuation below `cutoff_hz` with zero mean and unit standard deviation. | [15.3](#153-spectra-correlation-and-time-axes) |
| `compute_rms(x)` | Compute the Root Mean Square (RMS) of an array. | [15.2](#152-levels-and-statistics) |
| `normalize_to_rms(x, target_rms)` | Scale a signal array so its Root Mean Square (RMS) equals the target value. | [15.2](#152-levels-and-statistics) |
| `db_to_linear(db)` | Convert a decibel power ratio to a linear power ratio. | [15.2](#152-levels-and-statistics) |
| `linear_to_db(ratio)` | Convert a linear power ratio to decibels. | [15.2](#152-levels-and-statistics) |
| `bandpower(x, fs, fmin, fmax, method='welch', nperseg=None)` | Estimate the average power of a signal within a specific frequency band. | [15.3](#153-spectra-correlation-and-time-axes) |
| `spectral_quantile(f, psd, share)` | Frequency below which a share of the total power lies. | [15.3](#153-spectra-correlation-and-time-axes) |
| `spectral_shape(n, fs, exponent)` | Frequency weights that turn white noise into 1/f^exponent noise. | [15.3](#153-spectra-correlation-and-time-axes) |
| `compute_snr_components(clean, noise_components)` | Compute the SNR of every noise component. | [9.2](#92-an-snr-for-every-noise-model) |
| `butter_lowpass(x, fs, cutoff, order=4)` | Apply a zero-phase bidirectional lowpass Butterworth filter to a signal. | [15.1](#151-filters) |
| `butter_highpass(x, fs, cutoff, order=4)` | Apply a zero-phase bidirectional highpass Butterworth filter. | [15.1](#151-filters) |
| `butter_bandpass(x, fs, low, high, order=4)` | Apply a zero-phase bidirectional bandpass Butterworth filter. | [14.3](#143-benchmark-a-filter) |
| `butter_notch(x, fs, f_notch, q=30.0)` | Apply a zero-phase bidirectional IIR notch filter to remove line noise. | [15.1](#151-filters) |
| `apply_window(x, window_type='hann')` | Multiply a signal by a window, e.g. a Hann window. | [15.3](#153-spectra-correlation-and-time-axes) |
| `robust_std(x)` | Estimate standard deviation robustly using the Interquartile Range (IQR). | [15.2](#152-levels-and-statistics) |
| `autocorrelation(x, max_lag=None)` | Calculate the normalized autocorrelation sequence of a 1-D signal. | [8.6](#86-what-every-noise-model-can-do) |
| `crest_factor(x)` | Calculate the Crest Factor of a signal. | [15.2](#152-levels-and-statistics) |
| `peak_to_average_power_ratio(x)` | Calculate the Peak-to-Average Power Ratio (PAPR) in decibels. | [15.2](#152-levels-and-statistics) |
| `interpolate_1d_grid(t_orig, x, t_new, method='cubic')` | Interpolate a signal from one time grid to another. | [15.3](#153-spectra-correlation-and-time-axes) |
| `compute_skewness(x, bias=True)` | Calculate the skewness (third standardized moment) of a signal. | [15.2](#152-levels-and-statistics) |
| `compute_kurtosis(x, fisher=True, bias=True)` | Calculate the kurtosis (fourth standardized moment) of a signal. | [15.2](#152-levels-and-statistics) |
| `compute_zcr(x)` | Calculate the Zero-Crossing Rate (ZCR) of a signal. | [15.2](#152-levels-and-statistics) |
| `compute_shannon_entropy(x, bins=50)` | Calculate the Shannon Entropy of the signal's amplitude distribution. | [15.2](#152-levels-and-statistics) |
| `compute_cross_correlation(x, y)` | Calculate the Pearson correlation coefficient between two 1-D signals. | [15.2](#152-levels-and-statistics) |
| `chebyshev1_lowpass(x, fs, cutoff, rp=1.0, order=4)` | Apply a zero-phase Chebyshev Type I lowpass filter. | [15.1](#151-filters) |
| `chebyshev2_lowpass(x, fs, cutoff, rs=40.0, order=4)` | Apply a zero-phase Chebyshev Type II lowpass filter. | [15.1](#151-filters) |
| `ellip_lowpass(x, fs, cutoff, rp=1.0, rs=40.0, order=4)` | Apply a zero-phase Elliptic (Cauer) lowpass filter. | [15.1](#151-filters) |
| `bessel_lowpass(x, fs, cutoff, order=4)` | Apply a zero-phase Bessel lowpass filter. | [15.1](#151-filters) |
| `detrend_polynomial(x, deg=1)` | Remove polynomial trend of degree `deg` from a signal. | [15.1](#151-filters) |
| `moving_average(x, window_size)` | Apply a moving average smoothing filter to a 1-D signal. | [15.1](#151-filters) |
| `compute_rmse(x, y)` | Calculate the Root Mean Square Error (RMSE) between two signals. | [11.1](#111-same-snr-different-damage) |
| `compute_ssim_1d(x, y, window_size=101, k1=0.01, k2=0.03, dynamic_range=None)` | Calculate the structural similarity index (SSIM) of two 1-D signals. | [11.1](#111-same-snr-different-damage) |
| `chebyshev1_highpass(x, fs, cutoff, rp=1.0, order=4)` | Apply a zero-phase Chebyshev Type I highpass filter. | [15.1](#151-filters) |
| `chebyshev2_highpass(x, fs, cutoff, rs=40.0, order=4)` | Apply a zero-phase Chebyshev Type II highpass filter. | [15.1](#151-filters) |
| `ellip_highpass(x, fs, cutoff, rp=1.0, rs=40.0, order=4)` | Apply a zero-phase Elliptic (Cauer) highpass filter. | [15.1](#151-filters) |
| `bessel_highpass(x, fs, cutoff, order=4)` | Apply a zero-phase Bessel highpass filter. | [15.1](#151-filters) |

</details>

<details>
<summary><b>Command line</b>: <code>biosignal_simulator.cli</code> (4 entries)</summary>

| Name | Purpose | Shown in |
| :--- | :--- | :--- |
| `print_banner()` | Print the banner of the command line tool. | [17.1](#171-generate-check-and-plot) |
| `prompt_user(text, default, val_type=<class 'str'>, choices=None)` | Ask for a value in the wizard and check it. | [17.1](#171-generate-check-and-plot) |
| `CliCommandSuite(*args, **kwargs)` | The subcommands of the command line tool.<br/>Methods: `handle_generate()`, `handle_validate()`, `handle_sweep()`, `handle_interactive()`, `handle_list()`, `handle_plot()` | [17.1](#171-generate-check-and-plot) |
| `main(argv=None)` | Entry point of the command `biosignal-sim`. | [17.4](#174-overview-and-wizard) |

</details>

<!-- function index: end -->

---

## 📖 Comprehensive Documentation

* 📘 **[User Guide](https://github.com/therajpoots/Biosim/blob/main/docs/USER_GUIDE.md)**: Concepts and standard pipelines in short form.
* 📕 **[Reference Manual](https://github.com/therajpoots/Biosim/blob/main/docs/REFERENCE_MANUAL.md)**: The mathematical models, all settings with their allowed ranges, file formats, and the limits of the simulation.
* 📗 **[Code Examples and FAQ](https://github.com/therajpoots/Biosim/blob/main/docs/REFERENCE_MANUAL_APPENDIX.md)**: Datasets, benchmarks, wearable recordings, reference tables.
* 📝 **[Changelog](https://github.com/therajpoots/Biosim/blob/main/CHANGELOG.md)**

---

## 🧪 Tests

More than 2,000 test cases check physical parameters, spectra, SNR accuracy, file round trips, invalid input, the command line, and all examples of this page. They run on Linux and Windows with Python 3.10 to 3.14 before every release, and on macOS with the oldest and the newest of these versions:

```bash
git clone https://github.com/therajpoots/Biosim.git
cd Biosim
pip install -e ".[dev]"
pytest
```
