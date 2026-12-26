# 🌟 BioSignal Simulator (BSS)

[![PyPI version](https://img.shields.io/pypi/v/biosignal-simulator.svg)](https://pypi.org/project/biosignal-simulator/)
[![Python support](https://img.shields.io/pypi/pyversions/biosignal-simulator.svg)](https://pypi.org/project/biosignal-simulator/)
[![Tests](https://github.com/therajpoots/Biosim/actions/workflows/ci.yml/badge.svg)](https://github.com/therajpoots/Biosim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Interactive Colab Demo](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/therajpoots/Biosim/blob/main/demo.ipynb)

**Stress-test biomedical ML models and digital signal processing (DSP) filters under controlled, parameterized noise.**

Algorithms evaluated only on clean recordings can fail under motion, interference, sensor-contact changes, and acquisition faults. BSS generates simplified clean biosignals (ECG, EEG, EMG, PPG, EDA, and respiration) and applies parameterized disturbances for controlled software experiments. These simulations are not clinically validated recordings and do not replace evaluation on representative patient data.

---

## ⚡ Quick Start (Copy-Paste)

```bash
pip install biosignal-simulator
```

Generate a clean PPG signal, contaminate it with ramping pink noise and motion artifacts, and export it to an EDF file:

```python
import biosignal_simulator as bss

# 1. Clean signal
ppg = bss.PPGGenerator(bss.PPGConfig(fs=125.0, duration_s=10.0, heart_rate=72.0, seed=42))

# 2. Pink (1/f) noise that grows during the recording, and motion artifacts
pink_noise = bss.NoiseScheduler(
    noise_model=bss.PinkNoise(seed=1),
    schedule=bss.RampSchedule(control_times=[0.0, 10.0], levels=[0.0, 0.4])
)
motion = bss.MotionArtifact(lf_amplitude=0.2, seed=2)

# 3. Mix at exactly 12 dB SNR
record = bss.SignalMixer(ppg, noise_models=[pink_noise, motion], target_snr_db=12.0).mix()
print(record.snr_db)              # 12.0
print(list(record.noise_components))   # ['NoiseScheduler', 'MotionArtifact']: the scaled noise of every model

# 4. Save and load; the extension selects the format
bss.save_record(record, "ppg_stress_test.edf")
record = bss.load_record("ppg_stress_test.edf")
```

The same from the command line:

```bash
biosignal-sim generate --type ppg --hr 72 --noise pink motion --snr 12 --seed 42 --output ppg.edf
biosignal-sim plot ppg.edf --style dashboard --output ppg.html
```

> **New in 0.2.0:** a review of every module fixed many defects, among them noise models whose energy was concentrated at the start of the record, powerline interference at the wrong frequency in short records, wrong precordial ECG leads and ignored settings. The same seed gives different signals than version 0.1.3 in many cases, so state the version you used. See the [changelog](https://github.com/therajpoots/Biosim/blob/main/CHANGELOG.md).

---

## 🎨 Interactive Visual Previews

### 1. Signal Composition Pipeline
The `SignalMixer` adds any number of noise models, shaped by schedules (ramps, steps, sigmoids) if needed, and scales them to your target SNR:

![Signal Mixer Pipeline](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/13_mixer_pipeline.png)

### 2. Noise Gallery
Seven of the 14 noise and artifact models on a 1.5 Hz carrier:

![Contaminating Noise Gallery](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/11_noise_gallery.png)

### 3. Signal Quality Metrics
Segmental, narrowband and wavelet SNR, PRD, SSIM and spectral metrics compare the clean and noisy signals. `biosignal-sim plot --style dashboard` writes a self-contained HTML page with zoomable charts:

![Metrics Dashboard Preview](https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/14_metrics_dashboard.png)

### 4. Clean Bio-Signal Waveform Showcase
BSS includes mathematical models for six biosignal categories. They provide controllable baseline templates for software testing; physiological or clinical fidelity is not implied:

<table width="100%">
  <tr>
    <td width="50%"><b>ECG (Gaussian-wave VCG with a fixed 12-lead projection)</b><br/><img src="https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/03_ecg_12lead.png" width="100%"/></td>
    <td width="50%"><b>EEG (Delta, Theta, Alpha, Beta, Sleep states)</b><br/><img src="https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/04_eeg_states.png" width="100%"/></td>
  </tr>
  <tr>
    <td width="50%"><b>EMG (Surface and needle recordings, pathologies)</b><br/><img src="https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/06_emg_pathologies.png" width="100%"/></td>
    <td width="50%"><b>PPG (Arterial stiffness, respiratory modulation, VPG/APG)</b><br/><img src="https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/08_ppg_signal.png" width="100%"/></td>
  </tr>
  <tr>
    <td width="50%"><b>EDA (Tonic SCL + Phasic SCR sweat responses)</b><br/><img src="https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/09_eda_signal.png" width="100%"/></td>
    <td width="50%"><b>Respiration (Normal, slow and rapid breathing, 8 other patterns)</b><br/><img src="https://raw.githubusercontent.com/therajpoots/Biosim/main/docs/images/10_resp_patterns.png" width="100%"/></td>
  </tr>
</table>

---

## 🚀 Key Highlights

* **🧠 6 BioSignals**: Configurable generators for **ECG** (Gaussian PQRST components and fixed lead projection), **EEG**, **EMG**, **PPG**, **EDA**, and **respiration**. Named states are controlled software conditions, not clinically validated disease replicas.
* **⚡ 14 Noise and Artifact Models**: white Gaussian, colored ($1/f^\alpha$ pink/brown/blue/violet), baseline wander, powerline harmonics, motion, electrode contact (popcorn, thermal, polarization), muscle activity, impulse spikes, crosstalk, ADC quantization, sensor detachment, electrode displacement, light leakage, and packet loss.
* **🎛️ Composer and schedules**: Static additive-SNR scaling is the path verified in the manuscript (version 0.1.3). Time-varying SNR schedules were corrected in 0.2.0: the noise gain follows the signal power within a window of 0.4 s. Verify them for your task before you base quantitative claims on them.
* **💾 Seven file formats**: EDF, WFDB (formats 16 and 212), HDF5, MATLAB, NumPy NPZ, CSV, and JSON can be written and read back.
* **📈 Quality Metrics**: Wideband, segmental, narrowband and wavelet SNR, Percent Root-mean-square Difference (PRD), SSIM, correlation, and spectral metrics such as the median and edge frequency.
* **🔁 Reproducible**: Every generator and noise model takes a seed, and a record stores all parameters it was made with.

---

## 📖 Comprehensive Documentation

For detailed guides, class APIs, configuration schemas, mathematical background, and CLI options:

* 📘 **[User Guide](https://github.com/therajpoots/Biosim/blob/main/docs/USER_GUIDE.md)**: Standard pipelines, setup, quick examples, and configurations.
* 📕 **[Reference Manual](https://github.com/therajpoots/Biosim/blob/main/docs/REFERENCE_MANUAL.md)**: All generators, noise models, metrics, file formats, the mathematical models behind them, and their limits.
* 📗 **[Code Examples and FAQ](https://github.com/therajpoots/Biosim/blob/main/docs/REFERENCE_MANUAL_APPENDIX.md)**: Datasets, benchmarks, wearable recordings, reference tables.
* 📝 **[Changelog](https://github.com/therajpoots/Biosim/blob/main/CHANGELOG.md)**

---

## 🧪 Tests

More than 2,000 test cases check physical parameters, spectra, SNR accuracy, file round trips, invalid input and the command line. They run on Windows, Linux and macOS with Python 3.10 to 3.14 before every release:

```bash
git clone https://github.com/therajpoots/Biosim.git
cd Biosim
pip install -e ".[dev]"
pytest
```
