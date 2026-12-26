# 🌟 BioSignal Simulator Library: Comprehensive User Guide

Welcome to the **BioSignal Simulator Library (BSS)** user guide. This document provides a complete technical reference, design architectural patterns, comprehensive code examples, and expected console/file outputs for the simulator.

BSS is a classical signal-processing library written in Python. It generates controllable, simplified physiological waveforms (ECG, EEG, EMG, PPG, EDA, and respiration) and applies parameterized disturbance models (Gaussian and colored noise, power-line interference, motion, electrode changes, muscle bursts, quantization, packet loss, and sensor detachment). The generated signals and named states are intended for software experiments and are not clinically validated.

---

## 🗺️ Architectural Topology

BSS utilizes a decoupled configuration-driven architecture:

```mermaid
graph TD
    Config[Signal / Noise Configs] -->|Instantiates| Gen[Signal Generators / Noise Models]
    Gen -->|Clean / Noise Arrays| Mixer[SignalMixer / NoiseScheduler]
    Mixer -->|Composition & SNR scaling| Record[SignalRecord]
    Record -->|Verify / Detect| Val[SignalIntegrity / PhysiologicalValidator]
    Record -->|Export| IO[EDF / WFDB / HDF5 / CSV Exporters]
    Record -->|Render| Viz[Matplotlib Grid / Interactive HTML Canvas]
    Record -->|Score| Metrics[SNR / SSIM / PRD / SEF95 Metrics]
```

Every signal generator inherits from `BaseSignal`, and every noise model inherits from `BaseNoiseModel`. Outputs of compositions are packaged in a `SignalRecord`, which holds the clean and noisy signals, every noise component, the sampling rate, all parameters, and the metadata.

---

## 🛠️ Installation & Dependency Matrix

Python 3.10 or newer is required. NumPy, SciPy, pandas, h5py, Matplotlib, and PyYAML are installed automatically:

```bash
pip install biosignal-simulator

# From a clone of the repository, with the tools to run the tests
pip install -e ".[dev]"
```

---

## 🧠 1. Physiological Waveform Generators (`signals/`)

### Gaussian-Wave 12-Lead Electrocardiogram (ECG)
Generates timed Gaussian P, Q, R, S, and T components in a three-dimensional VCG path and projects it to 12 leads with the $12\times3$ matrix of Dower et al. (1980). This is not the McSharry ECGSYN differential-equation model, and the resulting leads are not validated for diagnostic use: their amplitudes are nominal. Configurable HRV, PVC-like events, and AF-like oscillations are controlled software states rather than clinical disease models.

![12-Lead ECG standard grid projection](images/03_ecg_12lead.png)

#### Code Example: 12-Lead ECG with AFib Rhythm
```python
from biosignal_simulator import ECGGenerator, ECGConfig

config = ECGConfig(
    fs=500.0,
    duration_s=10.0,
    heart_rate=80.0,
    qrs_amplitude=1.2,
    rhythm_type="afib",          # Irregular beats, f-waves instead of P-waves
    lead_type="12lead",          # All 12 leads instead of a single one
    seed=42                      # Same seed, same signal
)
generator = ECGGenerator(config)
ecg = generator.generate()

print(f"Leads x samples: {ecg.shape}")
print(f"Leads: {generator.lead_names}")
print(f"First beats at {[round(beat.r_time, 2) for beat in generator.beat_events[:4]]} s")
```

#### Output
```text
Leads x samples: (12, 5000)
Leads: ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
First beats at [0.22, 1.01, 2.07, 2.76] s
```

---

### Resting Brainwaves & Sleep Transients (EEG)
Simulates EEG as band-limited noise (delta, theta, alpha, beta, gamma) on a $1/f$ background, spatially correlated by the Cholesky factor of a channel correlation matrix. Twelve states set the band powers and the amplitude, among them the sleep stages with spindles and K-complexes, tonic-clonic, absence and focal seizures, and burst suppression.

![EEG Physiological Brain States](images/04_eeg_states.png)

#### Code Example: Multi-channel EEG during N2 Sleep Stage
```python
import numpy as np
from biosignal_simulator import EEGGenerator, EEGConfig

# N2 sleep in 4 channels with a given correlation between them
corr_matrix = [
    [1.0, 0.6, 0.4, 0.2],
    [0.6, 1.0, 0.5, 0.3],
    [0.4, 0.5, 1.0, 0.6],
    [0.2, 0.3, 0.6, 1.0]
]
config = EEGConfig(
    fs=256.0,
    duration_s=60.0,
    n_channels=4,
    corr_matrix=corr_matrix,
    state="n2_sleep",
    seed=42
)
eeg = EEGGenerator(config).generate()

print(f"Channels x samples: {eeg.shape}")
print(f"RMS values: {np.round(eeg.std(axis=1), 1)} uV")
print(f"Correlation of channels 1 and 2: {np.corrcoef(eeg)[0, 1]:.2f}")
```

#### Output
```text
Channels x samples: (4, 15360)
RMS values: [65.2 65.5 65.4 65.9] uV
Correlation of channels 1 and 2: 0.65
```

---

### Muscle Activation & Fatigue (EMG)
Models surface and intramuscular (needle) electromyograms. The surface EMG is band-limited noise that follows a contraction envelope, and `generate_high_density_semg()` returns a grid of spatially correlated electrodes; the needle EMG is the sum of motor unit spike trains. Ten conditions change the spectrum, amplitude and firing pattern, among them neuropathy, myopathy, ALS with fasciculations, myasthenia gravis, Parkinsonian tremor, and muscle fatigue with a falling median frequency.

![EMG Pathology Library](images/06_emg_pathologies.png)

#### Code Example: Muscle Fatigue
```python
from biosignal_simulator import EMGGenerator, EMGConfig
from biosignal_simulator.metrics import compute_median_frequency

config = EMGConfig(
    fs=2000.0,
    duration_s=40.0,
    emg_type="surface",
    pathology="fatigue",
    envelope_type="constant",
    amplitude_uv=300.0,
    seed=42
)
emg = EMGGenerator(config).generate()

print(f"Samples: {emg.shape}")
for start in (0, 30):
    segment = emg[start * 2000:(start + 10) * 2000]
    print(f"{start:2d}-{start + 10} s: RMS {segment.std():.0f} uV, "
          f"median frequency {compute_median_frequency(segment, 2000.0):.0f} Hz")
```

#### Output
```text
Samples: (80000,)
 0-10 s: RMS 163 uV, median frequency 99 Hz
30-40 s: RMS 96 uV, median frequency 67 Hz
```

---

### Cardiovascular Photoplethysmography (PPG)
Generates the pulse wave of the blood volume. Every beat is the sum of a systolic and a reflected diastolic wave, whose timing and size depend on the arterial stiffness. Breathing modulates the amplitude and the baseline. The signal has no unit and an RMS value of 1; its first (VPG) and second derivative (APG) are available as well.

![PPG Waveform with Respiratory Modulation](images/08_ppg_signal.png)

#### Code Example: PPG with Respiration Modulation
```python
from biosignal_simulator import PPGGenerator, PPGConfig

config = PPGConfig(
    fs=125.0,
    duration_s=30.0,
    heart_rate=72.0,
    resp_modulation=0.15,         # The amplitude varies by 15% with breathing
    resp_rate=0.25,               # Breathing rate in Hz
    stiffness_factor=0.3,         # 0 = compliant, 1 = stiff arteries
    seed=42
)
generator = PPGGenerator(config)
ppg = generator.generate()

print(f"Samples: {ppg.shape}")
print(f"Measured pulse rate: {generator.compute_features()['mean_hr_bpm']:.1f} BPM")
```

#### Output
```text
Samples: (3750,)
Measured pulse rate: 71.9 BPM
```

---

### Electrodermal Activity (EDA) & Respiration (Resp)
* **EDA**: Sum of a slow tonic skin conductance level (SCL, smooth random walk) and phasic skin conductance responses (SCR) at random times.
* **Respiration**: Asymmetric breathing curves and named patterns such as tachypnea, Cheyne-Stokes breathing, Biot's breathing, Kussmaul breathing, and apnea.

![EDA Signal Conductance (Tonic SCL + Phasic SCR)](images/09_eda_signal.png)

![Respiration Signal Breathing Patterns](images/10_resp_patterns.png)

#### Code Example: Breathing and Skin Conductance
```python
from biosignal_simulator import EDAGenerator, EDAConfig, RespGenerator, RespConfig

eda_generator = EDAGenerator(EDAConfig(fs=32.0, duration_s=60.0, scl_amplitude_us=5.0, event_rate_hz=0.1, seed=42))
eda = eda_generator.generate()
print(f"EDA: {eda.shape}, mean {eda.mean():.2f} uS")

resp_generator = RespGenerator(RespConfig(fs=50.0, duration_s=180.0, resp_rate_hz=0.25, pattern="cheyne_stokes", seed=42))
breathing = resp_generator.generate()
pauses = resp_generator.detect_apneas(min_duration_s=5.0)
print(f"Respiration: {breathing.shape}, {len(pauses)} breathing pauses of at least 5 s")
```

#### Output
```text
EDA: (1920,), mean 5.46 uS
Respiration: (9000,), 3 breathing pauses of at least 5 s
```

---

## ⚡ 2. Parameterized Noise Models (`noise/`)

Every noise model creates noise with `generate(n_samples, fs)`, scales it to an SNR with `generate_scaled(signal, snr_db, fs)`, and returns the noisy signal and the noise with `apply(signal, fs)`. The settings can be passed as keywords, e.g. `GaussianNoise(std=0.05, seed=1)`, or as a configuration object.

| Class | Models | Key settings (default) |
| :--- | :--- | :--- |
| `GaussianNoise` | White noise | `std` (1.0) |
| `PinkNoise`, `BrownNoise`, `BlueNoise`, `VioletNoise`, `ColoredNoise` | Noise with a $1/f^\alpha$ spectrum | `std` (1.0); `exponent` of `ColoredNoise` |
| `BaselineWander` | Breathing, electrode drift, trend | `amplitude` (0.1), `f_resp_hz` (0.25) |
| `PowerlineNoise` | Mains interference with harmonics | `f_line_hz` (50), `amplitude` (0.05), `n_harmonics` (3) |
| `MotionArtifact` | Slow displacement, impacts, cable noise | `lf_amplitude` (0.2), `enable_impacts`, `impact_rate_hz` |
| `ElectrodeNoise` | Popcorn noise, thermal noise, settling of the electrode potential | `popcorn_amplitude` (0.05), `initial_polarization_mv` (15) |
| `EMGArtifact` | Muscle activity in other signals | `amplitude_fraction` (0.1), `burst_rate_hz` |
| `ImpulseNoise` | Spikes with heavy-tailed amplitudes | `rate_hz` (1.0), `amplitude_scale` (2.0) |
| `CrosstalkNoise` | Leakage from another signal source | `source_type`, `coupling_factor` |
| `QuantizationNoise` | Analog-to-digital converter | `n_bits` (12), `v_range` (5.0), `dither` |
| `SensorDetachmentNoise` | Lead-off with a transient | `detachment_time_s` (5.0) |
| `ElectrodeDisplacementNoise` | Offset jumps | `displacement_times`, `shift_amplitudes` |
| `LightLeakageNoise` | Ambient light in PPG sensors | `leakage_amplitude`, `f_line_hz` |
| `PacketLossNoise` | Lost samples of a wireless link | `loss_rate`, `burst_length_samples`, `interpolation_mode` |

The amplitudes are in the unit of the signal. The [Reference Manual](REFERENCE_MANUAL.md#47-noise-configuration-classes) lists all settings.

![Noise Model Gallery (7 Physical Artifacts)](images/11_noise_gallery.png)

---

## 🎛️ 3. Composer, Mixers, & Schedulers (`composer/`)

The `SignalMixer` adds noise to a clean signal and returns a `SignalRecord`. A `NoiseScheduler` gives a noise model a time-varying level (steps, ramps, periodic, sigmoid, or random):

```python
from biosignal_simulator import (
    ECGGenerator, ECGConfig,
    PinkNoise, PowerlineNoise,
    SignalMixer, NoiseScheduler, RampSchedule
)

# 1. Clean signal
ecg_generator = ECGGenerator(ECGConfig(fs=250, duration_s=15, seed=42))

# 2. Pink noise that grows from 0 to 0.5 mV
growing_noise = NoiseScheduler(
    noise_model=PinkNoise(seed=1),
    schedule=RampSchedule(control_times=[0.0, 15.0], levels=[0.0, 0.5])
)

# 3. Constant powerline interference
mains_hum = PowerlineNoise(f_line_hz=50.0, amplitude=0.08, seed=2)

# 4. Scale the sum of both to an SNR of 12 dB
record = SignalMixer(ecg_generator, [growing_noise, mains_hum], target_snr_db=12.0).mix()

print(record)
for name, noise in record.noise_components.items():
    print(f"{name}: {noise.std():.4f} mV RMS")
```

#### Output
```text
SignalRecord(type=ecg, fs=250.0, samples=3750, channels=1, snr=12.00 dB)
NoiseScheduler: 0.0280 mV RMS
PowerlineNoise: 0.0081 mV RMS
```

![SignalMixer Pipeline (Clean → Noise → Mixed)](images/13_mixer_pipeline.png)

`target_snr_db` can also be a schedule for an SNR that changes over time. A pair such as `(PinkNoise(seed=1), 20.0)` in the list of noise models gives this model an SNR of its own. Sensor detachment, packet loss, and quantization act on the noisy signal afterwards and are not scaled.

---

## 💾 4. Clinical Format I/O (`io/`)

`save_record()` and `load_record()` write and read EDF, WFDB, HDF5, MATLAB, NumPy NPZ, CSV, and JSON files; the extension selects the format. EDF and WFDB store 16 bits per sample, the other formats store the exact values together with all parameters and metadata.

### Round Trip through an EDF File
```python
import os
import tempfile
import numpy as np
from biosignal_simulator import (ECGGenerator, ECGConfig, GaussianNoise, SignalMixer,
                                 save_record, load_record)

generator = ECGGenerator(ECGConfig(fs=250, duration_s=5, lead_type="12lead", seed=42))
record = SignalMixer(generator, [GaussianNoise(seed=1)], target_snr_db=20.0).mix()

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "ecg.edf")
    save_record(record, path)
    loaded = load_record(path)

print(loaded)
print(f"Largest deviation: {1000 * np.max(np.abs(loaded.noisy - record.noisy)):.3f} uV")
```

![Export Format Size Comparison](images/16_io_formats.png)

#### Output
```text
SignalRecord(type=ecg, fs=250.0, samples=1250, channels=12, snr=20.00 dB)
Largest deviation: 0.007 uV
```

---

## 📈 5. Evaluation & Quality Metrics (`metrics/`)

Compare a noisy signal with its clean reference:

```python
import numpy as np
from biosignal_simulator.metrics import compute_snr_segmental, compute_prd, compute_ssim_1d

rng = np.random.default_rng(42)
clean = np.sin(2 * np.pi * 10.0 * np.arange(1000) / 100.0)
noisy = clean + 0.35 * rng.standard_normal(1000)

print(f"Mean segmental SNR: {np.mean(compute_snr_segmental(clean, noisy, fs=100.0, segment_s=1.0)):.2f} dB")
print(f"Percent Root-mean-square Difference (PRD): {compute_prd(clean, noisy):.2f}%")
print(f"Structural Similarity (SSIM): {compute_ssim_1d(clean, noisy):.4f}")
```

![Signal Quality Metrics Dashboard](images/14_metrics_dashboard.png)

#### Output
```text
Mean segmental SNR: 6.26 dB
Percent Root-mean-square Difference (PRD): 48.96%
Structural Similarity (SSIM): 0.6115
```

---

## 📊 6. Signal Checks & Dashboard (`utils/`)

`validate_signal()` looks for missing samples, flat lines, clipping, powerline interference and motion bursts, and measures values such as the heart rate or the EEG band powers. It is a plausibility check, not a clinical assessment.

```python
from biosignal_simulator import ECGGenerator, ECGConfig, validate_signal

ecg = ECGGenerator(ECGConfig(fs=500, duration_s=10, heart_rate=75, seed=42)).generate()
report = validate_signal(ecg, fs=500.0, expected_type="ecg")

print(f"Detected heart rate: {report.metrics['heart_rate_bpm']:.1f} BPM")
print(f"Passed: {report.is_valid}, warnings: {report.warnings}")
```

#### Output
```text
Detected heart rate: 75.7 BPM
Passed: True, warnings: []
```

---

## 💻 7. CLI Reference Suite (`biosignal-sim`)

The command `biosignal-sim` (or `python -m biosignal_simulator.cli`) has six subcommands. `biosignal-sim <command> --help` lists their options.

```bash
# 1. Generate a record from options or from a YAML file
biosignal-sim generate --type ecg --duration 10 --fs 250 --noise gaussian baseline --snr 15 --seed 42 --output ecg.h5
biosignal-sim generate --config setup.yaml

# 2. Check a file; optionally write an HTML report
biosignal-sim validate ecg.h5 --html report.html

# 3. Sweep a setting and write the SNR, RMSE and correlation to a table
biosignal-sim sweep --type ecg --param heart_rate --values "[60, 80, 100, 120]" --output benchmark.csv

# 4. Plot a file: standard, ecg-12, eeg-bands, emg-fatigue, eda-decomp or dashboard
biosignal-sim plot ecg.h5 --style standard --output plot.png
biosignal-sim plot ecg.h5 --style dashboard --output dashboard.html

# 5. List all signal models, noise types and file formats
biosignal-sim list

# 6. Step-by-step wizard in the terminal
biosignal-sim interactive
```

The [Reference Manual](REFERENCE_MANUAL.md#12-command-line-interface-cli) describes the YAML file and the options of every command.

---

## 🚀 Complete End-to-End Pipeline Example

Clean signal, scheduled noise, a motion burst, checks, export and an interactive dashboard:

```python
import biosignal_simulator as bss

# 1. Clean ECG
ecg = bss.ECGGenerator(bss.ECGConfig(fs=250.0, duration_s=12.0, heart_rate=72.0, seed=42))

# 2. Noise models: growing pink noise, powerline hum, and motion from 6.0 s to 7.5 s only
noise_models = [
    bss.NoiseScheduler(
        noise_model=bss.PinkNoise(seed=1),
        schedule=bss.RampSchedule(control_times=[0.0, 12.0], levels=[0.01, 0.3])
    ),
    bss.PowerlineNoise(f_line_hz=50.0, amplitude=0.05, seed=2),
    bss.NoiseScheduler(
        noise_model=bss.MotionArtifact(lf_amplitude=0.5, seed=3),
        schedule=bss.StepSchedule(breakpoints=[6.0, 7.5], levels=[0.0, 1.0, 0.0])
    ),
]

# 3. Mix at 15 dB SNR
record = bss.SignalMixer(ecg, noise_models, target_snr_db=15.0).mix()
print(f"SNR: {record.snr_db:.2f} dB, components: {list(record.noise_components)}")

# 4. Check the noisy signal
report = bss.validate_signal(record.noisy, record.fs, record.signal_type)
print(f"Detected heart rate: {report.metrics['heart_rate_bpm']:.1f} BPM")
for warning in report.warnings:
    print(f"Warning: {warning}")

# 5. Export the record and an interactive HTML page
bss.save_record(record, "pipeline_output.edf")
bss.generate_interactive_html_dashboard(record, "pipeline_dashboard.html")
```

#### Output
```text
SNR: 15.00 dB, components: ['NoiseScheduler', 'PowerlineNoise', 'NoiseScheduler_1']
Detected heart rate: 72.6 BPM
```
