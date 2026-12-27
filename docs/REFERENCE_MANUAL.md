# BioSignal Simulator — Complete Reference Manual

> **Version**: 0.3.0 | **Python**: ≥ 3.10 | **License**: MIT
>
> `pip install biosignal-simulator`

---

## Table of Contents

1. [Introduction & Philosophy](#1-introduction--philosophy)
2. [Installation & Dependencies](#2-installation--dependencies)
3. [Architecture Overview](#3-architecture-overview)
4. [Configuration System](#4-configuration-system)
   - 4.1 [ECGConfig](#41-ecgconfig)
   - 4.2 [EEGConfig](#42-eegconfig)
   - 4.3 [EMGConfig](#43-emgconfig)
   - 4.4 [PPGConfig](#44-ppgconfig)
   - 4.5 [EDAConfig](#45-edaconfig)
   - 4.6 [RespConfig](#46-respconfig)
   - 4.7 [Noise Configuration Classes](#47-noise-configuration-classes)
   - 4.8 [Wearable Condition Configurations](#48-wearable-condition-configurations)
   - 4.9 [ConfigSerializer](#49-configserializer)
5. [Signal Generators](#5-signal-generators)
   - 5.1 [ECGGenerator](#51-ecggenerator)
   - 5.2 [EEGGenerator](#52-eeggenerator)
   - 5.3 [EMGGenerator](#53-emggenerator)
   - 5.4 [PPGGenerator](#54-ppggenerator)
   - 5.5 [EDAGenerator](#55-edagenerator)
   - 5.6 [RespGenerator](#56-respgenerator)
6. [Noise Models](#6-noise-models)
   - 6.1 [GaussianNoise](#61-gaussiannoise)
   - 6.2 [ColoredNoise / PinkNoise / BrownNoise / BlueNoise / VioletNoise](#62-colorednoise--pinknoise--brownnoise--bluenoise--violetnoise)
   - 6.3 [BaselineWander](#63-baselinewander)
   - 6.4 [PowerlineNoise](#64-powerlinenoise)
   - 6.5 [MotionArtifact](#65-motionartifact)
   - 6.6 [ElectrodeNoise](#66-electrodenoise)
   - 6.7 [EMGArtifact](#67-emgartifact)
   - 6.8 [ImpulseNoise](#68-impulsenoise)
   - 6.9 [QuantizationNoise](#69-quantizationnoise)
   - 6.10 [CrosstalkNoise](#610-crosstalknoise)
7. [Wearable Artifact Models](#7-wearable-artifact-models)
   - 7.1 [SensorDetachmentNoise](#71-sensordetachmentnoise)
   - 7.2 [ElectrodeDisplacementNoise](#72-electrodedisplacementnoise)
   - 7.3 [LightLeakageNoise](#73-lightleakagenoise)
   - 7.4 [PacketLossNoise](#74-packetlossnoise)
8. [Composer Pipeline](#8-composer-pipeline)
   - 8.1 [SignalMixer](#81-signalmixer)
   - 8.2 [NoiseScheduler](#82-noisescheduler)
   - 8.3 [ArtifactInjector](#83-artifactinjector)
   - 8.4 [SNRController](#84-snrcontroller)
9. [SignalRecord](#9-signalrecord)
10. [Quality Metrics](#10-quality-metrics)
    - 10.1 [SNR Metrics](#101-snr-metrics)
    - 10.2 [Distortion Metrics](#102-distortion-metrics)
    - 10.3 [Spectral Metrics](#103-spectral-metrics)
11. [I/O and Export](#11-io-and-export)
12. [Command-Line Interface (CLI)](#12-command-line-interface-cli)
13. [Advanced Usage Patterns](#13-advanced-usage-patterns)
    - 13.1 [Parameter Sweeps and Benchmarking](#131-parameter-sweeps-and-benchmarking)
    - 13.2 [Multi-Signal Composite Recordings](#132-multi-signal-composite-recordings)
    - 13.3 [Dynamic SNR Scheduling](#133-dynamic-snr-scheduling)
    - 13.4 [Reproducibility and Seeding](#134-reproducibility-and-seeding)
    - 13.5 [Baseline Correction Methods](#135-baseline-correction-methods)
    - 13.6 [Resampling and Interpolation](#136-resampling-and-interpolation)
14. [Design Reference: Physiological Models](#14-design-reference-physiological-models)
    - 14.1 [ECG: VCG Dipole Model & Dower Projection](#141-ecg-vcg-dipole-model--dower-projection)
    - 14.2 [EEG: Power-Law Band Composition](#142-eeg-power-law-band-composition)
    - 14.3 [EMG: Motor Unit Activation Model](#143-emg-motor-unit-activation-model)
    - 14.4 [PPG: Optical Vascular Model](#144-ppg-optical-vascular-model)
    - 14.5 [EDA: SCL-SCR Two-Component Model](#145-eda-scl-scr-two-component-model)
    - 14.6 [Respiration: Harmonic Oscillator](#146-respiration-harmonic-oscillator)
15. [API Quick Reference](#15-api-quick-reference)
16. [Validation Against Clinical Norms](#16-validation-against-clinical-norms)
17. [Extending the Library](#17-extending-the-library)
18. [Testing](#18-testing)
19. [Contributing](#19-contributing)
20. [References](#20-references)

---

## 1. Introduction & Philosophy

**BioSignal Simulator** (`biosignal-simulator`) is a Python library for synthesizing simplified, controllable bioelectrical and biophysical signals. The clean signal, every noise component and all parameters are known, which makes it a source of ground truth for:

- Training and benchmarking **machine learning classifiers** for arrhythmia detection, seizure identification, and motion artifact rejection.
- Evaluating **signal processing algorithms** (filters, denoising, baseline removal) under precisely controlled noise conditions.
- Generating **synthetic training datasets** that augment scarce clinical recordings.
- Creating **unit-tested reference signals** for embedded DSP firmware validation.
- Studying the **impact of wearable sensor conditions** (sensor detachment, packet loss, light leakage) on downstream analytics.

### Design Philosophy

The library is built around five core principles:

1. **Physiologically Motivated Models**: ECG uses a heart vector with Gaussian waves and the Dower projection; EEG uses band-power spectral models of brain states; EMG uses band-limited noise and motor unit firing models. Parameters are limited to plausible ranges. The generated signals and named states are intended for software experiments and are not clinically validated.

2. **Configuration-Driven Architecture**: Every aspect of generation is controlled by a serializable dataclass configuration. This enables reproducibility, batch sweeping, YAML/JSON import/export, and makes parameters self-documenting.

3. **Composable Noise Pipeline**: Clean signals and noise models are independent layers. The `SignalMixer` orchestrates a physical cascade of additive, transient, and discretization noise, supporting SNR targeting, time-varying noise schedules, and composite multi-source recordings.

4. **First-Class I/O**: The `SignalRecord` container holds clean and noisy arrays, configuration metadata, noise components, and quality metrics in a single, serializable structure. EDF, HDF5, CSV, WFDB, MATLAB, JSON, and NumPy NPZ files can be written and read out-of-the-box.

5. **Zero Configuration Defaults**: Every generator and noise model works with sensible clinical defaults. A minimal two-line script produces a realistic 10-second ECG.

### Supported Signal Modalities

| Modality | Class | Typical fs | Key Parameters |
|----------|-------|-----------|----------------|
| Electrocardiogram (ECG) | `ECGGenerator` | 100–2000 Hz | Heart rate, arrhythmia type, 12-lead |
| Electroencephalogram (EEG) | `EEGGenerator` | 128–1024 Hz | Brain state, band powers, n_channels |
| Electromyogram (EMG) | `EMGGenerator` | 500–4000 Hz | Pathology, envelope type |
| Photoplethysmogram (PPG) | `PPGGenerator` | 25–500 Hz | Heart rate, dicrotic wave |
| Electrodermal Activity (EDA) | `EDAGenerator` | 4–64 Hz | SCL amplitude, SCR event rate |
| Respiration | `RespGenerator` | 4–128 Hz | Breathing rate, asymmetry |

### Supported Noise/Artifact Models

| Category | Model | Physical Basis |
|----------|-------|----------------|
| Additive | `GaussianNoise` | AWGN (thermal amplifier noise) |
| Additive | `PinkNoise`, `BrownNoise`, `BlueNoise`, `VioletNoise` | 1/f^α spectral noise |
| Additive | `BaselineWander` | Respiration chest movement |
| Additive | `PowerlineNoise` | 50/60 Hz AC mains interference |
| Additive | `MotionArtifact` | LF body motion + impact transients |
| Additive | `ElectrodeNoise` | Thermal Johnson + popcorn noise |
| Additive | `EMGArtifact` | Muscle artifact on ECG/EEG |
| Additive | `ImpulseNoise` | Spike/popcorn transients |
| Additive | `CrosstalkNoise` | Physiological leakage between channels |
| Non-linear | `SensorDetachmentNoise` | Lead-off event with transient spike |
| Additive | `ElectrodeDisplacementNoise` | DC offset jumps from loose contacts |
| Additive | `LightLeakageNoise` | Ambient light into PPG photodetector |
| Non-linear | `PacketLossNoise` | Wireless dropout with fill strategy |
| Non-linear | `QuantizationNoise` | ADC discretization and dithering |

---

## 2. Installation & Dependencies

### PyPI Installation (Recommended)

```bash
pip install biosignal-simulator
```

All required dependencies are installed automatically:

| Package | Minimum Version | Purpose |
|---------|-----------------|---------|
| `numpy` | ≥ 1.24.0 | Array operations, FFT |
| `scipy` | ≥ 1.10.0 | Signal processing, statistics, IIR filters |
| `pandas` | ≥ 2.0.0 | DataFrame export, CSV I/O |
| `h5py` | ≥ 3.8.0 | HDF5 file format I/O |
| `matplotlib` | ≥ 3.7.0 | Built-in visualization |
| `pyyaml` | ≥ 6.0.0 | YAML config serialization |

### Development Installation

```bash
git clone https://github.com/therajpoots/Biosim.git
cd Biosim
pip install -e ".[dev]"
```

### Verify Installation

```python
import biosignal_simulator as bss
print(bss.__version__)         # "0.3.0"
print(bss.list_generators())   # ['ecg', 'eeg', 'emg', 'ppg', 'eda', 'resp']
```

### Quick Smoke Test

```python
from biosignal_simulator import ECGGenerator, ECGConfig

gen = ECGGenerator(ECGConfig(fs=500, duration_s=5, heart_rate=72, seed=42))
signal = gen.generate()
print(signal.shape)            # (2500,)
print(signal.min(), signal.max())  # about -0.11 and 0.78 mV
```

---

## 3. Architecture Overview

```
biosignal_simulator/
├── core/
│   ├── base.py          ← BaseSignal, BaseNoiseModel, SignalRegistry metaclass
│   ├── config.py        ← All configuration dataclasses (ECGConfig, EEGConfig, ...)
│   ├── record.py        ← SignalRecord: the universal output container
│   └── math_utils.py    ← RMS, SNR, SSIM, entropy, spectral utilities
├── signals/
│   ├── ecg.py           ← ECGGenerator, BeatEventGenerator, VCG dipole model
│   ├── eeg.py           ← EEGGenerator, brain state spectral shaping
│   ├── emg.py           ← EMGGenerator, motor unit firing model
│   ├── ppg.py           ← PPGGenerator, optical pulse model
│   ├── eda.py           ← EDAGenerator, tonic+phasic SCL/SCR model
│   └── resp.py          ← RespGenerator, harmonic oscillator model
├── noise/
│   ├── gaussian.py      ← GaussianNoise (AWGN)
│   ├── colored.py       ← ColoredNoise, PinkNoise, BrownNoise, BlueNoise, VioletNoise
│   ├── baseline.py      ← BaselineWander (respiratory + drift + trend)
│   ├── powerline.py     ← PowerlineNoise (50/60 Hz + harmonics)
│   ├── motion.py        ← MotionArtifact (LF + impact + cable)
│   ├── electrode.py     ← ElectrodeNoise (Johnson thermal + popcorn)
│   ├── emg_artifact.py  ← EMGArtifact (contamination of other channels)
│   ├── impulse.py       ← ImpulseNoise (Gamma-distributed spikes)
│   ├── quantization.py  ← QuantizationNoise (ADC roundoff + dither)
│   ├── crosstalk.py     ← CrosstalkNoise (physiological coupling)
│   └── wearable.py      ← SensorDetachment, ElectrodeDisplacement,
│                           LightLeakage, PacketLoss
├── composer/
│   ├── mixer.py         ← SignalMixer: orchestrates the full pipeline
│   ├── scheduler.py     ← NoiseScheduler: time-varying noise envelopes
│   ├── injector.py      ← ArtifactInjector: event-based artifact insertion
│   └── snr_controller.py ← SNRController, DynamicSNRController
├── metrics/
│   ├── snr.py           ← compute_snr_wideband/segmental/spectral/wavelet/adaptive
│   ├── distortion.py    ← compute_prd, compute_ssim_1d, compute_mse
│   └── spectral.py      ← compute_mean_frequency, compute_spectral_entropy, bandpower
├── io/
│   └── exporters.py     ← BiosignalExporter, BiosignalImporter, save_record, load_record
│                           (EDF, HDF5, CSV, WFDB, MAT, NPZ, JSON)
├── utils/
│   ├── validation.py    ← validate_signal, SignalIntegrityChecker, PhysiologicalValidator
│   └── visualization.py ← plot_record, plot_multi_lead_ecg, HTML dashboard
└── cli.py               ← biosignal-sim (generate, validate, sweep, plot, list, interactive)
```

### Data Flow Diagram

```
┌──────────────┐     ┌─────────────────┐
│  ECGConfig   │────▶│  ECGGenerator   │
│  EEGConfig   │     │  EEGGenerator   │──▶ clean np.ndarray
│  EMGConfig   │     │  EMGGenerator   │    (1D or 2D)
└──────────────┘     └─────────────────┘
                              │
                    ┌─────────▼──────────┐
┌──────────────┐    │    SignalMixer     │
│  NoiseConfigs│───▶│  ┌─────────────┐  │
│ (10+ models) │    │  │ SNRController│  │
└──────────────┘    │  │ Scheduler   │  │
                    │  │ Artifact    │  │
                    │  └─────────────┘  │
                    └─────────┬──────────┘
                              │
                    ┌─────────▼──────────┐
                    │   SignalRecord     │──▶ .clean, .noisy
                    │  ┌──────────────┐ │    .noise_components
                    │  │  Metadata    │ │    .quality_metrics
                    │  │  UUID + ts   │ │    .quality_flags
                    │  └──────────────┘ │    .snr_db
                    └─────────┬──────────┘
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
   BiosignalExporter    Metrics API       CLI (biosignal-sim)
  (EDF/HDF5/CSV/WFDB)  (SNR/SSIM/PRD)   (generate/plot)
```

![System Architecture](images/17_architecture.png)

---

## 4. Configuration System

All generator parameters are encapsulated in **dataclasses** that validate inputs on construction. An out-of-range value, NaN or a value of the wrong type raises a descriptive `ValueError`; range errors list every failing constraint simultaneously. The listings below show all fields with their default values.

### Design Rationale

- **Immutability**: Config objects should not be mutated after construction. Use `copy.deepcopy()` or `sweep_config()` to create variants.
- **Self-documenting defaults**: Every field has a type annotation and default value matching the physiological "typical resting" condition.
- **Serializable**: `ConfigSerializer.to_json()`, `.to_yaml()`, `.to_dict()` roundtrip configs losslessly.

All configuration classes of this chapter are in `biosignal_simulator.core.config`; most of them can be imported from `biosignal_simulator` as well:

```python
from biosignal_simulator.core.config import (
    ECGConfig, EEGConfig, EMGConfig, PPGConfig, EDAConfig, RespConfig,
    GaussianNoiseConfig, ColoredNoiseConfig, BaselineWanderConfig, PowerlineNoiseConfig,
    MotionArtifactConfig, ElectrodeNoiseConfig, ImpulseNoiseConfig, QuantizationNoiseConfig,
    SensorDetachmentConfig, ElectrodeDisplacementConfig, LightLeakageConfig, PacketLossConfig
)
```

---

### 4.1 ECGConfig

Controls all parameters of the vectorcardiographic ECG generator.

```python
ECGConfig(
    fs=500.0,                # Sampling frequency in Hz [50, 5000]
    duration_s=10.0,         # Signal duration in seconds (> 0)
    heart_rate=75.0,         # Heart rate in BPM [40, 200]
    hr_variability_std=0.05, # HRV: standard deviation of the RR intervals in seconds [0, 0.5]
    p_amplitude=0.15,        # Atrial source amplitude in mV [0, 2.0]
    qrs_amplitude=1.0,       # Ventricular depolarization source amplitude in mV [0.3, 3.0]
    t_amplitude=0.35,        # Repolarization source amplitude in mV [0, 2.0]
    qrs_width=0.08,          # QRS complex duration in seconds [0.03, 0.25]
    pr_interval=0.16,        # PR interval in seconds [0.08, 0.4]
    st_elevation=0.0,        # ST shift of the heart vector in mV [-2.0, 2.0]
    lead_type='single',      # Output mode: 'single', '12lead', 'vcg'
    lead_name='II',          # Lead name for single mode
    rhythm_type='normal',    # Arrhythmia type (see below)
    seed=None                # RNG seed for reproducibility
)
```

**Allowed `rhythm_type` values:**

| Value | Description |
|-------|-------------|
| `'normal'` | Normal Sinus Rhythm (NSR) |
| `'bradycardia'` | Slow sinus rhythm of at most 50 BPM |
| `'tachycardia'` | Fast sinus rhythm of at least 110 BPM |
| `'afib'` | Atrial Fibrillation (irregular, no P-waves, f-waves) |
| `'aflutter'` | Atrial Flutter (sawtooth F-waves, 2:1, 3:1 or 4:1 conduction) |
| `'pvc'` | Premature Ventricular Contractions (ectopic wide QRS) |
| `'pac'` | Premature Atrial Contractions (early narrow QRS) |
| `'vtach'` | Ventricular Tachycardia (wide QRS, no P-waves; `heart_rate` from 120 BPM upwards, otherwise 150–200 BPM) |
| `'vfib'` | Ventricular Fibrillation (chaotic, no organized QRS) |
| `'av_block'` | Second-degree AV Block Mobitz II (fixed PR, dropped QRS) |
| `'wenckebach'` | Second-degree AV Block Mobitz I (progressive PR lengthening) |
| `'complete_av_block'` | Third-degree AV block (complete P/QRS dissociation) |
| `'rbbb'` | Right Bundle Branch Block (late R' in V1, wide S in I, V6) |
| `'lbbb'` | Left Bundle Branch Block (broad notched R without Q or S in I and V6, opposite T-wave) |
| `'wpw'` | Wolff-Parkinson-White syndrome (short PR, delta wave that slurs the upstroke of the R-wave) |
| `'long_qt'` | Long QT Syndrome (prolonged QT, flattened T-wave) |
| `'stemi'` | ST elevation of the heart vector (0.25 mV unless `st_elevation` is set) |
| `'ischemia'` | ST depression of the heart vector (-0.15 mV unless `st_elevation` is set) |

The three source amplitudes scale the heart vector. The deflection in a lead is its projection onto that lead and is smaller: with the default values lead II shows about 0.04 mV for P, 0.8 mV for R and 0.17 mV for T.

**Allowed `lead_type` values:**

| Value | Output shape | Description |
|-------|-------------|-------------|
| `'single'` | `(n_samples,)` | One lead specified by `lead_name` |
| `'12lead'` | `(12, n_samples)` | Full standard 12-lead ECG |
| `'vcg'` | `(3, n_samples)` | Frank XYZ vectorcardiogram |

**Allowed `lead_name` values:**  
`'I'`, `'II'`, `'III'`, `'aVR'`, `'aVL'`, `'aVF'`, `'V1'`, `'V2'`, `'V3'`, `'V4'`, `'V5'`, `'V6'`

**Example — Basic ECG configuration:**

```python
from biosignal_simulator import ECGConfig

# Resting 12-lead ECG at 500 Hz
cfg = ECGConfig(
    fs=500,
    duration_s=10,
    heart_rate=72,
    hr_variability_std=0.05,   # RR intervals vary by 50 ms
    p_amplitude=0.15,          # Normal P-wave
    qrs_amplitude=1.0,         # Normal QRS
    t_amplitude=0.35,          # Normal T-wave
    qrs_width=0.08,            # Normal QRS duration (80 ms)
    pr_interval=0.16,          # Normal PR interval (160 ms)
    lead_type='single',
    lead_name='II',            # Lead II is the standard monitoring lead
    rhythm_type='normal',
    seed=42                    # For reproducibility
)
print(cfg)
# ECGConfig(fs=500.0, duration_s=10.0, heart_rate=72.0, ...)
```

**Example — STEMI configuration:**

```python
# ST elevation with a tall T-wave
cfg_stemi = ECGConfig(
    fs=500, duration_s=10, heart_rate=88,
    st_elevation=0.25,         # ST shift of the heart vector in mV
    qrs_amplitude=0.8,
    t_amplitude=0.5,           # Tall upright T-wave (hyperacute phase)
    rhythm_type='stemi',
    lead_type='12lead',
    seed=42
)
```

**Example — Validation error:**

```python
try:
    bad = ECGConfig(fs=50000, heart_rate=300)
except ValueError as e:
    print(e)
# ECGConfig Validation Errors:
# fs must be between 50.0 and 5000.0 Hz, got 50000.0
# heart_rate must be between 40.0 and 200.0 bpm, got 300.0
```

---

### 4.2 EEGConfig

Controls multi-channel EEG brain rhythm generation.

```python
EEGConfig(
    fs=256.0,                # Sampling frequency [32, 4000] Hz
    duration_s=10.0,         # Signal duration in seconds (> 0)
    band_powers=None,        # Relative power per band; None = profile of the state
    background_1f_power=None,  # Share of 1/f background [0, 1]; None = profile of the state
    alpha_peak_hz=10.0,      # Individual alpha frequency [6, 14] Hz
    n_channels=1,            # Number of EEG channels (>= 1)
    corr_matrix=None,        # Spatial correlation (n_channels x n_channels)
    amplitude_uv=None,       # Standard deviation in uV (> 0); None = profile of the state
    state='relaxed',         # Brain state (see below)
    seed=None
)
```

`band_powers` accepts the bands `'infraslow'` (0.01–0.5 Hz), `'delta'` (0.5–4 Hz), `'theta'` (4–8 Hz), `'alpha'` (8–13 Hz), `'beta'` (13–30 Hz), `'gamma'` (30–80 Hz) and `'high_gamma'` (80–150 Hz). Bands that are not listed are left out. With `None`, `band_powers`, `background_1f_power` and `amplitude_uv` follow the profile of the state in `signals.eeg.BRAIN_STATE_PROFILES`.

**Allowed `state` values:**

| Value | EEG Characteristic | Context |
|-------|-------------------|-----------------|
| `'active'` | Dominant beta (13–30 Hz), suppressed alpha | Alert, cognitive task |
| `'relaxed'` | Dominant alpha (8–13 Hz) | Eyes closed, resting |
| `'n1_sleep'` | Theta (4–8 Hz), fading alpha | NREM Stage 1 |
| `'n2_sleep'` | Theta, sleep spindles (11–16 Hz) + K-complexes | NREM Stage 2 |
| `'n3_sleep'` | High-amplitude delta (0.5–4 Hz), >75 μV | Slow-wave/deep sleep |
| `'rem_sleep'` | Mixed frequencies of low amplitude | REM sleep |
| `'tonic_clonic'` | 10 Hz tonic phase, clonic spike-wave slowing from 8 to 3 Hz, suppression | Generalized tonic-clonic seizure |
| `'absence'` | 3-Hz generalized spike-and-wave | Absence seizure (petit mal) |
| `'focal_seizure'` | Rhythmic build-up that spreads across channels | Focal onset seizure |
| `'epileptiform_spikes'` | Isolated spikes with slow wave | Inter-ictal epileptiform activity |
| `'anesthesia'` | Delta with alpha | General anesthesia |
| `'burst_suppression'` | Bursts separated by near-flat EEG | Deep anesthesia, coma |

**Multi-channel spatial correlation:**

The `corr_matrix` defines the inter-channel correlation structure. When provided, the generator uses Cholesky decomposition to spatially mix the independently generated channels, producing realistic topographic correlation patterns.

```python
import numpy as np
from biosignal_simulator import EEGConfig

# 3-channel recording: Fz, Cz, Pz with realistic spatial correlations
corr = np.array([
    [1.00, 0.72, 0.45],   # Fz-Fz, Fz-Cz, Fz-Pz
    [0.72, 1.00, 0.68],   # Cz-Fz, Cz-Cz, Cz-Pz
    [0.45, 0.68, 1.00]    # Pz-Fz, Pz-Cz, Pz-Pz
])

cfg = EEGConfig(
    fs=256,
    duration_s=30,
    n_channels=3,
    corr_matrix=corr.tolist(),
    state='relaxed',
    amplitude_uv=60.0,
    band_powers={'delta': 0.1, 'theta': 0.2, 'alpha': 1.0, 'beta': 0.4, 'gamma': 0.05},
    seed=42
)
```

---

### 4.3 EMGConfig

Controls neuromuscular EMG signal generation with ten neuromuscular phenotypes.

```python
EMGConfig(
    fs=2000.0,               # Sampling frequency [100, 10000] Hz
    duration_s=10.0,         # Signal duration in seconds (> 0)
    fmin_hz=20.0,            # EMG bandpass low cutoff [1, fmax)
    fmax_hz=500.0,           # EMG bandpass high cutoff
    envelope_type='constant',  # Activation profile (see below)
    contraction_level=1.0,   # Peak activation [0, 1]
    amplitude_uv=500.0,      # RMS of a normal muscle at full activation in uV (> 0)
    burst_rate_hz=1.0,       # Repetition rate of bursts in Hz
    burst_duration_s=0.2,    # Burst active period in seconds
    burst_amplitude=1.0,     # Additional scale factor of the bursts
    ramp_duration_s=2.0,     # Build-up duration of 'ramp' and 'trapezoid'
    emg_type='surface',      # 'surface' or 'intramuscular'
    pathology='normal',      # Neuromuscular phenotype (see below)
    seed=None
)
```

**Allowed `pathology` values:**

| Value | Neuromuscular Phenotype | Characteristics |
|-------|------------------------|----------------|
| `'normal'` | Healthy motor unit activity | Broadband noise-like (20–500 Hz), smooth amplitude |
| `'neuropathic'` | Nerve damage (fibrillation, fasciculation) | Increased spikes, instability, altered MUAP shape |
| `'myopathic'` | Muscle fiber disease (myositis, myopathy) | Low amplitude, high frequency, polyphasic |
| `'als'` | Amyotrophic Lateral Sclerosis | Large fasciculation potentials, giant MUAPs |
| `'myasthenia_gravis'` | Neuromuscular junction disorder | Progressive amplitude decrement on repetitive stimulation |
| `'parkinsons_tremor'` | Parkinsonian 4–6 Hz resting tremor | Rhythmic burst pattern at 4–6 Hz |
| `'peripheral_neuropathy'` | Reduced recruitment | Few active units, sharp waves |
| `'muscular_dystrophy'` | Myopathic pattern with early fatigue | Low amplitude, polyphasic, decreasing |
| `'lambert_eaton'` | Presynaptic junction disorder | Amplitude increment, then fatigue |
| `'fatigue'` | Healthy muscle that fatigues | Median frequency decreases over the record |

**Envelope types:**

| Value | Description | Use Case |
|-------|-------------|---------|
| `'constant'` | Sustained steady contraction | Isometric force, grip, posture |
| `'ramp'` | Gradual build-up over `ramp_duration_s` then decay | Fatiguing contraction, strength testing |
| `'trapezoid'` | Build-up, plateau and release | Force tracking |
| `'burst'` | Repetitive on/off at `burst_rate_hz` | Dynamic movement, stepping |
| `'sinusoidal'` | Smooth oscillation at `burst_rate_hz` | Rhythmic contraction |
| `'staircase'` | Increasing steps | Graded contraction |
| `'random'` | Slow random fluctuation | Free movement |

**intramuscular vs surface EMG:**

- `surface`: Spatially averaged signal from multiple motor units detected via skin electrodes. Lower frequency bandwidth (20–500 Hz), smoother envelope.
- `intramuscular`: Single-fiber or limited motor unit needle recording. Higher frequency content (500–10,000 Hz), individual motor unit action potentials (MUAPs) distinguishable.

---

### 4.4 PPGConfig

Controls optical photoplethysmography simulation.

```python
PPGConfig(
    fs=100.0,                # Sampling frequency [10, 2000] Hz
    duration_s=10.0,         # Signal duration (> 0)
    heart_rate=75.0,         # Pulse rate [30, 220] BPM
    systolic_fraction=0.25,  # Systolic peak width as a fraction of the cycle (0, 0.6)
    dicrotic_fraction=0.45,  # Size of the dicrotic wave [0, 1]
    resp_modulation=0.15,    # Respiratory amplitude modulation depth [0, 0.8]
    resp_rate=0.25,          # Respiratory frequency in Hz (0, 2.0]
    derivative='none',       # Output: 'none', 'vpg' (first) or 'apg' (second derivative)
    seed=None,
    rhythm='normal',         # 'normal' or 'afib' (irregular beats)
    stiffness_factor=0.0     # Arterial stiffness from 0 (young) to 1 (elderly)
)
```

The PPG waveform models three physiological components:
1. **Systolic peak**: Upstroke representing left ventricular ejection and arterial expansion.
2. **Dicrotic notch**: Aortic valve closure artifact mid-diastole.
3. **Respiratory modulation**: Amplitude oscillation at breathing rate (RIAV phenomenon).

---

### 4.5 EDAConfig

Controls electrodermal activity (galvanic skin response) simulation.

```python
EDAConfig(
    fs=32.0,                 # Sampling frequency [1, 500] Hz
    duration_s=60.0,         # Signal duration (> 0), typically >= 30 s
    scl_amplitude_us=10.0,   # Tonic SCL baseline in uS (> 0)
    scl_drift_rate=0.01,     # Tonic drift coefficient
    event_rate_hz=0.2,       # Average SCR event rate [0, 5.0] Hz
    scr_rise_s=1.0,          # Phasic SCR rise time in seconds (0, 10]
    scr_decay_s=4.0,         # Phasic SCR decay constant in seconds (> scr_rise_s)
    seed=None,
    drift_type='random_walk' # 'random_walk', 'linear', 'sinusoidal' or 'constant'
)
```

EDA is modeled as the sum of:
- **Tonic component (SCL)**: A slow-varying baseline representing sweat gland activity. Modeled as a correlated random walk.
- **Phasic component (SCR)**: Event-driven skin conductance responses. Each event triggers a Poisson-sampled impulse convolved with a fast-rise/slow-decay response kernel, simulating sympathetic nervous system activation.

---

### 4.6 RespConfig

Controls breathing pattern generation.

```python
RespConfig(
    fs=32.0,                 # Sampling frequency [2, 1000] Hz
    duration_s=60.0,         # Signal duration (> 0)
    resp_rate_hz=0.25,       # Base breathing rate [0.05, 2.0] Hz (0.25 Hz = 15 breaths/min)
    amplitude=1.0,           # RMS value of the signal (> 0)
    harmonic_k=0.3,          # Relative amplitude of the second harmonic [0, 0.9]
    phase_noise_std=0.1,     # Slow phase drift in radians [0, 0.5]
    seed=None,
    pattern='normal'         # Breathing pattern (see below)
)
```

The `'normal'` pattern is a sine wave with a phase-shifted second harmonic of relative amplitude `harmonic_k`, which makes inspiration and expiration unequal, and a slow random phase drift. The other patterns are sequences of single breaths:

| `pattern` | Description |
|-----------|-------------|
| `'normal'` (alias `'eupnea'`) | Regular breathing at `resp_rate_hz` |
| `'tachypnea'` | Rapid shallow breathing |
| `'bradypnea'` | Slow breathing |
| `'hyperventilation'` | Rapid deep breathing |
| `'hypoventilation'` | Slow shallow breathing |
| `'cheyne_stokes'` | Waxing and waning breaths with apneas |
| `'biot'` | Clusters of breaths separated by apneas |
| `'kussmaul'` | Deep, labored, rapid breathing |
| `'apnea'` | Normal breathing with pauses of 10–30 s |

`resp_rate_hz` sets the rate, except where it contradicts the pattern: tachypnea, hyperventilation and Kussmaul breathing use 25 breaths/min if it is 20 or less, bradypnea and hypoventilation use 8 breaths/min if it is 12 or more.

---

### 4.7 Noise Configuration Classes

All noise models are parameterized by configuration dataclasses that enforce physical constraints. Amplitudes are in the unit of the signal they are added to.

#### GaussianNoiseConfig

```python
GaussianNoiseConfig(
    std=1.0,         # Standard deviation in the unit of the signal (>= 0)
    mean=0.0,        # Mean value (DC offset)
    seed=None
)
```

#### ColoredNoiseConfig

```python
ColoredNoiseConfig(
    exponent=1.0,    # Spectral exponent a of 1/f^a: 0 white, 1 pink, 2 brown, -1 blue, -2 violet
    std=1.0,         # RMS value (>= 0)
    method='fft',    # 'fft' (any exponent), 'iir' (1 and 2) or 'voss' (1)
    seed=None
)
```

#### BaselineWanderConfig

```python
BaselineWanderConfig(
    amplitude=0.1,          # RMS value of the wander (>= 0)
    f_resp_hz=0.25,         # Respiratory modulation frequency (> 0)
    resp_fraction=0.6,      # Weight of the respiratory component
    drift_fraction=0.3,     # Weight of the slow random drift
    trend_fraction=0.1,     # Weight of the polynomial trend
    trend_degree=1,         # Polynomial degree of the trend (1 linear, 2 quadratic, negative off)
    f_resp_variation=0.02,  # Standard deviation of the breathing rate in Hz
    seed=None
)
```

Note: weights that do not add up to 1.0 are normalized with a warning.

#### PowerlineNoiseConfig

```python
PowerlineNoiseConfig(
    f_line_hz=50.0,           # Line frequency: 50.0 (Europe/Asia) or 60.0 (Americas)
    n_harmonics=3,            # Number of harmonics including the fundamental (>= 1)
    amplitude=0.05,           # RMS value of the interference (>= 0)
    harmonic_decay=1.0,       # Harmonic h has the relative amplitude 1 / h^harmonic_decay
    freq_std_hz=0.1,          # Standard deviation of the slow frequency fluctuation in Hz
    amplitude_mod_depth=0.1,  # Standard deviation of the slow amplitude modulation
    phase_drift_std=0.02,     # Standard deviation of the slow phase drift in radians
    seed=None
)
```

#### MotionArtifactConfig

```python
MotionArtifactConfig(
    lf_amplitude=0.2,        # RMS value of the low-frequency displacement (>= 0)
    lf_fmin_hz=0.1,          # Displacement band, low edge
    lf_fmax_hz=10.0,         # Displacement band, high edge
    impact_rate_hz=0.1,      # Impact transient rate (events/second)
    impact_amplitude=1.0,    # Initial amplitude of an impact (>= 0)
    impact_decay_s=0.2,      # Exponential decay time constant in seconds
    impact_freq_hz=20.0,     # Mechanical vibration frequency of an impact
    cable_amplitude=0.1,     # RMS value of the cable noise (>= 0)
    enable_lf=True,          # Low-frequency displacement
    enable_impacts=False,    # Transient impacts
    enable_cable=False,      # Triboelectric cable noise
    seed=None
)
```

#### ElectrodeNoiseConfig

```python
ElectrodeNoiseConfig(
    enable_popcorn=True,         # Popcorn (random telegraph) noise
    popcorn_amplitude=0.05,      # Amplitude of the two popcorn levels in mV (>= 0)
    popcorn_rate_hz=5.0,         # Mean number of level changes per second
    enable_impedance_noise=True, # Johnson thermal noise
    impedance_ohms=5000.0,       # Electrode impedance in ohms (>= 0)
    temperature_k=310.0,         # Temperature in kelvin (human body about 310 K)
    bandwidth_hz=None,           # Noise bandwidth in Hz (None = fs/2)
    seed=None
)
```

The Johnson thermal noise power is given by:
```
v_noise = sqrt(4 * k_B * T * R * BW)
```
where k_B = 1.38 × 10⁻²³ J/K, T is temperature, R is impedance, BW is bandwidth.

#### ImpulseNoiseConfig

```python
ImpulseNoiseConfig(
    rate_hz=1.0,           # Average spike rate (events/second, >= 0)
    amplitude_scale=2.0,   # Scale of the generalised Pareto amplitude distribution
    amplitude_shape=0.5,   # Shape of that distribution (larger = heavier tail)
    pulse_width_s=0.0,     # Spike duration (0 = single sample)
    polarity='bipolar',    # 'bipolar', 'positive', or 'negative'
    seed=None
)
```

#### QuantizationNoiseConfig

```python
QuantizationNoiseConfig(
    n_bits=12,       # ADC resolution in bits [4, 32]
    v_range=5.0,     # Full-scale range in the unit of the signal (> 0)
    dither=False,    # Add triangular probability density dither noise
    seed=None,
    saturate=False   # Clip values outside the full-scale range like a real converter
)
```

The quantization step size is: `Δ = v_range / 2^n_bits`  
The quantization noise power is: `σ²_q = Δ²/12` (uniform SQNR ≈ 6.02 × n_bits + 1.76 dB)

---

### 4.8 Wearable Condition Configurations

#### SensorDetachmentConfig

```python
SensorDetachmentConfig(
    detachment_time_s=5.0,      # Time of detachment event (>= 0)
    transient_duration_s=0.2,   # Duration of initial bounce spike
    transient_amplitude=5.0,    # Amplitude of the initial transient
    noise_level_uv=10.0,        # Post-detachment amplifier noise (uV)
    seed=None
)
```

#### ElectrodeDisplacementConfig

```python
ElectrodeDisplacementConfig(
    displacement_times=[3.0, 7.0],   # Times of the shifts in seconds
    shift_amplitudes=[0.5, -0.3],    # Offset added at each event
    noise_increments=[2.0, 1.5],     # Change of the relative noise level at each event
    seed=None
)
```

All three lists must have equal length. Each triplet `(time, shift, noise_increment)` describes one displacement event.

#### LightLeakageConfig

```python
LightLeakageConfig(
    leakage_amplitude=0.2,         # Base light leakage magnitude (>= 0)
    modulation_frequency_hz=0.25,  # Modulation from motion/respiration
    f_line_hz=50.0,                # Mains frequency; indoor light flickers at twice this rate
    harmonic_leakage=0.05,         # Relative harmonic leakage amplitude
    seed=None
)
```

#### PacketLossConfig

```python
PacketLossConfig(
    loss_rate=0.05,             # Expected fraction of lost samples [0, 1]
    burst_length_samples=5,     # Average consecutive sample losses (>= 1)
    interpolation_mode='zero',  # Gap fill: 'zero', 'hold', 'linear' or 'cubic'
    seed=None
)
```

| `interpolation_mode` | Behavior |
|---------------------|---------|
| `'zero'` | Fill dropped samples with zeros (hard zeros, visible gap) |
| `'hold'` | Fill with last valid sample (zero-order hold, step artifacts) |
| `'linear'` | Linear interpolate between last valid and next valid sample |
| `'cubic'` | Cubic spline through the received samples |

---

### 4.9 ConfigSerializer

The `ConfigSerializer` provides complete roundtrip serialization for all configuration objects.

```python
from biosignal_simulator.core.config import ConfigSerializer, ECGConfig

cfg = ECGConfig(fs=500, heart_rate=75, rhythm_type='afib', seed=42)

# Serialize to dictionary
d = ConfigSerializer.to_dict(cfg)
print(d)  # {'fs': 500.0, 'heart_rate': 75.0, 'rhythm_type': 'afib', ...}

# Serialize to JSON string
json_str = ConfigSerializer.to_json(cfg)

# Serialize to YAML string
yaml_str = ConfigSerializer.to_yaml(cfg)

# Save to file
ConfigSerializer.save_json(cfg, "ecg_config.json")
ConfigSerializer.save_yaml(cfg, "ecg_config.yaml")

# Load from file/string
cfg_loaded = ConfigSerializer.load_json("ecg_config.json", ECGConfig)
assert cfg_loaded.heart_rate == cfg.heart_rate
```

**Batch config export for parameter sweeps:**

```python
from biosignal_simulator.core.config import sweep_config

base_cfg = ECGConfig(fs=500, duration_s=10, seed=42)
hr_sweep = sweep_config(base_cfg, 'heart_rate', [50, 60, 72, 90, 110, 150])
# Returns List[ECGConfig] with 6 configs, each with a different heart_rate
```

---

## 5. Signal Generators

All signal generators inherit from `BaseSignal` and share a common interface:

| Member | Description |
|--------|-------------|
| `generate()` | Generate a new random realisation and return it |
| `generate_cached()` | Return the current realisation; generate one first if there is none |
| `reset_rng()` | Restart the random number generator from the seed |
| `to_record(noisy=None, noise_components=None, snr_db=None, notes='')` | Wrap the current realisation in a `SignalRecord` |
| `resample(new_fs, method=None)` | Current realisation at another sampling rate, with anti-aliasing |
| `remove_baseline(method='cubic_spline')` | Current realisation without baseline drift |
| `plot(show=True, filepath=None)` | Plot the current realisation |
| `t`, `n_samples` | Time vector `[0, duration_s)` and number of samples |
| `signal_rms`, `signal_energy`, `mean`, `standard_deviation` | Statistics of the current realisation |

The *current realisation* is the signal returned by the last call of `generate()`. All analysis methods, such as `ECGGenerator.detect_peaks()`, `get_lead()` or `compute_features()`, refer to it.

---

### 5.1 ECGGenerator

The ECGGenerator implements a **Vectorcardiographic (VCG) Dipole Model** projected to standard ECG leads using the **Dower Transformation Matrix**.

```python
from biosignal_simulator import ECGGenerator, ECGConfig
```

**Constructor:**

```python
gen = ECGGenerator(ECGConfig(heart_rate=60))
```

**`generate()` return shape:**

| `lead_type` | Output shape |
|-------------|-------------|
| `'single'` | `(n_samples,)` |
| `'12lead'` | `(12, n_samples)` |
| `'vcg'` | `(3, n_samples)` |

---

#### Example 1 — Normal sinus rhythm

```python
from biosignal_simulator import ECGGenerator, ECGConfig
import numpy as np

cfg = ECGConfig(
    fs=500,
    duration_s=10,
    heart_rate=72,
    hr_variability_std=0.05,
    rhythm_type='normal',
    lead_type='single',
    lead_name='II',
    seed=42
)

gen = ECGGenerator(cfg)
signal = gen.generate()   # shape: (5000,)
t = gen.t                  # shape: (5000,) in seconds

print(f"Shape:     {signal.shape}")        # (5000,)
print(f"Duration:  {gen.duration_s:.2f} s")
print(f"Max (R):   {signal.max():.3f} mV")
print(f"Min (S):   {signal.min():.3f} mV")
print(f"RMS:       {np.sqrt(np.mean(signal**2)):.3f} mV")
```

**Output:**
```
Shape:     (5000,)
Duration:  10.00 s
Max (R):   0.777 mV
Min (S):   -0.106 mV
RMS:       0.114 mV
```

![Normal ECG](images/01_ecg_normal.png)

---

#### Example 2 — Arrhythmia comparison

```python
import matplotlib.pyplot as plt
from biosignal_simulator import ECGGenerator, ECGConfig

rhythms = ['normal', 'afib', 'pvc', 'bradycardia', 'tachycardia']
heart_rates = [72, 85, 72, 45, 130]

fig, axes = plt.subplots(5, 1, figsize=(14, 10), sharex=False)

for i, (rhythm, hr) in enumerate(zip(rhythms, heart_rates)):
    cfg = ECGConfig(fs=500, duration_s=6, heart_rate=hr, rhythm_type=rhythm, seed=42)
    gen = ECGGenerator(cfg)
    sig = gen.generate()
    axes[i].plot(gen.t, sig, lw=1.0)
    axes[i].set_ylabel(rhythm.upper(), fontsize=9)
    axes[i].set_xlim(0, 5.5)
    axes[i].grid(alpha=0.2)

axes[-1].set_xlabel('Time (s)')
fig.tight_layout()
plt.savefig('ecg_rhythms.png', dpi=150, bbox_inches='tight')
```

![ECG Rhythm Library](images/02_ecg_rhythms.png)

---

#### Example 3 — 12-Lead ECG

```python
from biosignal_simulator import ECGGenerator, ECGConfig
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

cfg = ECGConfig(
    fs=500, duration_s=10, heart_rate=72,
    lead_type='12lead',    # Returns (12, n_samples)
    seed=42
)

gen = ECGGenerator(cfg)
sig12 = gen.generate()    # shape: (12, 5000)
t = gen.t

print(f"12-lead shape: {sig12.shape}")   # (12, 5000)

lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

fig = plt.figure(figsize=(16, 9))
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.3)
for i, name in enumerate(lead_names):
    ax = fig.add_subplot(gs[i // 4, i % 4])
    ax.plot(t, sig12[i], lw=0.9)
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])

plt.savefig('12lead_ecg.png', dpi=150, bbox_inches='tight')
```

![12-Lead ECG](images/03_ecg_12lead.png)

---

#### Example 4 — HRV analysis

```python
from biosignal_simulator import ECGGenerator, ECGConfig
from biosignal_simulator.signals.ecg import detect_r_peaks, compute_hrv_metrics

cfg = ECGConfig(fs=500, duration_s=300, heart_rate=72, hr_variability_std=0.08, seed=42)
gen = ECGGenerator(cfg)
sig = gen.generate()

# Detect R-peaks using Pan-Tompkins algorithm
r_peaks = detect_r_peaks(sig, fs=500)
print(f"Detected R-peaks: {len(r_peaks)}")   # about 360 peaks in 5 minutes

# Compute HRV time-domain metrics
hrv = compute_hrv_metrics(r_peaks, fs=500)
print(f"Mean RR:   {hrv['mean_rr_ms']:.1f} ms")   # expected 833 ms (72 BPM)
print(f"SDNN:      {hrv['sdnn_ms']:.1f} ms")       # expected 80 ms = hr_variability_std, ±3 ms by chance
print(f"RMSSD:     {hrv['rmssd_ms']:.1f} ms")
print(f"pNN50:     {hrv['pnn50']:.1f}%")
print(f"Mean HR:   {hrv['mean_hr_bpm']:.1f} BPM")
print(f"Min RR:    {hrv['min_rr_ms']:.1f} ms")
print(f"Max RR:    {hrv['max_rr_ms']:.1f} ms")
```

**Output:**
```
Detected R-peaks: 360
Mean RR:   832.2 ms
SDNN:      76.1 ms
RMSSD:     103.4 ms
pNN50:     61.2%
Mean HR:   72.1 BPM
Min RR:    650.0 ms
Max RR:    1096.0 ms
```

Successive RR intervals are drawn independently, so RMSSD is about 1.4 times SDNN. In a single minute the measured SDNN scatters by about 10% around the configured value.

---

#### Example 5 — VCG and cardiac axis

```python
from biosignal_simulator import ECGGenerator, ECGConfig
from biosignal_simulator.signals.ecg import calculate_axis_from_vcg, vcg_loop_area

cfg = ECGConfig(fs=500, duration_s=5, lead_type='vcg', seed=42)
gen = ECGGenerator(cfg)
vcg = gen.generate()    # shape: (3, 2500) — [X, Y, Z]
t = gen.t

print(f"VCG shape: {vcg.shape}")  # (3, 2500)
print(f"X range: [{vcg[0].min():.3f}, {vcg[0].max():.3f}] mV")
print(f"Y range: [{vcg[1].min():.3f}, {vcg[1].max():.3f}] mV")
print(f"Z range: [{vcg[2].min():.3f}, {vcg[2].max():.3f}] mV")

# Compute cardiac electrical axis
axis = calculate_axis_from_vcg(vcg, t)
print(f"Frontal axis:     {axis['frontal_axis_deg']:.1f}°")     # 65.6° (normal: 0–90°)
print(f"Horizontal axis:  {axis['horizontal_axis_deg']:.1f}°")

# Compute QRS loop area in frontal plane
area = vcg_loop_area(vcg, plane='frontal')
print(f"QRS loop area:    {area:.4f} mV²")
```

---

#### QRS Morphology Extraction

```python
from biosignal_simulator.signals.ecg import compute_qrs_morphology, detect_r_peaks

cfg = ECGConfig(fs=500, duration_s=30, heart_rate=72, seed=42)
gen = ECGGenerator(cfg)
sig = gen.generate()

r_peaks = detect_r_peaks(sig, fs=500)
morpho = compute_qrs_morphology(sig, r_peaks, fs=500)

print(f"Mean R amplitude: {morpho['mean_r_amplitude_mv']:.3f} mV")
print(f"Std R amplitude:  {morpho['std_r_amplitude_mv']:.3f} mV")
print(f"Mean QRS width:   {morpho['mean_qrs_duration_ms']:.1f} ms")   # visible part in this lead, about 62 ms
```

---

### 5.2 EEGGenerator

```python
from biosignal_simulator import EEGGenerator, EEGConfig
```

#### Example 1 — Brain state generation

```python
from biosignal_simulator import EEGGenerator, EEGConfig

# Relaxed (eyes-closed) alpha-dominant EEG
cfg = EEGConfig(
    fs=256,
    duration_s=30,
    state='relaxed',
    amplitude_uv=55.0,
    alpha_peak_hz=9.8,         # Individual alpha frequency (IAF)
    band_powers={
        'delta': 0.15, 'theta': 0.25,
        'alpha': 1.00, 'beta': 0.35, 'gamma': 0.05
    },
    background_1f_power=0.25,
    seed=42
)

gen = EEGGenerator(cfg)
sig = gen.generate()           # shape: (7680,)
t = gen.t

print(f"Shape:      {sig.shape}")         # (7680,)
print(f"RMS:        {sig.std():.1f} μV")  # ~55 μV
print(f"Min/Max:    {sig.min():.1f} / {sig.max():.1f} μV")
```

![EEG Brain States](images/04_eeg_states.png)

---

#### Example 2 — Seizure EEG

```python
cfg_seiz = EEGConfig(
    fs=256,
    duration_s=20,
    state='tonic_clonic',       # Tonic phase, clonic phase, suppression
    seed=42
)

gen_seiz = EEGGenerator(cfg_seiz)
sig_seiz = gen_seiz.generate()
print(f"Seizure peak: {abs(sig_seiz).max():.1f} μV")
```

---

#### Example 3 — Multi-channel EEG with spatial correlation

```python
import numpy as np
from biosignal_simulator import EEGGenerator, EEGConfig

# Example correlation matrix: neighbouring electrodes are more similar
corr_matrix = np.array([
    [1.00, 0.78, 0.62, 0.41, 0.33],  # Fz
    [0.78, 1.00, 0.73, 0.55, 0.44],  # Cz
    [0.62, 0.73, 1.00, 0.68, 0.58],  # Pz
    [0.41, 0.55, 0.68, 1.00, 0.75],  # O1
    [0.33, 0.44, 0.58, 0.75, 1.00],  # O2
])

cfg = EEGConfig(
    fs=256,
    duration_s=30,
    n_channels=5,
    corr_matrix=corr_matrix.tolist(),
    state='relaxed',
    amplitude_uv=60.0,
    seed=42
)

gen = EEGGenerator(cfg)
sig_mc = gen.generate()    # shape: (5, 7680)
t = gen.t

print(f"Multi-channel shape: {sig_mc.shape}")  # (5, 7680)

# Verify spatial correlation
from numpy import corrcoef
c = corrcoef(sig_mc)
print(f"Achieved Fz-Cz correlation:  {c[0,1]:.2f}")  # Close to 0.78
print(f"Achieved Fz-O2 correlation:  {c[0,4]:.2f}")  # Close to 0.33
```

![EEG Multi-Channel](images/05_eeg_multichannel.png)

---

### 5.3 EMGGenerator

```python
from biosignal_simulator import EMGGenerator, EMGConfig
```

#### Example 1 — Normal surface EMG

```python
cfg = EMGConfig(
    fs=2000,
    duration_s=5,
    fmin_hz=20.0,
    fmax_hz=500.0,
    envelope_type='constant',
    contraction_level=1.0,      # 100% MVC (maximum voluntary contraction)
    amplitude_uv=500.0,
    emg_type='surface',
    pathology='normal',
    seed=42
)

gen = EMGGenerator(cfg)
sig = gen.generate()            # shape: (10000,)
t = gen.t

print(f"Shape:   {sig.shape}")             # (10000,)
print(f"RMS:     {np.sqrt(np.mean(sig**2)):.1f} μV")  # ~500 μV
print(f"Max:     {sig.max():.1f} μV")
```

---

#### Example 2 — Parkinson's tremor EMG

```python
cfg_pk = EMGConfig(
    fs=2000,
    duration_s=10,
    envelope_type='burst',
    burst_rate_hz=5.0,          # 4–6 Hz characteristic Parkinsonian tremor
    burst_duration_s=0.08,      # Short burst duration (typical MUAP cluster)
    pathology='parkinsons_tremor',
    amplitude_uv=300.0,
    seed=42
)

gen_pk = EMGGenerator(cfg_pk)
sig_pk = gen_pk.generate()
# Visible rhythmic bursting at ~5 Hz
```

![EMG Pathologies](images/06_emg_pathologies.png)

---

#### Example 3 — ALS fasciculation EMG

```python
cfg_als = EMGConfig(
    fs=2000,
    duration_s=5,
    pathology='als',            # Giant MUAPs, fasciculation potentials
    emg_type='intramuscular',  # Intramuscular needle recording
    amplitude_uv=800.0,
    seed=42
)
gen_als = EMGGenerator(cfg_als)
sig_als = gen_als.generate()
```

---

#### Example 4 — Burst contraction pattern

```python
cfg_burst = EMGConfig(
    fs=2000,
    duration_s=10,
    envelope_type='burst',
    burst_rate_hz=2.0,          # Burst every 0.5 seconds
    burst_duration_s=0.15,      # 150 ms active periods
    burst_amplitude=1.0,
    pathology='normal',
    seed=42
)

gen_burst = EMGGenerator(cfg_burst)
sig_burst = gen_burst.generate()
```

![EMG Envelopes](images/07_emg_envelopes.png)

---

### 5.4 PPGGenerator

```python
from biosignal_simulator import PPGGenerator, PPGConfig
```

#### Example 1 — Basic PPG signal

```python
cfg = PPGConfig(
    fs=100,
    duration_s=15,
    heart_rate=72,
    systolic_fraction=0.25,    # Width of the systolic peak
    dicrotic_fraction=0.45,    # Size of the dicrotic wave
    resp_modulation=0.15,      # 15% amplitude modulation from breathing
    resp_rate=0.25,            # 0.25 Hz = 15 breaths/min
    seed=42
)

gen = PPGGenerator(cfg)
sig = gen.generate()           # shape: (1500,)
t = gen.t

print(f"Shape:   {sig.shape}")
print(f"Min/Max: {sig.min():.3f} / {sig.max():.3f} (normalized units)")
```

![PPG Signal](images/08_ppg_signal.png)

---

#### Example 2 — Tachycardic PPG

```python
cfg_tachy = PPGConfig(
    fs=100,
    duration_s=20,
    heart_rate=130,            # Tachycardic rate
    resp_modulation=0.25,
    dicrotic_fraction=0.30,    # Smaller dicrotic wave
    seed=42
)

gen_tachy = PPGGenerator(cfg_tachy)
sig_tachy = gen_tachy.generate()
```

---

#### Example 3 — PPG Derivatives (VPG & APG)

The Velocity Plethysmogram (VPG) and Acceleration Plethysmogram (APG) are the first and second derivatives of the PPG signal, respectively. They are used clinically to assess vascular compliance and arterial stiffness.

```python
from biosignal_simulator import make_vpg, make_apg

# Generate VPG (first derivative)
vpg = make_vpg(duration_s=10.0, heart_rate=72.0, fs=100.0)

# Generate APG (second derivative)
apg = make_apg(duration_s=10.0, heart_rate=72.0, fs=100.0)
```

Alternatively, configure these directly in `PPGConfig` using the `derivative` parameter:

```python
cfg = PPGConfig(fs=100.0, duration_s=10.0, derivative='vpg')
vpg = PPGGenerator(cfg).generate()
```

---

#### Example 4 — Ambient Noise Contamination (Light & Motion)

Wearable PPG sensors suffer from motion artifacts (due to sensor movement on the skin) and ambient light leakage (due to changes in the skin-sensor seal).

```python
from biosignal_simulator import make_ppg_motion_artifact, make_ppg_light_leakage

# Generate PPG with motion artifact (LF drifts + sudden transient impact spikes)
motion_ppg = make_ppg_motion_artifact(duration_s=15.0, snr_db=12.0)

# Generate PPG with indoor AC light leakage flicker (100/120 Hz flicker modulated by breathing)
light_ppg = make_ppg_light_leakage(duration_s=15.0, snr_db=12.0)
```

---

### 5.5 EDAGenerator

```python
from biosignal_simulator import EDAGenerator, EDAConfig
```

#### Example 1 — Resting EDA

```python
cfg = EDAConfig(
    fs=32,
    duration_s=120,
    scl_amplitude_us=8.0,      # Resting tonic conductance 8 μS
    scl_drift_rate=0.005,      # Slow tonic drift
    event_rate_hz=0.1,         # One SCR every ~10 seconds
    scr_rise_s=1.5,            # 1.5s rise time (typical)
    scr_decay_s=5.0,           # 5s decay constant
    seed=42
)

gen = EDAGenerator(cfg)
sig = gen.generate()           # shape: (3840,)
t = gen.t

print(f"Mean SCL:   {sig.mean():.2f} μS")   # 8.77 μS: tonic level plus responses
print(f"Max SCR:    {sig.max():.2f} μS")     # Peak amplitude
print(f"Std:        {sig.std():.2f} μS")
```

![EDA Signal](images/09_eda_signal.png)

---

#### Example 2 — Stress state EDA

```python
cfg_stress = EDAConfig(
    fs=32,
    duration_s=60,
    scl_amplitude_us=20.0,     # Elevated tonic level during stress
    event_rate_hz=0.5,         # More frequent SCRs (one every 2s)
    scr_rise_s=0.8,            # Faster rise during sympathetic activation
    scr_decay_s=3.5,
    seed=42
)
gen_stress = EDAGenerator(cfg_stress)
sig_stress = gen_stress.generate()
print(f"Stress SCL: {sig_stress.mean():.2f} μS")  # 22.04 μS
```

---

### 5.6 RespGenerator

```python
from biosignal_simulator import RespGenerator, RespConfig
```

#### Example 1 — Normal breathing

```python
cfg = RespConfig(
    fs=32,
    duration_s=120,
    resp_rate_hz=0.25,         # 15 breaths/min (normal)
    amplitude=1.0,
    harmonic_k=0.3,            # Second harmonic: unequal inspiration and expiration
    phase_noise_std=0.08,      # Slow phase drift
    seed=42
)

gen = RespGenerator(cfg)
sig = gen.generate()           # shape: (3840,)
t = gen.t

print(f"Shape:   {sig.shape}")
print(f"Mean:    {sig.mean():.3f}")  # Near zero (centered)
print(f"Std:     {sig.std():.3f}")   # equal to amplitude
```

![Respiration Patterns](images/10_resp_patterns.png)

---

#### Example 2 — Slow deep breathing (relaxation technique)

```python
cfg_deep = RespConfig(
    fs=32,
    duration_s=120,
    resp_rate_hz=0.1,          # 6 breaths/min (diaphragmatic breathing)
    amplitude=1.5,             # Larger tidal volume
    harmonic_k=0.4,
    phase_noise_std=0.05,
    seed=42
)
gen_deep = RespGenerator(cfg_deep)
sig_deep = gen_deep.generate()
```

---

#### BaseSignal Common Methods

These methods are available on **all** signal generators:

**`resample(new_fs)`** — Resample to new sampling frequency:

```python
from biosignal_simulator import ECGGenerator, ECGConfig

gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=42))
sig_500 = gen.generate()           # 5000 samples

sig_250 = gen.resample(250.0)      # 2500 samples at 250 Hz
print(f"Original: {sig_500.shape}") # (5000,)
print(f"Resampled: {sig_250.shape}") # (2500,)
```

**`remove_baseline(method)`** — Remove baseline drift:

```python
from biosignal_simulator import ECGGenerator, ECGConfig

gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=42))

# Available methods: 'mean', 'linear', 'cubic_spline', 'iir_highpass',
#                    'savitzky_golay', 'double_median'
corrected_spline = gen.remove_baseline('cubic_spline')
corrected_median = gen.remove_baseline('double_median')
corrected_hp = gen.remove_baseline('iir_highpass')
```

**`to_record()`** — Package into SignalRecord:

```python
rec = gen.to_record(notes="Resting ECG, simulated")
print(rec.summary())
```

---

## 6. Noise Models

All noise models inherit from `BaseNoiseModel`:

| Method | Description |
|--------|-------------|
| `generate(n_samples, fs)` | One noise realisation of shape `(n_samples,)` |
| `generate_multichannel(n_channels, n_samples, fs)` | Noise for several channels, shape `(n_channels, n_samples)` |
| `generate_scaled(signal, snr_db, fs)` | Noise scaled to an SNR relative to `signal`, of the same shape |
| `apply(signal, fs)` | Add the noise at its own amplitude; returns `(noisy, noise)` |
| `reset_rng()` | Restart the random number generator from the seed |

`generate_scaled()` is useful for adding noise at a precise SNR without using `SignalMixer`.

A model is created from a configuration object or directly from keywords: `GaussianNoise(GaussianNoiseConfig(std=0.05))` and `GaussianNoise(std=0.05)` are the same. Keywords next to a configuration object replace its values.

---

### 6.1 GaussianNoise

White Gaussian noise (AWGN) — the most fundamental and universal noise model in signal processing. Represents thermal noise in electronic amplifier circuits.

**Mathematical model:** `n[t] ~ N(mean, std²)`

```python
from biosignal_simulator import GaussianNoise
from biosignal_simulator.core.config import GaussianNoiseConfig

model = GaussianNoise(GaussianNoiseConfig(std=0.05, mean=0.0, seed=42))
noise = model.generate(n_samples=1000, fs=500)

print(f"Shape:   {noise.shape}")   # (1000,)
print(f"Mean:    {noise.mean():.4f}")  # ~0.0
print(f"Std:     {noise.std():.4f}")   # ~0.05
```

**Scaled to target SNR:**

```python
from biosignal_simulator import ECGGenerator, ECGConfig, GaussianNoise
from biosignal_simulator.core.config import GaussianNoiseConfig

gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=42))
clean_sig = gen.generate()

model = GaussianNoise(GaussianNoiseConfig(seed=1))

# Add noise at exactly 20 dB SNR
noise_20db = model.generate_scaled(clean_sig, snr_db=20.0, fs=500)
noisy_20db = clean_sig + noise_20db

# Verify achieved SNR
p_sig = np.mean(clean_sig**2)
p_noise = np.mean(noise_20db**2)
achieved_snr = 10 * np.log10(p_sig / p_noise)
print(f"Target SNR:   20.0 dB")
print(f"Achieved SNR: {achieved_snr:.2f} dB")  # 20.00 dB
```

---

### 6.2 ColoredNoise / PinkNoise / BrownNoise / BlueNoise / VioletNoise

Colored noise with power spectral density following `S(f) ∝ 1/f^α`.

```python
from biosignal_simulator import ColoredNoise, PinkNoise, BrownNoise, BlueNoise, VioletNoise
from biosignal_simulator.core.config import ColoredNoiseConfig

# Generic colored noise (α = 1.5, between pink and brown)
model_colored = ColoredNoise(ColoredNoiseConfig(exponent=1.5, std=1.0, method='fft', seed=42))

# Convenience constructors for common colors:
pink = PinkNoise(std=1.0, method='fft', seed=42)    # α = 1.0 (1/f)
brown = BrownNoise(std=1.0, seed=42)                 # α = 2.0 (1/f²)
blue = BlueNoise(std=1.0, seed=42)                   # α = -1.0 (f)
violet = VioletNoise(std=1.0, seed=42)               # α = -2.0 (f²)

for model, name in [(pink, 'Pink'), (brown, 'Brown'), (blue, 'Blue'), (violet, 'Violet')]:
    n = model.generate(n_samples=10000, fs=500)
    print(f"{name}: mean={n.mean():.4f}, std={n.std():.4f}")
```

**Three generation algorithms:**

| Method | `method=` | Exponents | Properties |
|--------|-----------|-----------|------------|
| FFT spectral shaping | `'fft'` | Any | Exact spectrum |
| Voss-McCartney cascade | `'voss'` | 1 | Approximately 1/f |
| IIR filter | `'iir'` | 1 and 2 | Approximately 1/f, 1/f² |

For an exponent that a method does not support, the model warns and uses `'fft'`.

**Choosing the generation method:**

```python
# Exact spectrum, any exponent
pink_fft = PinkNoise(std=1.0, method='fft', seed=42)

# Alternatives for pink noise
pink_iir = PinkNoise(std=1.0, method='iir', seed=42)
pink_voss = PinkNoise(std=1.0, method='voss', seed=42)
```

---

### 6.3 BaselineWander

Simulates baseline drift caused by electrode impedance changes from respiratory chest wall movement, body position shifts, and sweating.

**Components:**
1. **Respiratory component**: Sinusoidal at `f_resp_hz` (0.25 Hz ≈ 15 breaths/min).
2. **Random-walk drift**: Slow Brownian motion from electrode gel absorption.
3. **Polynomial trend**: Linear or quadratic long-term drift from posture changes.

```python
from biosignal_simulator import BaselineWander
from biosignal_simulator.core.config import BaselineWanderConfig

cfg = BaselineWanderConfig(
    amplitude=0.2,             # RMS value of the wander (mV for ECG)
    f_resp_hz=0.25,            # 15 breaths/min respiration
    resp_fraction=0.6,         # 60% is respiratory
    drift_fraction=0.3,        # 30% is random walk drift
    trend_fraction=0.1,        # 10% is polynomial trend
    trend_degree=1,            # Linear trend
    seed=42
)

model = BaselineWander(cfg)
wander = model.generate(n_samples=5000, fs=500)  # shape: (5000,)

print(f"RMS:   {wander.std():.3f} mV")          # 0.200 mV
print(f"Range: {np.ptp(wander):.3f} mV")
```

**Combining with ECG:**

```python
from biosignal_simulator import ECGGenerator, ECGConfig, BaselineWander
from biosignal_simulator.core.config import ECGConfig, BaselineWanderConfig

gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=42))
clean = gen.generate()

bw = BaselineWander(BaselineWanderConfig(amplitude=0.15, f_resp_hz=0.25, seed=1))
wander = bw.generate(len(clean), 500)

noisy = clean + wander
```

---

### 6.4 PowerlineNoise

50 Hz or 60 Hz AC mains interference with harmonics (100/120 Hz, 150/180 Hz, …). Models the coupling of electrical grid interference into biomedical recording amplifiers through common-mode rejection failure.

```python
from biosignal_simulator import PowerlineNoise
from biosignal_simulator.core.config import PowerlineNoiseConfig

# European 50 Hz grid with 3 harmonics
cfg = PowerlineNoiseConfig(
    f_line_hz=50.0,            # 50 Hz (Europe/Asia) or 60.0 Hz (Americas)
    n_harmonics=3,             # 50, 100, 150 Hz components
    amplitude=0.05,            # RMS value of the interference
    harmonic_decay=1.0,        # Harmonic h has the relative amplitude 1/h
    freq_std_hz=0.1,           # Frequency instability (grid frequency drift)
    amplitude_mod_depth=0.1,   # 10% amplitude modulation (load variation)
    phase_drift_std=0.02,
    seed=42
)

model = PowerlineNoise(cfg)
noise = model.generate(n_samples=5000, fs=500)

# Verify 50 Hz component using FFT
fft = np.fft.rfft(noise)
freqs = np.fft.rfftfreq(len(noise), d=1/500)
peak_idx = np.argmax(np.abs(fft))
print(f"Dominant frequency: {freqs[peak_idx]:.1f} Hz")  # 50.0 Hz
```

---

### 6.5 MotionArtifact

Multi-component motion artifact model combining:
1. **Low-frequency movement artifacts** (0.1–10 Hz): Body sway, walking, respiration.
2. **Impact transients**: Sharp mechanical shocks from activity.
3. **Cable friction artifacts**: Intermittent contact noise from electrode lead movement.

```python
from biosignal_simulator import MotionArtifact
from biosignal_simulator.core.config import MotionArtifactConfig

cfg = MotionArtifactConfig(
    lf_amplitude=0.3,          # Low-frequency motion amplitude
    lf_fmin_hz=0.1,
    lf_fmax_hz=8.0,
    impact_rate_hz=0.3,        # One impact every ~3 seconds
    impact_amplitude=1.5,      # Large transient spike amplitude
    impact_decay_s=0.3,        # 300 ms decay
    cable_amplitude=0.05,
    enable_lf=True,
    enable_impacts=True,        # Also add impacts
    enable_cable=True,
    seed=42
)

model = MotionArtifact(cfg)
noise = model.generate(n_samples=5000, fs=500)
```

---

### 6.6 ElectrodeNoise

Model of electrode interface noise in millivolts with three components:
1. **Popcorn (burst) noise**: Random telegraph signal caused by lattice defects in metal-electrolyte interface. Manifests as sudden, random discrete jumps in amplitude.
2. **Johnson thermal (impedance) noise**: Fundamental thermal noise limited by electrode impedance. `V_n = sqrt(4 k_B T R BW)`, well below 1 μV for typical electrodes.
3. **Polarization settling**: The half-cell potential after the electrode was attached, `initial_polarization_mv` · exp(-t / `settling_time_s`). With the default of 15 mV and 3 s it dominates the noise; set `initial_polarization_mv=0.0` for an electrode that has settled.

```python
from biosignal_simulator import ElectrodeNoise
from biosignal_simulator.core.config import ElectrodeNoiseConfig

# High-impedance electrode (poor contact, dry electrode)
cfg_hi = ElectrodeNoiseConfig(
    enable_popcorn=True,
    popcorn_amplitude=0.08,
    popcorn_rate_hz=10.0,      # Frequent bursts (poor contact)
    enable_impedance_noise=True,
    impedance_ohms=50000.0,    # High impedance (50 kΩ dry electrode)
    temperature_k=310.0,
    seed=42
)

model_hi = ElectrodeNoise(cfg_hi, initial_polarization_mv=0.0)
noise_hi = model_hi.generate(n_samples=5000, fs=500)
print(f"High-Z noise std: {noise_hi.std():.4f} mV")   # Popcorn noise dominates

# Low-impedance electrode (gel, good contact)
cfg_lo = ElectrodeNoiseConfig(
    enable_popcorn=False,
    enable_impedance_noise=True,
    impedance_ohms=2000.0,     # 2 kΩ gel electrode
    temperature_k=310.0,
    seed=42
)
model_lo = ElectrodeNoise(cfg_lo, initial_polarization_mv=0.0)
noise_lo = model_lo.generate(n_samples=5000, fs=500)
print(f"Low-Z noise std:  {1e6 * noise_lo.std():.1f} nV")   # Thermal noise only
```

---

### 6.7 EMGArtifact

Simulates electromyographic contamination of EEG or ECG signals from nearby muscle groups. Produces bandpass-filtered burst activity that looks like noise from a different tissue of origin.

```python
from biosignal_simulator import EMGArtifact
from biosignal_simulator.core.config import EMGArtifactConfig

cfg = EMGArtifactConfig(
    fmin_hz=20.0,              # EMG bandwidth start
    fmax_hz=500.0,             # EMG bandwidth end
    burst_rate_hz=2.0,         # Muscle contraction bursts at 2 Hz
    burst_duration_s=0.3,      # 300 ms burst duration
    amplitude_fraction=0.15,   # RMS value in the unit of the signal
    seed=42
)

model = EMGArtifact(cfg)
noise = model.generate(n_samples=5000, fs=500)
```

---

### 6.8 ImpulseNoise

Isolated transient spike noise at random times with generalised Pareto distributed amplitudes. Represents electrostatic discharge, power supply glitches, or artifact spikes from electrode movement.

```python
from biosignal_simulator import ImpulseNoise
from biosignal_simulator.core.config import ImpulseNoiseConfig

cfg = ImpulseNoiseConfig(
    rate_hz=2.0,               # 2 spikes per second average (Poisson)
    amplitude_scale=3.0,       # Scale factor for spike amplitudes
    amplitude_shape=0.5,       # Shape of the distribution (0.5 = heavy tail)
    pulse_width_s=0.0,         # Single-sample spikes; wider pulses need at least one sampling interval
    polarity='bipolar',        # Random polarity (both + and -)
    seed=42
)

model = ImpulseNoise(cfg)
noise = model.generate(n_samples=5000, fs=500)

# Count detected spikes
spikes = np.count_nonzero(noise)
print(f"Spikes: {spikes}")  # about 20 in 10 seconds
```

---

### 6.9 QuantizationNoise

Simulates the discretization error from analog-to-digital conversion. Key parameters are the bit resolution and voltage range.

```python
from biosignal_simulator import QuantizationNoise
from biosignal_simulator.core.config import QuantizationNoiseConfig

# 16-bit ADC
cfg_16 = QuantizationNoiseConfig(n_bits=16, v_range=5.0, dither=False)
qn_16 = QuantizationNoise(cfg_16)

# 8-bit ADC with dither
cfg_8 = QuantizationNoiseConfig(n_bits=8, v_range=5.0, dither=True, seed=1)
qn_8 = QuantizationNoise(cfg_8)

# Generate and apply
from biosignal_simulator import ECGGenerator, ECGConfig
gen = ECGGenerator(ECGConfig(fs=500, duration_s=3, seed=42))
clean = gen.generate()

quantized_16, q_error_16 = qn_16.apply(clean.copy())
quantized_8, q_error_8 = qn_8.apply(clean.copy())

# Theoretical SQNR: 6.02*n + 1.76 dB
print(f"16-bit theory SQNR: {6.02*16 + 1.76:.1f} dB")   # 98.1 dB
print(f"8-bit theory SQNR:  {6.02*8 + 1.76:.1f} dB")    # 49.9 dB

# Measured SQNR
snr_16 = 10*np.log10(np.mean(clean**2) / np.mean(q_error_16**2))
snr_8 = 10*np.log10(np.mean(clean**2) / np.mean(q_error_8**2))
print(f"16-bit measured:    {snr_16:.1f} dB")
print(f"8-bit measured:     {snr_8:.1f} dB")
```

**Output:**
```
16-bit theory SQNR: 98.1 dB
8-bit theory SQNR:  49.9 dB
16-bit measured:    73.0 dB
8-bit measured:     21.5 dB
```

The theoretical values hold for a full-scale sine wave without dither. This ECG uses only a small part of the 5 V range, so its SNR is lower: the ratio of signal and range matters as much as the number of bits. Values outside the range are clipped with `saturate=True`.

![Quantization Noise](images/18_quantization.png)

---

### 6.10 CrosstalkNoise

Simulates physiological signal leakage from one modality into another (e.g., cardiac waveforms appearing in EEG due to pulse artifact, or breathing modulation in ECG).

```python
from biosignal_simulator import CrosstalkNoise
from biosignal_simulator.core.config import CrosstalkNoiseConfig

cfg = CrosstalkNoiseConfig(
    coupling_factor=0.08,      # 8% amplitude bleeding
    source_type='ecg',         # Source modality leaking in
    seed=42
)

model = CrosstalkNoise(cfg)
crosstalk = model.generate(n_samples=5000, fs=500)
# Returns a synthetic ECG-like signal scaled by coupling_factor
```

---

## 7. Wearable Artifact Models

These models describe problems of wearable sensors. `SensorDetachmentNoise` and `PacketLossNoise` replace parts of the signal; `ElectrodeDisplacementNoise` and `LightLeakageNoise` add to it. All of them have a method `.apply(signal, fs)` that returns `(noisy, error)`.

---

### 7.1 SensorDetachmentNoise

Simulates sudden electrode detachment events. After the detachment time:
1. A brief high-voltage **transient spike** models the discharge of stored charge at the electrode interface.
2. The signal **flatlines** to a low-amplitude amplifier noise baseline (no signal information).

```python
from biosignal_simulator.noise.wearable import SensorDetachmentNoise
from biosignal_simulator.core.config import SensorDetachmentConfig
from biosignal_simulator import ECGGenerator, ECGConfig

gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=42))
clean_ecg = gen.generate()

cfg = SensorDetachmentConfig(
    detachment_time_s=4.0,     # Lead falls off at t=4s
    transient_duration_s=0.2,  # 200 ms transient spike
    transient_amplitude=5.0,   # ±5 mV spike amplitude
    noise_level_uv=15.0,       # Amplifier baseline noise (15 μV)
    seed=42
)

model = SensorDetachmentNoise(cfg)
noisy_ecg, det_error = model.apply(clean_ecg.copy(), fs=500)
# noisy_ecg: clean until t=4s, then spike + flatline
# det_error: the difference signal (subtraction residual)
```

![Wearable Artifacts](images/15_wearable_artifacts.png)

---

### 7.2 ElectrodeDisplacementNoise

Simulates electrode movement events that produce sudden DC offset jumps and increased noise at the affected time points.

```python
from biosignal_simulator.noise.wearable import ElectrodeDisplacementNoise
from biosignal_simulator.core.config import ElectrodeDisplacementConfig

cfg = ElectrodeDisplacementConfig(
    displacement_times=[2.0, 5.5, 8.0],      # Three displacement events
    shift_amplitudes=[0.3, -0.5, 0.2],        # DC offset shifts (mV)
    noise_increments=[3.0, 2.5, 1.5],         # Noise multiplier after event
    seed=42
)

model = ElectrodeDisplacementNoise(cfg)
noisy_ecg, disp_error = model.apply(clean_ecg.copy(), fs=500)
```

---

### 7.3 LightLeakageNoise

Simulates ambient light interference into PPG optical sensors:
1. **Daylight**: Slow drift of the background light.
2. **Lamp flicker**: Indoor light flickers at twice the mains frequency (100 or 120 Hz) with harmonics. Components above the Nyquist frequency are left out.
3. **Modulation**: Respiration or motion opens and closes the gap at `modulation_frequency_hz`.

```python
from biosignal_simulator import PPGGenerator, PPGConfig
from biosignal_simulator.noise.wearable import LightLeakageNoise
from biosignal_simulator.core.config import LightLeakageConfig

cfg = LightLeakageConfig(
    leakage_amplitude=0.25,        # In the unit of the signal
    modulation_frequency_hz=0.25,  # Modulated at breathing rate
    f_line_hz=50.0,                # Mains frequency, flicker at 100 Hz
    harmonic_leakage=0.08,         # 8% harmonic leakage
    seed=42
)

model = LightLeakageNoise(cfg)
ppg = PPGGenerator(PPGConfig(fs=250, duration_s=10, seed=42)).generate()
noisy_ppg, light_error = model.apply(ppg, fs=250)
```

---

### 7.4 PacketLossNoise

Simulates wireless telemetry data dropouts using a two-state Markov process that gives bursts of lost samples. The gaps are filled using one of four strategies.

```python
from biosignal_simulator.noise.wearable import PacketLossNoise
from biosignal_simulator.core.config import PacketLossConfig

# Zero-fill (easy to detect)
cfg_zero = PacketLossConfig(
    loss_rate=0.05,              # 5% of the samples are lost
    burst_length_samples=10,     # Bursts of ~10 samples (20 ms at 500 Hz)
    interpolation_mode='zero',   # Fill with zeros
    seed=42
)

# Hold-last (zero-order hold)
cfg_hold = PacketLossConfig(
    loss_rate=0.03,
    burst_length_samples=8,
    interpolation_mode='hold',   # Repeat last valid sample
    seed=42
)

# Linear interpolation (smoothest but may create false features)
cfg_linear = PacketLossConfig(
    loss_rate=0.04,
    burst_length_samples=15,
    interpolation_mode='linear',
    seed=42
)

model_zero = PacketLossNoise(cfg_zero)
noisy_ecg, loss_error = model_zero.apply(clean_ecg.copy())
```

---

## 8. Composer Pipeline

The composer pipeline orchestrates multi-source composite signal generation with precise noise control.

![Mixer Pipeline](images/13_mixer_pipeline.png)

---

### 8.1 SignalMixer

`SignalMixer` is the central orchestrator of the simulation pipeline. It:
1. Takes the current realisation of the primary signal.
2. Optionally mixes in additional composite signals (ECG + Respiration, etc.).
3. Generates all additive noise components. A pair `(model, snr_db)` in `noise_models` scales that model to its own SNR.
4. Scales the sum of the additive components to `target_snr_db` (static or a schedule).
5. Applies non-linear wearable artifacts in the correct physical cascade order:
   - Sensor Detachment
   - Packet Loss
   - ADC Quantization
6. Returns a complete `SignalRecord` with all metadata.

**Mathematical Pipeline:**

```
x_composite = Σⱼ βⱼ · sⱼ(t)          ← Clean signal superposition
n_additive = Σₖ wₖ(t)                 ← Additive noise sum
x_noisy = Q(D(P(x_composite + n_SNR))) ← Non-linear cascade
```

where P = Sensor Detachment suppression, D = Packet Loss dropout, Q = ADC Quantization. These three act on the recorded signal: they are not scaled to the SNR target and lower the achieved SNR. All entries of `noise_components` add up to `noisy - clean`. Several models of one class are numbered, e.g. `'GaussianNoise'` and `'GaussianNoise_1'`.

```python
from biosignal_simulator import (ECGGenerator, ECGConfig, GaussianNoise,
                                   BaselineWander, PowerlineNoise, SignalMixer)
from biosignal_simulator.core.config import (GaussianNoiseConfig, BaselineWanderConfig,
                                              PowerlineNoiseConfig)

# Primary signal
gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, heart_rate=72, seed=42))

# Noise models
noises = [
    GaussianNoise(GaussianNoiseConfig(std=0.02, seed=0)),
    BaselineWander(BaselineWanderConfig(amplitude=0.15, f_resp_hz=0.25, seed=1)),
    PowerlineNoise(PowerlineNoiseConfig(f_line_hz=50.0, amplitude=0.03, seed=2)),
]

# Create mixer with 20 dB target SNR
mixer = SignalMixer(
    signal_generator=gen,
    noise_models=noises,
    target_snr_db=20.0,            # Static SNR target
    metadata={"patient_id": "P001", "study": "baseline"}
)

rec = mixer.mix()                  # Returns SignalRecord

print(f"Target SNR:   20.0 dB")
print(f"Achieved SNR: {rec.snr_db:.2f} dB")          # 20.00
print(f"Clean shape:  {rec.clean.shape}")              # (5000,)
print(f"Noisy shape:  {rec.noisy.shape}")              # (5000,)
print(f"Noise comps:  {list(rec.noise_components.keys())}")
# ['GaussianNoise', 'BaselineWander', 'PowerlineNoise']
```

**Composite multi-signal mixing:**

```python
from biosignal_simulator import (ECGGenerator, RespGenerator, ECGConfig, RespConfig, SignalMixer)
from biosignal_simulator.core.config import GaussianNoiseConfig

# Primary: ECG
ecg_gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, heart_rate=72, seed=42))

# Secondary: Respiration (chest wall movement)
resp_gen = RespGenerator(RespConfig(fs=500, duration_s=10, resp_rate_hz=0.25, seed=43))

# Add the respiration signal with a coupling of 0.2
mixer = SignalMixer(
    signal_generator=ecg_gen,
    noise_models=[GaussianNoise(GaussianNoiseConfig(seed=0))],
    target_snr_db=25.0,
    composite_signals=[(resp_gen, 0.20)],   # (generator, coupling factor)
)

rec = mixer.mix()
# rec.clean now contains ECG + 0.2 * respiration
```

---

### 8.2 NoiseScheduler

`NoiseScheduler` gives a noise model an RMS value that changes over time: it brings the noise to unit RMS and multiplies it by a schedule. The levels of the schedule therefore replace the amplitude that is set in the model. It is a noise model itself and can be used wherever one is expected.

| Schedule | Parameters | Level over time |
|----------|------------|-----------------|
| `StepSchedule` | `breakpoints`, `levels` | Constant between the breakpoints. With one more level than breakpoints, the first one applies before the first breakpoint. |
| `RampSchedule` | `control_times`, `levels` | Linear between the control points |
| `PeriodicSchedule` | `base_level`, `modulation_amplitude`, `frequency_hz`, `phase_rad` | Sinusoidal |
| `SigmoidSchedule` | `start_level`, `end_level`, `midpoint_s`, `slope` | Smooth transition |
| `StochasticSchedule` | `initial_level`, `step_std`, `seed` | Random walk |

Schedules can be combined with `+`, `-` and `*`, also with numbers: `0.5 * ramp + 0.1`.

```python
from biosignal_simulator.composer import (
    NoiseScheduler, RampSchedule, StepSchedule, PeriodicSchedule
)
from biosignal_simulator import GaussianNoise

model = GaussianNoise(std=1.0, seed=0)

# Example 1: Linearly increasing noise over 10 s
ramp = RampSchedule(control_times=[0.0, 10.0], levels=[0.01, 0.15])
noise_ramp = NoiseScheduler(model, ramp).generate(n_samples=5000, fs=500)

# Example 2: Step schedule (noise turns on at t = 3 s)
step = StepSchedule(breakpoints=[3.0], levels=[0.0, 0.10])
noise_step = NoiseScheduler(model, step).generate(n_samples=5000, fs=500)

# Example 3: Sinusoidal modulation between 0.01 and 0.09
periodic = PeriodicSchedule(base_level=0.05, modulation_amplitude=0.04, frequency_hz=0.5)
noise_periodic = NoiseScheduler(model, periodic).generate(n_samples=5000, fs=500)
```

**As an SNR target of SignalMixer:** the levels are then SNR values in dB. The noise is scaled so that the SNR follows the schedule within a sliding window of 0.4 s.

```python
mixer = SignalMixer(
    signal_generator=gen,
    noise_models=[GaussianNoise(seed=0)],
    target_snr_db=RampSchedule(control_times=[0.0, 10.0], levels=[20.0, 0.0]),
)
rec_dynamic = mixer.mix()
print(rec_dynamic.target_snr_db)   # Text of the schedule
```

---

### 8.3 ArtifactInjector

`ArtifactInjector` inserts sections of any noise model at specified times.

```python
from biosignal_simulator import ArtifactInjector, ImpulseNoise, MotionArtifact

gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=42))
clean = gen.generate()

injector = ArtifactInjector()

# Spikes around t = 3.5 s
injector.add(
    artifact=ImpulseNoise(rate_hz=20.0, amplitude_scale=1.0, seed=1),
    timestamps_s=[3.5],
    duration_s=0.2,
)

# Motion bursts at t = 6 s and t = 8 s, with smooth ends and a random shift of the onset
injector.add(
    artifact=MotionArtifact(lf_amplitude=0.4, seed=2),
    timestamps_s=[6.0, 8.0],
    duration_s=0.5,
    amplitude_scale=1.5,
    fade_in_s=0.05,
    fade_out_s=0.05,
    jitter_std_s=0.02,
)

noisy = injector.apply(clean, fs=500)   # The signal with the artifacts added
artifacts = noisy - clean
```

`target_channels` limits an artifact to some channels of a multi-channel signal, and `ArtifactInjector(spatial_coupling=matrix)` spreads artifacts across channels.

---

### 8.4 SNRController

The `SNRController` scales noise to achieve a specific target SNR. The `DynamicSNRController` extends this for time-varying SNR profiles.

```python
from biosignal_simulator.composer.snr_controller import SNRController, DynamicSNRController
from biosignal_simulator import ECGGenerator, ECGConfig, GaussianNoise
from biosignal_simulator.core.config import GaussianNoiseConfig

gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=42))
clean = gen.generate()

noise_model = GaussianNoise(GaussianNoiseConfig(seed=0))

# Static SNR control
controller = SNRController(noise_model, target_snr_db=15.0)
scaled_noise = controller.apply(clean, fs=500)

# Verify
p_sig = np.mean(clean**2)
p_noise = np.mean(scaled_noise**2)
actual_snr = 10*np.log10(p_sig / p_noise)
print(f"Target: 15.0 dB, Achieved: {actual_snr:.2f} dB")
```

---

## 9. SignalRecord

`SignalRecord` is the universal output container for all simulation results. It is returned by `SignalMixer.mix()`, `generator.to_record()`, and loaded from any I/O export.

```python
from biosignal_simulator.core.record import SignalRecord
```

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `signal_type` | `str` | Signal modality ('ecg', 'eeg', etc.) |
| `fs` | `float` | Sampling frequency in Hz |
| `t` | `np.ndarray` | Time vector of shape `(n_samples,)` |
| `clean` | `np.ndarray` | Clean reference signal |
| `noisy` | `np.ndarray` | Noisy output signal |
| `noise_components` | `Dict[str, np.ndarray]` | Individual noise realizations by model name |
| `signal_params` | `Dict[str, Any]` | Signal generator configuration |
| `noise_params` | `Dict[str, Any]` | Noise model configurations |
| `snr_db` | `Optional[float]` | Achieved post-hoc SNR |
| `target_snr_db` | `Optional[float or str]` | Requested SNR; the text of a schedule if it varies |
| `metadata` | `Dict[str, Any]` | Custom annotations |
| `quality_flags` | `Dict[str, bool]` | Automated quality checks |
| `quality_metrics` | `Dict[str, float]` | Statistical descriptors |

### Properties

| Property | Returns | Description |
|----------|---------|-------------|
| `.duration_s` | `float` | Signal length in seconds |
| `.n_channels` | `int` | Number of channels |
| `.n_samples` | `int` | Samples per channel |
| `.unit` | `str` | Amplitude unit: 'mV', 'uV', 'uS' or 'a.u.' |
| `.is_valid` | `bool` | All quality checks pass |
| `.has_artifacts` | `bool` | Any artifact quality flags active |
| `.dynamic_range` | `float` | max(noisy) - min(noisy) |
| `.peak_to_peak` | `float` | Same as `dynamic_range` |
| `.snr_linear` | `float` | SNR in linear power ratio |

### Quality Flags (auto-computed)

| Flag | Fail Condition |
|------|---------------|
| `has_nan` | Signal contains NaN values |
| `has_inf` | Signal contains Infinite values |
| `is_clipped` | >0.1% of the samples are runs of equal values at the extremes |
| `has_dc_offset` | Mean > 15% of standard deviation (EDA: relative to the tonic level) |
| `too_noisy` | Achieved SNR < -5.0 dB |
| `is_flatline` | Standard deviation < 1e-6 |
| `has_high_kurtosis` | Excess kurtosis > 8.0 and 1.5 times that of the clean signal |

### Quality Metrics (auto-computed)

The keys below also exist with the prefix `noisy_`. For multi-channel records they hold the mean over the channels, and `ch0_...`, `ch1_...` hold the single ones.

| Metric | Key | Description |
|--------|-----|-------------|
| RMS (clean) | `clean_rms` | Root mean square of clean signal |
| Skewness | `clean_skewness` | Asymmetry of amplitude distribution |
| Kurtosis | `clean_kurtosis` | Tail heaviness (excess) |
| Zero-Crossing Rate | `clean_zcr` | Sign changes per sample interval, 0 to 1 |
| Shannon Entropy | `clean_entropy` | Information content (bits) |
| Crest Factor | `clean_crest_factor` | Peak-to-RMS ratio |
| RMSE | `rmse` | RMS error between clean and noisy |
| SSIM | `ssim_index` | Structural similarity index, 1 for identical signals |

### Usage Examples

```python
mixer = SignalMixer(
    signal_generator=gen,
    noise_models=[
        GaussianNoise(std=0.02, seed=0),
        BaselineWander(amplitude=0.15, seed=1),
        PowerlineNoise(amplitude=0.03, seed=2),
    ],
    target_snr_db=20.0
)
rec = mixer.mix()

# Inspect structure
print(rec.summary())
# ══════════════════════════════════════════════════════════
#              BIOSIGNAL RECORD SUMMARY
# ══════════════════════════════════════════════════════════
# UUID:         3f7d4e9a-...
# Signal Type:  ECG
# Sampling:     500.0 Hz
# Duration:     10.000 seconds
# Channels:     1
# Samples/Ch:   5000
# ...
# Actual SNR:   20.00 dB

# Access individual noise components
gauss_noise = rec.noise_components['GaussianNoise']
bw_noise = rec.noise_components['BaselineWander']

# Quality check
if rec.is_valid:
    print("Record passed all quality checks")
else:
    for flag, status in rec.quality_flags.items():
        if status:
            print(f"FAILED: {flag}")

# Export quality report as Markdown
rec.export_quality_report("quality_report.md")

# Convert to pandas DataFrame
df = rec.to_dataframe()
print(list(df.columns))
# ['clean', 'noisy', 'noise_GaussianNoise', 'noise_BaselineWander', 'noise_PowerlineNoise']
# Index: time in seconds

# Write and read a file; the extension selects the format
rec.save("record.h5")
same_record = SignalRecord.load("record.h5")
```

---

## 10. Quality Metrics

The `biosignal_simulator.metrics` package provides signal quality assessment tools. SNR values are limited to ±100 dB.

### 10.1 SNR Metrics

```python
from biosignal_simulator.metrics.snr import (
    compute_snr_wideband,
    compute_snr_segmental,
    compute_snr_narrowband,
    compute_snr_spectral,
    compute_snr_adaptive,
    compute_snr_wavelet
)
```

#### `compute_snr_wideband(clean, noisy, fs)` → `float`

Wideband time-domain SNR:

**Formula:** `SNR = 10 · log₁₀(P_signal / P_noise)`

```python
from biosignal_simulator.metrics.snr import compute_snr_wideband

snr = compute_snr_wideband(rec.clean, rec.noisy, fs=500)
print(f"Wideband SNR: {snr:.2f} dB")
```

#### `compute_snr_segmental(clean, noisy, fs, segment_s)` → `np.ndarray`

Computes SNR over consecutive 1-second windows — ideal for detecting time-varying noise.

```python
from biosignal_simulator.metrics.snr import compute_snr_segmental
import numpy as np

snr_segs = compute_snr_segmental(rec.clean, rec.noisy, fs=500, segment_s=1.0)
print(f"Per-second SNR: {snr_segs}")           # Array of 10 values
print(f"Mean SNR:       {np.mean(snr_segs):.2f} dB")
print(f"Min SNR:        {np.min(snr_segs):.2f} dB")
print(f"Max SNR:        {np.max(snr_segs):.2f} dB")
```

#### `compute_snr_narrowband(clean, noisy, fs, fmin, fmax)` → `float`

SNR in a specific frequency band (e.g., QRS energy band 5–35 Hz for ECG):

```python
from biosignal_simulator.metrics.snr import compute_snr_narrowband

# ECG clinical band (5-35 Hz contains most QRS energy)
snr_qrs = compute_snr_narrowband(rec.clean, rec.noisy, fs=500, fmin=5.0, fmax=35.0)
print(f"QRS-band SNR:  {snr_qrs:.2f} dB")

# Alpha band SNR for EEG (8-13 Hz)
# snr_alpha = compute_snr_narrowband(eeg_clean, eeg_noisy, fs=256, fmin=8.0, fmax=13.0)
```

#### `compute_snr_spectral(clean, noisy, fs, fmin, fmax)` → `float`

Frequency-domain SNR using Welch PSD integration:

```python
from biosignal_simulator.metrics.snr import compute_snr_spectral

snr_spec = compute_snr_spectral(rec.clean, rec.noisy, fs=500, fmin=0.5, fmax=40.0)
print(f"Spectral SNR: {snr_spec:.2f} dB")
```

#### `compute_snr_adaptive(noisy, fs, window_s)` → `float`

**Blind SNR estimation** — no clean reference required. The noise floor is the variance around a straight line in the quietest tenth of many short windows (0.1 s by default). For white noise on an ECG, a PPG, breathing or EMG bursts, the estimate is within 2 dB of the true value from 0 to 30 dB. EEG and a sustained EMG look like noise themselves and give far too low values. Slow noise is missed: the estimate is about 5 dB too high for pink noise and useless for baseline wander.

```python
from biosignal_simulator import ECGConfig, ECGGenerator, GaussianNoise, SignalMixer
from biosignal_simulator.metrics.snr import compute_snr_adaptive

# Estimate the SNR without access to the clean reference
ecg = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=1))
white = SignalMixer(ecg, [GaussianNoise(seed=1)], target_snr_db=15.0).mix()
estimated_snr = compute_snr_adaptive(white.noisy, fs=500)
print(f"Blind estimated SNR: {estimated_snr:.2f} dB")
print(f"True SNR:            {white.snr_db:.2f} dB")
```

#### `compute_snr_wavelet(clean, noisy, fs, level)` → `Dict[str, float]`

Subband SNR using Haar discrete wavelet decomposition — reveals noise distribution across frequency bands.

```python
from biosignal_simulator.metrics.snr import compute_snr_wavelet

subband_snr = compute_snr_wavelet(rec.clean, rec.noisy, fs=500, level=4)
for band, snr_val in subband_snr.items():
    print(f"  {band}: {snr_val:.2f} dB")
# Band at 500 Hz sampling rate:
# D1 (125-250 Hz): 16.50 dB
# D2  (62-125 Hz): 22.22 dB
# D3   (31-62 Hz): 27.87 dB
# D4   (16-31 Hz): 40.53 dB
# A4    (0-16 Hz): 18.28 dB
```

![Metrics Dashboard](images/14_metrics_dashboard.png)

---

### 10.2 Distortion Metrics

```python
from biosignal_simulator.metrics.distortion import (
    compute_prd,
    compute_ssim_1d,
    compute_mse,
    compute_rmse,
    compute_mae,
    compute_correlation
)
```

#### Percent Root-Mean-Square Difference (PRD)

**Formula:** `PRD = 100 · sqrt(Σ(x_noisy - x_clean)² / Σ x_clean²)`

Common in the evaluation of ECG compression, where values below about 9% are usually rated as good.

```python
from biosignal_simulator.metrics.distortion import compute_prd

prd = compute_prd(rec.clean, rec.noisy)
print(f"PRD:     {prd:.2f} %")           # Lower = better, 10% at an SNR of 20 dB
```

#### Structural Similarity Index (SSIM)

One-dimensional adaptation of the Wang et al. (2004) SSIM metric. Measures luminance, contrast, and structural similarity in sliding windows of 15 samples. The constants c₁ and c₂ follow from the range of the reference signal, so the result does not depend on its unit.

**Formula:** `SSIM = (2μ₁μ₂ + c₁)(2σ₁₂ + c₂) / ((μ₁² + μ₂² + c₁)(σ₁² + σ₂² + c₂))`

```python
from biosignal_simulator.metrics.distortion import compute_ssim_1d

ssim = compute_ssim_1d(rec.clean, rec.noisy)
print(f"SSIM:    {ssim:.4f}")             # 1.0 = identical, 0 = no similarity
```

#### Other Distortion Metrics

```python
from biosignal_simulator.metrics.distortion import compute_mse, compute_rmse, compute_mae, compute_correlation

mse = compute_mse(rec.clean, rec.noisy)
rmse = compute_rmse(rec.clean, rec.noisy)
mae = compute_mae(rec.clean, rec.noisy)
corr = compute_correlation(rec.clean, rec.noisy)

print(f"MSE:         {mse:.6f}")
print(f"RMSE:        {rmse:.6f}")
print(f"MAE:         {mae:.6f}")
print(f"Correlation: {corr:.4f}")    # 1.0 = perfect correlation
```

---

### 10.3 Spectral Metrics

```python
from biosignal_simulator.metrics.spectral import (
    compute_mean_frequency,
    compute_median_frequency,
    compute_spectral_entropy,
    compute_bandpower_ratio,
    compute_spectral_flatness
)
```

#### Mean and Median Frequency

```python
from biosignal_simulator.metrics.spectral import compute_mean_frequency, compute_median_frequency

mnf = compute_mean_frequency(rec.clean, fs=500)
mdf = compute_median_frequency(rec.clean, fs=500)
print(f"Mean frequency:   {mnf:.1f} Hz")    # Weighted average frequency
print(f"Median frequency: {mdf:.1f} Hz")    # Frequency splitting power 50/50
```

#### Spectral Entropy

```python
from biosignal_simulator.metrics.spectral import compute_spectral_entropy

ent = compute_spectral_entropy(rec.clean, fs=500)
print(f"Spectral entropy: {ent:.4f}")  # Normalized: near 0 for a sine wave, near 1 for white noise
```

#### Band Power Ratio

```python
from biosignal_simulator.metrics.spectral import compute_bandpower_ratio

# Alpha/beta ratio of a relaxed EEG
eeg = EEGGenerator(EEGConfig(state='relaxed', duration_s=30, seed=42)).generate()
ab_ratio = compute_bandpower_ratio(
    eeg, fs=256,
    band1=(8, 13),       # Alpha band
    band2=(13, 30)       # Beta band
)
print(f"Alpha/Beta ratio: {ab_ratio:.2f}")  # Well above 1 with dominant alpha
```

---

## 11. I/O and Export

Records can be written to and read from seven file formats. The file extension selects the format:

```python
from biosignal_simulator import ECGGenerator, ECGConfig, GaussianNoise, SignalMixer
from biosignal_simulator import save_record, load_record

gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, heart_rate=72, seed=42))
rec = SignalMixer(gen, [GaussianNoise(seed=1)], target_snr_db=15.0).mix()

save_record(rec, "ecg_recording.edf")
loaded = load_record("ecg_recording.edf")
print(loaded)   # SignalRecord(type=ecg, fs=500.0, samples=5000, channels=1, snr=15.00 dB)
```

`rec.save(path)` and `SignalRecord.load(path)` do the same.

### Formats

| Extension | Export method | Import method | Content |
|-----------|---------------|---------------|---------|
| `.npz` | `export_numpy` | `import_numpy` | Everything, exact |
| `.csv` | `export_csv` | `import_csv` | Everything, exact; metadata in header comments |
| `.h5`, `.hdf5` | `export_hdf5` | `import_hdf5` | Everything, exact; compressed |
| `.mat` | `export_mat` | `import_mat` | Everything, exact; a MATLAB struct |
| `.json`, `.json.gz` | `export_json` | `import_json` | Everything, exact |
| `.edf` | `export_edf` | `import_edf` | All signals with 16 bits per sample |
| `.hea`, `.dat` | `export_wfdb` | `import_wfdb` | All signals with 16 bits (format 212: 12 bits) per sample |

*Everything* means the clean and noisy signals, all noise components, the parameters and the metadata. EDF and WFDB store the signals, the sampling rate and the signal type; the SNR is measured again on import.

The methods belong to `BiosignalExporter` and `BiosignalImporter` and take options that are specific to a format:

```python
from biosignal_simulator import BiosignalExporter, BiosignalImporter

BiosignalExporter.export_hdf5(rec, "ecg_recording.h5", compression="gzip", compression_opts=9)
BiosignalExporter.export_csv(rec, "ecg_recording.csv", delimiter=";")
BiosignalExporter.export_wfdb(rec, "ecg_recording", format_code=212)

record_h5 = BiosignalImporter.import_hdf5("ecg_recording.h5")
record_csv = BiosignalImporter.import_csv("ecg_recording.csv", delimiter=";")

# Get as pandas DataFrame, indexed by time
df = BiosignalExporter.export_dataframe(rec)
print(df.columns.tolist())   # ['clean', 'noisy', 'noise_GaussianNoise']
```

### Files from other sources

- **WFDB**: single-segment records in the formats 16 and 212, such as those of the MIT-BIH databases on PhysioNet. All signals of the record become channels; `clean` and `noisy` are the same.
- **EDF**: files of other software. EDF+ annotation channels are left out.
- **CSV**: a table with one time column. The sampling rate follows from it.

![I/O Format Comparison](images/16_io_formats.png)

---

## 12. Command-Line Interface (CLI)

The command `biosignal-sim` gives access to generation, validation, sweeps, and plots. `python -m biosignal_simulator.cli` does the same.

```text
usage: biosignal-sim [-h] [--version]
                     {generate,validate,sweep,interactive,list,plot} ...

  generate      Synthesize clean and contaminated physiological waveforms
  validate      Execute signal integrity and biological verification
  sweep         Perform parameter grid sweep experiments
  interactive   Start terminal setup wizard
  list          Print all signal classes, noise models, and file formats
  plot          Generate and save visual signal diagnostics
```

`biosignal-sim <command> --help` shows the options of a command. The exit code is 0 on success, 1 after an error and 2 for invalid arguments.

### `biosignal-sim generate`

```bash
# 10 s of ECG lead II at 500 Hz, saved as HDF5
biosignal-sim generate --type ecg --fs 500 --duration 10 --hr 72 --output ecg.h5

# 12-lead ECG with atrial fibrillation; all additive noise together at 20 dB
biosignal-sim generate --type ecg --lead-type 12lead --rhythm afib --hr 85 \
    --noise gaussian baseline powerline --snr 20 --seed 42 --output afib.edf

# An SNR for each noise model
biosignal-sim generate --type ppg --noise gaussian:25 motion:10 --output ppg.csv

# From a YAML file; --output, --snr and --seed replace its values
biosignal-sim generate --config setup.yaml --output result.npz
```

The YAML file has four sections. `params` accepts all fields of the configuration classes:

```yaml
signal:
  type: eeg
  params:
    fs: 256
    duration_s: 60
    state: relaxed
    n_channels: 4
noise:
  - type: gaussian
    params: {std: 2.0}
  - type: powerline
    params: {f_line_hz: 60}
    snr_db: 20          # Optional SNR of this model
mixer:
  target_snr_db: 10     # Optional SNR of the sum of all additive noise
output:
  path: eeg_relaxed.h5
```

### `biosignal-sim validate`

```bash
# Signal integrity and physiological plausibility of a file
biosignal-sim validate ecg.h5 --html report.html

# Files of other software: state the signal type
biosignal-sim validate recording.csv --type ppg
```

### `biosignal-sim sweep`

```bash
# Sweep the heart rate at 15 dB SNR
biosignal-sim sweep --type ecg --param heart_rate --values "[60, 80, 100, 120]" --output heart_rate.csv

# Sweep the SNR
biosignal-sim sweep --type ecg --param snr --values "[0, 5, 10, 15, 20]" --noise emg_artifact --output snr.csv

# Text values can be separated by commas
biosignal-sim sweep --type ecg --param rhythm_type --values normal,afib,pvc --output rhythms.csv
```

`--param` is `snr` or any field of the signal configuration. The CSV file has the columns `sweep_value`, `snr_target_db`, `snr_achieved_db`, `rmse` and `correlation`; `plot_snr_sweep(pandas.read_csv("snr.csv"))` plots it.

### `biosignal-sim plot`

```bash
biosignal-sim plot ecg.h5 --output ecg.png                       # Clean, noisy and noise components
biosignal-sim plot afib.edf --style ecg-12 --output leads.png    # ECG paper; 12 leads if the file has them
biosignal-sim plot eeg_relaxed.h5 --style eeg-bands              # Spectrogram and band powers
biosignal-sim plot ecg.h5 --style dashboard --output ecg.html    # Interactive HTML page
```

Other styles are `emg-fatigue` and `eda-decomp`.

---

## 13. Advanced Usage Patterns

### 13.1 Parameter Sweeps and Benchmarking

```python
from biosignal_simulator.core.config import sweep_config, ECGConfig
from biosignal_simulator import ECGGenerator, SignalMixer, GaussianNoise
from biosignal_simulator.core.config import GaussianNoiseConfig
from biosignal_simulator.metrics.snr import compute_snr_wideband
from biosignal_simulator.metrics.distortion import compute_prd, compute_ssim_1d
import numpy as np

# Sweep heart rate across physiological range
base_cfg = ECGConfig(fs=500, duration_s=10, seed=42)
hr_values = [45, 55, 65, 72, 80, 90, 100, 110, 120, 140]
hr_configs = sweep_config(base_cfg, 'heart_rate', hr_values)

results = []
for cfg in hr_configs:
    gen = ECGGenerator(cfg)
    noise_model = GaussianNoise(GaussianNoiseConfig(seed=0))
    mixer = SignalMixer(gen, [noise_model], target_snr_db=20.0)
    rec = mixer.mix()

    results.append({
        'heart_rate': cfg.heart_rate,
        'snr_achieved': rec.snr_db,
        'prd': compute_prd(rec.clean, rec.noisy),
        'ssim': compute_ssim_1d(rec.clean, rec.noisy),
        'rms': rec.quality_metrics['clean_rms']
    })

import pandas as pd
df = pd.DataFrame(results)
print(df.round(3).to_string(index=False))
```

**Output:**
```
 heart_rate  snr_achieved  prd  ssim   rms
         45          20.0 10.0 0.901 0.095
         55          20.0 10.0 0.892 0.100
         65          20.0 10.0 0.880 0.110
         72          20.0 10.0 0.875 0.114
         80          20.0 10.0 0.869 0.118
         90          20.0 10.0 0.861 0.125
        100          20.0 10.0 0.852 0.132
        110          20.0 10.0 0.849 0.136
        120          20.0 10.0 0.840 0.142
        140          20.0 10.0 0.838 0.151
```

The PRD follows from the SNR alone (10% at 20 dB). The SSIM falls with the heart rate although the SNR is constant, because the RMS value of the ECG and with it the noise grows.

---

### 13.2 Multi-Signal Composite Recordings

Simulate a wearable patch that captures ECG, breathing, and EMG simultaneously:

```python
from biosignal_simulator import (ECGGenerator, RespGenerator, EMGGenerator,
                                   SignalMixer, ECGConfig, RespConfig, EMGConfig,
                                   GaussianNoise, BaselineWander, MotionArtifact)
from biosignal_simulator.core.config import (GaussianNoiseConfig, BaselineWanderConfig,
                                              MotionArtifactConfig)

# Primary signal: ECG at 500 Hz
ecg_gen = ECGGenerator(ECGConfig(fs=500, duration_s=30, heart_rate=75, seed=42))

# Secondary signals at same fs
resp_gen = RespGenerator(RespConfig(fs=500, duration_s=30, resp_rate_hz=0.25, seed=43))
emg_gen = EMGGenerator(EMGConfig(fs=500, duration_s=30, envelope_type='burst',
                                   burst_rate_hz=1.0, seed=44))

# Noise for a chest patch recording
noises = [
    GaussianNoise(GaussianNoiseConfig(std=0.01, seed=0)),           # Amplifier noise
    BaselineWander(BaselineWanderConfig(amplitude=0.12, seed=1)),   # Respiratory sway
    MotionArtifact(MotionArtifactConfig(lf_amplitude=0.05, seed=2)) # Walking movement
]

# Mix: ECG primary + 15% respiration coupling + 5% EMG crosstalk
mixer = SignalMixer(
    signal_generator=ecg_gen,
    noise_models=noises,
    target_snr_db=25.0,
    composite_signals=[
        (resp_gen, 0.15),   # 15% respiration amplitude
        (emg_gen, 0.05),    # 5% muscle artifact
    ],
    metadata={"recording_site": "chest_patch", "activity": "walking"}
)

rec = mixer.mix()
print(f"SNR: {rec.snr_db:.1f} dB")
print(f"Duration: {rec.duration_s:.1f} s, Channels: {rec.n_channels}")
```

---

### 13.3 Dynamic SNR Scheduling

Simulate real-world scenarios where signal quality changes over time. A schedule passed as `target_snr_db` gives the SNR in dB at every instant:

```python
from biosignal_simulator import (ECGGenerator, ECGConfig, GaussianNoise, SignalMixer,
                                 RampSchedule)
from biosignal_simulator.core.config import GaussianNoiseConfig
from biosignal_simulator.metrics.snr import compute_snr_segmental

gen = ECGGenerator(ECGConfig(fs=500, duration_s=30, seed=42))
model = GaussianNoise(GaussianNoiseConfig(seed=0))

# Scenario: the SNR degrades linearly from 30 dB at t = 0 s to 5 dB at t = 30 s
# (electrode contact getting worse during the recording)
degrading_snr = RampSchedule(control_times=[0, 30], levels=[30.0, 5.0])

rec = SignalMixer(gen, [model], target_snr_db=degrading_snr).mix()

# Verify the SNR of every 5-second segment
segments = compute_snr_segmental(rec.clean, rec.noisy, fs=500, segment_s=5.0)
for i, snr in enumerate(segments):
    middle = 5.0 * i + 2.5
    print(f"t = {5 * i:2d}-{5 * (i + 1)} s: {snr:4.1f} dB (schedule at {middle:4.1f} s: "
          f"{30.0 - 25.0 * middle / 30.0:4.1f} dB)")
```

**Output:**
```
t =  0-5 s: 27.5 dB (schedule at  2.5 s: 27.9 dB)
t =  5-10 s: 23.8 dB (schedule at  7.5 s: 23.8 dB)
t = 10-15 s: 19.1 dB (schedule at 12.5 s: 19.6 dB)
t = 15-20 s: 15.1 dB (schedule at 17.5 s: 15.4 dB)
t = 20-25 s: 11.1 dB (schedule at 22.5 s: 11.2 dB)
t = 25-30 s:  7.1 dB (schedule at 27.5 s:  7.1 dB)
```

The noise gain follows the signal power in a sliding window of 0.4 s, so between two heartbeats the noise is weaker than at the QRS complexes.

---

### 13.4 Reproducibility and Seeding

All random processes of a generator or noise model are controlled by the `seed` parameter of its configuration. With the same version of this library and of NumPy/SciPy, the same seed produces the same signal. Other platforms and NumPy/SciPy versions can differ by rounding errors, and a new release of this library may change a signal model; the release notes say so when it does. State the library version together with the seeds in publications.

```python
from biosignal_simulator import ECGGenerator, ECGConfig
import numpy as np

# Generate with seed=42 twice
gen1 = ECGGenerator(ECGConfig(fs=500, duration_s=5, seed=42))
gen2 = ECGGenerator(ECGConfig(fs=500, duration_s=5, seed=42))

sig1 = gen1.generate()
sig2 = gen2.generate()

assert np.allclose(sig1, sig2), "Identical seeds must produce identical output"
print("Reproducibility verified!")  # Always passes

# Different seeds → different realizations
gen3 = ECGGenerator(ECGConfig(fs=500, duration_s=5, seed=99))
sig3 = gen3.generate()
assert not np.allclose(sig1, sig3)
print("Different seeds produce different outputs")
```

**Realisations:**

Every call of `generate()` draws a new realisation from the random stream of the generator and makes it the *current* one. `generate_cached()`, `resample()`, `to_record()`, `SignalMixer`, beat detection and all feature functions work on the current realisation:

```python
gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=42))

first = gen.generate()
second = gen.generate()                     # Next realisation of the same random stream
assert not np.allclose(first, second)

current = gen.generate_cached()             # The current realisation, without computing it again
assert np.array_equal(current, second)

gen.reset_rng()                             # Restart the random stream from the seed
assert np.array_equal(gen.generate(), first)
```

---

### 13.5 Baseline Correction Methods

Six baseline removal algorithms are built into every signal generator. Without further arguments `remove_baseline()` corrects the current realisation; a noisy version of it is passed as `signal`:

```python
from biosignal_simulator import ECGGenerator, ECGConfig, BaselineWander
from biosignal_simulator.core.config import BaselineWanderConfig
import numpy as np

# ECG with artificial baseline wander
gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=42))
clean = gen.generate()
wander = BaselineWander(BaselineWanderConfig(amplitude=0.2, seed=1)).generate(len(clean), 500)
drifting = clean + wander
print(f"{'uncorrected':<16}: error {np.std(drifting - clean):.4f} mV")

for method in ['double_median',      # Two median filters of 200 ms and 600 ms
               'iir_highpass',       # Zero-phase highpass filter, 0.5 Hz cutoff
               'cubic_spline',       # Spline through local medians every 0.5 s
               'savitzky_golay',     # Smoothing polynomial over 1.5 s
               'linear',             # Straight line only
               'mean']:              # Offset only
    corrected = gen.remove_baseline(method, signal=drifting)
    print(f"{method:<16}: error {np.std(corrected - clean):.4f} mV")
```

**Output:**
```
uncorrected     : error 0.2000 mV
double_median   : error 0.0182 mV
iir_highpass    : error 0.0164 mV
cubic_spline    : error 0.0199 mV
savitzky_golay  : error 0.0094 mV
linear          : error 0.1962 mV
mean            : error 0.2000 mV
```

Which method is best depends on the signal and on the wander. All of them also change slow parts of the signal itself; compare diagnostic features such as the ST level before and after the correction.

---

### 13.6 Resampling and Interpolation

`resample()` converts the current realisation to another sampling rate. When the rate is reduced, frequencies above the new Nyquist frequency are removed first, so they do not alias into the result:

```python
from biosignal_simulator import ECGGenerator, ECGConfig
import numpy as np

gen = ECGGenerator(ECGConfig(fs=1000, duration_s=5, seed=42))
sig_1000hz = gen.generate()

sig_250hz = gen.resample(250.0)                     # Cubic interpolation (default)
sig_lanczos = gen.resample(250.0, method='lanczos') # Windowed sinc

print(f"Original:  {sig_1000hz.shape}")             # (5000,)
print(f"Resampled: {sig_250hz.shape}")              # (1250,)

# The new samples lie at every 4th sample of the original signal
for name, result in [('cubic', sig_250hz), ('lanczos', sig_lanczos)]:
    print(f"{name}: largest deviation {1000 * np.max(np.abs(result - sig_1000hz[::4])):.2f} μV")
```

**Output:**
```
Original:  (5000,)
Resampled: (1250,)
cubic: largest deviation 4.14 μV
lanczos: largest deviation 0.52 μV
```

The other methods are `'linear'`, `'spline'` (quadratic) and `'nearest'`.

---

## 14. Design Reference: Physiological Models

### 14.1 ECG: VCG Dipole Model & Dower Projection

The ECG generator is based on the Vectorcardiogram (VCG) cardiac dipole model.

**Physical basis:**  
The heart's electrical activity can be represented as a single equivalent dipole vector `d(t) = [x(t), y(t), z(t)]^T` in the Frank lead system (X = left, Y = inferior, Z = posterior). This vector traces the VCG loops of atrial depolarization, ventricular depolarization and repolarization.

**Mathematical model:**  
Each cardiac wave (P, Q, R, S, T) is a Gaussian pulse along a fixed direction:

```
d_wave(t) = A · v · exp(-0.5 · ((t - t_center) / σ)²)
```

where:
- `A` = amplitude of the source, scaled by `p_amplitude`, `qrs_amplitude` and `t_amplitude`
- `v` = direction vector in Frank (X, Y, Z) space
- `σ` = temporal width in seconds; that of Q, R and S grows with `qrs_width`
- `t_center` = wave center relative to the R-peak, given by the PR and QT intervals

The complete VCG is the sum over all beats and waves, plus the ST segment (a half sine between the J-point and the peak of the T-wave) and the atrial activity of the rhythm:
```
d(t) = Σ_beats [d_P(t) + d_Q(t) + d_R(t) + d_S(t) + d_ST(t) + d_T(t)] + d_atrial(t)
```

**Dower Projection to 12-Lead ECG:**  
```
V₁₂(t) = P_Dower @ d(t)
```

where `P_Dower` is the 12×3 Dower transformation matrix (Dower et al., 1980), available as `ECGGenerator.dower_matrix`. Leads III, aVR, aVL and aVF are derived from I and II, so Einthoven's and Goldberger's relations hold exactly:

```
P_Dower = [
    [ 0.632 , -0.235 ,  0.059 ],  # Lead I
    [ 0.235 ,  1.066 , -0.132 ],  # Lead II
    [-0.397 ,  1.301 , -0.191 ],  # Lead III = II - I
    [-0.4335, -0.4155,  0.0365],  # aVR = -(I + II) / 2
    [ 0.5145, -0.768 ,  0.125 ],  # aVL = I - II / 2
    [-0.081 ,  1.1835, -0.1615],  # aVF = II - I / 2
    [-0.515 ,  0.157 , -0.917 ],  # V1
    [ 0.044 ,  0.164 , -1.387 ],  # V2
    [ 0.882 ,  0.098 , -1.277 ],  # V3
    [ 1.213 ,  0.127 , -0.601 ],  # V4
    [ 1.125 ,  0.127 , -0.086 ],  # V5
    [ 0.831 ,  0.076 ,  0.230 ],  # V6
]
```

The wave directions were chosen for a plausible lead II and a plausible polarity in the other leads. The amplitudes of the precordial leads are nominal and have not been compared with patient data.

**Rhythms:**  
Each rhythm type changes the sequence of beats or their shape. Records of an ectopic rhythm contain at least one ectopic beat.

| Rhythm | Model |
|--------|-------|
| `afib` | Independent RR intervals from a Gamma distribution with a coefficient of variation of 0.24 (Tateno & Glass 2001), not shorter than 0.3 s or, above 120 BPM, 60% of the mean; no P-waves; fibrillatory waves between 4 and 8 Hz with a dominant frequency of 5–7 Hz that differs between records |
| `aflutter` | Sawtooth waves at 250–320/min with constant 2:1, 3:1 or 4:1 conduction |
| `pvc` | About 15% of the sinus beats are followed by a wide, inverted beat without P-wave after 55–72% of the normal interval; full compensatory pause |
| `pac` | About 12% of the sinus beats are followed by an early narrow beat after 65–82% of the normal interval; the sinus node is reset |
| `vtach` | Wide beats (140–200 ms) of constant shape at `heart_rate` if that is at least 120 BPM, otherwise at 150–200 BPM |
| `vfib` | Noise of 3–15 Hz with pulsating amplitude, no beats |
| `wenckebach` | Cycles of 3–5 regular P-waves; the PR interval grows by 20–40 ms per beat and the last P-wave of the cycle is not conducted |
| `av_block` | Mobitz II: constant PR interval, every third beat is not conducted |
| `complete_av_block` | P-waves at 65–90/min and an independent wide escape rhythm at 25–40/min |
| `rbbb` | QRS of at least 130 ms with late forces to the right and front: R' in V1, wide S in I and V6 |
| `lbbb` | QRS of at least 140 ms without Q- and S-wave: broad notched R in I, V5 and V6, broad negative complex in V1; T-wave opposite to the QRS |
| `wpw` | PR interval of at most 90 ms, QRS of at least 110 ms without Q-wave; its upstroke is slurred by the delta wave |
| `long_qt` | QT interval of 550 ms at rest, broad flat T-wave |

---

### 14.2 EEG: Power-Law Band Composition

**Physical basis:**  
Scalp EEG is a mixture of rhythms generated by synchronized cortical and thalamocortical networks and a background whose power falls with 1/f.

**Mathematical model:**

The background EEG is the weighted sum of band-limited Gaussian noises and pink noise:

```
EEG(t) = A · normalize( Σ_b sqrt(w_b) · L @ x_b(t) + sqrt(w_1f) · L @ x_1f(t) )
```

where:
- `x_b(t)` — independent noise of the frequency band `b` with unit RMS (zero-phase Butterworth bandpass)
- `w_b` — share of the band in the power: `band_powers`, normalized so that all shares add up to `1 - w_1f`
- `x_1f(t)`, `w_1f` — 1/f noise and its share (`background_1f_power`)
- `L` — mixing matrix for the spatial correlation (see below)
- `A` — RMS value in μV (`amplitude_uv`)

The alpha rhythm is a spectral peak at `alpha_peak_hz` that is 2 Hz wide at half of its power.

**Brain states:** the profile of a state applies to all settings that are left at `None`. Excerpt from `BRAIN_STATE_PROFILES`:

| State | delta | theta | alpha | beta | gamma | 1/f share | RMS (μV) | Added patterns |
|-------|-------|-------|-------|------|-------|-----------|----------|----------------|
| `active` | 0.10 | 0.10 | 0.20 | 0.70 | 0.45 | 0.20 | 15 | – |
| `relaxed` | 0.10 | 0.15 | 1.00 | 0.30 | 0.10 | 0.30 | 35 | – |
| `n1_sleep` | 0.20 | 0.80 | 0.35 | 0.10 | 0.05 | 0.35 | 50 | Vertex waves |
| `n2_sleep` | 0.40 | 1.00 | 0.05 | 0.10 | 0.02 | 0.40 | 65 | Sleep spindles, K-complexes |
| `n3_sleep` | 1.50 | 0.20 | 0.02 | 0.05 | 0.01 | 0.20 | 120 | Vertex waves, sometimes spindles |
| `rem_sleep` | 0.10 | 0.60 | 0.30 | 0.50 | 0.25 | 0.25 | 20 | Sawtooth waves |
| `tonic_clonic` | 0.30 | 0.30 | 0.70 | 0.40 | 0.15 | 0.30 | 45 | Tonic and clonic discharges, suppression |
| `absence` | 0.20 | 0.25 | 0.50 | 0.20 | 0.08 | 0.25 | 40 | 3-Hz spike-and-wave |

**Multi-channel spatial mixing:**  
For `n_channels > 1`, the Cholesky factor `L` with `L @ L.T = C` of the correlation matrix `C` is used:

```
X_multichannel = L @ X_independent
```

where `X_independent` has shape `(n_channels, n_samples)`. Without `corr_matrix`, the correlation of the channels `i` and `j` is `0.6 · exp(-0.25 · |i - j|)`.

---

### 14.3 EMG: Motor Unit Activation Model

**Physical basis:**  
Surface EMG results from the spatial and temporal summation of motor unit action potentials (MUAPs). During stronger contractions the aggregate signal is approximately band-limited Gaussian noise whose amplitude follows the activation of the muscle.

**Surface EMG** (`emg_type='surface'`):

```
EMG(t) = A · g · e(t) · n(t) + spontaneous activity
```

where:
- `n(t)` = Gaussian noise with unit RMS, limited to `fmin_hz` … `fmax_hz` (zero-phase Butterworth bandpass, order 4)
- `e(t)` = contraction envelope: `'constant'`, `'ramp'` (= `'trapezoid'`), `'burst'`, `'sinusoidal'`, `'staircase'` or `'random'`, with `contraction_level` as its peak
- `A` = `amplitude_uv`, the RMS value at full contraction
- `g` = amplitude factor of the pathology

| `pathology` | Frequency band | Factor `g` | Course and spontaneous activity |
|-----------|-------------|-----|------|
| `normal` | `fmin_hz` – `fmax_hz` | 1.0 | – |
| `neuropathic` | Lower (0.65 · `fmin_hz` – 0.55 · `fmax_hz`) | 2.5 | Fasciculations |
| `als` | Lower | 2.5 | Fasciculations and fibrillations |
| `peripheral_neuropathy` | Lower | 2.0 | Fibrillations |
| `myopathic` | Higher (1.5 · `fmin_hz` – 1.35 · `fmax_hz`) | 0.35 | – |
| `muscular_dystrophy` | Higher | 0.35 | Falls with a time constant of 2.5 s, irregular; fibrillations |
| `myasthenia_gravis` | as `normal` | 0.85 | Falls with a time constant of 4 s |
| `lambert_eaton` | as `normal` | 0.5 | Grows threefold within 2 s, then falls with a time constant of 8 s |
| `parkinsons_tremor` | as `normal` | 1.0 | Tremor of 4–6 Hz between 25% and 100% |
| `fatigue` | 0.8 · `fmin_hz` – 0.65 · `fmax_hz` | 0.8 | Falls towards 40% with a time constant of 5 s; median frequency decreases |

The lower edge is at least 10 Hz in the low, 40 Hz in the high and 15 Hz in the fatigue band; the upper edge stays below the Nyquist frequency. Within the band the spectrum is flat, so the default median frequency is about 250 Hz, whereas real surface EMG has most of its power between 50 and 150 Hz. Set `fmax_hz` accordingly (e.g. 200 Hz) if the spectrum matters.

**Intramuscular EMG** (`emg_type='intramuscular'`): the sum of the spike trains of 3–12 motor units. Firing rate, amplitude, duration, shape and jitter of the MUAPs follow `PATHOLOGY_PARAMS`, e.g. 15 Hz and triphasic potentials of 8 ms for `normal`, 6 Hz and five times larger potentials of 20 ms for `neuropathic`, 25 Hz and small polyphasic potentials of 4 ms for `myopathic`. The envelope acts on the voluntary activity only, not on spontaneous discharges.

---

### 14.4 PPG: Optical Vascular Model

**Physical basis:**  
PPG detects volumetric blood flow changes in peripheral vasculature via optical reflectance/transmission. The waveform reflects the cardiac cycle plus respiratory modulation (RIAV/RIIV).

**Mathematical model per cardiac cycle:**

The PPG waveform is modeled using an additive dual-component wave model that sums a systolic forward wave and a diastolic reflected wave, followed by a linear boundary correction to ensure smooth, continuous transitions ($C^0$ continuity) across adjacent beats without non-physiological flatlines:

$$\text{PPG}_{\text{beat}}(t) = P_{\text{sys}}(t) + P_{\text{dia}}(t) - \text{Correction}(t)$$

where:
1. **Systolic Peak Wave** $P_{\text{sys}}(t)$ is modeled as an asymmetric split-Gaussian:
   $$P_{\text{sys}}(t) = \begin{cases}
   A \cdot \exp\left(-0.5 \left(\frac{t - t_{\text{sys}}}{\sigma_{\text{rise}}}\right)^2\right) & \text{for } t < t_{\text{sys}} \\
   A \cdot \exp\left(-0.5 \left(\frac{t - t_{\text{sys}}}{\sigma_{\text{fall}}}\right)^2\right) & \text{for } t \ge t_{\text{sys}}
   \end{cases}$$
   where $t_{\text{sys}} = \text{systolic\_fraction} \cdot T$, $\sigma_{\text{rise}} = 0.25 \cdot t_{\text{sys}}$, and $\sigma_{\text{fall}} = 0.325 \cdot t_{\text{sys}}$.

2. **Diastolic Reflected Wave** $P_{\text{dia}}(t)$ is modeled as an asymmetric split-Gaussian:
   $$P_{\text{dia}}(t) = \begin{cases}
   A_{\text{dia}} \cdot \exp\left(-0.5 \left(\frac{t - t_{\text{dia}}}{\sigma_{\text{dia,rise}}}\right)^2\right) & \text{for } t < t_{\text{dia}} \\
   A_{\text{dia}} \cdot \exp\left(-0.5 \left(\frac{t - t_{\text{dia}}}{\sigma_{\text{dia,fall}}}\right)^2\right) & \text{for } t \ge t_{\text{dia}}
   \end{cases}$$
   where the time delay $t_{\text{dia}}$, amplitude $A_{\text{dia}}$, and widths shift with the arterial compliance/stiffness factor $S \in [0, 1]$:
   - $t_{\text{dia}} = (\text{dicrotic\_fraction} - 0.10 \cdot S) \cdot T$
   - $A_{\text{dia}} = (0.42 + 0.08 \cdot S) \cdot 0.95 \cdot \text{amplitude\_scale}$
   - $\sigma_{\text{dia,rise}} = 0.055 \cdot T$
   - $\sigma_{\text{dia,fall}} = 0.16 \cdot T$

3. **Boundary Correction** $\text{Correction}(t)$ is a linear drift function subtracting the boundary offsets at the start ($t=0$) and end ($t=T$) of the beat cycle to ensure seamless alignment:
   $$\text{Correction}(t) = V_0 + (V_T - V_0) \cdot \frac{t}{T}$$
   where $V_0 = P_{\text{sys}}(0) + P_{\text{dia}}(0)$ and $V_T = P_{\text{sys}}(T) + P_{\text{dia}}(T)$.

**Respiratory Modulation:**
$$\text{PPG}(t) = \text{PPG}_{\text{beats}}(t) \cdot (1 + m \cdot \sin(2\pi f_{\text{resp}} t)) + 0.08 \, m \cdot \cos(2\pi f_{\text{resp}} t)$$

with $m$ = `resp_modulation` and $f_{\text{resp}}$ = `resp_rate`. The result is centred and scaled to unit RMS.

**Derivatives:**
1. **Velocity Plethysmogram (VPG)**: First derivative representing blood flow velocity:
   $$\text{VPG}(t) = \frac{d\text{PPG}(t)}{dt}$$
2. **Acceleration Plethysmogram (APG)**: Second derivative representing blood flow acceleration, useful for vascular age and compliance evaluation:
   $$\text{APG}(t) = \frac{d^2\text{PPG}(t)}{dt^2}$$

---

### 14.5 EDA: SCL-SCR Two-Component Model

**Physical basis:**  
EDA reflects eccrine sweat gland activity controlled by the sympathetic nervous system. It has two components: slow tonic baseline (SCL) and rapid phasic responses (SCR) to arousing stimuli.

**Mathematical model:**

```
EDA(t) = SCL(t) + SCR(t)

SCL(t) = A_scl + r(t) + drift_rate · t        # r(t): smooth random walk with a spread of 15%

SCR(t) = Σ_k A_k · h(t - t_k)                 # One response per event
h(t) = c · (1 - exp(-t/τ_rise)) · exp(-t/τ_decay)   for t ≥ 0
```

The factor `c` normalizes the peak of the kernel `h` to 1. Event times `t_k` come from a Poisson process with rate `event_rate_hz`, amplitudes `A_k` from a log-normal distribution with a median of 0.5 μS. The time constants `scr_rise_s` and `scr_decay_s` vary by ±20% between responses. `drift_type` selects the course of the tonic level: `'random_walk'`, `'linear'`, `'sinusoidal'` or `'constant'`.

---

### 14.6 Respiration: Harmonic Oscillator

**Physical basis:**  
Normal breathing (eupnea) produces a quasi-sinusoidal chest wall movement in which inspiration is shorter than expiration.

**Normal breathing** (`pattern='normal'`) is a sine with a phase-shifted second harmonic:

```
θ(t)    = 2π · f_resp · t + ψ(t)
Resp(t) = A · normalize( sin(θ(t)) + k · sin(2·θ(t) - π/2) )
```

- `A` = `amplitude`, the RMS value
- `k` = `harmonic_k`, which makes the breathing curve asymmetric
- `ψ(t)` = slow random phase drift (below 0.02 Hz) with the standard deviation `phase_noise_std` in rad

**Other patterns** (`'tachypnea'`, `'bradypnea'`, `'hyperventilation'`, `'hypoventilation'`, `'kussmaul'`, `'cheyne_stokes'`, `'biot'`, `'apnea'`) are rendered breath by breath with individual depth, duration and end-expiratory pause, plus a little measurement noise. The lung volume returns to the resting level after every breath, so breaths and apneas join without steps. In `'apnea'`, 15% of the cycles are pauses of 10–30 s and at least one breath follows every pause.

---

## 15. API Quick Reference

### Signal Generators

```python
# ECG
from biosignal_simulator import ECGGenerator, ECGConfig
gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, heart_rate=72, seed=42))
sig = gen.generate()         # np.ndarray (5000,)
t = gen.t                    # np.ndarray (5000,)

# EEG
from biosignal_simulator import EEGGenerator, EEGConfig
gen = EEGGenerator(EEGConfig(fs=256, duration_s=30, state='relaxed', n_channels=4, seed=42))
sig = gen.generate()         # np.ndarray (4, 7680)

# EMG
from biosignal_simulator import EMGGenerator, EMGConfig
gen = EMGGenerator(EMGConfig(fs=2000, duration_s=5, pathology='normal', seed=42))
sig = gen.generate()         # np.ndarray (10000,)

# PPG
from biosignal_simulator import PPGGenerator, PPGConfig
gen = PPGGenerator(PPGConfig(fs=100, duration_s=15, heart_rate=75, seed=42))
sig = gen.generate()         # np.ndarray (1500,)

# EDA
from biosignal_simulator import EDAGenerator, EDAConfig
gen = EDAGenerator(EDAConfig(fs=32, duration_s=60, event_rate_hz=0.2, seed=42))
sig = gen.generate()         # np.ndarray (1920,)

# Respiration
from biosignal_simulator import RespGenerator, RespConfig
gen = RespGenerator(RespConfig(fs=32, duration_s=60, resp_rate_hz=0.25, seed=42))
sig = gen.generate()         # np.ndarray (1920,)
```

### Noise Models

```python
from biosignal_simulator import (GaussianNoise, PinkNoise, BrownNoise, BlueNoise, VioletNoise,
                                 BaselineWander, PowerlineNoise, MotionArtifact,
                                 ElectrodeNoise, ImpulseNoise, QuantizationNoise,
                                 CrosstalkNoise, EMGArtifact, SensorDetachmentNoise,
                                 ElectrodeDisplacementNoise, LightLeakageNoise, PacketLossNoise)
from biosignal_simulator.core.config import GaussianNoiseConfig

model = GaussianNoise(GaussianNoiseConfig(std=0.05, seed=0))
model = GaussianNoise(std=0.05, seed=0)          # Same model without a configuration object
noise = model.generate(n_samples=1000, fs=500)   # np.ndarray (1000,)
```

### Complete Pipeline

```python
from biosignal_simulator import (SignalMixer, ECGGenerator, ECGConfig, RespGenerator, RespConfig,
                                 GaussianNoise, PowerlineNoise, save_record, load_record)

ecg = ECGGenerator(ECGConfig(fs=500, duration_s=10, seed=42))
breathing = RespGenerator(RespConfig(fs=500, duration_s=10, seed=43))

mixer = SignalMixer(
    signal_generator=ecg,
    noise_models=[GaussianNoise(seed=0), PowerlineNoise(f_line_hz=50.0, seed=1)],
    target_snr_db=20.0,                    # SNR of the sum of all noise: a number or a schedule
    composite_signals=[(breathing, 0.1)],
    metadata={"study_id": "001"}
)
rec = mixer.mix()                          # SignalRecord

print(rec.snr_db)
print(rec.clean.shape)
print(rec.quality_flags)

save_record(rec, "ecg.h5")                 # or .npz, .csv, .json, .mat, .edf, .hea
restored = load_record("ecg.h5")
```

### Metrics

```python
from biosignal_simulator.metrics.snr import compute_snr_wideband, compute_snr_segmental
from biosignal_simulator.metrics.distortion import compute_prd, compute_ssim_1d

snr = compute_snr_wideband(rec.clean, rec.noisy, fs=500)   # float (dB)
segs = compute_snr_segmental(rec.clean, rec.noisy, fs=500) # np.ndarray (dB per second)
prd = compute_prd(rec.clean, rec.noisy)                    # float (%)
ssim = compute_ssim_1d(rec.clean, rec.noisy)               # float, at most 1
```

---

## 16. Validation Against Clinical Norms

The default settings lie within the ranges that textbooks give for healthy adults at rest. This is a plausibility check of single parameters: the signals have **not** been validated clinically and must not be used to assess diagnostic performance without comparison with real recordings.

### ECG

| Parameter | Typical range | Simulator default |
|-----------|-------------|-------------------|
| Heart rate | 60–100 BPM | 75 BPM |
| PR interval | 120–200 ms | 160 ms |
| QRS duration | below 120 ms | 80 ms |
| QT interval | QTc below 450 ms (men), 460 ms (women) | 400 ms; QTc 447 ms at 75 BPM (Bazett) |
| P-wave in lead II | below 0.25 mV | 0.04 mV |
| R-wave in lead II | up to about 2 mV | 0.8 mV |
| T-wave in lead II | upright, smaller than the R-wave | 0.17 mV |
| Variability of the RR intervals (SDNN) | about 50 ms over 5 minutes | 50 ms |

The amplitudes of the other leads follow from the projection of the heart vector and are nominal. `p_amplitude`, `qrs_amplitude` and `t_amplitude` scale the sources (section 4.1).

### EEG

| Parameter | Typical value | Simulator |
|-----------|-------------|-----------|
| Alpha peak frequency | 8–13 Hz | 10 Hz (`alpha_peak_hz`) |
| Dominant rhythm, eyes closed | Alpha | Alpha in `relaxed`, 35 μV RMS |
| Sleep spindles | 11–16 Hz | In `n2_sleep` |
| Deep sleep | Delta waves above 75 μV | `n3_sleep`: dominant delta, 120 μV RMS |
| Absence seizure | 3-Hz spike-and-wave | In `absence` |

### EMG

| Parameter | Typical value | Simulator |
|-----------|-------------|-----------|
| Bandwidth of the surface EMG | below 500 Hz | 20–500 Hz (`fmin_hz`, `fmax_hz`) |
| Amplitude | Grows with the contraction | `amplitude_uv` (500 μV RMS) times `contraction_level` |
| Parkinsonian rest tremor | 4–6 Hz | 4–6 Hz in `parkinsons_tremor` |
| Muscle fatigue | Falling median frequency | Falls in `fatigue` |

---

## 17. Extending the Library

### Adding a Custom Signal Generator

```python
from biosignal_simulator.core.base import BaseSignal
from biosignal_simulator.core.config import ECGConfig
import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

@dataclass
class CustomSignalConfig:
    fs: float = 500.0
    duration_s: float = 10.0
    frequency_hz: float = 1.0
    amplitude: float = 1.0
    seed: Optional[int] = None
    
    def __post_init__(self):
        if self.fs <= 0:
            raise ValueError("fs must be positive")
        if self.frequency_hz <= 0 or self.frequency_hz >= self.fs / 2:
            raise ValueError("frequency_hz must be in (0, fs/2)")


class CustomSignalGenerator(BaseSignal):
    """
    Example custom generator: pure sinusoid.
    Registers automatically as 'customsignal' in the SignalRegistry.
    """
    
    def __init__(self, config: CustomSignalConfig):
        super().__init__(
            fs=config.fs,
            duration_s=config.duration_s,
            seed=config.seed
        )
        self.config = config
    
    def generate(self) -> np.ndarray:
        t = self.t
        signal = self.config.amplitude * np.sin(2 * np.pi * self.config.frequency_hz * t)
        return signal
    
    def validate_parameters(self) -> Tuple[bool, str]:
        if self.config.frequency_hz <= 0:
            return False, "frequency_hz must be positive"
        return True, ""


# Usage:
gen = CustomSignalGenerator(CustomSignalConfig(fs=500, frequency_hz=2.5, amplitude=0.8))
sig = gen.generate()
print(f"Generated custom signal: {sig.shape}")
```

### Adding a Custom Noise Model

```python
from biosignal_simulator.noise.base import BaseNoiseModel
import numpy as np
from typing import Optional

class HumNoise(BaseNoiseModel):
    """
    A custom "hum" noise model: a low-frequency sinusoidal interference.
    """
    
    def __init__(self, frequency_hz: float = 0.5, amplitude: float = 0.05,
                 seed: Optional[int] = None):
        super().__init__(seed=seed)
        self.frequency_hz = frequency_hz
        self.amplitude = amplitude
    
    def generate(self, n_samples: int, fs: float) -> np.ndarray:
        t = np.arange(n_samples, dtype=np.float64) / fs
        # Random phase for each realization
        phase = self.rng.uniform(0, 2 * np.pi)
        return self.amplitude * np.sin(2 * np.pi * self.frequency_hz * t + phase)


# Use with SignalMixer
hum = HumNoise(frequency_hz=0.5, amplitude=0.1, seed=0)
mixer = SignalMixer(gen, noise_models=[hum], target_snr_db=20.0)
rec = mixer.mix()
```

---

## 18. Testing

The library includes a test suite with more than 2,000 test cases, which runs on Windows and Linux with Python 3.10 to 3.14 before every release, and on macOS with the oldest and the newest of these versions. The tests also execute all examples of the README:

```bash
cd Biosim
pip install -e ".[dev]"

# Run all tests
pytest

# Run specific test modules
pytest tests/test_ecg.py tests/test_ecg_arrhythmia_exhaustive.py -v

# Run with coverage
pytest --cov=biosignal_simulator --cov-report=html
```

**Test modules:**

| Test modules | Coverage |
|-------------|---------|
| `test_signals*.py`, `test_ecg*.py`, `test_eeg*.py`, `test_emg*.py`, `test_ppg_eda_resp_exhaustive.py`, `test_pathologies_wearable.py` | Signal generators: shapes, spectra, rhythms, brain states, pathologies, breathing patterns |
| `test_noise*.py` | Noise and artifact models: statistics, spectra, edge cases |
| `test_composer*.py`, `test_integration.py` | Mixing, schedules, SNR control, complete pipeline |
| `test_core_abstractions.py`, `test_parameter_bounds.py`, `test_property.py` | Base classes, registry, configuration limits, invariants |
| `test_math*.py`, `test_metrics.py` | Filters, PSD estimators, SNR, distortion and spectral metrics |
| `test_validation*.py`, `test_visualization.py` | Signal checks and plots |
| `test_io*.py` | Round trips of all file formats, damaged files |
| `test_cli.py` | Command-line interface |
| `test_public_functions.py`, `test_options_and_limits.py` | All remaining functions and options, compared with theory; limits of every setting |
| `test_regressions_0_2_0.py`, `test_regressions_0_3_0.py` | The defects fixed in versions 0.2.0 and 0.3.0 |
| `test_readme.py` | The examples of the README, which must show every public function |

---

## 19. Contributing

Contributions are welcome! Please open an issue first to discuss the proposed change before submitting a pull request.

### Development Setup

```bash
git clone https://github.com/therajpoots/Biosim.git
cd Biosim
pip install -e ".[dev]"
pytest
```

### Contribution Guidelines

1. **New signal generator**: Must include a `*Config` dataclass with validated fields, `generate()` returning `np.ndarray`, and `validate_parameters()`.
2. **New noise model**: Must inherit from `BaseNoiseModel`, implement `generate(n_samples, fs)`.
3. **Tests**: New features need tests, bug fixes a regression test that fails without the fix.
4. **Documentation**: Add a docstring following the NumPy docstring standard and an entry in `CHANGELOG.md`.

---

## 20. References

1. **Dower, G.E., Machado, H.B. & Osborne, J.A.** (1980). On deriving the electrocardiogram from vectorcardiographic leads. *Clinical Cardiology*, 3(2):87–95.

2. **McSharry, P.E., et al.** (2003). A dynamical model for generating synthetic electrocardiogram signals. *IEEE Trans. Biomed. Eng.*, 50(3):289–294.

3. **Pan, J. & Tompkins, W.J.** (1985). A real-time QRS detection algorithm. *IEEE Trans. Biomed. Eng.*, 32(3):230–236.

4. **Clifford, G.D., Azuaje, F. & McSharry, P.E.** (2006). *Advanced Methods and Tools for ECG Data Analysis*. Artech House.

5. **Macfarlane, P.W., et al.** (2010). *Comprehensive Electrocardiology* (2nd ed.). Springer.

6. **Nunez, P.L. & Srinivasan, R.** (2006). *Electric Fields of the Brain: The Neurophysics of EEG* (2nd ed.). Oxford University Press.

7. **Buzsaki, G.** (2006). *Rhythms of the Brain*. Oxford University Press.

8. **De Luca, C.J.** (1997). The use of surface electromyography in biomechanics. *J. Appl. Biomech.*, 13(2):135–163.

9. **Farina, D., et al.** (2014). The extraction of neural information from the surface EMG for the control of upper-limb prostheses: emerging avenues and challenges. *IEEE Trans. Neural Syst. Rehabil. Eng.*, 22(4):797–809.

10. **Allen, J.** (2007). Photoplethysmography and its application in clinical physiological measurement. *Physiol. Meas.*, 28(3):R1–R39.

11. **Boucsein, W.** (2012). *Electrodermal Activity* (2nd ed.). Springer.

12. **Benedek, M. & Kaernbach, C.** (2010). A continuous measure of phasic electrodermal activity. *J. Neurosci. Methods*, 190(1):80–91.

13. **Wang, Z., et al.** (2004). Image quality assessment: from error visibility to structural similarity. *IEEE Trans. Image Process.*, 13(4):600–612.

14. **Tateno, K. & Glass, L.** (2001). Automatic detection of atrial fibrillation using the coefficient of variation and density histograms of RR and ΔRR intervals. *Med. Biol. Eng. Comput.*, 39(6):664–671.

---

*Generated with BioSignal Simulator — [GitHub](https://github.com/therajpoots/Biosim) | [PyPI](https://pypi.org/project/biosignal-simulator/)*
