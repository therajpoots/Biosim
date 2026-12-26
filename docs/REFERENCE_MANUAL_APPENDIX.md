---

# Appendix A — Code Examples

All examples run as they are; the outputs shown were produced with version 0.2.0.

## A.1 Complete 12-Lead ECG Workflow

This end-to-end example covers configuration → generation → noise → quality assessment → export.

```python
"""
Generate a 30-second 12-lead ECG at 500 Hz with typical recording artifacts,
compute signal quality metrics and export the record to an EDF file.
"""
import numpy as np

from biosignal_simulator import (
    ECGGenerator, ECGConfig,
    GaussianNoise, BaselineWander, PowerlineNoise, MotionArtifact,
    SignalMixer, save_record
)
from biosignal_simulator.core.config import (
    GaussianNoiseConfig, BaselineWanderConfig,
    PowerlineNoiseConfig, MotionArtifactConfig
)
from biosignal_simulator.metrics.snr import compute_snr_wideband, compute_snr_segmental
from biosignal_simulator.metrics.distortion import compute_prd, compute_ssim_1d

# ─── 1. ECG generator ────────────────────────────────────────────────────────
gen = ECGGenerator(ECGConfig(
    fs=500,                        # Sampling rate in Hz
    duration_s=30,
    heart_rate=72,
    hr_variability_std=0.06,       # RR intervals vary by 60 ms
    lead_type='12lead',
    rhythm_type='normal',
    seed=42
))

# ─── 2. Noise models ─────────────────────────────────────────────────────────
noise_models = [
    GaussianNoise(GaussianNoiseConfig(std=0.005, seed=100)),       # Amplifier noise
    BaselineWander(BaselineWanderConfig(                           # Breathing, electrode drift
        amplitude=0.15,
        f_resp_hz=0.25,            # 15 breaths/min
        resp_fraction=0.65,
        drift_fraction=0.25,
        trend_fraction=0.10,
        seed=101
    )),
    PowerlineNoise(PowerlineNoiseConfig(                           # 50 Hz and two harmonics
        f_line_hz=50.0, n_harmonics=3, amplitude=0.02, seed=102
    )),
    MotionArtifact(MotionArtifactConfig(                           # Slow movements
        lf_amplitude=0.08, lf_fmin_hz=0.1, lf_fmax_hz=5.0, seed=103
    )),
]

# ─── 3. Mix signal and noise at a target SNR ─────────────────────────────────
rec = SignalMixer(
    signal_generator=gen,
    noise_models=noise_models,
    target_snr_db=25.0,
    metadata={"scenario": "resting ECG, chest patch"}
).mix()
print(f"Record: {rec.n_channels} leads, {rec.duration_s:.0f} s at {rec.fs:.0f} Hz")
print(f"SNR of the record: {rec.snr_db:.2f} dB")

# ─── 4. Quality of lead II ───────────────────────────────────────────────────
clean, noisy = rec.clean[1], rec.noisy[1]
segments = compute_snr_segmental(clean, noisy, rec.fs, segment_s=5.0)
print("Lead II:")
print(f"  Wideband SNR:       {compute_snr_wideband(clean, noisy, rec.fs):.2f} dB")
print(f"  SNR per 5 seconds:  {np.mean(segments):.2f} dB ± {np.std(segments):.2f}")
print(f"  PRD:                {compute_prd(clean, noisy):.2f} %")
print(f"  SSIM:               {compute_ssim_1d(clean, noisy):.4f}")
print("Quality flags:")
for flag, raised in rec.quality_flags.items():
    print(f"  {flag:<20}: {'raised' if raised else 'ok'}")

# ─── 5. Export ───────────────────────────────────────────────────────────────
save_record(rec, "ecg_12lead_30s.edf")
print("Saved: ecg_12lead_30s.edf")
```

**Output:**
```
Record: 12 leads, 30 s at 500 Hz
SNR of the record: 25.00 dB
Lead II:
  Wideband SNR:       28.58 dB
  SNR per 5 seconds:  28.98 dB ± 2.08
  PRD:                3.73 %
  SSIM:               0.9868
Quality flags:
  has_nan             : ok
  has_inf             : ok
  is_clipped          : ok
  has_dc_offset       : ok
  too_noisy           : ok
  is_flatline         : ok
  has_high_kurtosis   : ok
Saved: ecg_12lead_30s.edf
```

---

## A.2 EEG Sleep Stage Dataset

Generate a balanced 4-class EEG dataset for testing a classification pipeline. The classes differ in the way the simulator defines them; a classifier trained on them is not validated for real sleep recordings.

```python
"""
Generate a balanced EEG dataset with four sleep stages, 5 channels and 30 s per epoch.
"""
import numpy as np
import h5py
from biosignal_simulator import EEGGenerator, EEGConfig
from biosignal_simulator import GaussianNoise, ElectrodeNoise, SignalMixer
from biosignal_simulator.core.config import GaussianNoiseConfig, ElectrodeNoiseConfig

CHANNELS = ['Fz', 'Cz', 'Pz', 'O1', 'O2']
SPATIAL_CORRELATION = [
    [1.00, 0.78, 0.62, 0.41, 0.33],
    [0.78, 1.00, 0.73, 0.55, 0.44],
    [0.62, 0.73, 1.00, 0.68, 0.58],
    [0.41, 0.55, 0.68, 1.00, 0.75],
    [0.33, 0.44, 0.58, 0.75, 1.00],
]
CLASSES = {'Wake': 'relaxed', 'N1': 'n1_sleep', 'N2': 'n2_sleep', 'N3': 'n3_sleep'}
N_TRIALS = 5      # Epochs per class; use more for training
FS = 256          # Hz
DURATION = 30.0   # Seconds per epoch

epochs, labels = [], []
for label, state in enumerate(CLASSES.values()):
    for trial in range(N_TRIALS):
        seed = 1000 * label + 10 * trial     # Different for every epoch and noise model

        # Without further settings, spectrum and amplitude follow the profile of the state
        gen = EEGGenerator(EEGConfig(
            fs=FS,
            duration_s=DURATION,
            state=state,
            n_channels=len(CHANNELS),
            corr_matrix=SPATIAL_CORRELATION,
            alpha_peak_hz=np.random.default_rng(seed).uniform(9.0, 11.0),
            seed=seed
        ))

        # Amplifier noise and unstable electrode contact, here in the unit of the EEG (μV)
        noises = [
            GaussianNoise(GaussianNoiseConfig(std=0.5, seed=seed + 1)),
            ElectrodeNoise(
                ElectrodeNoiseConfig(popcorn_amplitude=0.3, popcorn_rate_hz=2.0, seed=seed + 2),
                initial_polarization_mv=0.0
            ),
        ]
        rec = SignalMixer(gen, noises, target_snr_db=30.0).mix()
        epochs.append(rec.noisy)             # Shape (5, 7680)
        labels.append(label)

X = np.array(epochs, dtype=np.float32)
y = np.array(labels, dtype=np.int32)

print(f"Dataset: {X.shape}, labels: {y.shape}, epochs per class: {np.bincount(y)}")
for label, name in enumerate(CLASSES):
    print(f"  {name:<5} mean RMS value: {X[y == label].std(axis=-1).mean():6.1f} μV")

with h5py.File("sleep_eeg_dataset.h5", 'w') as f:
    f.create_dataset('X', data=X, compression='gzip', compression_opts=4)
    f.create_dataset('y', data=y)
    f.attrs['fs'] = FS
    f.attrs['channel_names'] = CHANNELS
    f.attrs['class_names'] = list(CLASSES)
```

**Output:**
```
Dataset: (20, 5, 7680), labels: (20,), epochs per class: [5 5 5 5]
  Wake  mean RMS value:   35.0 μV
  N1    mean RMS value:   50.9 μV
  N2    mean RMS value:   65.7 μV
  N3    mean RMS value:  120.5 μV
```

---

## A.3 EMG Fatigue

During a sustained contraction the median frequency of the surface EMG falls because the muscle fibre conduction velocity decreases. `pathology='fatigue'` models this together with a falling amplitude:

```python
import numpy as np
from biosignal_simulator import EMGGenerator, EMGConfig
from biosignal_simulator.metrics.spectral import compute_median_frequency

FS = 2000          # Hz
DURATION = 60.0    # Seconds

emg = EMGGenerator(EMGConfig(
    fs=FS,
    duration_s=DURATION,
    envelope_type='constant',
    amplitude_uv=500.0,
    pathology='fatigue',
    seed=42
)).generate()

print(f"{'Time (s)':<10} {'RMS (μV)':<10} {'Median frequency (Hz)'}")
window = 5 * FS
for start in range(0, len(emg), 2 * window):
    segment = emg[start:start + window]
    rms = np.sqrt(np.mean(segment**2))
    mdf = compute_median_frequency(segment, fs=FS)
    print(f"{start / FS:2.0f}-{(start + window) / FS:<6.0f} {rms:<10.1f} {mdf:.1f}")
```

**Output:**
```
Time (s)   RMS (μV)   Median frequency (Hz)
 0-5      316.8      100.0
10-15     180.2      92.4
20-25     159.7      89.9
30-35     159.8      78.2
40-45     159.8      74.9
50-55     160.9      64.9
```

---

## A.4 Comparison of Noise Models

Compare the effect of different noise models on the same ECG:

```python
from biosignal_simulator import (ECGGenerator, ECGConfig, SignalMixer,
                                 GaussianNoise, BaselineWander, PowerlineNoise,
                                 MotionArtifact, ElectrodeNoise, ImpulseNoise)
from biosignal_simulator.metrics.distortion import compute_prd, compute_ssim_1d

# (noise models, target SNR); None keeps the amplitudes of the noise models
scenarios = {
    "AWGN, 30 dB": ([GaussianNoise(seed=0)], 30.0),
    "AWGN, 20 dB": ([GaussianNoise(seed=0)], 20.0),
    "AWGN, 10 dB": ([GaussianNoise(seed=0)], 10.0),
    "Baseline wander": ([BaselineWander(amplitude=0.05, seed=1)], None),
    "Powerline 50 Hz": ([PowerlineNoise(f_line_hz=50.0, amplitude=0.01, seed=2)], None),
    "Motion artifact": ([MotionArtifact(lf_amplitude=0.05, seed=3)], None),
    "Electrode noise": ([ElectrodeNoise(popcorn_amplitude=0.02, initial_polarization_mv=0.1, seed=4)], None),
    "Impulse spikes": ([ImpulseNoise(rate_hz=3.0, amplitude_scale=0.2, seed=5)], None),
    "Resting recording": ([
        BaselineWander(amplitude=0.12, seed=1),
        PowerlineNoise(f_line_hz=50.0, amplitude=0.02, seed=2),
        GaussianNoise(std=0.01, seed=0)
    ], 25.0),
    "Ambulatory recording": ([
        MotionArtifact(lf_amplitude=0.2, enable_impacts=True, seed=3),
        GaussianNoise(std=0.01, seed=0)
    ], 12.0),
}

print(f"{'Scenario':<22} {'SNR (dB)':<10} {'PRD (%)':<10} {'SSIM'}")
for name, (noise_models, target_snr) in scenarios.items():
    gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, heart_rate=72, seed=42))
    rec = SignalMixer(gen, noise_models, target_snr_db=target_snr).mix()
    prd = compute_prd(rec.clean, rec.noisy)
    ssim = compute_ssim_1d(rec.clean, rec.noisy)
    print(f"{name:<22} {rec.snr_db:<10.2f} {prd:<10.2f} {ssim:.4f}")
```

**Output:**
```
Scenario               SNR (dB)   PRD (%)    SSIM
AWGN, 30 dB            30.00      3.16       0.9856
AWGN, 20 dB            20.00      10.00      0.8749
AWGN, 10 dB            10.00      31.62      0.4414
Baseline wander        7.16       43.84      0.4370
Powerline 50 Hz        21.14      8.77       0.8988
Motion artifact        7.16       43.84      0.4759
Electrode noise        7.53       42.04      0.3977
Impulse spikes         9.71       32.71      0.9409
Resting recording      25.00      5.62       0.9709
Ambulatory recording   12.00      25.12      0.7036
```

The PRD depends on the SNR alone. The SSIM also reflects how the noise is distributed: impulse spikes and white noise at 10 dB have nearly the same SNR, but the spikes leave most of the signal untouched.

---

## A.5 Dataset Generation from a YAML File

```yaml
# dataset_config.yaml
dataset:
  name: "ecg-rhythms"
  description: "9-class synthetic ECG rhythm dataset"

recordings:
  fs: 500
  duration_s: 10
  n_trials_per_class: 200

classes:
  - name: Normal
    rhythm_type: normal
    heart_rate: [55, 100]        # Range: sampled uniformly

  - name: Bradycardia
    rhythm_type: bradycardia
    heart_rate: [40, 50]

  - name: Tachycardia
    rhythm_type: tachycardia
    heart_rate: [110, 180]

  - name: AFib
    rhythm_type: afib
    heart_rate: [60, 100]

  - name: PVC
    rhythm_type: pvc
    heart_rate: [60, 100]

  - name: RBBB
    rhythm_type: rbbb
    qrs_width: [0.13, 0.16]

  - name: LBBB
    rhythm_type: lbbb
    qrs_width: [0.14, 0.18]

  - name: STEMI
    rhythm_type: stemi
    st_elevation: [0.15, 0.5]

  - name: Ischemia
    rhythm_type: ischemia
    st_elevation: [-0.3, -0.05]

noise:
  target_snr_db: [15, 35]       # Random SNR between 15 and 35 dB
  models:
    - type: gaussian
      std: 0.01
    - type: baseline_wander
      amplitude: 0.1
    - type: powerline
      f_line_hz: 50.0
      amplitude: 0.02
```

```python
import yaml
import numpy as np
from biosignal_simulator import ECGGenerator, ECGConfig, SignalMixer
from biosignal_simulator import GaussianNoise, BaselineWander, PowerlineNoise

NOISE_MODELS = {
    'gaussian': GaussianNoise,
    'baseline_wander': BaselineWander,
    'powerline': PowerlineNoise,
}

def generate_dataset_from_yaml(config_path: str):
    """Generate a dataset from a YAML specification."""
    with open(config_path, encoding='utf-8') as f:
        spec = yaml.safe_load(f)

    rng = np.random.default_rng(0)
    X_all, y_all = [], []

    for class_idx, class_spec in enumerate(spec['classes']):
        for trial in range(spec['recordings']['n_trials_per_class']):
            trial_seed = 10 * (class_idx * 10000 + trial)

            # Sample every parameter that is given as a range
            params = {
                key: float(rng.uniform(*value)) if isinstance(value, list) else value
                for key, value in class_spec.items() if key != 'name'
            }
            gen = ECGGenerator(ECGConfig(
                fs=spec['recordings']['fs'],
                duration_s=spec['recordings']['duration_s'],
                seed=trial_seed,
                **params
            ))

            noises = []
            for number, settings in enumerate(spec['noise']['models'], start=1):
                settings = dict(settings)
                model_class = NOISE_MODELS[settings.pop('type')]
                noises.append(model_class(seed=trial_seed + number, **settings))

            target_snr = float(rng.uniform(*spec['noise']['target_snr_db']))
            rec = SignalMixer(gen, noises, target_snr_db=target_snr).mix()

            X_all.append(rec.noisy)
            y_all.append(class_idx)

    return np.array(X_all, dtype=np.float32), np.array(y_all, dtype=np.int32)

# X, y = generate_dataset_from_yaml("dataset_config.yaml")   # X.shape: (1800, 5000)
```

The command `biosignal-sim generate --config` reads YAML files of single records, see section 12 of the manual.

---

## A.6 Wearable Patch Simulation

Simulate a wrist-worn PPG and EDA patch with environmental noise:

```python
"""
Simultaneous PPG and EDA of a wearable with motion artifacts, ambient light
and wireless packet loss.
"""
import numpy as np
from biosignal_simulator import PPGGenerator, PPGConfig, EDAGenerator, EDAConfig
from biosignal_simulator import (GaussianNoise, MotionArtifact, LightLeakageNoise,
                                 PacketLossNoise, SignalMixer)

# ─── PPG channel ─────────────────────────────────────────────────────────────
ppg_gen = PPGGenerator(PPGConfig(fs=250, duration_s=120, heart_rate=75, resp_rate=0.25, seed=42))

walking = MotionArtifact(
    lf_amplitude=0.35,
    lf_fmax_hz=5.0,
    enable_impacts=True,
    impact_rate_hz=0.5,          # An impact every 2 s
    impact_amplitude=0.8,
    impact_decay_s=0.3,
    seed=100
)
amplifier = GaussianNoise(std=0.005, seed=102)
ppg_rec = SignalMixer(ppg_gen, [walking, amplifier], target_snr_db=20.0).mix()

# Room light that leaks into the sensor; apply() returns the noisy signal and the noise
room_light = LightLeakageNoise(
    leakage_amplitude=0.12,      # Slow part, modulated by breathing
    modulation_frequency_hz=0.25,
    f_line_hz=50.0,              # Lamps flicker at 100 Hz
    harmonic_leakage=0.06,
    seed=101
)
ppg_with_light, _ = room_light.apply(ppg_rec.noisy, ppg_rec.fs)

# 5% of the samples are lost in bursts of 80 ms; the last value is held
packet_loss = PacketLossNoise(loss_rate=0.05, burst_length_samples=20, interpolation_mode='hold', seed=103)
ppg_received, _ = packet_loss.apply(ppg_with_light, ppg_rec.fs)

error = ppg_received - ppg_rec.clean
print(f"PPG: SNR {ppg_rec.snr_db:.1f} dB with motion and amplifier noise, "
      f"{10 * np.log10(np.mean(ppg_rec.clean**2) / np.mean(error**2)):.1f} dB as received")

# ─── EDA channel ─────────────────────────────────────────────────────────────
eda_gen = EDAGenerator(EDAConfig(
    fs=32, duration_s=120, scl_amplitude_us=12.0, scl_drift_rate=0.01, event_rate_hz=0.15, seed=43
))
eda_noises = [MotionArtifact(lf_amplitude=0.03, lf_fmax_hz=2.0, seed=104), GaussianNoise(std=0.01, seed=105)]
eda_rec = SignalMixer(eda_gen, eda_noises).mix()      # Without a target SNR: amplitudes in μS
print(f"EDA: mean level {eda_rec.noisy.mean():.1f} μS, noise {np.std(eda_rec.noisy - eda_rec.clean):.3f} μS RMS")
```

**Output:**
```
PPG: SNR 20.0 dB with motion and amplifier noise, 13.8 dB as received
EDA: mean level 13.0 μS, noise 0.032 μS RMS
```

---

## A.7 Benchmark for ST-Elevation Detectors

Records with and without ST elevation at several noise levels. All SNR levels of a trial share the same clean signal, so differences between them come from the noise alone:

```python
import numpy as np
from biosignal_simulator import ECGGenerator, ECGConfig, SignalMixer
from biosignal_simulator import GaussianNoise, BaselineWander, PowerlineNoise

N_PER_CLASS = 10                       # Trials per class; use more for a benchmark
SNR_LEVELS = [5, 10, 15, 20, 25]       # dB
CLASSES = [
    ('Normal', 'normal', (0.0, 0.02)),
    ('ST elevation', 'stemi', (0.15, 0.50)),   # ST shift of the heart vector in mV
]

rng = np.random.default_rng(42)
dataset = {snr: {'X': [], 'y': [], 'error': []} for snr in SNR_LEVELS}

for label, (name, rhythm, st_range) in enumerate(CLASSES):
    for trial in range(N_PER_CLASS):
        seed = 100000 * label + 10 * trial
        gen = ECGGenerator(ECGConfig(
            fs=500, duration_s=10,
            heart_rate=float(rng.uniform(55, 95)),
            rhythm_type=rhythm,
            st_elevation=float(rng.uniform(*st_range)),
            lead_name='II',
            seed=seed
        ))
        noises = [
            GaussianNoise(std=0.01, seed=seed + 1),
            BaselineWander(amplitude=0.08, seed=seed + 2),
            PowerlineNoise(f_line_hz=50.0, amplitude=0.02, seed=seed + 3),
        ]
        for snr in SNR_LEVELS:
            rec = SignalMixer(gen, noises, target_snr_db=float(snr)).mix()
            dataset[snr]['X'].append(rec.noisy)
            dataset[snr]['y'].append(label)
            dataset[snr]['error'].append(abs(rec.snr_db - snr))

print(f"{'SNR (dB)':<10} {'Records':<10} {'Normal':<10} {'Elevated':<10} {'Largest SNR error (dB)'}")
for snr, data in dataset.items():
    y = np.array(data['y'])
    print(f"{snr:<10} {len(y):<10} {np.sum(y == 0):<10} {np.sum(y == 1):<10} {max(data['error']):.1e}")
```

**Output:**
```
SNR (dB)   Records    Normal     Elevated   Largest SNR error (dB)
5          20         10         10         1.8e-15
10         20         10         10         1.8e-15
15         20         10         10         1.8e-15
20         20         10         10         3.6e-15
25         20         10         10         0.0e+00
```

---

## A.8 Heart Rate Variability

Check the variability measured from detected beats against the configured one:

```python
import numpy as np
from biosignal_simulator import ECGGenerator, ECGConfig

print(f"{'Configured (ms)':<17} {'Mean HR (BPM)':<15} {'SDNN (ms)':<11} {'RMSSD (ms)':<12} {'pNN50 (%)'}")
for std_s in [0.015, 0.03, 0.06, 0.10]:
    gen = ECGGenerator(ECGConfig(fs=500, duration_s=300, heart_rate=70, hr_variability_std=std_s, seed=1))
    gen.generate()
    hrv = gen.compute_hrv()            # Detects the beats of the current realisation
    print(f"{1000 * std_s:<17.0f} {hrv['mean_hr_bpm']:<15.1f} {hrv['sdnn_ms']:<11.1f} "
          f"{hrv['rmssd_ms']:<12.1f} {hrv['pnn50']:.1f}")
```

**Output:**
```
Configured (ms)   Mean HR (BPM)   SDNN (ms)   RMSSD (ms)   pNN50 (%)
15                70.1            13.7        20.8         2.0
30                70.3            27.3        41.4         18.9
60                70.6            54.6        82.4         51.3
100               71.0            90.7        137.3        70.0
```

Successive RR intervals are independent of each other. RMSSD is therefore about √2 times SDNN, while in healthy subjects at rest it is usually smaller than SDNN, and the power spectrum of the RR intervals has no distinct LF and HF components.

---

# Appendix B — Configuration Parameter Reference Tables

## B.1 ECGConfig Parameter Ranges

| Parameter | Type | Default | Min | Max | Meaning |
|-----------|------|---------|-----|-----|-----------------|
| `fs` | float | 500.0 | 50.0 | 5000.0 | Sampling frequency (Hz) |
| `duration_s` | float | 10.0 | > 0 | – | Recording duration (s) |
| `heart_rate` | float | 75.0 | 40.0 | 200.0 | Heart rate (BPM) |
| `hr_variability_std` | float | 0.05 | 0.0 | 0.5 | Standard deviation of the RR intervals (s) |
| `p_amplitude` | float | 0.15 | 0.0 | 2.0 | P-wave source amplitude (mV) |
| `qrs_amplitude` | float | 1.0 | 0.3 | 3.0 | QRS source amplitude (mV) |
| `t_amplitude` | float | 0.35 | 0.0 | 2.0 | T-wave source amplitude (mV) |
| `qrs_width` | float | 0.08 | 0.03 | 0.25 | QRS duration (s) |
| `pr_interval` | float | 0.16 | 0.08 | 0.40 | PR interval (s) |
| `st_elevation` | float | 0.0 | -2.0 | 2.0 | ST shift of the heart vector (mV) |

The source amplitudes scale the heart vector; the deflections in a lead are smaller (section 4.1 of the manual).

## B.2 EEG Brain State Profiles

Relative band weights, share of the 1/f background and RMS amplitude of every state (`signals.eeg.BRAIN_STATE_PROFILES`). The strongest band is printed in bold. `EEGConfig.band_powers`, `background_1f_power` and `amplitude_uv` replace the values of the profile.

| State | infraslow 0.01–0.5 Hz | delta 0.5–4 Hz | theta 4–8 Hz | alpha 8–13 Hz | beta 13–30 Hz | gamma 30–80 Hz | high gamma 80–120 Hz | 1/f share | RMS (μV) |
|---|---|---|---|---|---|---|---|---|---|
| `active` | 0.05 | 0.10 | 0.10 | 0.20 | **0.70** | 0.45 | 0.15 | 0.20 | 15 |
| `relaxed` | 0.10 | 0.10 | 0.15 | **1.00** | 0.30 | 0.10 | 0.05 | 0.30 | 35 |
| `n1_sleep` | 0.15 | 0.20 | **0.80** | 0.35 | 0.10 | 0.05 | 0.02 | 0.35 | 50 |
| `n2_sleep` | 0.15 | 0.40 | **1.00** | 0.05 | 0.10 | 0.02 | 0.01 | 0.40 | 65 |
| `n3_sleep` | 0.20 | **1.50** | 0.20 | 0.02 | 0.05 | 0.01 | 0.00 | 0.20 | 120 |
| `rem_sleep` | 0.10 | 0.10 | **0.60** | 0.30 | 0.50 | 0.25 | 0.10 | 0.25 | 20 |
| `tonic_clonic` | 0.05 | 0.30 | 0.30 | **0.70** | 0.40 | 0.15 | 0.10 | 0.30 | 45 |
| `absence` | 0.05 | 0.20 | 0.25 | **0.50** | 0.20 | 0.08 | 0.05 | 0.25 | 40 |
| `focal_seizure` | 0.10 | 0.25 | 0.35 | **0.45** | 0.30 | 0.20 | 0.15 | 0.25 | 40 |
| `epileptiform_spikes` | 0.05 | 0.25 | 0.30 | **0.70** | 0.35 | 0.15 | 0.08 | 0.25 | 40 |
| `anesthesia` | 0.30 | **1.20** | 0.40 | 0.80 | 0.10 | 0.05 | 0.01 | 0.30 | 80 |
| `burst_suppression` | 0.20 | **0.50** | 0.20 | 0.10 | 0.05 | 0.02 | 0.01 | 0.20 | 60 |

The seizure and sleep states add their characteristic patterns to this background (section 14.2 of the manual).

## B.3 EMG Motor Unit Parameters

Parameters of the intramuscular EMG for every `pathology` (`signals.emg.PATHOLOGY_PARAMS`); firing rate, amplitude and duration vary between the motor units. The surface EMG is described in section 14.3 of the manual.

| Pathology | Motor units | Firing rate (Hz) | Amplitude factor | MUAP duration (ms) | MUAP shape | Interval jitter | Decay time constant | Spontaneous activity |
|---|---|---|---|---|---|---|---|---|
| `normal` | 8 | 15 | 1.0 | 8.0 | triphasic | 12% | – | – |
| `neuropathic` | 4 | 6 | 5.0 | 20.0 | triphasic | 20% | – | fasciculations |
| `myopathic` | 12 | 25 | 0.3 | 4.0 | polyphasic | 15% | – | – |
| `als` | 3 | 5 | 4.5 | 22.0 | polyphasic | 30% | – | fibrillations, fasciculations |
| `myasthenia_gravis` | 7 | 18 | 1.0 | 7.5 | triphasic | 15% | 3.5 s | – |
| `parkinsons_tremor` | 6 | 14 | 1.0 | 8.0 | triphasic | 25% | – | – |
| `peripheral_neuropathy` | 4 | 8 | 3.5 | 16.0 | triphasic | 25% | – | fibrillations |
| `muscular_dystrophy` | 10 | 22 | 0.4 | 5.0 | complex polyphasic | 20% | 2.0 s | fibrillations |
| `lambert_eaton` | 6 | 20 | 0.5 | 7.0 | triphasic | 18% | 8.0 s | – |
| `fatigue` | 8 | 12 | 0.8 | 9.0 | triphasic | 18% | 5.0 s | – |

## B.4 Default Amplitudes of the Noise Models

RMS value of every noise model with its default settings, and the SNR it gives with the default ECG (lead II, 0.11 mV RMS) when `target_snr_db` is not used. The defaults are not tuned to a signal type: set the amplitude of the noise model or a target SNR.

| Noise Model | RMS value | SNR with the default ECG | Main frequency range |
|-------------|-----------------|------------------|----------------|
| `GaussianNoise` | 1.0 | -19 dB | All frequencies |
| `PinkNoise` | 1.0 | -19 dB | 1/f |
| `BaselineWander` | 0.1 | 1 dB | Below 1 Hz |
| `PowerlineNoise` | 0.05 | 7 dB | 50 Hz, 100 Hz, 150 Hz |
| `MotionArtifact` | 0.2 | -5 dB | 0.1–10 Hz |
| `ElectrodeNoise` | 5.8 | -34 dB | Settling of the 15 mV electrode potential |
| `ElectrodeNoise(initial_polarization_mv=0)` | 0.05 | 7 dB | Below 5 Hz (level changes) |
| `EMGArtifact` | 0.1 | 1 dB | Above 20 Hz |
| `ImpulseNoise` | about 0.2, varies widely | -13 to 7 dB | All frequencies (single samples) |
| `CrosstalkNoise` | 0.01 | 21 dB | Spectrum of an ECG |
| `QuantizationNoise` (12 bits, 5 mV range) | 0.0004 | 50 dB | All frequencies |

---

# Appendix C — Mathematical Reference

## C.1 Signal Quality Metrics Formulas

**Root Mean Square (RMS)**
```
RMS = sqrt( (1/N) · Σᵢ xᵢ² )
```

**Signal-to-Noise Ratio (SNR)**
```
SNR_dB = 10 · log₁₀( P_signal / P_noise )
       = 10 · log₁₀( Σ s²ᵢ / Σ nᵢ² )
```
where `s = clean`, `n = noisy - clean`.

**Percent Root-mean-square Difference (PRD)**
```
PRD (%) = 100 · sqrt( Σ (x_noisy - x_clean)² / Σ x_clean² )
        = 100 · 10^(-SNR_dB / 20)
```

**Structural Similarity Index (SSIM)**
```
SSIM(x, y) = (2μₓμᵧ + c₁)(2σₓᵧ + c₂) / ((μₓ² + μᵧ² + c₁)(σₓ² + σᵧ² + c₂))
```
averaged over sliding windows, where:
- μₓ, μᵧ = mean values
- σₓ², σᵧ² = variances
- σₓᵧ = covariance
- c₁ = (0.01·L)², c₂ = (0.03·L)², L = range of the clean signal

**Shannon Entropy**
```
H = -Σₖ p_k · log₂(p_k)
```
where p_k are the normalized histogram bin probabilities or the normalized power spectrum (spectral entropy).

**Crest Factor and Peak-to-Average Power Ratio (PAPR)**
```
CF = max(|x|) / RMS(x)
PAPR_dB = 10 · log₁₀( max(x²) / mean(x²) ) = 20 · log₁₀(CF)
```

## C.2 Timing of the ECG Waves

Positions of the waves of a normal beat with the default configuration, relative to the R-peak:

| Wave | Center | Standard deviation of the Gaussian | Depends on |
|-------|--------|----------|-----------|
| P | -150 ms | 18 ms | `pr_interval` (a longer PR interval moves the P-wave away from the QRS complex) |
| Q | -15 ms | 4 ms | `qrs_width` (width) |
| R | 0 ms | 9 ms | `qrs_width` (width) |
| S | +18 ms | 7 ms | `qrs_width` (position and width) |
| ST segment | from +38 ms to the T-wave peak | half sine | `st_elevation` |
| T | +300 ms | 38 ms | QT interval: 400 ms, shortened with the square root of the RR interval above 100 BPM |

## C.3 EEG Frequency Band Definitions

| Band | Range in this library | Associated with |
|------|----------------|-------------------|
| Infraslow | 0.01–0.5 Hz | Very slow cortical potentials |
| Delta (δ) | 0.5–4 Hz | Deep sleep |
| Theta (θ) | 4–8 Hz | Drowsiness, light sleep |
| Alpha (α) | 8–13 Hz | Relaxed wakefulness, eyes closed |
| Beta (β) | 13–30 Hz | Alertness, motor activity |
| Gamma (γ) | 30–80 Hz | Cognitive processing |
| High gamma | 80–150 Hz | Local neural firing |

The definitions vary slightly between publications.

## C.4 Johnson Thermal Noise

For electrode contact noise at body temperature:

```
V_noise_RMS = sqrt(4 · k_B · T · R · BW)
```

with the Boltzmann constant k_B = 1.381 × 10⁻²³ J/K, T = 310 K, the electrode impedance R and the bandwidth BW:

| Electrode impedance R | Bandwidth BW | V_noise |
|--------------|-----|---------|
| 2 kΩ | 500 Hz | 0.13 μV |
| 10 kΩ | 500 Hz | 0.29 μV |
| 50 kΩ | 500 Hz | 0.65 μV |

## C.5 ADC Quantization

| Resolution | Number of Levels | LSB (5 V range) | SQNR (theory) |
|----------------|-----------------|-----------------|---------------|
| 4-bit | 16 | 312.5 mV | 25.8 dB |
| 8-bit | 256 | 19.5 mV | 49.9 dB |
| 10-bit | 1,024 | 4.9 mV | 62.0 dB |
| 12-bit | 4,096 | 1.2 mV | 74.0 dB |
| 16-bit | 65,536 | 76.3 μV | 98.1 dB |
| 24-bit | 16,777,216 | 0.30 μV | 146.2 dB |

`SQNR = 6.02 × n_bits + 1.76 dB` holds for a sine wave that uses the full range. A smaller signal has a correspondingly lower SQNR.

---

# Appendix D — Frequently Asked Questions

**Q: How do I generate a signal with exactly the same noise realization every time?**

Set a `seed` on both the generator and the noise models:
```python
from biosignal_simulator import ECGGenerator, ECGConfig, GaussianNoise, SignalMixer

def make_record():
    gen = ECGGenerator(ECGConfig(fs=500, duration_s=10, heart_rate=72, seed=42))
    return SignalMixer(gen, [GaussianNoise(seed=100)], target_snr_db=15.0).mix()

first, second = make_record(), make_record()
assert (first.noisy == second.noisy).all()
```
A second `generate()` or `mix()` of the *same* objects continues their random streams. The generator keeps its current realisation, so the clean signal stays the same and only the noise is new; see section 13.4 of the manual.

**Q: What is the difference between `target_snr_db` in `SignalMixer` and the noise `std` parameter?**

- `std` sets the standard deviation of the noise without considering the signal amplitude.
- `target_snr_db` in `SignalMixer` scales the sum of all additive noise so that `10·log₁₀(P_sig/P_noise)` reaches the target, regardless of the signal amplitude. This is the recommended approach for benchmarking.

**Q: Can I use biosignal-simulator with PyTorch or TensorFlow?**

Yes — `generate()` returns standard NumPy arrays, which can be converted directly, e.g. with `torch.from_numpy(gen.generate())`.

**Q: How accurate is the 12-lead ECG compared to real recordings?**

It is a simplified model. The leads follow from one heart vector through the Dower matrix, so the relations between the limb leads hold exactly and the polarities are plausible. Every beat has the same shape, the amplitudes are nominal, and the differences between patients (body shape, electrode placement, disease) are not modeled. The library is meant for testing algorithms with known ground truth, not for clinical training or for the validation of diagnostic software.

**Q: How do I add respiratory sinus arrhythmia (RSA)?**

The ECG generator draws independent RR intervals and does not couple them to breathing. `RespGenerator` can create a breathing signal together with a matching series of RR intervals:
```python
from biosignal_simulator import RespGenerator, RespConfig

resp_gen = RespGenerator(RespConfig(fs=50, duration_s=60, resp_rate_hz=0.25, seed=42))
breathing, rr_intervals_s = resp_gen.generate_with_heartbeat_coupling(hr_bpm=72)
```

**Q: My configuration raises a `ValueError` — how do I debug it?**

The message lists all invalid settings with their allowed ranges:
```
ValueError: ECGConfig Validation Errors:
heart_rate must be between 40.0 and 200.0 bpm, got 220
qrs_width must be between 0.03 and 0.25 s, got 0.005
```

**Q: How do I add my own arrhythmia?**

Subclass `ECGGenerator` and build the sequence of beats yourself:
```python
from biosignal_simulator import ECGConfig
from biosignal_simulator.signals.ecg import BeatEvent, ECGGenerator

class BigeminyGenerator(ECGGenerator):
    """Every sinus beat is followed by a premature ventricular contraction."""

    def generate(self):
        beats = []
        r_time = 0.4
        while r_time < self.duration_s:
            beats.append(BeatEvent(r_time=r_time))
            beats.append(BeatEvent(r_time=r_time + 0.5, beat_type='pvc', has_p_wave=False, qrs_width=0.16))
            r_time += 1.6
        self.beat_events = beats
        vcg = self._build_vcg_from_events(beats, self.t)
        return self._select_output(vcg, self.dower_matrix @ vcg)

signal = BigeminyGenerator(ECGConfig(lead_type='12lead', seed=1)).generate()   # Shape (12, 5000)
```

**Q: Can biosignal-simulator generate signals in real time (streaming)?**

No, generators create complete records. To test a real-time algorithm, generate the record first and feed it in blocks:
```python
gen = ECGGenerator(ECGConfig(fs=500, duration_s=60, seed=42))
signal = gen.generate()
for start in range(0, len(signal), 50):       # 50 samples = 100 ms
    block = signal[start:start + 50]          # Pass the block to your algorithm here
```

**Q: How do I check that the noise was added correctly?**

`noisy - clean` is the noise. `compute_snr_wideband()` returns the achieved SNR:
```python
from biosignal_simulator.metrics.snr import compute_snr_wideband

record = make_record()
achieved_snr = compute_snr_wideband(record.clean, record.noisy, fs=500)
assert abs(achieved_snr - 15.0) < 0.01
```

**Q: What is the maximum signal duration?**

There is no limit apart from memory. One hour of ECG at 500 Hz takes about a second to compute and up to 260 MB of memory (530 MB for a mixed record with one noise model). Generate very long recordings in sections and save each one.

**Q: How many noise models can I stack?**

Any number. Models of the same class are kept apart as `GaussianNoise`, `GaussianNoise_1` and so on in `noise_components`.

---

# Appendix E — Version History

See [CHANGELOG.md](../CHANGELOG.md).

---

*© 2025 BioSignal Simulator Contributors. MIT License.*  
*Repository: [https://github.com/therajpoots/Biosim](https://github.com/therajpoots/Biosim)*  
*PyPI: [https://pypi.org/project/biosignal-simulator/](https://pypi.org/project/biosignal-simulator/)*
