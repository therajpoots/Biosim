# Changelog

All notable changes to `biosignal-simulator`. Version numbers follow [Semantic Versioning](https://semver.org/); before 1.0, a new minor version may change the generated signals.

## 0.3.0 – 2026-12-27

The README is now a tutorial with code, output and plots for every public function. Writing it brought further defects to light, which are fixed here.

**The same seed gives different signals than version 0.2.0** for the ECG rhythms `afib`, `lbbb` and `wpw`, PPG with `rhythm='afib'`, EEG, needle EMG of the conditions `myopathic` and `als`, and the breathing pattern `apnea`. Surface EMG with `fatigue` and `CrosstalkNoise` differ slightly. All other signals and noise models are unchanged.

### Changed

- Atrial fibrillation: the RR intervals have a coefficient of variation of 0.24, as measured in recordings (Tateno and Glass 2001). It was 0.65, and a fifth of the intervals was exactly 0.3 s, so that the pulse rate of a PPG at 75 BPM was measured as 61 BPM.
- Left bundle branch block: broad notched R-wave without Q and S in the lateral leads and an opposite T-wave, instead of a normal complex followed by a separate spike. WPW: the delta wave slurs the upstroke of the R-wave instead of preceding it.
- EEG: the alpha rhythm is a peak at `alpha_peak_hz`, 2 Hz wide at half of its power, instead of a flat band 4 Hz wide.
- `generate_muap_polyphasic()` produces the number of phases that is requested; 5 phases came out as 18. This makes the needle EMG of myopathy and ALS plausible.
- Breathing pattern `apnea`: 15% of the cycles are pauses of 10–30 s and at least one breath follows every pause. Pauses merged before, up to 152 s, and filled 72% of the record.
- `compute_snr_adaptive()` uses windows of 0.1 s and measures the noise around a straight line. For white noise on ECG, PPG, breathing and EMG bursts it is within 2 dB of the true SNR between 0 and 30 dB; it returned −3 to −14 dB before, whatever the true value was. The manual lists the signals and noise types for which it is not suitable.

### Added

- `vcg_loop_area()` accepts `'horizontal'` as another name for `'transverse'`.
- `docs/update_readme.py` runs all examples of the README and updates their outputs, their plots and the function index.
- 2,123 tests; new ones run every chapter of the README and check that it shows every public function.

### Fixed

- Filters had transients at the end of records that stop within a T-wave or QRS complex: a band-pass from 0.5 to 40 Hz changed such ECGs by up to 0.5 mV (error 5–10 dB below the signal, now at least 25 dB). The record is now continued with its mirror image and its trend, long enough for the filter to settle.
- `butter_notch()` left a third of the interference in the first and last 0.3 s. It now continues the mains wave in phase and removes it up to the edges.
- Skin conductance responses: slow waves of the tonic level and noise were counted as responses, 746 detections for 333 responses at rest, and 2,121 for 285 with 0.01 µS of noise. It is now 329 and 276.
- `measure_alpha_peak()` returned the highest single bin of the spectrum, which scattered by 0.8 Hz; it now finds the centre of the peak (0.1 Hz).
- Respiration features: small ripples were counted as breaths, so the variation of the depth came out as 10¹² and the mean depth too small for all patterns except normal breathing.
- Plots show the unit of the signal, and the weaker noise component is drawn on top of the stronger one. The table of a sweep over the SNR shows 0 dB as 0 instead of 1.9e-15.
- Documentation: levels of a `NoiseScheduler` are RMS values that replace the amplitude of the model; `step_std` of the random walk is the step per sample.

## 0.2.0 – 2026-12-26

Every module was reviewed and compared with its documentation, with reference implementations (SciPy, WFDB, MNE) and with the theory. The defects found are fixed and covered by regression tests.

**The same seed gives different signals than version 0.1.3** for most generators and noise models. Keep `biosignal-simulator==0.1.3` to reproduce earlier results, and state the version you used in publications.

### Results of version 0.1.3 to check

If you used one of these features, repeat the analysis with version 0.2.0:

- `PowerlineNoise`: in short records the interference was not at 50 or 60 Hz but at another frequency that changed with the seed, typically 27 Hz too low or too high in records of 10 s and 2 Hz in records of 20 s. The SNR was correct.
- `MotionArtifact`: a filter transient in the first 2 s held most of the power (86% in records of 10 s), so the rest of the record was much cleaner than the SNR suggested. The slow EEG bands, the tonic level of EDA and the phase of the breathing had weaker transients of the same kind, and the breathing component of `BaselineWander` hardly varied in rate and depth.
- Precordial ECG leads (V1–V6): the projection matrix did not match the published one. Lead II is unchanged for normal rhythms with the default QRS width.
- Time-varying SNR targets with more than one channel: the achieved SNR was wrong, e.g. 0 dB instead of 20 dB.
- EEG at sampling rates of 500 Hz and more: the first and the last second were up to five times too strong, and longer records or higher rates contained only NaN (e.g. 10 s at 1 kHz).
- WFDB files could not be read correctly by other software.

### Changed

- `EEGConfig`: `band_powers`, `background_1f_power` and `amplitude_uv` had no effect and are now used. They default to `None`, which selects the profile of the brain state.
- Settings passed as keywords next to a configuration object replace those of the object; they were ignored before.
- `generate()` always draws a new realisation, and `generate_cached()`, `detect_peaks()`, `to_record()`, `SignalMixer` and the feature functions use the signal that was returned last. They silently analysed another realisation before.
- `BaseSignal.resample()` removes frequencies above the new Nyquist frequency with every method and at every ratio of the rates.
- `compute_ssim_1d` derives its constants from the range of the signal, so the result does not depend on the unit.
- The median and spectral edge frequencies are interpolated within the spectrum instead of rounded to its grid (7.8 Hz for an EMG at 2 kHz).
- `validate_signal` evaluates EEG bands of 8–13, 13–30 and 30–80 Hz and EMG frequencies between 10 and 500 Hz.
- Command line: the default sampling rate depends on the signal type, and the exit code is 0 after success, 1 after an error and 2 for invalid arguments.
- CSV files of other software: the sampling rate follows from the time column.

### Added

- `save_record()` and `load_record()`, also as `SignalRecord.save()` and `SignalRecord.load()`, choose the format from the file extension.
- A noise model can have an SNR of its own: `SignalMixer(gen, [(GaussianNoise(), 20.0), BaselineWander()])`.
- New settings: `RespConfig.pattern`, `PPGConfig.rhythm` and `stiffness_factor`, `EDAConfig.drift_type`, `QuantizationNoiseConfig.saturate`. The first four existed in the code but could not be configured.
- `remove_baseline(method, signal=...)` corrects any signal, for example the noisy version of a generated one.
- `EMGGenerator.compute_features()`, like in the other generators.
- Schedules can be combined with numbers in any order and subtracted: `3 - 0.5 * ramp`.
- Command line: `--seed`, `--lead-type`, `--version`, an SNR per noise model (`--noise gaussian:25 motion:10`), sweeps over the SNR and over text values, and all file formats.
- Top-level imports of `DynamicSNRController`, all schedules, `validate_signal`, `sweep_config` and `ClinicalPresets`.
- Tests on Windows, Linux and macOS with Python 3.10 to 3.14, and with the oldest supported versions of the dependencies.

### Fixed

**Core**

- Narrow and low-frequency filters became inaccurate and then diverged at high sampling rates, from 500 Hz in the EEG generator; all filters use second-order sections now.
- Band powers depended on the sampling rate: narrow bands vanished between the bins of the spectrum above 500 Hz, and strong rhythms leaked into neighbouring bands.
- NaN, infinite and non-numeric settings are rejected with a clear message.
- The cubic-spline baseline removal did not follow the baseline, and the double-median filter bent it at the ends of the record.
- Records keep their target SNR and all parameters when they are saved, accept missing samples and do not share metadata with each other. Clean ECG and EDA signals no longer raise quality flags.

**Signals**

- ECG: premature beats came late instead of early; PP intervals were irregular in Wenckebach block; `st_elevation` had almost no effect; `qrs_width` acted twice on the R-wave and was ignored for bundle branch blocks and WPW; the fibrillatory waves of atrial fibrillation were the same 6 Hz tone in every record; bundle branch blocks had no typical late forces.
- ECG analysis: beats were missed in leads with a negative QRS complex, at high rates and in ventricular tachycardia; the QRS duration was the half-width of the R-wave; several helper functions raised an error.
- EEG: the states N1 sleep, REM sleep, focal seizure, anesthesia and burst suppression were rejected by `EEGConfig`; spectra of short records and spindles without a time axis raised an error.
- EMG: the upper band limit was not reached; the envelope and `contraction_level` had no effect on intramuscular recordings; the conditions `fatigue` and `lambert_eaton` and the envelopes `trapezoid` and `staircase` were rejected; the amplitude of the high-density array fell with the channel number.
- PPG: heart rates above 150 BPM were neither generated nor measured correctly.
- EDA: skin conductance responses were detected at their peak or on single noisy samples.
- Respiration: named patterns had steps between breaths; the measured rate was rounded to a coarse grid; a flat signal was not recognised as apnea.

**Noise**

- Pink noise had a wrong slope with `method='iir'`; combinations of `method` and exponent that are not supported now give a warning.
- Very short records (down to one sample) work with every model.
- Packet loss reaches the requested rate and mean burst length; cubic recovery stays bounded at gaps at the end of a record.
- Impulses at the end of a record no longer appear at the start of other channels.
- `CrosstalkNoise` raised an error at low sampling rates and ignored `source_config` given as a dictionary.
- `SignalMixer` stored the parameters of only one of several noise models of the same class, and applied only the last of several converters or packet-loss models.
- `QuantizationNoise` and `PacketLossNoise` accept the sampling rate in `apply()` like all other models. Noise shaping acts on the dither as well.

**Metrics, files, validation and plots**

- Narrowband SNR was dominated by filter transients (errors of about 2 dB), PRD of a zero reference is infinite instead of 0, total harmonic distortion works at high sampling rates.
- EDF files keep the last incomplete second, sampling rates that are not integers, and small amplitudes. WFDB headers follow the standard, and PhysioNet records can be imported.
- Validation works for several channels, gaps, low sampling rates, fast rhythms and 60 Hz interference. A flat line at the end of a record is found, the level of EDA is not reported as motion.
- The 12-lead plot made up missing leads from a single one; it now shows only leads that exist. Plots show the right units, and the fatigue plot no longer reports random changes.
- The interactive dashboard works on displays with scaling and offers a channel selector.
- Command line: `--hr` applies to PPG, output files get the extension that was given, misspelled YAML settings are reported, and the wizard writes all files next to the record.

**Tests**

- 2,062 tests execute every concrete function of the package and 96% of its statements (0.1.3: 1,443 tests, 71%).

**Documentation**

- All examples were executed, and the outputs shown are real. References that could not be verified were removed or corrected.

## 0.1.3 – 2026-06-04

- Version number increased to resolve a conflict of the PyPI upload. This is the version evaluated in the manuscript.

## 0.1.2 – 2026-06-03

- Added missing `scipy.signal` imports in the visualization module.
- Command line: fixed errors of the `plot` command, of unexpected settings and of the interactive wizard.
- New tests for the command line and the plots.
- The documentation uses the correct command name `biosignal-sim`.

## 0.1.1 – 2026-06-03

- Links in the README work on PyPI.
- Added `biosignal_simulator.__version__`.
- Added the notebook `demo.ipynb` for Google Colab.

## 0.1.0

- Initial release: generators for ECG, EEG, EMG, PPG, EDA and respiration, noise and wearable artifact models, `SignalMixer` with SNR control, metrics, file export, and command line.
