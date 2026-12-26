"""
Regression tests for the defects fixed in version 0.2.0.

Every test describes the correct behaviour and fails with version 0.1.3.
"""

import json
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import signal as sp_signal
from scipy import stats

import biosignal_simulator as bss
from biosignal_simulator import cli
from biosignal_simulator.composer import (
    CompositeSchedule, DynamicSNRController, SigmoidSchedule, StochasticSchedule
)
from biosignal_simulator.core import math_utils
from biosignal_simulator.core.config import ConfigSerializer
from biosignal_simulator.core.record import SignalRecord
from biosignal_simulator.io import BiosignalExporter, BiosignalImporter
from biosignal_simulator.metrics import distortion, snr, spectral
from biosignal_simulator.signals import ecg as ecg_module
from biosignal_simulator.signals import eda as eda_module
from biosignal_simulator.signals import eeg as eeg_module
from biosignal_simulator.signals import emg as emg_module
from biosignal_simulator.signals import ppg as ppg_module
from biosignal_simulator.signals import resp as resp_module
from biosignal_simulator.utils import validation, visualization


def snr_db(clean, noise):
    """SNR of two arrays in dB."""
    return 10.0 * np.log10(np.mean(np.square(clean)) / np.mean(np.square(noise)))


def make_ecg(**config):
    """ECG generator with a fixed seed."""
    return bss.ECGGenerator(bss.ECGConfig(**{'seed': 1, **config}))


def make_record(noise=None, target_snr_db=None, **config):
    """Mixed ECG record with a fixed seed."""
    noise = [bss.GaussianNoise(seed=2)] if noise is None else noise
    return bss.SignalMixer(make_ecg(**config), noise, target_snr_db=target_snr_db).mix()


# =====================================================================
# Filters and numerical helpers
# =====================================================================

@pytest.mark.parametrize("fs", [250, 1000, 2000, 5000])
@pytest.mark.parametrize("low", [0.05, 0.5])
def test_bandpass_is_stable_at_high_sampling_rates(fs, low):
    """The (b, a) form of narrow low-frequency filters diverged from 1-2 kHz upwards."""
    noise = np.random.default_rng(0).normal(size=10 * fs)
    filtered = math_utils.butter_bandpass(noise, fs, low, 40.0)
    assert np.max(np.abs(filtered)) < 10.0


@pytest.mark.parametrize("fs", [250, 500, 1000, 4000])
def test_bandpower_resolves_narrow_bands_at_every_sampling_rate(fs):
    """A unit sine has a power of 0.5; it vanished between the bins above 500 Hz."""
    t = np.arange(10 * fs) / fs
    assert math_utils.bandpower(np.sin(2 * np.pi * 50 * t), fs, 48.0, 52.0) == pytest.approx(0.5, rel=0.02)


def test_zero_crossings_through_exact_zeros_count_once():
    x = np.array([1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0])
    assert math_utils.compute_zcr(x) * (len(x) - 1) == pytest.approx(3.0)


def test_unbiased_kurtosis_matches_scipy():
    x = np.random.default_rng(0).standard_t(5, 200)
    for fisher in (True, False):
        expected = stats.kurtosis(x, fisher=fisher, bias=False)
        assert math_utils.compute_kurtosis(x, fisher=fisher, bias=False) == pytest.approx(expected)


def test_records_with_missing_samples_are_accepted():
    """The quality metrics raised a ValueError, so the has_nan flag could never be set."""
    x = np.sin(np.arange(200) / 10.0)
    noisy = np.where(np.arange(200) == 50, np.nan, x)
    record = SignalRecord('ecg', 100.0, np.arange(200) / 100.0, x, noisy, {})
    assert record.quality_flags['has_nan']
    assert np.isnan(record.quality_metrics['noisy_entropy'])


# =====================================================================
# Base classes, configuration and records
# =====================================================================

def test_resampling_removes_frequencies_above_the_new_nyquist_frequency():
    generator = make_ecg(fs=500.0, duration_s=10.0)
    generator.generate_cached()
    generator._cache = np.sin(2 * np.pi * 60.0 * generator.t)
    assert np.std(generator.resample(100.0)) < 0.02


def test_cubic_spline_baseline_removal_works():
    generator = make_ecg(fs=250.0, duration_s=30.0)
    clean = generator.generate_cached()
    wander = 0.5 * np.sin(2 * np.pi * 0.25 * generator.t)
    generator._cache = clean + wander
    remaining = generator.remove_baseline('cubic_spline') - clean
    assert np.std(remaining) < 0.2 * np.std(wander)


@pytest.mark.parametrize("method", ['cubic_spline', 'double_median', 'iir_highpass', 'savitzky_golay'])
def test_baseline_of_a_noisy_signal_can_be_removed(method):
    """Only the clean signal of the generator itself could be corrected."""
    generator = make_ecg(lead_type='12lead')
    clean = generator.generate()
    wander = 0.5 * np.sin(2 * np.pi * 0.2 * generator.t)
    corrected = generator.remove_baseline(method, signal=clean + wander)
    assert corrected.shape == clean.shape
    assert np.std(corrected - clean) < 0.4 * np.std(wander)


def test_analysis_uses_the_signal_returned_by_generate():
    """detect_peaks() and to_record() silently worked on a second random realisation."""
    generator = make_ecg()
    signal = generator.generate()
    assert np.array_equal(generator.to_record().clean, signal)
    assert np.array_equal(generator.get_lead('II'), signal)
    peaks = generator.detect_peaks()
    assert np.all(signal[peaks] > 0.5 * np.max(signal))


@pytest.mark.parametrize("make", [
    lambda: make_ecg(duration_s=20.0),
    lambda: bss.EEGGenerator(bss.EEGConfig(state='epileptiform_spikes', duration_s=20.0, seed=3)),
    lambda: bss.EEGGenerator(bss.EEGConfig(state='absence', duration_s=20.0, seed=3)),
])
def test_reset_rng_repeats_the_signal(make):
    generator = make()
    first = generator.generate()
    generator.reset_rng()
    assert np.array_equal(first, generator.generate())


def test_keywords_next_to_a_configuration_are_used():
    assert bss.GaussianNoise(bss.GaussianNoiseConfig(std=1.0), std=7.0).config.std == 7.0


@pytest.mark.parametrize("config, field", [
    (bss.ECGConfig, 'heart_rate'), (bss.EEGConfig, 'amplitude_uv'), (bss.PowerlineNoiseConfig, 'amplitude'),
])
def test_nan_and_text_are_rejected_as_numbers(config, field):
    """NaN passed the range checks and gave signals full of NaN; text gave confusing errors."""
    for value in (float('nan'), 'high'):
        with pytest.raises(ValueError, match=field):
            config(**{field: value})


def test_serializer_reports_unknown_fields():
    with pytest.warns(UserWarning, match='heartrate'):
        ConfigSerializer.from_dict({'heartrate': 100.0}, bss.ECGConfig)


def test_record_keeps_target_snr_and_configuration(tmp_path):
    record = make_record(target_snr_db=10.0)
    loaded = SignalRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    assert loaded.target_snr_db == 10.0
    assert loaded.signal_params['heart_rate'] == 75.0
    # Records made from a generator could not be written at all
    make_ecg().to_record().to_json(str(tmp_path / 'record.json'))


def test_clean_default_signals_have_no_quality_flags():
    for generator in (make_ecg(), bss.EDAGenerator(bss.EDAConfig(seed=1))):
        assert not any(generator.to_record().quality_flags.values())


def test_benchmark_suite_accepts_every_noise_model():
    for noise_class in (bss.PinkNoise, bss.SensorDetachmentNoise, bss.PacketLossNoise, bss.LightLeakageNoise):
        table = bss.BenchmarkSuite(
            bss.ECGGenerator, noise_class, {'duration_s': [2.0], 'seed': [1]}, {'seed': [1]},
            ['rmse'], lambda x, fs: x
        ).run()
        assert np.all(np.isfinite(table['rmse']))


# =====================================================================
# Metrics
# =====================================================================

@pytest.mark.parametrize("fs", [500, 1000, 4000])
def test_total_harmonic_distortion_at_high_sampling_rates(fs):
    t = np.arange(10 * fs) / fs
    x = np.sin(2 * np.pi * 50 * t) + 0.1 * np.sin(2 * np.pi * 100 * t)
    assert spectral.compute_thd(x, fs) == pytest.approx(0.01, rel=0.05)


@pytest.mark.parametrize("low, high", [(0.05, 4.0), (0.5, 40.0)])
def test_narrowband_snr_is_not_dominated_by_filter_transients(low, high):
    fs = 1000
    errors = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        clean = rng.normal(size=20 * fs)
        errors.append(snr.compute_snr_narrowband(clean, clean + rng.normal(size=20 * fs), fs, low, high))
    assert np.std(errors) < 1.5


def test_ssim_does_not_depend_on_the_unit():
    record = make_record(target_snr_db=5.0)
    in_millivolts = distortion.compute_ssim_1d(record.clean, record.noisy)
    in_volts = distortion.compute_ssim_1d(record.clean / 1000.0, record.noisy / 1000.0)
    assert in_volts == pytest.approx(in_millivolts, abs=1e-6)


def test_prd_of_a_zero_reference_is_infinite():
    assert distortion.compute_prd(np.zeros(10), np.ones(10)) == np.inf


def test_median_frequency_is_not_rounded_to_the_frequency_grid():
    """At 2 kHz the median frequency of an EMG moved in steps of 7.8 Hz."""
    rng = np.random.default_rng(1)
    for upper in (130.0, 134.0, 138.0):
        sos = sp_signal.butter(8, [50.0, upper], btype='bandpass', fs=2000.0, output='sos')
        noise = sp_signal.sosfilt(sos, rng.normal(size=400000))
        assert spectral.compute_median_frequency(noise, 2000.0) == pytest.approx(25.0 + 0.5 * upper, abs=1.0)


def test_unknown_psd_method_is_an_error():
    with pytest.raises(ValueError, match='wellch'):
        spectral.compute_psd(np.random.default_rng(0).normal(size=100), 100.0, method='wellch')


# =====================================================================
# ECG
# =====================================================================

def test_limb_leads_follow_einthoven_and_goldberger():
    lead_i, lead_ii, lead_iii, avr, avl, avf = make_ecg(lead_type='12lead').generate()[:6]
    assert np.allclose(lead_iii, lead_ii - lead_i)
    assert np.allclose(avr, -(lead_i + lead_ii) / 2)
    assert np.allclose(avl, (lead_i - lead_iii) / 2)
    assert np.allclose(avf, (lead_ii + lead_iii) / 2)


def test_precordial_leads_have_r_wave_progression():
    """V1 is mainly negative and V5 mainly positive in a normal ECG."""
    leads = make_ecg(lead_type='12lead', hr_variability_std=0.0).generate()
    v1, v5 = leads[6], leads[10]
    assert np.max(-v1) > 2 * np.max(v1)
    assert np.max(v5) > 2 * np.max(-v5)


@pytest.mark.parametrize("rhythm, lead, sign", [('rbbb', 'V1', 1), ('lbbb', 'V1', -1), ('lbbb', 'V6', 1)])
def test_bundle_branch_blocks_have_the_typical_late_forces(rhythm, lead, sign):
    generator = make_ecg(fs=1000.0, heart_rate=60.0, hr_variability_std=0.0, rhythm_type=rhythm, lead_type='12lead')
    generator.generate()
    r_time = int(round(generator.beat_events[2].r_time * 1000))
    window = (r_time + 60, r_time + 120) if rhythm == 'rbbb' else (r_time - 40, r_time + 100)
    deflection = generator.get_lead(lead)[window[0]:window[1]]
    assert np.sign(deflection[np.argmax(np.abs(deflection))]) == sign


def test_ectopic_beats_come_early():
    for rhythm, coupling in (('pvc', 0.75), ('pac', 0.85)):
        generator = make_ecg(rhythm_type=rhythm, heart_rate=60.0, hr_variability_std=0.0, duration_s=120.0)
        generator.generate()
        beats = generator.beat_events
        intervals = [
            beats[i].r_time - beats[i - 1].r_time for i in range(1, len(beats)) if beats[i].beat_type == rhythm
        ]
        assert intervals and max(intervals) < coupling


def test_wenckebach_has_a_regular_atrial_rhythm():
    generator = make_ecg(rhythm_type='wenckebach', hr_variability_std=0.0, duration_s=30.0)
    generator.generate()
    p_times = [beat.r_time - beat.pr_interval for beat in generator.beat_events]
    assert np.ptp(np.diff(p_times)) < 1e-9


def test_st_elevation_shifts_the_st_segment():
    levels = {}
    for st in (-0.3, 0.0, 0.3):
        generator = make_ecg(st_elevation=st, hr_variability_std=0.0)
        signal = generator.generate()
        r = int(round(generator.beat_events[3].r_time * generator.fs))
        levels[st] = signal[r + 60]
    assert levels[-0.3] < levels[0.0] - 0.05 and levels[0.3] > levels[0.0] + 0.05


def test_every_ecg_helper_runs():
    assert ecg_module.make_vfib(seed=1).shape == (12, 5000)
    assert set(ecg_module.batch_generate_rhythms(['normal', 'unknown'], duration_s=2.0)) == {'normal'}


@pytest.mark.parametrize("lead", ['II', 'V1'])
@pytest.mark.parametrize("rhythm, heart_rate", [('normal', 75.0), ('normal', 190.0), ('vtach', 180.0)])
def test_beat_detection_finds_every_beat(lead, rhythm, heart_rate):
    generator = make_ecg(duration_s=30.0, heart_rate=heart_rate, rhythm_type=rhythm, lead_name=lead)
    generator.generate()
    expected = [beat.r_time for beat in generator.beat_events if beat.r_time < 29.9]
    found = generator.detect_peaks() / generator.fs
    assert len(found) == pytest.approx(len(expected), abs=1)
    assert all(np.min(np.abs(found - time)) < 0.06 for time in expected)


@pytest.mark.parametrize("lead", ['II', 'V1'])
def test_measured_qrs_duration_follows_the_configured_width(lead):
    """The half-width of the R wave was returned, and qrs_width acted twice on the R wave."""
    durations = []
    for width in (0.06, 0.08, 0.12):
        generator = make_ecg(fs=1000.0, qrs_width=width, lead_name=lead)
        signal = generator.generate()
        morphology = ecg_module.compute_qrs_morphology(signal, generator.detect_peaks(), 1000.0)
        durations.append(morphology['mean_qrs_duration_ms'] / (1000.0 * width))
    assert all(0.65 < share < 1.0 for share in durations)


@pytest.mark.parametrize("rhythm, narrowest", [('rbbb', 0.13), ('lbbb', 0.14), ('wpw', 0.11)])
def test_configured_qrs_width_is_used_for_conduction_disorders(rhythm, narrowest):
    for configured, expected in ((0.08, narrowest), (0.17, 0.17)):
        generator = make_ecg(rhythm_type=rhythm, qrs_width=configured)
        generator.generate()
        assert {beat.qrs_width for beat in generator.beat_events} == {expected}


def test_rhythm_classification_of_atrial_fibrillation_and_empty_records():
    assert ecg_module.classify_rhythm_from_hrv({}) == 'unknown'
    generator = make_ecg(rhythm_type='afib', heart_rate=115.0, duration_s=60.0)
    generator.generate()
    assert ecg_module.classify_rhythm_from_hrv(generator.compute_hrv()) == 'afib'


def atrial_waves(rhythm, seed):
    """Atrial activity of 60 s at 500 Hz without the beats, as heart vector (X, Y, Z)."""
    generator = make_ecg(rhythm_type=rhythm, duration_s=60.0, seed=seed)
    beats = ecg_module.BeatEventGenerator(rhythm, 75.0, 0.05, 60.0, generator.rng, generator.config)
    beats.generate()
    return generator._add_rhythm_baseline(np.zeros((3, generator.n_samples)), generator.t, rhythm, beats)


def test_fibrillation_waves_differ_between_records():
    """Every record had the same tone of 6.0 Hz."""
    centres = []
    for seed in range(6):
        frequency, power = sp_signal.welch(atrial_waves('afib', seed)[0], 500.0, nperseg=5000)
        band = (frequency > 3.0) & (frequency < 9.0)
        centres.append(np.average(frequency[band], weights=power[band]))
    assert np.ptp(centres) > 0.3 and 4.5 < min(centres) and max(centres) < 7.5


def test_flutter_waves_are_a_sawtooth():
    """They were symmetric triangles."""
    assert np.mean(np.diff(atrial_waves('aflutter', seed=1)[1]) > 0) == pytest.approx(0.25, abs=0.02)


# =====================================================================
# EEG
# =====================================================================

@pytest.mark.parametrize("fs", [256.0, 1000.0, 4000.0])
def test_eeg_is_finite_with_dominant_alpha_at_every_sampling_rate(fs):
    """From 1 kHz upwards the generator returned only NaN."""
    signal = bss.EEGGenerator(bss.EEGConfig(fs=fs, duration_s=20.0, state='relaxed', seed=1)).generate()
    assert np.all(np.isfinite(signal))
    _, metrics = validation.PhysiologicalValidator.validate_eeg(signal, fs)
    assert metrics['rel_alpha'] == max(metrics[f'rel_{band}'] for band in ('delta', 'theta', 'alpha', 'beta', 'gamma'))


def test_eeg_spectrum_settings_are_used():
    """amplitude_uv, band_powers and background_1f_power had no effect."""
    def generate(**config):
        return bss.EEGGenerator(bss.EEGConfig(duration_s=30.0, seed=1, **config)).generate()

    assert np.std(generate(amplitude_uv=5.0)) == pytest.approx(5.0, rel=0.05)
    delta = generate(band_powers={'delta': 1.0}, background_1f_power=0.0)
    _, metrics = validation.PhysiologicalValidator.validate_eeg(delta, 256.0)
    assert metrics['rel_delta'] > 0.95


def test_eeg_starts_without_a_filter_transient():
    """The first quarter second of deep sleep was up to three times too large."""
    ratios = []
    for seed in range(10):
        signal = bss.EEGGenerator(bss.EEGConfig(state='n3_sleep', duration_s=20.0, seed=seed)).generate()
        ratios.append(np.mean(signal[:64] ** 2) / np.mean(signal ** 2))
    assert np.sqrt(np.mean(ratios)) < 1.6


@pytest.mark.parametrize("state", ['n1_sleep', 'rem_sleep', 'focal_seizure', 'anesthesia', 'burst_suppression'])
def test_all_brain_states_can_be_configured(state):
    assert np.all(np.isfinite(bss.EEGGenerator(bss.EEGConfig(state=state, duration_s=4.0, seed=1)).generate()))


def test_eeg_helpers():
    with pytest.raises(ValueError, match='sigma'):
        eeg_module.synthesize_band(np.random.default_rng(0), 'sigma', 1, 512, 256.0)
    assert 'alpha' in eeg_module.compute_band_power_spectrum(np.random.default_rng(0).normal(size=384), 256.0)
    transients = eeg_module.SleepTransientGenerator(np.random.default_rng(0), 256.0)
    assert transients.generate_sleep_spindle(1.0, 13.0, 1.0, 30.0, n_samples=512).shape == (512,)


# =====================================================================
# EMG, PPG, EDA and respiration
# =====================================================================

def test_surface_emg_covers_the_configured_band():
    fs = 2000.0
    signal = bss.EMGGenerator(bss.EMGConfig(fs=fs, duration_s=30.0, fmax_hz=800.0, seed=1)).generate()
    f, psd = sp_signal.welch(signal, fs, nperseg=2048)
    assert f[psd > 0.5 * np.max(psd)].max() == pytest.approx(790.0, abs=40.0)


def test_intramuscular_emg_follows_the_contraction():
    signals = [
        bss.EMGGenerator(bss.EMGConfig(duration_s=2.0, emg_type='intramuscular', contraction_level=level, seed=1)).generate()
        for level in (1.0, 0.3)
    ]
    assert np.std(signals[1]) < 0.7 * np.std(signals[0])


@pytest.mark.parametrize("config", [
    dict(pathology='fatigue'), dict(pathology='lambert_eaton'), dict(envelope_type='trapezoid'), dict(envelope_type='staircase'),
    dict(fs=200.0, pathology='als'), dict(fs=10000.0, duration_s=0.57, emg_type='intramuscular'),
])
def test_emg_options_that_failed(config):
    signal = bss.EMGGenerator(bss.EMGConfig(**{'duration_s': 2.0, 'seed': 1, **config})).generate()
    assert np.all(np.isfinite(signal)) and np.any(signal)


@pytest.mark.parametrize("heart_rate", [45.0, 150.0, 180.0, 220.0])
def test_ppg_rate_is_generated_and_measured(heart_rate):
    generator = bss.PPGGenerator(bss.PPGConfig(heart_rate=heart_rate, duration_s=60.0, seed=1))
    generator.generate()
    assert generator.compute_features()['mean_hr_bpm'] == pytest.approx(heart_rate, rel=0.03)


def test_scr_detection_finds_onsets_and_rejects_spikes():
    fs = 32.0
    t = np.arange(int(100 * fs)) / fs
    times = np.array([10.0, 40.0, 70.0])
    scr = eda_module.generate_phasic_scr(t, times, np.array([0.1, 0.5, 1.0]), 1.0, 4.0, np.random.default_rng(0))
    events = eda_module.detect_scr_events(scr, fs)
    assert np.allclose(events['onset_indices'] / fs, times, atol=0.2)
    spike = np.zeros(1000)
    spike[500] = 1.0
    assert len(eda_module.detect_scr_events(spike, fs)['peak_indices']) == 0


@pytest.mark.parametrize("fs", [25.0, 50.0, 100.0])
@pytest.mark.parametrize("rate", [12.0, 15.0, 18.0])
def test_respiratory_rate_is_not_rounded_to_a_coarse_grid(fs, rate):
    generator = bss.RespGenerator(bss.RespConfig(fs=fs, resp_rate_hz=rate / 60.0, seed=1))
    generator.generate()
    assert generator.compute_features()['resp_rate_bpm'] == pytest.approx(rate, abs=0.5)


@pytest.mark.parametrize("pattern", ['bradypnea', 'hypoventilation', 'cheyne_stokes', 'biot', 'kussmaul', 'apnea'])
def test_breathing_patterns_are_continuous(pattern):
    signal = bss.RespGenerator(bss.RespConfig(fs=50.0, duration_s=120.0, pattern=pattern, seed=4)).generate()
    assert np.max(np.abs(np.diff(signal))) < 0.15 * np.max(np.abs(signal))


def test_flat_respiration_is_one_apnea():
    events = resp_module.detect_apnea_events(np.zeros(3000), 50.0)
    assert len(events) == 1 and events[0]['duration_s'] == pytest.approx(60.0)


# =====================================================================
# Noise models
# =====================================================================

NOISE_MODELS = [
    bss.GaussianNoise, bss.PinkNoise, bss.BaselineWander, bss.PowerlineNoise, bss.MotionArtifact,
    bss.ElectrodeNoise, bss.EMGArtifact, bss.ImpulseNoise, bss.ElectrodeDisplacementNoise,
    bss.LightLeakageNoise, bss.CrosstalkNoise,
]


@pytest.mark.parametrize("model_class", NOISE_MODELS)
@pytest.mark.parametrize("fs", [32.0, 250.0, 5000.0])
def test_noise_of_short_records(model_class, fs):
    for n_samples in (1, 8, 40):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            noise = model_class(seed=1).generate(n_samples, fs)
        assert noise.shape == (n_samples,) and np.all(np.isfinite(noise))


@pytest.mark.parametrize("model_class", NOISE_MODELS + [
    bss.SensorDetachmentNoise, bss.PacketLossNoise, bss.QuantizationNoise,
])
def test_every_noise_model_is_applied_alike(model_class):
    """Packet loss and quantization did not accept the sampling rate."""
    signal = make_ecg().generate()
    noisy, noise = model_class(seed=1).apply(signal, 500.0)
    assert noisy == pytest.approx(signal + noise)


@pytest.mark.parametrize("duration_s", [1, 5, 10])
def test_powerline_interference_is_at_the_line_frequency(duration_s):
    """In records of up to 10 s the line wandered to frequencies such as 23 Hz."""
    fs = 500.0
    for seed in range(10):
        noise = bss.PowerlineNoise(f_line_hz=50.0, n_harmonics=1, seed=seed).generate(int(duration_s * fs), fs)
        spectrum = np.abs(np.fft.rfft(noise * np.hanning(len(noise)), 1 << 16))
        assert np.fft.rfftfreq(1 << 16, 1.0 / fs)[np.argmax(spectrum)] == pytest.approx(50.0, abs=1.0)


def test_powerline_above_the_nyquist_frequency_warns():
    with pytest.warns(UserWarning, match='50 Hz'):
        assert not np.any(bss.PowerlineNoise(seed=1).generate(100, 80.0))


def test_motion_artifact_is_not_concentrated_at_the_start():
    """The start-up transient of the filter held most of the power."""
    power = np.zeros(12)
    for seed in range(40):
        noise = bss.MotionArtifact(seed=seed).generate(6000, 500.0)
        power += np.mean(noise.reshape(12, 500) ** 2, axis=1) / np.mean(noise ** 2)
    assert power[0] / np.mean(power) < 2.0


@pytest.mark.parametrize("method", ['fft', 'voss', 'iir'])
def test_pink_noise_has_a_slope_of_minus_one(method):
    noise = bss.PinkNoise(method=method, seed=1).generate(200000, 1000.0)
    f, psd = sp_signal.welch(noise, 1000.0, nperseg=4096)
    keep = (f > 1.0) & (f < 100.0)
    assert np.polyfit(np.log(f[keep]), np.log(psd[keep]), 1)[0] == pytest.approx(-1.0, abs=0.1)


def test_unsupported_noise_method_warns():
    with pytest.warns(UserWarning, match='voss'):
        bss.BlueNoise(method='voss', seed=1).generate(100, 250.0)


def test_correlated_noise_keeps_the_mean():
    correlation = [[1.0, 0.9], [0.9, 1.0]]
    noise = bss.GaussianNoise(mean=5.0, std=0.1, spatial_correlation=correlation, seed=1).generate_multichannel(2, 5000, 100.0)
    assert np.allclose(noise.mean(axis=1), 5.0, atol=0.05)


@pytest.mark.parametrize("loss_rate, burst", [(0.6, 1), (0.9, 5), (1.0, 5)])
def test_packet_loss_rate_is_reached(loss_rate, burst):
    signal = np.ones(100000)
    received, _ = bss.PacketLossNoise(loss_rate=loss_rate, burst_length_samples=burst, seed=1).apply(signal)
    assert np.mean(received == 0.0) == pytest.approx(loss_rate, abs=0.02)


def test_cubic_packet_recovery_stays_bounded():
    """The spline was extrapolated into a gap at the end and reached thousands."""
    for seed in range(40):
        signal = np.sin(2 * np.pi * np.arange(500) / 50.0) + 0.05 * np.random.default_rng(seed).normal(size=500)
        model = bss.PacketLossNoise(loss_rate=0.4, burst_length_samples=25, interpolation_mode='cubic', seed=seed)
        assert np.max(np.abs(model.apply(signal)[0])) < 20.0


def test_converter_can_saturate():
    signal = np.linspace(-10.0, 10.0, 1001)
    output, _ = bss.QuantizationNoise(n_bits=8, v_range=5.0, saturate=True).apply(signal)
    assert np.max(np.abs(output)) <= 2.5


def test_impulses_do_not_wrap_around(monkeypatch):
    """A pulse at the end of the record leaked into the start of the other channels."""
    model = bss.ImpulseNoise(rate_hz=5.0, seed=1)
    monkeypatch.setattr(model, 'generate', lambda n_samples, fs: np.r_[np.zeros(n_samples - 1), 1.0])
    assert not np.any(model.generate_multichannel(3, 100, 100.0)[:, :2])


def test_crosstalk_sources():
    low_rate = bss.CrosstalkNoise(source_type='ecg', seed=1).generate(320, 32.0)
    assert np.all(np.isfinite(low_rate)) and np.any(low_rate)
    model = bss.CrosstalkNoise(source_type='ecg', source_config={'heart_rate': 60.0}, seed=1)
    assert model.config.source_config.heart_rate == 60.0


# =====================================================================
# Composition
# =====================================================================

def test_dynamic_snr_of_multichannel_records():
    """The SNR came out at 0 dB instead of 20 dB for more than one channel."""
    schedule = bss.RampSchedule([0.0, 10.0], [20.0, 20.0])
    record = make_record(target_snr_db=schedule, lead_type='12lead')
    assert record.snr_db == pytest.approx(20.0, abs=0.5)


def test_dynamic_snr_components_add_up_and_stay_bounded():
    noise = [bss.GaussianNoise(seed=2), bss.GaussianNoise(seed=3)]
    record = make_record(noise, bss.RampSchedule([0.0, 60.0], [10.0, 10.0]), duration_s=60.0)
    total = record.noisy - record.clean
    assert np.allclose(sum(record.noise_components.values()), total)
    assert max(np.max(np.abs(part)) for part in record.noise_components.values()) < 2 * np.max(np.abs(total))


def test_dynamic_snr_of_a_record_shorter_than_the_window():
    controller = DynamicSNRController(bss.GaussianNoise(seed=1), bss.RampSchedule([0, 1], [10, 10]), window_duration_s=0.5)
    assert controller.apply(np.ones(20), 100.0).shape == (20,)


def test_every_model_can_have_its_own_snr():
    record = make_record([(bss.GaussianNoise(seed=2), 15.0), (bss.BaselineWander(seed=3), 3.0)])
    achieved = {name: snr_db(record.clean, part) for name, part in record.noise_components.items()}
    assert achieved == pytest.approx({'GaussianNoise': 15.0, 'BaselineWander': 3.0})


def test_models_of_the_same_class_are_kept_apart():
    record = make_record([bss.GaussianNoise(std=1.0, seed=2), bss.GaussianNoise(std=9.0, seed=3)])
    assert [params['std'] for params in record.noise_params.values()] == [1.0, 9.0]
    record = make_record([bss.QuantizationNoise(n_bits=4), bss.QuantizationNoise(n_bits=16)])
    assert len(np.unique(np.round(record.noisy, 9))) <= 16


def test_spatial_correlation_and_packet_loss_across_channels():
    correlation = np.full((3, 3), 0.95) + 0.05 * np.eye(3)
    noise = [bss.GaussianNoise(seed=2, spatial_correlation=correlation), bss.PacketLossNoise(loss_rate=0.2, seed=3)]
    record = make_record(noise, lead_type='vcg')
    gaussian = record.noise_components['GaussianNoise']
    assert np.corrcoef(gaussian[0], gaussian[1])[0, 1] == pytest.approx(0.95, abs=0.03)
    is_lost = record.noisy == 0.0
    assert np.any(is_lost) and np.array_equal(is_lost[0], is_lost[1])


def test_records_do_not_share_metadata():
    metadata = {'study': 'a'}
    mixer = bss.SignalMixer(make_ecg(), [bss.GaussianNoise(seed=2)], metadata=metadata)
    assert mixer.mix().metadata is not mixer.mix().metadata
    assert metadata == {'study': 'a'}


def test_schedule_arithmetic_and_levels():
    ramp = bss.RampSchedule([0.0, 1.0], [1.0, 1.0])
    t = np.array([0.0, 1.0])
    for schedule in (2 * ramp, 1 + ramp, ramp * np.int64(2), 3 - ramp, ramp - (-1), 3 * ramp - ramp):
        assert np.allclose(schedule.get_envelope(t), 2.0)
    steps = bss.StepSchedule([2.0, 4.0], [1.0, 2.0, 3.0])
    assert np.allclose(steps.get_envelope(np.array([0.0, 2.0, 4.0])), [1.0, 2.0, 3.0])
    walk = StochasticSchedule(-5.0, 0.01, seed=1)
    assert walk.get_envelope(np.arange(5.0))[0] == pytest.approx(-5.0)
    assert np.array_equal(walk.get_envelope(np.arange(5.0)), walk.get_envelope(np.arange(5.0)))
    assert isinstance(SigmoidSchedule(0.0, 1.0, 5.0) + 1.0, CompositeSchedule)


def test_injected_artifacts_at_the_ends_of_the_record():
    injector = bss.ArtifactInjector()
    injector.add(bss.MotionArtifact(seed=1), [-0.5, 9.9], duration_s=1.0)
    noise = injector.apply(np.zeros(1000), 100.0)
    assert np.any(noise[:50]) and np.any(noise[990:]) and not np.any(noise[50:990])


# =====================================================================
# File formats
# =====================================================================

@pytest.mark.parametrize("extension", ['.npz', '.csv', '.h5', '.mat', '.json', '.edf', '.hea'])
@pytest.mark.parametrize("lead_type", ['single', '12lead'])
def test_round_trip_of_every_format(tmp_path, extension, lead_type):
    record = make_record([bss.GaussianNoise(seed=2), bss.BaselineWander(seed=3)], 12.0, fs=250.0, duration_s=10.5, lead_type=lead_type)
    path = str(tmp_path / f"record{extension}")
    bss.save_record(record, path)
    loaded = bss.load_record(path)
    tolerance = np.ptp(record.noisy) / 60000 if extension in ('.edf', '.hea') else 0.0
    assert loaded.signal_type == 'ecg' and loaded.fs == pytest.approx(250.0)
    assert np.allclose(loaded.clean, record.clean, rtol=0.0, atol=tolerance)
    assert np.allclose(loaded.noisy, record.noisy, rtol=0.0, atol=tolerance)
    assert list(loaded.noise_components) == ['GaussianNoise', 'BaselineWander']
    assert loaded.snr_db == pytest.approx(12.0, abs=0.01)


def test_edf_keeps_fractional_rates_and_small_amplitudes(tmp_path):
    t = np.arange(350) / 33.3
    record = SignalRecord('eeg', 33.3, t, 2e-5 * np.sin(t), 2e-5 * np.cos(t), {})
    path = str(tmp_path / 'record.edf')
    BiosignalExporter.export_edf(record, path)
    loaded = BiosignalImporter.import_edf(path)
    assert loaded.fs == pytest.approx(33.3)
    assert np.allclose(loaded.clean, record.clean, rtol=0.0, atol=1e-9)


def test_wfdb_header_follows_the_standard(tmp_path):
    """Gain, baseline and unit were in the wrong order, so other WFDB software read NaN."""
    record = make_record(target_snr_db=10.0)
    BiosignalExporter.export_wfdb(record, str(tmp_path / 'record'))
    fields = (tmp_path / 'record.hea').read_text().splitlines()[1].split()
    gain, baseline, unit = fields[2].replace('(', ' ').replace(')/', ' ').split()
    codes = np.fromfile(tmp_path / 'record.dat', dtype='<i2').reshape(-1, 3)[:, 0].astype(int)
    assert unit == 'mV'
    assert np.allclose((codes - int(baseline)) / float(gain), record.clean, atol=1e-4)
    assert (int(np.sum(codes)) - int(fields[6])) % 65536 == 0


def test_wfdb_reads_physionet_headers(tmp_path):
    """Records in the format of the MIT-BIH databases could not be imported."""
    samples = np.array([[995, 1011], [1000, 1008], [1024, 1024]], dtype='<i2')
    samples.tofile(tmp_path / '100.dat')
    (tmp_path / '100.hea').write_text(
        "100 2 360 3\n100.dat 16 200 11 1024 995 0 0 MLII\n100.dat 16 200 11 1024 1011 0 0 V5\n# 69 M\n"
    )
    record = BiosignalImporter.import_wfdb(str(tmp_path / '100'))
    assert record.fs == 360.0 and record.clean.shape == (2, 3)
    assert np.allclose(record.clean, (samples.T - 1024) / 200.0)


def test_sampling_rate_of_foreign_csv_files_comes_from_the_time_column(tmp_path):
    path = tmp_path / 'foreign.csv'
    path.write_text("time,lead\n" + "\n".join(f"{i / 500.0},{np.sin(i / 20)}" for i in range(100)))
    assert BiosignalImporter.import_csv(str(path)).fs == pytest.approx(500.0)


# =====================================================================
# Validation and plots
# =====================================================================

def test_validation_of_multichannel_and_incomplete_signals():
    leads = make_ecg(lead_type='12lead', duration_s=20.0).generate()
    assert validation.validate_signal(leads, 500.0, 'ecg').is_valid
    leads[4] = 0.0
    assert any('channel 4' in text for text in validation.validate_signal(leads, 500.0, 'ecg').warnings)
    emg = bss.EMGGenerator(bss.EMGConfig(duration_s=2.0, seed=1)).generate()
    emg[100] = np.nan
    assert validation.validate_signal(emg, 2000.0, 'emg').metrics['median_frequency_hz'] > 0.0


@pytest.mark.parametrize("line_hz", [50.0, 60.0])
def test_interference_of_both_line_frequencies_is_reported(line_hz):
    signal = make_ecg(duration_s=20.0).generate()
    noisy = signal + 0.2 * np.sin(2 * np.pi * line_hz * np.arange(len(signal)) / 500.0)
    assert any(f"{line_hz:g} Hz" in text for text in validation.validate_signal(noisy, 500.0, 'ecg').warnings)


@pytest.mark.parametrize("kind, fs, rate", [('ppg', 10.0, 72.0), ('ppg', 100.0, 180.0), ('ecg', 250.0, 180.0), ('resp', 2.0, 15.0)])
def test_rates_are_validated_at_low_sampling_rates_and_fast_rhythms(kind, fs, rate):
    generator = {
        'ppg': lambda: bss.PPGGenerator(bss.PPGConfig(fs=fs, duration_s=30.0, heart_rate=rate, seed=1)),
        'ecg': lambda: make_ecg(fs=fs, duration_s=30.0, heart_rate=rate),
        'resp': lambda: bss.RespGenerator(bss.RespConfig(fs=fs, resp_rate_hz=rate / 60.0, seed=1)),
    }[kind]()
    metrics = validation.validate_signal(generator.generate(), fs, kind).metrics
    key = {'ppg': 'pulse_rate_bpm', 'ecg': 'heart_rate_bpm', 'resp': 'respiration_rate_cpm'}[kind]
    assert metrics[key] == pytest.approx(rate, rel=0.03)


def test_flatline_at_the_end_of_the_record():
    signal = np.random.default_rng(0).normal(size=200)
    signal[150:] = 1.0
    assert validation.SignalIntegrityChecker.detect_flatline(signal, 100.0) == [(1.5, 1.99)]


def test_skin_conductance_level_is_not_a_motion_artifact():
    signal = bss.EDAGenerator(bss.EDAConfig(fs=4.0, seed=1)).generate()
    assert validation.SignalIntegrityChecker.detect_motion_bursts(signal, 4.0) == []


def test_missing_ecg_leads_are_not_made_up():
    """A single lead was shifted and scaled into a '12-lead' figure."""
    figure = visualization.plot_multi_lead_ecg(make_record(duration_s=5.0))
    assert len(figure.axes) == 1
    assert '12-Lead' not in figure._suptitle.get_text()
    plt.close(figure)

    record = make_record(lead_type='12lead')
    figure = visualization.plot_multi_lead_ecg(record)
    # Reading order of the panels: I, II, III in the first column, then aVR, aVL, aVF
    panel = figure.axes[3]
    assert panel.texts[0].get_text() == 'aVR'
    assert np.allclose(panel.lines[1].get_ydata()[:10], record.clean[3][1250:1260])
    plt.close(figure)


def test_axis_labels_show_the_unit_of_the_signal():
    record = bss.SignalMixer(bss.EEGGenerator(bss.EEGConfig(duration_s=2.0, seed=1)), []).mix()
    options = {'dpi': 50}
    figure = visualization.plot_record(record, fig_kwargs=options)
    assert figure.axes[0].get_ylabel() == 'Amplitude (uV)'
    assert options == {'dpi': 50}
    plt.close(figure)


def test_random_frequency_changes_are_not_reported_as_fatigue():
    def title(pathology, seed):
        generator = bss.EMGGenerator(bss.EMGConfig(duration_s=20.0, pathology=pathology, seed=seed))
        figure = visualization.plot_emg_fatigue_indicators(generator.to_record())
        text = figure._suptitle.get_text()
        plt.close(figure)
        return text

    assert all('No Fatigue' in title('normal', seed) for seed in range(6))
    assert 'Fatigue Indicated' in title('fatigue', 1)


def test_dashboard_embeds_names_safely(tmp_path):
    t = np.arange(100) / 100.0
    noise = np.where(t > 0.5, np.nan, 0.1)
    record = SignalRecord('ecg', 100.0, t, np.sin(t), np.sin(t), {'</script><b>x': noise})
    path = tmp_path / 'dashboard.html'
    visualization.generate_interactive_html_dashboard(record, str(path))
    page = path.read_text(encoding='utf-8')
    assert page.count('</script>') == 1 and 'NaN' not in page
    assert '1.00 seconds' in page


# =====================================================================
# Command line
# =====================================================================

def run_cli(monkeypatch, tmp_path, *arguments):
    """Exit code of a command line call in a temporary directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['biosignal-sim', *map(str, arguments)])
    try:
        cli.main()
    except SystemExit as stop:
        return stop.code
    return 0


def test_cli_snr_of_single_noise_models(monkeypatch, tmp_path):
    assert run_cli(monkeypatch, tmp_path, 'generate', '-n', 'gaussian:15', 'baseline:3', '-o', 'a.npz') == 0
    record = bss.load_record(str(tmp_path / 'a.npz'))
    achieved = {name: snr_db(record.clean, part) for name, part in record.noise_components.items()}
    assert achieved == pytest.approx({'GaussianNoise': 15.0, 'BaselineWander': 3.0})


def test_cli_seed_and_ppg_heart_rate(monkeypatch, tmp_path):
    for name in ('a.npz', 'b.npz'):
        assert run_cli(monkeypatch, tmp_path, 'generate', '-t', 'ppg', '--hr', 120, '--seed', 4, '-n', 'pink', '-o', name) == 0
    first, second = (bss.load_record(str(tmp_path / name)) for name in ('a.npz', 'b.npz'))
    assert first.signal_params['heart_rate'] == 120.0
    assert np.array_equal(first.noisy, second.noisy)


@pytest.mark.parametrize("extension", ['json', 'mat', 'hea', 'edf'])
def test_cli_writes_and_reads_every_format(monkeypatch, tmp_path, extension):
    """Some extensions produced files like out.json.npz."""
    name = f'out.{extension}'
    assert run_cli(monkeypatch, tmp_path, 'generate', '-d', 3, '-o', name) == 0
    assert (tmp_path / name).exists()
    assert run_cli(monkeypatch, tmp_path, 'validate', name) == 0
    assert run_cli(monkeypatch, tmp_path, 'plot', name, '-o', 'figures/plot.png') == 0
    assert (tmp_path / 'figures' / 'plot.png').exists()


def test_cli_sweep_of_the_snr(monkeypatch, tmp_path):
    assert run_cli(monkeypatch, tmp_path, 'sweep', '-p', 'snr', '-v', '[0, 10]', '-o', 'sweep.csv') == 0
    rows = (tmp_path / 'sweep.csv').read_text().splitlines()
    assert rows[0] == 'sweep_value,snr_target_db,snr_achieved_db,rmse,correlation' and len(rows) == 3
    assert float(rows[2].split(',')[2]) == pytest.approx(10.0)


@pytest.mark.parametrize("arguments", [
    ['generate', '-n', 'gaussian:abc'], ['generate', '-n', 'gausian'], ['generate', '-o', 'record.xyz'],
    ['sweep', '-p', 'nothing'], ['sweep', '-v', '[900]'], ['plot', 'missing.npz'], ['validate', 'missing.npz'],
])
def test_cli_errors_have_an_exit_code(monkeypatch, tmp_path, capsys, arguments):
    assert run_cli(monkeypatch, tmp_path, *arguments) == 1
    assert capsys.readouterr().err.startswith(('Error:', '    Simulation failed'))


def test_cli_reports_misspelled_yaml_settings(monkeypatch, tmp_path, capsys):
    (tmp_path / 'config.yaml').write_text("signal:\n  type: ecg\n  params: {heartrate: 60}\n")
    assert run_cli(monkeypatch, tmp_path, 'generate', '-c', 'config.yaml') == 1
    assert 'heartrate' in capsys.readouterr().err


def test_cli_wizard_with_muscle_fatigue(monkeypatch, tmp_path):
    answers = iter(['emg', '1000', '3', '0.8', 'y'] + ['n'] * 8 + ['npz', 'emg'])
    monkeypatch.setattr('builtins.input', lambda prompt: next(answers))
    assert run_cli(monkeypatch, tmp_path, 'interactive') == 0
    assert bss.load_record(str(tmp_path / 'emg.npz')).signal_params['pathology'] == 'fatigue'
    assert (tmp_path / 'emg_dashboard.html').exists()
