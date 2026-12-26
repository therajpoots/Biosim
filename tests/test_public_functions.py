"""
Tests of the public functions that the other test modules do not use.

The expected values come from the definition of each function or from theory.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import signal as sp_signal

import biosignal_simulator as bss
from biosignal_simulator.composer import CompositeSNRController
from biosignal_simulator.core import math_utils
from biosignal_simulator.core.base import ParameterValidationError, RegistryError, validate_params
from biosignal_simulator.core.config import ConfigSerializer
from biosignal_simulator.core.record import SignalRecord, SignalRecordMetadata
from biosignal_simulator.metrics import distortion, spectral
from biosignal_simulator.signals import ecg, eda, eeg, emg, ppg, resp

GENERATORS = {
    'ecg': (bss.ECGGenerator, bss.ECGConfig),
    'eeg': (bss.EEGGenerator, bss.EEGConfig),
    'emg': (bss.EMGGenerator, bss.EMGConfig),
    'ppg': (bss.PPGGenerator, bss.PPGConfig),
    'eda': (bss.EDAGenerator, bss.EDAConfig),
    'resp': (bss.RespGenerator, bss.RespConfig),
}


def power_db(signal, reference):
    """Power of a signal relative to another one in dB."""
    return 10.0 * np.log10(np.mean(np.square(signal)) / np.mean(np.square(reference)))


def main_frequency(signal, fs, lowest=0.0):
    """Frequency of the strongest spectral line above `lowest`."""
    spectrum = np.abs(np.fft.rfft(signal - np.mean(signal)))
    f = np.fft.rfftfreq(len(signal), 1.0 / fs)
    return f[f >= lowest][np.argmax(spectrum[f >= lowest])]


# =====================================================================
# Base classes
# =====================================================================

def test_registry():
    assert set(bss.list_generators()) >= set(GENERATORS)
    assert bss.get_generator(' ECG ') is bss.ECGGenerator
    with pytest.raises(RegistryError, match='sonar'):
        bss.get_generator('sonar')


def test_parameter_validation_decorator():
    class Checked:
        limit = 1.0

        def validate_parameters(self):
            return self.limit > 0.0, 'limit must be positive'

        @validate_params
        def run(self, factor):
            return factor * self.limit

    checked = Checked()
    assert checked.run(2.0) == 2.0
    checked.limit = -1.0
    with pytest.raises(ParameterValidationError, match='limit must be positive'):
        checked.run(2.0)


@pytest.mark.parametrize("name", GENERATORS)
def test_common_generator_interface(name):
    generator_class, config_class = GENERATORS[name]
    generator = generator_class(config_class(duration_s=20.0, seed=5))
    assert generator.validate_parameters() == (True, '')
    signal = generator.generate()
    assert generator.standard_deviation == pytest.approx(np.std(signal))
    assert generator_class.__name__ in repr(generator) and 'seed=5' in repr(generator)
    summary = generator.summary()
    assert summary['fs_hz'] == generator.fs and summary['n_samples'] == generator.n_samples
    generator.config.duration_s = -1.0
    is_valid, message = generator.validate_parameters()
    assert not is_valid and 'duration_s' in message


@pytest.mark.parametrize("method", ['cubic', 'lanczos', 'linear', 'spline', 'nearest'])
@pytest.mark.parametrize("new_fs", [99.9, 100.0, 333.3, 1000.0, 1234.5])
def test_resampling_keeps_the_signal_and_does_not_alias(method, new_fs):
    generator = bss.ECGGenerator(bss.ECGConfig(fs=500.0, duration_s=10.0, seed=1))
    generator.generate()
    slow, fast = (np.sin(2 * np.pi * f * generator.t) for f in (5.0, 170.0))
    generator._cache = slow
    resampled = generator.resample(new_fs, method=method)
    t = np.arange(len(resampled)) / new_fs
    inside = (t > 0.5) & (t < 9.5)
    tolerance = 0.04 if method == 'nearest' else 0.013
    assert np.max(np.abs(resampled - np.sin(2 * np.pi * 5.0 * t))[inside]) < tolerance
    if new_fs < 340.0:
        generator._cache = fast
        assert np.std(generator.resample(new_fs, method=method)[inside]) < 0.05


def test_common_noise_interface():
    model = bss.GaussianNoise(std=2.0, seed=3)
    batch = model.generate_batch(500, 100.0, batch_size=4)
    assert batch.shape == (4, 500) and np.max(np.abs(np.corrcoef(batch) - np.eye(4))) < 0.2
    model.reset_rng()
    assert np.array_equal(model.generate(500, 100.0), batch[0])
    assert repr(model) == 'GaussianNoise(seed=3)'
    channels = bss.EMGArtifact(seed=3).generate_multichannel(3, 500, 100.0)
    assert channels.shape == (3, 500) and not np.allclose(channels[0], channels[1])
    assert bss.EMGArtifact(seed=3).generate_multichannel(0, 500, 100.0).shape == (0, 0)


# =====================================================================
# Configuration files
# =====================================================================

@pytest.mark.parametrize("config", [
    bss.ECGConfig(rhythm_type='pvc', seed=1),
    bss.EEGConfig(n_channels=2, corr_matrix=[[1.0, 0.5], [0.5, 1.0]], band_powers={'alpha': 1.0}),
    bss.EMGConfig(pathology='als'), bss.PPGConfig(derivative='vpg'), bss.EDAConfig(drift_type='linear'),
    bss.RespConfig(pattern='biot'), bss.ElectrodeDisplacementConfig(displacement_times=[1.0], shift_amplitudes=[0.2], noise_increments=[0.0]),
], ids=lambda config: type(config).__name__)
def test_configuration_files(config, tmp_path):
    cls = type(config)
    assert ConfigSerializer.from_dict(ConfigSerializer.to_dict(config), cls) == config
    assert ConfigSerializer.from_json(ConfigSerializer.to_json(config), cls) == config
    assert ConfigSerializer.from_yaml(ConfigSerializer.to_yaml(config), cls) == config
    path = str(tmp_path / 'config')
    ConfigSerializer.save_json(config, path + '.json')
    ConfigSerializer.save_yaml(config, path + '.yaml')
    assert ConfigSerializer.load_json(path + '.json', cls) == ConfigSerializer.load_yaml(path + '.yaml', cls) == config


# =====================================================================
# Numerical helpers and metrics
# =====================================================================

@pytest.mark.parametrize("highpass", [
    math_utils.chebyshev1_highpass, math_utils.chebyshev2_highpass, math_utils.ellip_highpass, math_utils.bessel_highpass
])
def test_highpass_filters(highpass):
    t = np.arange(5000) / 500.0
    slow, fast = np.sin(2 * np.pi * 0.5 * t), np.sin(2 * np.pi * 60.0 * t)
    assert power_db(highpass(slow, 500.0, 10.0), slow) < -40.0
    assert power_db(highpass(fast, 500.0, 10.0)[500:-500], fast[500:-500]) == pytest.approx(0.0, abs=2.1)
    assert highpass(fast + 7.0, 500.0, 0.0) == pytest.approx(fast - np.mean(fast))


def test_window():
    assert math_utils.apply_window(np.ones(64), 'hann') == pytest.approx(sp_signal.get_window('hann', 64))
    assert np.array_equal(math_utils.apply_window(np.ones(1)), np.ones(1))


def test_absolute_error_and_error_of_large_deflections():
    reference = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0])
    filtered = reference + np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4])
    assert distortion.compute_mae(reference, filtered) == pytest.approx(0.24)
    # Only the deflection counts: 4.0 against an error of 0.4
    assert distortion.compute_ste(reference, filtered, 100.0) == pytest.approx(20.0)
    assert distortion.compute_ste(np.array([reference, reference]), np.array([filtered, filtered]), 100.0) == pytest.approx(20.0)


@pytest.mark.parametrize("fs", [128.0, 500.0, 4000.0])
def test_band_power_ratio(fs):
    t = np.arange(int(40 * fs)) / fs
    signal = 2.0 * np.sin(2 * np.pi * 10.0 * t) + np.sin(2 * np.pi * 20.0 * t)
    assert spectral.compute_bandpower_ratio(signal, fs, (8.0, 13.0), (13.0, 30.0)) == pytest.approx(4.0, rel=0.01)
    assert spectral.compute_bandpower_ratio(np.zeros(1000), fs, (8.0, 13.0), (13.0, 30.0)) == 0.0


# =====================================================================
# Noise models and composition
# =====================================================================

def test_noise_created_without_a_signal():
    lsb = 5.0 / 2 ** 8
    rounding = bss.QuantizationNoise(n_bits=8, v_range=5.0, seed=1).generate(100000, 500.0)
    assert np.std(rounding) == pytest.approx(lsb / np.sqrt(12.0), rel=0.02) and np.max(np.abs(rounding)) <= 0.5 * lsb
    dithered = bss.QuantizationNoise(n_bits=8, v_range=5.0, dither=True, seed=1).generate(100000, 500.0)
    assert np.std(dithered) == pytest.approx(0.5 * lsb, rel=0.02)

    detachment = bss.SensorDetachmentNoise(detachment_time_s=1.0, transient_amplitude=3.0, seed=1).generate(1000, 500.0)
    assert not np.any(detachment[:500]) and detachment[500] == pytest.approx(3.0, abs=0.1)
    assert not np.any(bss.PacketLossNoise(loss_rate=0.5, seed=1).generate(1000, 500.0))


def test_schedule_for_several_channels():
    scheduler = bss.NoiseScheduler(bss.GaussianNoise(std=1.0, seed=1), bss.StepSchedule([5.0], [0.0, 2.0]), seed=1)
    noise = scheduler.generate_multichannel(3, 10000, 1000.0)
    assert not np.any(noise[:, :5000]) and np.std(noise[:, 5000:]) == pytest.approx(2.0, rel=0.05)
    parameters = scheduler.describe_parameters()
    assert parameters['noise_model'] == 'GaussianNoise' and 'StepSchedule' in parameters['schedule']
    assert parameters['noise_model_params']['std'] == 1.0


def test_several_noise_models_with_individual_snr():
    clean = bss.ECGGenerator(bss.ECGConfig(seed=1)).generate()
    total = CompositeSNRController([(bss.GaussianNoise(seed=2), 10.0), (bss.GaussianNoise(seed=3), 10.0)]).apply(clean, 500.0)
    # Two independent components of the same power: 3 dB less than one of them
    assert power_db(clean, total) == pytest.approx(10.0 - 10.0 * np.log10(2.0), abs=0.2)


# =====================================================================
# Records
# =====================================================================

def test_record_properties_files_and_plot(tmp_path):
    record = bss.SignalMixer(bss.ECGGenerator(bss.ECGConfig(seed=1)), [bss.GaussianNoise(seed=2)], target_snr_db=20.0).mix()
    assert record.is_valid and not record.has_artifacts
    assert record.dynamic_range == record.peak_to_peak == pytest.approx(np.ptp(record.noisy))
    assert record.dynamic_range_clean == record.peak_to_peak_clean == pytest.approx(np.ptp(record.clean))

    record.save(str(tmp_path / 'record.npz'))
    assert np.array_equal(SignalRecord.load(str(tmp_path / 'record.npz')).noisy, record.noisy)
    record.to_json(str(tmp_path / 'record.json'))
    assert np.allclose(SignalRecord.from_json(str(tmp_path / 'record.json')).noisy, record.noisy)

    figure = record.plot(show=False, filepath=str(tmp_path / 'record.png'))
    assert len(figure.axes) == 2 and (tmp_path / 'record.png').stat().st_size > 0
    plt.close(figure)

    detached = bss.SignalMixer(bss.ECGGenerator(bss.ECGConfig(seed=1)), [bss.BaselineWander(amplitude=5.0, seed=2)]).mix()
    detached = SignalRecord(signal_type='ecg', fs=500.0, t=detached.t, clean=detached.clean, noisy=detached.noisy + 9.0)
    assert detached.has_artifacts and not detached.is_valid


def test_record_metadata():
    metadata = SignalRecordMetadata(signal_type='ppg', fs=100.0, signal_duration_s=2.0, n_channels=1, n_samples=200)
    assert SignalRecordMetadata.from_dict(metadata.to_dict()) == metadata


def test_validation_report():
    report = bss.validate_signal(np.zeros(1000), 500.0, 'ecg')
    assert not report.is_valid and 'is_valid=False' in repr(report)
    assert json.loads(report.to_json())['warnings'] == report.warnings


# =====================================================================
# ECG
# =====================================================================

def test_corrected_qt_interval():
    # A rate of 60 bpm needs no correction; at 100 bpm the formulas give known values
    for method in ('bazett', 'fridericia', 'hodges', 'framingham'):
        assert ecg._compute_qtc(0.40, 1.0, method) == pytest.approx(0.40)
    assert ecg._compute_qtc(0.35, 0.6, 'bazett') == pytest.approx(0.35 / np.sqrt(0.6))
    assert ecg._compute_qtc(0.35, 0.6, 'fridericia') == pytest.approx(0.35 / np.cbrt(0.6))
    assert ecg._compute_qtc(0.35, 0.6, 'hodges') == pytest.approx(0.42)
    assert ecg._compute_qtc(0.35, 0.6, 'framingham') == pytest.approx(0.35 + 0.154 * 0.4)


def test_heart_vector_geometry():
    generator = bss.ECGGenerator(bss.ECGConfig(lead_type='vcg', hr_variability_std=0.0, seed=1))
    vcg = generator.generate()
    assert generator.dower_matrix.shape == (12, 3) and generator.get_12lead_labels()[:2] == ['I', 'II']
    assert ecg.interpolate_vcg_to_frank(generator.dower_matrix @ vcg, 500.0) == pytest.approx(vcg)
    # Normal frontal axis between -30 and +90 degrees; leads I and aVF are both positive
    assert 0.0 < generator.get_vcg_axis()['frontal_axis_deg'] < 90.0

    phase = np.linspace(0.0, 2.0 * np.pi, 1000, endpoint=False)
    circle = np.array([2.0 * np.cos(phase), 2.0 * np.sin(phase), np.zeros(1000)])
    assert ecg.vcg_loop_area(circle, 'frontal') == pytest.approx(4.0 * np.pi, rel=1e-3)
    assert ecg.vcg_loop_area(circle, 'sagittal') == ecg.vcg_loop_area(circle, 'transverse') == 0.0


def test_ecg_table():
    for lead_type, columns in (('single', ['V5']), ('vcg', ['X', 'Y', 'Z']), ('12lead', ecg.LEAD_NAMES)):
        generator = bss.ECGGenerator(bss.ECGConfig(lead_type=lead_type, lead_name='V5', duration_s=2.0, seed=1))
        table = generator.to_dataframe()
        assert list(table.columns) == columns and table.index.name == 'time_s'
        assert np.array_equal(np.squeeze(table.to_numpy().T), generator.generate_cached())


def test_complete_av_block_has_independent_rhythms():
    generator = bss.ECGGenerator(bss.ECGConfig(rhythm_type='complete_av_block', duration_s=60.0, seed=1))
    generator.generate()
    p_waves = [beat.r_time for beat in generator.beat_events if beat.beat_type == 'p_only']
    escapes = [beat.r_time for beat in generator.beat_events if beat.beat_type == 'escape']
    assert 60.0 < 60.0 / np.mean(np.diff(p_waves)) < 95.0
    assert 24.0 < 60.0 / np.mean(np.diff(escapes)) < 42.0
    delays = [min(r - p for p in p_waves if p <= r) for r in escapes[1:]]
    assert np.std(delays) > 0.1  # No fixed PR interval


@pytest.mark.parametrize("make, rhythm, options", [
    (ecg.make_normal_sinus, 'normal', dict(heart_rate=72.0)),
    (ecg.make_afib, 'afib', dict(heart_rate=85.0)),
    (ecg.make_vtach, 'vtach', {}),
    (ecg.make_stemi, 'stemi', dict(st_elevation=0.25, heart_rate=72.0)),
    (ecg.make_complete_av_block, 'complete_av_block', {}),
    (ecg.make_wenckebach, 'wenckebach', {}),
    (ecg.make_lbbb, 'lbbb', dict(heart_rate=72.0)),
    (ecg.make_rbbb, 'rbbb', dict(heart_rate=72.0)),
], ids=lambda value: getattr(value, '__name__', ''))
def test_ecg_shortcuts(make, rhythm, options):
    signal = make(duration_s=8.0, lead_type='single', seed=4)
    assert signal.shape == (4000,)
    if options:
        config = bss.ECGConfig(rhythm_type=rhythm, duration_s=8.0, seed=4, **options)
        if rhythm != 'normal':
            assert np.array_equal(signal, bss.ECGGenerator(config).generate())
    assert make(duration_s=2.0, seed=4).shape == (12, 1000)


def test_beats_of_an_ecg():
    generator = bss.ECGGenerator(bss.ECGConfig(duration_s=20.0, seed=1))
    signal = generator.generate()
    beats, peaks = ecg.segment_ecg_beats(signal, 500.0, pre_r_ms=200.0, post_r_ms=400.0)
    assert beats.shape == (len(peaks), 300) and len(peaks) >= 20
    assert np.all(np.argmax(beats, axis=1) == 100)
    template = ecg.average_beat_template(signal, 500.0)
    assert np.argmax(template) == 100 and np.max(template) == pytest.approx(np.max(signal), rel=0.05)
    assert ecg.average_beat_template(np.zeros(1000), 500.0).size == 0


def test_resampled_ecg():
    signal = bss.ECGGenerator(bss.ECGConfig(fs=500.0, lead_type='12lead', seed=1)).generate()
    resampled = ecg.resample_ecg(signal, 500.0, 250.0)
    assert resampled.shape == (12, 2500) and np.max(np.abs(resampled - signal[:, ::2])) < 0.02
    assert ecg.resample_ecg(signal[1], 500.0, 360.0).shape == (3600,)
    assert np.array_equal(ecg.resample_ecg(signal, 500.0, 500.0), signal)


# =====================================================================
# EDA
# =====================================================================

def test_skin_conductance_analysis():
    fs = 32.0
    generator = bss.EDAGenerator(bss.EDAConfig(
        fs=fs, duration_s=300.0, scl_amplitude_us=8.0, scl_drift_rate=0.0, event_rate_hz=0.05, seed=3
    ))
    signal = generator.generate()
    tonic, phasic = generator.decompose()
    assert tonic + phasic == pytest.approx(signal)
    # The tonic part is smooth, the phasic part has no level
    assert np.max(np.abs(np.diff(tonic))) * fs < 0.5 and abs(np.mean(phasic)) < 0.05
    features = generator.compute_features()
    assert features == eda.compute_eda_features(signal, fs)
    assert features['mean_scl_us'] == pytest.approx(np.mean(signal), rel=0.02)
    assert features['scr_rate_per_min'] == pytest.approx(3.0, abs=1.5)


def test_arousal_levels():
    generator = bss.EDAGenerator(bss.EDAConfig(duration_s=300.0, scl_amplitude_us=5.0, event_rate_hz=0.05, seed=1))
    low, normal, high = generator.generate_low_arousal(), generator.generate(), generator.generate_high_arousal()
    assert np.mean(low) < 0.7 * np.mean(normal) < 0.7 * 0.7 * np.mean(high)
    levels = [np.mean(make(seed=1)) for make in (eda.make_eda_sleep, eda.make_eda_resting, eda.make_eda_stress)]
    assert levels[0] < levels[1] < levels[2]
    assert len(eda.make_eda_sleep(duration_s=10.0, fs=16.0, seed=1)) == 160


def test_gaussian_skin_conductance_response():
    t = np.arange(-5.0, 20.0, 0.01)
    response = eda.scr_gaussian_derivative(t, amplitude=0.4, peak_time=3.0, sigma=1.0)
    assert not np.any(response[t < 0.0])
    assert t[np.argmax(response)] == pytest.approx(3.0, abs=0.02) and np.max(response) == pytest.approx(0.4)


# =====================================================================
# EEG
# =====================================================================

def test_alpha_peak_is_measured():
    for peak_hz in (9.0, 11.0):
        generator = bss.EEGGenerator(bss.EEGConfig(
            state='relaxed', duration_s=120.0, alpha_peak_hz=peak_hz, band_powers={'alpha': 1.0}, background_1f_power=0.1, seed=1
        ))
        assert eeg.measure_alpha_peak(generator.generate(), generator.fs) == pytest.approx(peak_hz, abs=2.0)
    t = np.arange(256 * 60) / 256.0
    assert eeg.measure_alpha_peak(np.sin(2 * np.pi * 9.5 * t), 256.0) == pytest.approx(9.5, abs=0.25)


@pytest.mark.parametrize("name, latency_s, sign", [
    ('generate_p300', 0.300, 1), ('generate_n400', 0.400, -1),
    ('generate_mismatch_negativity', 0.150, -1), ('generate_n200', 0.200, -1),
])
def test_event_related_potentials(name, latency_s, sign):
    generator = eeg.ERPGenerator(np.random.default_rng(0), 1000.0)
    t = np.arange(3000) / 1000.0
    potential = sign * getattr(generator, name)(1.0, t)
    assert t[np.argmax(potential)] == pytest.approx(1.0 + latency_s) and np.min(potential) >= 0.0


@pytest.mark.parametrize("n_channels", [1, 4])
def test_eeg_with_event_related_potentials(n_channels):
    generator = bss.EEGGenerator(bss.EEGConfig(duration_s=200.0, n_channels=n_channels, amplitude_uv=5.0, seed=1))
    signal, times = generator.generate_with_erp('p300')
    assert signal.shape[-1] == generator.n_samples and len(times) == 100
    # Averaging over the stimuli shows the potential of 8 uV after 300 ms
    epochs = [np.atleast_2d(signal)[:, int(256 * time):int(256 * time) + 200] for time in times]
    average = np.mean(epochs, axis=(0, 1))
    assert np.argmax(average) / 256.0 == pytest.approx(0.3, abs=0.06) and np.max(average) > 5.0
    with pytest.raises(ValueError, match='p500'):
        generator.generate_with_erp('p500')


def test_positive_occipital_transient():
    transients = eeg.SleepTransientGenerator(np.random.default_rng(0), 256.0)
    t = np.arange(512) / 256.0
    wave = transients.generate_pos(1.0, 30.0, t)
    assert np.max(wave) == pytest.approx(30.0) and t[np.argmax(wave)] == pytest.approx(1.0)
    assert np.sum(wave[t < 1.0]) < np.sum(wave[t > 1.0])  # Fast rise, slow fall


def test_band_powers_and_sleep_stages():
    powers = bss.EEGGenerator(bss.EEGConfig(state='relaxed', duration_s=60.0, seed=1)).get_band_powers()
    assert max(powers, key=powers.get) == 'alpha'
    deep = eeg.compute_sleep_staging_features(eeg.make_eeg_n3_sleep(n_channels=1, seed=1), 256.0, epoch_s=30.0)
    awake = eeg.compute_sleep_staging_features(eeg.make_eeg_awake_active(duration_s=60.0, n_channels=1, seed=1), 256.0, epoch_s=30.0)
    assert len(deep) == len(awake) == 2
    assert deep[0]['delta_ratio'] > 0.6 > awake[0]['delta_ratio']
    assert deep[0]['spectral_edge_95_hz'] < awake[0]['spectral_edge_95_hz']


@pytest.mark.parametrize("make, state", [
    (eeg.make_eeg_awake_active, 'active'), (eeg.make_eeg_relaxed, 'relaxed'), (eeg.make_eeg_n2_sleep, 'n2_sleep'),
    (eeg.make_eeg_n3_sleep, 'n3_sleep'), (eeg.make_eeg_tonic_clonic, 'tonic_clonic'), (eeg.make_eeg_absence, 'absence'),
    (eeg.make_eeg_rem_sleep, 'rem_sleep'),
], ids=lambda value: value if isinstance(value, str) else '')
def test_eeg_shortcuts(make, state):
    expected = bss.EEGGenerator(bss.EEGConfig(state=state, duration_s=8.0, n_channels=2, seed=6)).generate()
    assert np.array_equal(make(duration_s=8.0, n_channels=2, seed=6), expected)


def test_several_eeg_states():
    with pytest.warns(UserWarning, match='daydream'):
        signals = eeg.batch_generate_eeg_states(['relaxed', 'n3_sleep', 'daydream'], duration_s=4.0, n_channels=2, seed=1)
    assert set(signals) == {'relaxed', 'n3_sleep'} and signals['relaxed'].shape == (2, 1024)


# =====================================================================
# EMG
# =====================================================================

def test_high_density_emg():
    generator = bss.EMGGenerator(bss.EMGConfig(fs=1000.0, duration_s=20.0, seed=1))
    single = generator.generate()
    array = generator.generate_high_density_semg(n_channels=16, inter_electrode_distance_mm=10.0)
    assert array.shape == (16, 20000) and np.allclose(array[0], single)
    assert np.std(array, axis=1) == pytest.approx(np.full(16, 500.0), rel=0.05)
    correlation = np.corrcoef(array)
    assert correlation[0, 1] == pytest.approx(np.exp(-10.0 / 25.0), abs=0.05)
    assert correlation[0, 4] == pytest.approx(np.exp(-10.0 / 25.0), abs=0.05)  # Next row of the 4 x 4 grid
    assert correlation[0, 15] == pytest.approx(np.exp(-10.0 * np.hypot(3, 3) / 25.0), abs=0.05)


def test_emg_features():
    generator = bss.EMGGenerator(bss.EMGConfig(fs=2000.0, duration_s=10.0, amplitude_uv=300.0, seed=1))
    signal = generator.generate()
    features = generator.compute_features()
    assert features == generator.compute_emg_features()
    assert features['rms_uv'] == pytest.approx(300.0, rel=0.01)
    assert features['mean_abs_value_uv'] == pytest.approx(300.0 * np.sqrt(2.0 / np.pi), rel=0.02)  # Gaussian noise
    assert features['waveform_length'] == pytest.approx(np.sum(np.abs(np.diff(signal))))
    # Rice's formula: zero crossings of Gaussian noise from the second moment of its spectrum
    f, psd = sp_signal.welch(signal, 2000.0, nperseg=2048)
    expected = 2.0 * np.sqrt(np.sum(f ** 2 * psd) / np.sum(psd))
    assert features['zero_crossing_rate_hz'] == pytest.approx(expected, rel=0.03)
    assert features['median_freq_hz'] == pytest.approx(255.0, rel=0.06)


def test_complex_polyphasic_potential():
    t = np.linspace(-0.01, 0.01, 401)
    potential = emg.generate_muap_complex_polyphasic(t, 100.0, 6.0, np.random.default_rng(1))
    assert np.max(np.abs(potential)) == pytest.approx(100.0) and abs(potential[0]) < 1.0
    significant = potential[np.abs(potential) > 5.0]
    assert np.count_nonzero(np.diff(np.sign(significant))) >= 2


@pytest.mark.parametrize("make, options", [
    (emg.make_normal_semg, dict(emg_type='surface', contraction_level=0.5)),
    (emg.make_neuropathic_iemg, dict(emg_type='intramuscular', pathology='neuropathic')),
    (emg.make_myopathic_iemg, dict(emg_type='intramuscular', pathology='myopathic')),
    (emg.make_als_iemg, dict(emg_type='intramuscular', pathology='als')),
    (emg.make_parkinsons_tremor_semg, dict(emg_type='surface', pathology='parkinsons_tremor', contraction_level=0.3)),
    (emg.make_ramp_emg, dict(emg_type='surface', envelope_type='ramp', ramp_duration_s=2.0)),
], ids=lambda value: getattr(value, '__name__', ''))
def test_emg_shortcuts(make, options):
    signal = make(duration_s=5.0, amplitude_uv=400.0, fs=4000.0, seed=2)
    config = bss.EMGConfig(fs=4000.0, duration_s=5.0, amplitude_uv=400.0, seed=2, **options)
    assert np.array_equal(signal, bss.EMGGenerator(config).generate())


def test_parkinsonian_tremor_frequency():
    signal = emg.make_parkinsons_tremor_semg(duration_s=20.0, seed=1)
    envelope = np.convolve(np.abs(signal), np.ones(80) / 80.0, mode='same')
    assert 4.0 <= main_frequency(envelope, 2000.0, lowest=1.0) <= 6.0


def test_several_emg_pathologies():
    with pytest.warns(UserWarning, match='unknown'):
        signals = emg.batch_generate_emg_pathologies(['normal', 'neuropathic', 'myopathic', 'unknown'], duration_s=2.0, seed=1)
    assert set(signals) == {'normal', 'neuropathic', 'myopathic'}
    assert np.std(signals['myopathic']) < np.std(signals['normal']) < np.std(signals['neuropathic'])


# =====================================================================
# PPG
# =====================================================================

def test_ppg_derivatives():
    generator = bss.PPGGenerator(bss.PPGConfig(fs=200.0, duration_s=20.0, seed=1))
    signal = generator.generate()
    assert generator.get_vpg() == pytest.approx(np.gradient(signal, 1.0 / 200.0))
    assert generator.get_apg() == pytest.approx(np.gradient(np.gradient(signal, 1.0 / 200.0), 1.0 / 200.0))
    # With a derivative configured, both still refer to the pulse wave behind it
    config = bss.PPGConfig(fs=200.0, duration_s=20.0, derivative='vpg', seed=1)
    generator = bss.PPGGenerator(config)
    velocity = generator.generate()
    assert np.corrcoef(velocity, generator.get_vpg())[0, 1] == pytest.approx(1.0)


@pytest.mark.parametrize("rate_hz", [0.15, 0.25, 0.35])
def test_breathing_rate_from_ppg(rate_hz):
    config = bss.PPGConfig(fs=125.0, duration_s=120.0, resp_rate=rate_hz, resp_modulation=0.3, seed=1)
    signal = bss.PPGGenerator(config).generate()
    assert ppg.extract_respiratory_rate_from_ppg(signal, 125.0) == pytest.approx(rate_hz, abs=0.02)


@pytest.mark.parametrize("make, rate", [
    (ppg.make_ppg_normal, 72.0), (ppg.make_ppg_tachycardia, 110.0), (ppg.make_ppg_bradycardia, 45.0)
])
def test_ppg_shortcuts(make, rate):
    signal = make(duration_s=60.0, seed=1)
    assert signal.shape == (7500,)
    assert ppg.compute_ppg_features(signal, 125.0)['mean_hr_bpm'] == pytest.approx(rate, rel=0.03)


def test_dicrotic_notch():
    t = np.arange(1000) / 1000.0
    notch = ppg.ppg_dicrotic_notch(t, notch_time=0.4, amplitude=0.2, sigma=0.02)
    assert np.min(notch) == pytest.approx(-0.2) and t[np.argmin(notch)] == pytest.approx(0.4)


# =====================================================================
# Respiration
# =====================================================================

@pytest.mark.parametrize("shape, low, high", [
    ('harmonic', -1.0, 1.0), ('sigmoid', -1.0, 1.0), ('volume', 0.0, 1.0), ('triangular', 0.0, 1.0), ('sinusoidal', -1.0, 1.0)
])
def test_breath_templates(shape, low, high):
    t = np.linspace(0.0, 4.0, 4001)
    breath = resp.generate_single_breath_template(t, 4.0, 0.35, 1.0, waveform_type=shape)
    assert np.min(breath) == pytest.approx(low, abs=0.01) and np.max(breath) == pytest.approx(high, abs=0.01)
    assert breath[0] == pytest.approx(breath[-1], abs=0.01)
    if shape in ('sigmoid', 'volume', 'triangular'):
        assert t[np.argmax(breath)] == pytest.approx(0.35 * 4.0, abs=0.01)  # End of the inspiration


@pytest.mark.parametrize("pattern, configured_hz, rate_hz", [('tachypnea', 0.5, 0.5), ('hyperventilation', 0.6, 0.6), ('tachypnea', 0.2, 25 / 60)])
def test_fast_breathing_patterns(pattern, configured_hz, rate_hz):
    generator = bss.RespGenerator(bss.RespConfig(duration_s=120.0, resp_rate_hz=configured_hz, pattern=pattern, seed=1))
    assert main_frequency(generator.generate(), generator.fs) == pytest.approx(rate_hz, rel=0.1)


def test_heartbeat_follows_the_breathing():
    generator = bss.RespGenerator(bss.RespConfig(fs=50.0, duration_s=300.0, resp_rate_hz=0.25, seed=1))
    breathing, rr_intervals = generator.generate_with_heartbeat_coupling(hr_bpm=60.0)
    assert breathing.shape == (15000,) and np.mean(rr_intervals) == pytest.approx(1.0, abs=0.02)
    # Tachogram on a uniform grid: its main frequency is the breathing rate
    beats = np.cumsum(rr_intervals)
    tachogram = np.interp(np.arange(0.0, 290.0, 0.25), beats, rr_intervals)
    assert main_frequency(tachogram, 4.0, lowest=0.1) == pytest.approx(0.25, abs=0.02)


def test_apneas_are_detected():
    generator = bss.RespGenerator(bss.RespConfig(fs=50.0, duration_s=300.0, pattern='cheyne_stokes', seed=1))
    signal = generator.generate()
    events = generator.detect_apneas(min_duration_s=8.0)
    assert events == resp.detect_apnea_events(signal, 50.0, min_apnea_duration_s=8.0) and len(events) >= 2
    assert not bss.RespGenerator(bss.RespConfig(fs=50.0, duration_s=120.0, seed=1)).detect_apneas(5.0)


@pytest.mark.parametrize("make, options", [
    (resp.make_resp_normal, {}),
    (resp.make_resp_cheyne_stokes, dict(pattern='cheyne_stokes')),
    (resp.make_resp_hyperventilation, dict(pattern='hyperventilation', resp_rate_hz=0.5)),
], ids=lambda value: getattr(value, '__name__', ''))
def test_respiration_shortcuts(make, options):
    config = bss.RespConfig(fs=50.0, duration_s=60.0, seed=3, **options)
    assert np.array_equal(make(duration_s=60.0, seed=3), bss.RespGenerator(config).generate())


def test_several_breathing_patterns():
    with pytest.warns(UserWarning, match='yoga'):
        signals = resp.batch_generate_resp_patterns(['normal', 'kussmaul', 'yoga'], duration_s=20.0, seed=1)
    assert set(signals) == {'normal', 'kussmaul'} and signals['normal'].shape == (1000,)
