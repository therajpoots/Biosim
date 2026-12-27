"""
Tests of options, several channels, limits and error messages that the other test modules
do not reach.
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import signal as sp_signal
from scipy import stats

import biosignal_simulator as bss
from biosignal_simulator import cli
from biosignal_simulator.core import config as config_module
from biosignal_simulator.core import math_utils
from biosignal_simulator.core.base import BaselineRemovalMethod, BaseNoiseModel, ParameterValidationError
from biosignal_simulator.core.record import SignalRecord, to_serializable
from biosignal_simulator.io import BiosignalExporter, BiosignalImporter
from biosignal_simulator.metrics import distortion, snr, spectral
from biosignal_simulator.signals import ecg, eda, eeg, emg, resp
from biosignal_simulator.utils import visualization


def make_ecg(**config):
    """ECG generator with a fixed seed."""
    return bss.ECGGenerator(bss.ECGConfig(**{'seed': 1, **config}))


def rms(signal):
    return np.sqrt(np.mean(np.square(signal)))


# =====================================================================
# Limits of the configuration
# =====================================================================

INVALID_SETTINGS = {
    bss.ECGConfig: dict(
        fs=[10.0, 6000.0], duration_s=[0.0, -1.0], heart_rate=[30.0, 250.0], hr_variability_std=[-0.1, 0.6],
        p_amplitude=[-0.1, 2.5], qrs_amplitude=[0.1, 4.0], t_amplitude=[-0.1, 2.5], qrs_width=[0.01, 0.3],
        pr_interval=[0.01, 0.5], st_elevation=[-3.0, 3.0], lead_name=['V9'], lead_type=['holter'], rhythm_type=['waltz'],
    ),
    bss.EEGConfig: dict(
        fs=[10.0, 5000.0], duration_s=[0.0], band_powers=[{'sigma': 1.0}, {'alpha': -1.0}], background_1f_power=[-0.1, 1.5],
        alpha_peak_hz=[3.0, 20.0], n_channels=[0], corr_matrix=[[[1.0, 0.5]]], amplitude_uv=[0.0], state=['daydream'],
    ),
    bss.EMGConfig: dict(
        duration_s=[0.0], fmax_hz=[5000.0], envelope_type=['zigzag'], burst_rate_hz=[-1.0], burst_duration_s=[-1.0],
        ramp_duration_s=[-1.0], burst_amplitude=[-1.0], contraction_level=[-0.1], amplitude_uv=[-5.0],
        emg_type=['optical'], pathology=['tired'],
    ),
    bss.PPGConfig: dict(
        fs=[1.0], duration_s=[0.0], heart_rate=[10.0, 400.0], systolic_fraction=[0.0, 0.7], dicrotic_fraction=[-0.1, 1.5],
        resp_modulation=[-0.1, 0.9], resp_rate=[0.0, 3.0], rhythm=['vtach'], stiffness_factor=[-0.1, 2.0], derivative=['third'],
    ),
    bss.EDAConfig: dict(
        fs=[0.5], duration_s=[0.0], scl_amplitude_us=[-1.0], event_rate_hz=[-0.1, 6.0], scr_rise_s=[0.0, 11.0],
        scr_decay_s=[0.5, 40.0], drift_type=['zigzag'],
    ),
    bss.RespConfig: dict(
        fs=[1.0, 2000.0], duration_s=[0.0], resp_rate_hz=[0.0], amplitude=[0.0], harmonic_k=[-0.1, 1.0],
        phase_noise_std=[-0.1, 0.6], pattern=['yoga'],
    ),
    bss.GaussianNoiseConfig: dict(std=[-1.0]),
    bss.ColoredNoiseConfig: dict(std=[-1.0], method=['magic']),
    bss.BaselineWanderConfig: dict(amplitude=[-1.0], f_resp_variation=[-1.0], resp_fraction=[-1.0]),
    bss.PowerlineNoiseConfig: dict(f_line_hz=[0.0], n_harmonics=[0], amplitude=[-1.0], freq_std_hz=[-1.0]),
    bss.MotionArtifactConfig: dict(lf_amplitude=[-1.0], lf_fmin_hz=[20.0], impact_rate_hz=[-1.0], impact_decay_s=[0.0]),
    bss.ElectrodeNoiseConfig: dict(popcorn_amplitude=[-1.0], popcorn_rate_hz=[-1.0], impedance_ohms=[-1.0], bandwidth_hz=[-1.0]),
    bss.EMGArtifactConfig: dict(fmin_hz=[600.0], burst_rate_hz=[-1.0], amplitude_fraction=[-1.0]),
    bss.ImpulseNoiseConfig: dict(rate_hz=[-1.0], amplitude_scale=[-1.0], polarity=['sideways']),
    bss.QuantizationNoiseConfig: dict(n_bits=[2, 64], v_range=[0.0]),
    bss.CrosstalkNoiseConfig: dict(coupling_factor=[-1.0], source_type=['radio']),
    bss.SensorDetachmentConfig: dict(detachment_time_s=[-1.0], transient_duration_s=[-1.0], noise_level_uv=[-1.0]),
    bss.ElectrodeDisplacementConfig: dict(displacement_times=[[-1.0, 2.0], [1.0]]),
    bss.LightLeakageConfig: dict(leakage_amplitude=[-1.0], modulation_frequency_hz=[-1.0], f_line_hz=[0.0], harmonic_leakage=[-1.0]),
    bss.PacketLossConfig: dict(loss_rate=[-0.1, 1.1], burst_length_samples=[0], interpolation_mode=['guess']),
}


@pytest.mark.parametrize("config_class, field, value", [
    pytest.param(cls, field, value, id=f"{cls.__name__}-{field}-{value}")
    for cls, settings in INVALID_SETTINGS.items() for field, values in settings.items() for value in values
])
def test_settings_out_of_range_are_rejected(config_class, field, value):
    config_class()
    with pytest.raises(ValueError):
        config_class(**{field: value})


def test_presets_and_sweeps():
    presets = config_module.ClinicalPresets
    makers = {name: getattr(presets, name) for name in dir(presets) if name.startswith('get_') and name != 'get_sleep_eeg'}
    makers.update({
        stage: lambda stage=stage: presets.get_sleep_eeg(stage)
        for stage in ('awake_active', 'awake_relaxed', 'n1_sleep', 'n2_sleep', 'n3_deep_sleep', 'rem_sleep')
    })
    assert len(makers) >= 9
    for name, make in makers.items():
        preset = make()
        generator_class = next(
            getattr(bss, f'{kind}Generator') for kind in ('ECG', 'EEG', 'EMG', 'PPG', 'EDA', 'Resp')
            if isinstance(preset, getattr(bss, f'{kind}Config'))
        )
        assert np.all(np.isfinite(generator_class(preset).generate())), name
    with pytest.raises(ValueError, match='nap'):
        presets.get_sleep_eeg('nap')

    base = bss.ECGConfig()
    with pytest.warns(UserWarning, match='500'):
        configs = bss.sweep_config(base, 'heart_rate', [60.0, 500.0, 90.0])
    assert [config.heart_rate for config in configs] == [60.0, 90.0] and base.heart_rate == 75.0
    with pytest.raises(ValueError, match='pulse'):
        bss.sweep_config(base, 'pulse', [60.0])
    with pytest.warns(UserWarning), pytest.raises(ValueError, match='all 2'):
        bss.sweep_config(base, 'heart_rate', [500.0, 600.0])


def test_baseline_fractions_are_normalized():
    with pytest.warns(UserWarning):
        config = bss.BaselineWanderConfig(resp_fraction=2.0, drift_fraction=1.0, trend_fraction=1.0)
    assert (config.resp_fraction, config.drift_fraction, config.trend_fraction) == pytest.approx((0.5, 0.25, 0.25))


# =====================================================================
# Base classes
# =====================================================================

class Ramp(BaseNoiseModel):
    """Noise model of a user: only `generate` is needed."""

    def generate(self, n_samples, fs):
        return self.rng.uniform() * np.arange(n_samples) / fs


def test_user_defined_classes():
    channels = Ramp(seed=1).generate_multichannel(3, 100, 50.0)
    assert channels.shape == (3, 100) and len(np.unique(channels[:, -1])) == 3
    record = bss.SignalMixer(make_ecg(lead_type='vcg'), [Ramp(seed=1)], target_snr_db=10.0).mix()
    assert record.snr_db == pytest.approx(10.0) and list(record.noise_components) == ['Ramp']
    with pytest.raises(TypeError, match='ECGConfig'):
        bss.GaussianNoise(bss.ECGConfig())


@pytest.mark.parametrize("settings", [dict(fs=0.0), dict(duration_s=0.0), dict(n_channels=0), dict(fs=1.0, duration_s=0.1)])
def test_invalid_base_settings(settings):
    class Constant(bss.BaseSignal):
        generate = validate_parameters = lambda self: None

    try:
        with pytest.raises(ParameterValidationError):
            Constant(**{'fs': 100.0, 'duration_s': 1.0, 'n_channels': 1, **settings})
    finally:
        type(bss.BaseSignal)._registry.pop('constant')


def test_simple_baseline_methods():
    generator = make_ecg(duration_s=5.0)
    clean = generator.generate()
    line = 3.0 + 0.5 * generator.t
    assert np.mean(generator.remove_baseline('mean', signal=clean + 3.0)) == pytest.approx(0.0, abs=1e-12)
    corrected = generator.remove_baseline(BaselineRemovalMethod.LINEAR, signal=clean + line)
    assert corrected == pytest.approx(generator.remove_baseline('linear', signal=clean), abs=1e-9)
    assert generator.resample(500.0) == pytest.approx(clean)
    with pytest.raises(ValueError, match='magic'):
        generator.remove_baseline('magic')
    with pytest.raises(ParameterValidationError):
        generator.resample(-1.0)


def test_plots_of_generators_and_noise(tmp_path):
    figure = make_ecg(lead_type='vcg').plot(show=False, filepath=str(tmp_path / 'signal.png'))
    assert len(figure.axes[0].lines) == 3
    figure_of_noise = bss.PinkNoise(seed=1).plot(500, 100.0, show=False, filepath=str(tmp_path / 'noise.png'))
    assert (tmp_path / 'signal.png').exists() and (tmp_path / 'noise.png').exists()
    plt.close(figure)
    plt.close(figure_of_noise)


# =====================================================================
# Metrics
# =====================================================================

@pytest.mark.parametrize("metric", [
    lambda a, b: snr.compute_snr_segmental(a, b, 250.0),
    lambda a, b: snr.compute_snr_narrowband(a, b, 250.0, 5.0, 35.0), lambda a, b: snr.compute_snr_spectral(a, b, 250.0),
    lambda a, b: snr.compute_snr_adaptive(b, 250.0), lambda a, b: list(snr.compute_snr_wavelet(a, b, 250.0).values()),
    distortion.compute_psnr, distortion.compute_mse, distortion.compute_mae, distortion.compute_prd, distortion.compute_prdn,
    distortion.compute_ssim_1d, distortion.compute_correlation,
    lambda a, b: spectral.compute_median_frequency(b, 250.0), lambda a, b: spectral.compute_mean_frequency(b, 250.0),
    lambda a, b: spectral.compute_spectral_edge_frequency(b, 250.0), lambda a, b: spectral.compute_spectral_entropy(b, 250.0),
    lambda a, b: spectral.compute_spectral_flatness(b, 250.0), lambda a, b: spectral.compute_band_power(b, 250.0, 5.0, 35.0),
    lambda a, b: spectral.compute_thd(b, 250.0),
])
def test_metrics_of_several_channels_are_averages(metric):
    clean = make_ecg(fs=250.0, lead_type='vcg').generate()
    noisy = clean + 0.02 * np.random.default_rng(1).normal(size=clean.shape)
    single = np.mean([metric(c, n) for c, n in zip(clean, noisy)], axis=0)
    assert metric(clean, noisy) == pytest.approx(single)


def test_wideband_snr_of_several_channels_is_the_ratio_of_the_total_power():
    clean, noise = np.array([[2.0] * 100, [0.0] * 100]), np.array([[1.0] * 100, [1.0] * 100])
    assert snr.compute_snr_wideband(clean, clean + noise, 100.0) == pytest.approx(10.0 * np.log10(2.0))


def test_metrics_of_identical_and_silent_signals():
    signal, silence = make_ecg().generate(), np.zeros(5000)
    assert snr.compute_snr_wideband(signal, signal, 500.0) == 100.0
    assert snr.compute_snr_wideband(silence, signal, 500.0) == -100.0
    assert distortion.compute_psnr(signal, signal) == 100.0 and distortion.compute_psnr(silence, signal) == -100.0
    assert distortion.compute_correlation(silence, signal) == 0.0 and distortion.compute_ssim_1d(signal, signal) == 1.0
    assert snr.compute_snr_segmental(signal[:100], signal[:100], 500.0) == pytest.approx([100.0])
    for metric in (spectral.compute_median_frequency, spectral.compute_mean_frequency, spectral.compute_spectral_entropy,
                   spectral.compute_spectral_edge_frequency, spectral.compute_spectral_flatness, spectral.compute_thd):
        assert metric(silence, 500.0) == 0.0


def test_invalid_metric_arguments():
    signal = make_ecg().generate()
    with pytest.raises(ValueError, match='segment_s'):
        snr.compute_snr_segmental(signal, signal, 500.0, segment_s=0.0)
    with pytest.raises(ValueError, match='fmin'):
        snr.compute_snr_narrowband(signal, signal, 500.0, 40.0, 5.0)
    with pytest.raises(ValueError, match='No frequencies'):
        snr.compute_snr_spectral(signal, signal, 500.0, 300.0, 400.0)
    with pytest.raises(ValueError, match='Percentile'):
        spectral.compute_spectral_edge_frequency(signal, 500.0, 120.0)
    with pytest.raises(ValueError, match='1-D'):
        spectral.compute_psd(np.zeros((2, 100)), 500.0)
    for arguments in ((-1.0, 5.0), (5.0, 5.0)):
        with pytest.raises(ValueError):
            math_utils.bandpower(signal, 500.0, *arguments)


def test_blind_snr_of_a_signal_with_pauses():
    rng = np.random.default_rng(1)
    t = np.arange(60 * 250) / 250.0
    signal = np.where(t % 10.0 < 5.0, np.sin(2 * np.pi * 5.0 * t), 0.0)
    noise = rng.normal(0.0, 0.1, size=len(t))
    true_snr = 10.0 * np.log10(np.mean(signal ** 2) / np.mean(noise ** 2))
    assert snr.compute_snr_adaptive(signal + noise, 250.0, window_s=1.0) == pytest.approx(true_snr, abs=1.0)


def test_periodogram_and_unbiased_statistics():
    rng = np.random.default_rng(1)
    noise = rng.gamma(2.0, size=5000)
    f, psd = spectral.compute_psd(noise, 100.0, method='periodogram')
    assert np.sum(psd) * f[1] == pytest.approx(np.var(noise), rel=0.01)
    assert math_utils.bandpower(noise, 100.0, 10.0, 20.0, method='periodogram') == pytest.approx(0.2 * np.var(noise), rel=0.1)
    assert math_utils.compute_skewness(noise, bias=False) == pytest.approx(stats.skew(noise, bias=False))


# =====================================================================
# Schedules, injected artifacts and mixing
# =====================================================================

@pytest.mark.parametrize("make", [
    lambda: bss.StepSchedule([], []), lambda: bss.StepSchedule([1.0], []), lambda: bss.StepSchedule([1.0], [1, 2, 3]),
    lambda: bss.StepSchedule([2.0, 1.0], [1, 2]), lambda: bss.RampSchedule([0.0, 1.0], [1.0]), lambda: bss.RampSchedule([0.0], [1.0]),
    lambda: bss.RampSchedule([1.0, 0.0], [1.0, 2.0]), lambda: bss.PeriodicSchedule(1.0, 0.5, frequency_hz=0.0),
    lambda: bss.SigmoidSchedule(0.0, 1.0, 5.0, slope=0.0), lambda: bss.StochasticSchedule(1.0, step_std=-1.0),
    lambda: bss.CompositeSchedule(bss.StepSchedule([1.0], [1.0]), 2.0, operator='divide'),
    lambda: bss.CompositeSNRController([]),
    lambda: bss.CompositeSNRController([(bss.GaussianNoise(), 900.0)]), lambda: bss.SNRController(bss.GaussianNoise(), 900.0),
])
def test_invalid_schedules_and_controllers(make):
    with pytest.raises(ValueError):
        make()


def test_combined_schedules():
    t = np.linspace(0.0, 10.0, 11)
    ramp, step = bss.RampSchedule([0.0, 10.0], [0.0, 10.0]), bss.StepSchedule([5.0], [6.0, 2.0])
    assert np.array_equal(bss.CompositeSchedule(ramp, step, 'max').get_envelope(t), np.maximum(t, np.where(t < 5, 6.0, 2.0)))
    assert np.array_equal(bss.CompositeSchedule(ramp, 3.0, 'min').get_envelope(t), np.minimum(t, 3.0))
    sigmoid = bss.SigmoidSchedule(1.0, 3.0, midpoint_s=5.0, slope=2.0).get_envelope(t)
    assert sigmoid[5] == pytest.approx(2.0) and sigmoid[0] == pytest.approx(1.0, abs=1e-3) and np.all(np.diff(sigmoid) > 0.0)
    periodic = bss.PeriodicSchedule(1.0, 0.5, frequency_hz=0.25).get_envelope(np.array([0.0, 1.0, 3.0]))
    assert periodic == pytest.approx([1.0, 1.5, 0.5])
    for operation in (lambda: ramp + 'a', lambda: ramp * 'a', lambda: ramp - 'a', lambda: 'a' - ramp):
        with pytest.raises(TypeError):
            operation()


def test_injected_artifacts():
    silence = np.zeros((3, 5000))
    injector = bss.ArtifactInjector()
    injector.add(bss.GaussianNoise(std=1.0, seed=1), [2.0], duration_s=1.0, target_channels=[1], fade_in_s=0.2, fade_out_s=0.2)
    noisy = injector.apply(silence, 500.0)
    assert not np.any(noisy[[0, 2]]) and not np.any(noisy[1, :1000]) and not np.any(noisy[1, 1500:])
    assert rms(noisy[1, 1000:1020]) < 0.5 < rms(noisy[1, 1150:1350])

    coupled = bss.ArtifactInjector(spatial_coupling=np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.25, 1.0]]))
    coupled.add(bss.GaussianNoise(std=1.0, seed=1), [2.0], duration_s=1.0, target_channels=[1])
    noisy = coupled.apply(silence, 500.0)
    assert noisy[0] == pytest.approx(0.5 * noisy[1]) and noisy[2] == pytest.approx(0.25 * noisy[1])
    with pytest.raises(ValueError, match='match signal channels'):
        coupled.apply(np.zeros((2, 100)), 500.0)
    with pytest.raises(ValueError, match='square'):
        bss.ArtifactInjector(spatial_coupling=np.ones((2, 3)))

    jittered = bss.ArtifactInjector()
    jittered.add(bss.GaussianNoise(seed=1), [2.0, 6.0], duration_s=0.5, jitter_std_s=0.2)
    onsets = np.flatnonzero(np.diff((np.abs(jittered.apply(np.zeros(5000), 500.0)) > 0.0).astype(int)) == 1) / 500.0
    assert len(onsets) == 2 and not np.allclose(onsets, [2.0, 6.0], atol=0.01) and np.allclose(onsets, [2.0, 6.0], atol=1.0)
    for settings in (dict(duration_s=0.0), dict(duration_s=1.0, fade_in_s=-1.0), dict(duration_s=0.1, fade_in_s=0.1),
                     dict(duration_s=1.0, amplitude_scale=-1.0)):
        with pytest.raises(ValueError):
            injector.add(bss.GaussianNoise(), [1.0], **settings)


def test_injected_impulses_are_never_empty():
    injector = bss.ArtifactInjector()
    model = bss.ImpulseNoise(rate_hz=0.01, seed=1)
    injector.add(model, [1.0, 2.0, 3.0], duration_s=0.2, fade_in_s=0.0, fade_out_s=0.0)
    artifacts = injector.apply(np.zeros(2500), 500.0)
    assert all(np.any(artifacts[start:start + 100]) for start in (500, 1000, 1500)) and model.config.rate_hz == 0.01


def test_mixer_messages_and_composite_signals():
    with pytest.raises(ValueError, match='cannot be scaled'):
        bss.SignalMixer(make_ecg(), [(bss.QuantizationNoise(), 20.0)]).mix()
    with pytest.raises(TypeError, match='str'):
        bss.SignalMixer(make_ecg(), ['gaussian']).mix()
    breathing = bss.RespGenerator(bss.RespConfig(fs=500.0, duration_s=10.0, seed=2))
    record = bss.SignalMixer(make_ecg(), [], composite_signals=[(breathing, 0.1)]).mix()
    assert record.clean == pytest.approx(make_ecg().generate() + 0.1 * breathing.generate_cached())
    assert record.metadata['composite_signals'][0]['signal_type'] == 'resp'


@pytest.mark.parametrize("channel_wise", [True, False])
def test_snr_of_several_channels(channel_wise):
    clean = make_ecg(lead_type='12lead').generate()
    noise = bss.SNRController(bss.GaussianNoise(seed=1), 10.0, channel_wise=channel_wise).apply(clean, 500.0)
    single = 10.0 * np.log10(np.mean(clean ** 2, axis=1) / np.mean(noise ** 2, axis=1))
    if channel_wise:
        assert single == pytest.approx(np.full(12, 10.0), abs=0.01)
    else:
        assert np.ptp(single) > 5.0
        assert 10.0 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2)) == pytest.approx(10.0)


# =====================================================================
# Noise models
# =====================================================================

@pytest.mark.parametrize("distribution, params, kurtosis", [
    ('uniform', {}, -1.2), ('laplacian', {}, 3.0), ('student_t', {'df': 10.0}, 1.0), ('gaussian', {}, 0.0),
])
def test_noise_distributions(distribution, params, kurtosis):
    noise = bss.GaussianNoise(std=2.0, mean=1.0, distribution=distribution, distribution_params=params, seed=1).generate(400000, 500.0)
    assert np.std(noise) == pytest.approx(2.0, rel=0.01) and np.mean(noise) == pytest.approx(1.0, abs=0.02)
    assert stats.kurtosis(noise) == pytest.approx(kurtosis, abs=0.25)


def test_noise_envelopes_of_several_channels():
    model = bss.GaussianNoise(envelope_type='exponential', envelope_params={'decay_rate': 0.5}, seed=1)
    noise = model.generate_multichannel(3, 50000, 5000.0)
    ratio = np.std(noise[:, -5000:], axis=1) / np.std(noise[:, :5000], axis=1)
    assert ratio == pytest.approx(np.full(3, np.exp(-0.5 * 9.0)), rel=0.1)
    swing = bss.GaussianNoise(envelope_type='sinusoidal', envelope_params={'freq_hz': 0.5, 'depth': 0.8}, seed=1).generate(100000, 50000.0)
    assert np.std(swing[20000:30000]) / np.std(swing[70000:80000]) == pytest.approx(1.8 / 0.2, rel=0.15)
    walk = bss.GaussianNoise(envelope_type='random_walk', seed=1).generate(1000, 100.0)
    assert np.all(np.isfinite(walk)) and np.any(walk)


@pytest.mark.parametrize("make", [
    lambda: bss.GaussianNoise(distribution='poisson'), lambda: bss.GaussianNoise(envelope_type='square'),
    lambda: bss.GaussianNoise(distribution='student_t', distribution_params={'df': -1.0}),
    lambda: bss.GaussianNoise(distribution='cauchy', distribution_params={'scale': 0.0}),
    lambda: bss.GaussianNoise(spatial_correlation=np.ones((2, 3))), lambda: bss.GaussianNoise(spatial_correlation=np.array([[1.0, 0.5], [0.1, 1.0]])),
    lambda: bss.GaussianNoise(spatial_correlation=np.array([[1.0, 2.0], [2.0, 1.0]])),
    lambda: bss.ColoredNoise(spatial_correlation=np.ones((2, 3))), lambda: bss.ColoredNoise(spatial_correlation=np.array([[1.0, 2.0], [2.0, 1.0]])),
    lambda: bss.ColoredNoise(spatial_correlation=np.eye(2), seed=1).generate_multichannel(3, 10, 10.0),
    lambda: bss.GaussianNoise(spatial_correlation=np.eye(2), seed=1).generate_multichannel(3, 10, 10.0),
    lambda: bss.QuantizationNoise(companding='b_law'), lambda: bss.QuantizationNoise(companding='mu_law', companding_factor=-1.0),
    lambda: bss.QuantizationNoise(noise_shaping_order=3), lambda: bss.ImpulseNoise(pulse_shape='star'),
    lambda: bss.ImpulseNoise(rise_time_s=0.0), lambda: bss.CrosstalkNoise(conduction_cutoff_hz=0.0),
    lambda: bss.CrosstalkNoise(coupling_matrix=[[1.0, 0.5]], seed=1).generate_multichannel(3, 100, 100.0),
])
def test_invalid_noise_options(make):
    with pytest.raises(ValueError):
        make()


def test_spatially_correlated_pink_noise():
    correlation = np.array([[1.0, 0.8, 0.3], [0.8, 1.0, 0.5], [0.3, 0.5, 1.0]])
    noise = bss.ColoredNoise(exponent=0.5, spatial_correlation=correlation, seed=1).generate_multichannel(3, 200000, 500.0)
    assert np.corrcoef(noise) == pytest.approx(correlation, abs=0.05)


def test_wearable_artifacts_of_several_channels():
    signal = make_ecg(lead_type='vcg').generate()
    detached, error = bss.SensorDetachmentNoise(detachment_time_s=4.0, transient_amplitude=2.0, seed=1).apply(signal, 500.0)
    assert np.array_equal(detached[:, :2000], signal[:, :2000]) and detached - signal == pytest.approx(error)
    assert detached[:, 2000] == pytest.approx(np.full(3, 2.0), abs=0.05) and np.all(np.std(detached[:, 4000:], axis=1) < 0.02)
    assert abs(np.corrcoef(detached[:, 4000:])[0, 1]) < 0.2  # Independent amplifier noise

    received, _ = bss.PacketLossNoise(loss_rate=0.2, interpolation_mode='linear', seed=1).apply(signal)
    assert received.shape == signal.shape and rms(received - signal) < 0.1 * rms(signal)
    unchanged, no_error = bss.PacketLossNoise(loss_rate=0.0).apply(signal)
    assert np.array_equal(unchanged, signal) and not np.any(no_error)


@pytest.mark.parametrize("scheme", ['mu_law', 'a_law'])
def test_companding_favours_small_signals(scheme):
    t = np.arange(20000) / 1000.0
    signal = 2.4 * np.exp(-0.3 * t) * np.sin(2 * np.pi * 3.3 * t)
    plain, _ = bss.QuantizationNoise(n_bits=6, v_range=5.0).apply(signal)
    companded, error = bss.QuantizationNoise(n_bits=6, v_range=5.0, companding=scheme).apply(signal)
    quiet = slice(12000, 16000)
    assert rms((companded - signal)[quiet]) < 0.5 * rms((plain - signal)[quiet])
    assert companded - signal == pytest.approx(error)


@pytest.mark.parametrize("order", [1, 2])
def test_noise_shaping_moves_the_error_to_high_frequencies(order):
    fs = 1000.0
    signal = np.sin(2 * np.pi * 5.03 * np.arange(20000) / fs)
    plain = bss.QuantizationNoise(n_bits=5, v_range=5.0, dither=True, seed=1).apply(signal)[1]
    shaped = bss.QuantizationNoise(n_bits=5, v_range=5.0, dither=True, noise_shaping_order=order, seed=1).apply(np.array([signal, signal]))[1][0]
    slow = math_utils.bandpower(shaped, fs, 1.0, 40.0) / math_utils.bandpower(plain, fs, 1.0, 40.0)
    fast = math_utils.bandpower(shaped, fs, 400.0, 499.0) / math_utils.bandpower(plain, fs, 400.0, 499.0)
    # Theory: (2 sin(pi f / fs)) ** (2 order), i.e. 0.02 and 0.0008 in the lower, 4 and 16 in the upper band
    assert slow < {1: 0.05, 2: 0.005}[order] and fast == pytest.approx(4.0 ** order, rel=0.25)


@pytest.mark.parametrize("shape", ['gaussian', 'double_exponential', 'rectangular', 'triangular'])
def test_impulse_shapes(shape):
    model = bss.ImpulseNoise(
        rate_hz=1.0, amplitude_scale=1.0, amplitude_shape=0.0, pulse_width_s=0.1, polarity='positive', pulse_shape=shape, seed=3
    )
    noise = model.generate(20000, 1000.0)
    assert np.min(noise) >= 0.0 and 100 < np.count_nonzero(noise > 1e-3) < 12000
    negative = bss.ImpulseNoise(rate_hz=5.0, polarity='negative', seed=3).generate(5000, 1000.0)
    assert np.max(negative) == 0.0 and np.min(negative) < 0.0


def test_impulse_options():
    with pytest.warns(UserWarning, match='no effect'):
        bss.ImpulseNoise(pulse_shape='triangular')
    assert not np.any(bss.ImpulseNoise(rate_hz=0.0, seed=1).generate(1000, 100.0))
    isolated = bss.ImpulseNoise(rate_hz=5.0, spatial_leakage_factor=0.0, seed=1).generate_multichannel(2, 5000, 500.0)
    leaking = bss.ImpulseNoise(rate_hz=5.0, spatial_leakage_factor=0.5, seed=1).generate_multichannel(2, 5000, 500.0)
    assert np.count_nonzero(leaking[0]) > np.count_nonzero(isolated[0])
    # Exponential amplitudes for a shape of 0
    amplitudes = bss.ImpulseNoise(rate_hz=100.0, amplitude_scale=2.0, amplitude_shape=0.0, polarity='positive', seed=1).generate(200000, 1000.0)
    assert np.sum(amplitudes) / 20000 == pytest.approx(2.0, rel=0.05)


def test_crosstalk_units_and_matrix():
    volts = bss.CrosstalkNoise(source_type='ecg', seed=1).generate(5000, 500.0)
    microvolts = bss.CrosstalkNoise(source_type='ecg', target_type='eeg', seed=1).generate(5000, 500.0)
    assert microvolts == pytest.approx(1000.0 * volts)
    same = bss.CrosstalkNoise(source_type='ecg', seed=1).generate_multichannel(3, 5000, 500.0)
    assert np.array_equal(same[0], same[2])
    with pytest.raises(ValueError):
        bss.CrosstalkNoise(source_type='ecg', target_type='radio')


# =====================================================================
# Signals
# =====================================================================

def test_rhythm_classification_rules():
    regular = dict(rmssd_ms=20.0, sdnn_ms=20.0, pnn50=0.0)
    assert ecg.classify_rhythm_from_hrv({'mean_hr_bpm': 45.0, **regular}) == 'bradycardia'
    assert ecg.classify_rhythm_from_hrv({'mean_hr_bpm': 130.0, **regular}) == 'tachycardia'
    assert ecg.classify_rhythm_from_hrv({'mean_hr_bpm': 70.0, **regular}) == 'normal'
    assert ecg.classify_rhythm_from_hrv({'mean_hr_bpm': 70.0, **regular, 'pnn50': 40.0}) == 'high_hrv'


def test_repolarization_disorders():
    levels, t_peaks = {}, {}
    for rhythm in ('normal', 'stemi', 'ischemia', 'long_qt'):
        generator = make_ecg(rhythm_type=rhythm, hr_variability_std=0.0, heart_rate=60.0)
        signal = generator.generate()
        r = int(round(generator.beat_events[3].r_time * 500.0))
        baseline = signal[r - 150]
        levels[rhythm] = signal[r + 60] - baseline
        t_peaks[rhythm] = np.argmax(signal[r + 75:r + 300]) + 75
    assert levels['stemi'] > levels['normal'] + 0.08 and levels['ischemia'] < levels['normal'] - 0.04
    assert t_peaks['long_qt'] > t_peaks['normal'] + 50


def test_ecg_filter_types():
    t = np.arange(5000) / 500.0
    slow, fast = np.sin(2 * np.pi * 1.0 * t), np.sin(2 * np.pi * 100.0 * t)
    for kind in ('butter', 'cheby1', 'bessel'):
        assert rms(ecg._apply_iir_filter(slow + fast, 500.0, high_hz=20.0, filter_type=kind) - slow) < 0.08
        assert rms(ecg._apply_iir_filter(slow + fast, 500.0, low_hz=20.0, filter_type=kind) - fast) < 0.08
    assert np.array_equal(ecg._apply_iir_filter(slow, 500.0), slow)
    with pytest.raises(ValueError, match='magic'):
        ecg._apply_iir_filter(slow, 500.0, low_hz=1.0, filter_type='magic')
    with pytest.raises(ValueError, match='sagittal'):
        ecg.vcg_loop_area(np.zeros((3, 10)), 'diagonal')
    with pytest.raises(ValueError, match='V9'):
        make_ecg().get_lead('V9')


def test_burst_suppression_alternates():
    signal = bss.EEGGenerator(bss.EEGConfig(state='burst_suppression', duration_s=120.0, seed=1)).generate()
    level = np.std(signal[:len(signal) // 256 * 256].reshape(-1, 256), axis=1)
    assert np.mean(level > 25.0) > 0.1 and np.mean(level < 10.0) > 0.3


def test_channel_correlation_is_always_usable():
    matrix = eeg.build_spatial_correlation_matrix(4, base_correlation=2.0, decay_rate=0.0)
    assert np.all(np.linalg.eigvalsh(matrix) > 0.0) and np.diag(matrix) == pytest.approx(np.ones(4))
    with pytest.warns(UserWarning, match='not positive definite'):
        assert np.array_equal(eeg.compute_cholesky_mixing(np.array([[1.0, 2.0], [2.0, 1.0]]), 2), np.eye(2))


@pytest.mark.parametrize("erp_type, sign", [('n400', -1), ('mmn', -1), ('n200', -1)])
def test_negative_event_related_potentials(erp_type, sign):
    generator = bss.EEGGenerator(bss.EEGConfig(duration_s=4.0, n_channels=2, seed=1))
    silence = np.zeros((2, 1024))
    result = generator.inject_erp(silence.copy(), generator.t, erp_type=erp_type, event_times=[1.0], erp_channels=[1])
    assert not np.any(result[0]) and np.min(result[1]) < -2.0 and np.max(result[1]) <= 0.0


@pytest.mark.parametrize("envelope", ['constant', 'ramp', 'trapezoid', 'burst', 'sinusoidal', 'staircase', 'random'])
def test_contraction_envelopes(envelope):
    t = np.arange(10000) / 1000.0
    shape = emg.build_emg_envelope(t, envelope, 0.8, burst_rate_hz=2.0, rng=np.random.default_rng(1))
    assert shape.shape == t.shape and np.min(shape) >= 0.0 and 0.5 < np.max(shape) <= 0.81
    if envelope == 'staircase':
        assert np.unique(shape) == pytest.approx([0.4, 0.8])
    with pytest.raises(ValueError, match='zigzag'):
        emg.build_emg_envelope(t, 'zigzag', 1.0)


@pytest.mark.parametrize("pathology", list(emg.PATHOLOGY_PARAMS))
@pytest.mark.parametrize("emg_type", ['surface', 'intramuscular'])
def test_course_of_every_pathology(pathology, emg_type):
    signal = bss.EMGGenerator(bss.EMGConfig(fs=4000.0, duration_s=12.0, pathology=pathology, emg_type=emg_type, seed=1)).generate()
    start, middle, end = (rms(signal[int(4000 * a):int(4000 * b)]) for a, b in ((0.0, 1.0), (2.0, 3.0), (11.0, 12.0)))
    if pathology in ('myasthenia_gravis', 'muscular_dystrophy', 'fatigue'):
        assert end < 0.75 * start
    elif pathology == 'lambert_eaton':
        assert middle > 1.4 * start and end < middle
    else:
        assert end == pytest.approx(start, rel=0.45)


def test_motor_unit_potential_shapes():
    t = np.linspace(-0.03, 0.03, 1201)
    for shape in ('biphasic', 'triphasic', 'polyphasic', 'complex_polyphasic', 'giant', 'fibrillation'):
        potential = emg.generate_muap(t, 100.0, 10.0, shape, np.random.default_rng(1))
        assert 60.0 < np.max(np.abs(potential)) < 135.0 and abs(potential[0]) < 5.0, shape


def test_irregular_pulse_in_atrial_fibrillation():
    variation = {}
    for rhythm in ('normal', 'afib'):
        signal = bss.PPGGenerator(bss.PPGConfig(fs=100.0, duration_s=120.0, heart_rate=75.0, rhythm=rhythm, seed=1)).generate()
        peaks, _ = sp_signal.find_peaks(signal, height=0.8, distance=25)
        intervals = np.diff(peaks)
        variation[rhythm] = np.std(intervals) / np.mean(intervals)
    assert variation['normal'] < 0.05 and 0.15 < variation['afib'] < 0.3


@pytest.mark.parametrize("drift_type", ['constant', 'linear', 'sinusoidal', 'random_walk'])
def test_course_of_the_tonic_level(drift_type):
    t = np.arange(32 * 200) / 32.0
    level = eda.generate_tonic_scl(t, 32.0, 5.0, 0.01, np.random.default_rng(1), drift_type)
    if drift_type == 'constant':
        assert np.all(level == 5.0)
    elif drift_type == 'linear':
        assert level == pytest.approx(5.0 + 0.01 * t)
    elif drift_type == 'sinusoidal':
        assert np.max(np.abs(level - 5.0 - 0.01 * t)) == pytest.approx(1.0, rel=0.01)
    else:
        assert np.std(level - 0.01 * t) == pytest.approx(0.75, rel=0.01)
    with pytest.raises(ValueError, match='zigzag'):
        eda.generate_tonic_scl(t, 32.0, 5.0, 0.0, np.random.default_rng(1), 'zigzag')


def test_gaussian_phasic_responses():
    t = np.arange(32 * 30) / 32.0
    scr = eda.generate_phasic_scr(t, np.array([5.0, 20.0]), np.array([0.5, 1.0]), 1.0, 4.0, np.random.default_rng(1), use_biexponential=False)
    peaks, _ = sp_signal.find_peaks(scr)
    assert t[peaks] == pytest.approx([7.0, 22.0], abs=0.05) and scr[peaks] == pytest.approx([0.5, 1.0], rel=0.01)


def test_breathing_without_a_breath_in_the_record():
    signal = bss.RespGenerator(bss.RespConfig(fs=50.0, duration_s=0.1, pattern='bradypnea', seed=1)).generate()
    assert signal.shape == (5,) and np.all(np.isfinite(signal))
    assert not resp.detect_apnea_events(np.array([]), 50.0)
    with pytest.raises(ValueError, match='square'):
        resp.generate_single_breath_template(np.zeros(3), 4.0, 0.3, 1.0, waveform_type='square')


# =====================================================================
# Records and files
# =====================================================================

def test_values_are_made_serializable():
    config = bss.PPGConfig(seed=1)
    values = to_serializable({'array': np.arange(3), 'number': np.float64(1.5), 'config': config, 'nested': [(1, 2)], 'text': 'a',
                              'method': BaselineRemovalMethod.MEAN, 'time': pd.Timestamp('2026-01-02')})
    assert values['array'] == [0, 1, 2] and values['number'] == 1.5 and values['config']['seed'] == 1
    assert values['method'] == 'mean' and values['time'].startswith('2026-01-02') and values['nested'] == [[1, 2]]


def test_records_are_checked_and_reported(tmp_path):
    t = np.arange(4) / 2.0
    with pytest.raises(ValueError):
        SignalRecord('ecg', 2.0, t, np.zeros(4), np.zeros(5))
    with pytest.raises(ValueError):
        SignalRecord('ecg', 2.0, t, np.zeros(4), np.zeros(4), noise_components={'noise': np.zeros(3)})
    record = SignalRecord('ecg', 2.0, list(t), [[0.0, 1.0, 0.0, 1.0]], [[0.0, 1.0, 0.5, 1.0]])
    assert record.clean.shape == (4,) and record.n_channels == 1

    mixed = bss.SignalMixer(make_ecg(lead_type='vcg'), [bss.PinkNoise(seed=1)], target_snr_db=10.0).mix()
    assert 'PinkNoise' in mixed.summary()
    mixed.export_quality_report(str(tmp_path / 'report.md'))
    assert '10 dB' in (tmp_path / 'report.md').read_text(encoding='utf-8')
    figure = mixed.plot(show=False)
    assert len(figure.axes[0].lines) == 6
    plt.close(figure)


def test_file_errors_and_warnings(tmp_path):
    record = make_ecg(duration_s=4.0).to_record()
    with pytest.raises(ValueError, match='spaces'):
        BiosignalExporter.export_wfdb(record, str(tmp_path / 'my record'))
    gap = SignalRecord('ecg', 500.0, record.t, record.clean, np.where(record.t > 2.0, np.nan, record.clean))
    with pytest.raises(ValueError, match='NaN'):
        BiosignalExporter.export_edf(gap, str(tmp_path / 'gap.edf'))
    with pytest.raises(ValueError, match='timestamp_format'):
        BiosignalExporter.export_csv(record, str(tmp_path / 'a.csv'), timestamp_format='lunar')

    BiosignalExporter.export_edf(record, str(tmp_path / 'a.edf'))
    content = (tmp_path / 'a.edf').read_bytes()
    (tmp_path / 'short.edf').write_bytes(content[:-1500])
    with pytest.warns(UserWarning, match='truncated'):
        shortened = BiosignalImporter.import_edf(str(tmp_path / 'short.edf'))
    assert 0 < shortened.n_samples < record.n_samples
    (tmp_path / 'text.edf').write_bytes(b'not an EDF file' * 50)
    with pytest.raises(ValueError):
        BiosignalImporter.import_edf(str(tmp_path / 'text.edf'))

    BiosignalExporter.export_wfdb(record, str(tmp_path / 'b'))
    (tmp_path / 'b.dat').write_bytes((tmp_path / 'b.dat').read_bytes()[:-400])
    with pytest.warns(UserWarning, match='truncated'):
        assert BiosignalImporter.import_wfdb(str(tmp_path / 'b')).n_samples < record.n_samples
    with pytest.raises(FileNotFoundError):
        BiosignalImporter.import_wfdb(str(tmp_path / 'missing'))


# =====================================================================
# Plots
# =====================================================================

def test_plot_options():
    record = bss.SignalMixer(make_ecg(lead_type='vcg'), [bss.GaussianNoise(seed=1)], target_snr_db=20.0).mix()
    figures = [visualization.plot_multi_lead_ecg(record)]
    assert [text.get_text() for axes in figures[0].axes for text in axes.texts][:3] == ['X', 'Y', 'Z']
    figures.append(visualization.plot_record(record, channel=2))
    assert np.array_equal(figures[1].axes[0].lines[0].get_ydata(), record.clean[2])
    with pytest.raises(ValueError, match='channel'):
        visualization.plot_record(record, channel=7)
    with pytest.raises(ValueError, match='lead_format'):
        visualization.plot_multi_lead_ecg(record, lead_format='round')
    with pytest.raises(ValueError, match='window_size_s'):
        visualization.plot_emg_fatigue_indicators(record, window_size_s=0.0)
    for table in (pd.DataFrame({'snr_target_db': [0.0, 10.0], 'rmse': [0.2, 0.1]}), [{'snr_in': 0.0, 'snr_out': 5.0}, {'snr_in': 10.0, 'snr_out': 14.0}]):
        figures.append(visualization.plot_snr_sweep(table))
    assert all(len(figure.axes) >= 3 for figure in figures[2:])
    for figure in figures:
        plt.close(figure)


# =====================================================================
# Command line
# =====================================================================

def run_cli(monkeypatch, tmp_path, *arguments, answers=()):
    """Exit code of a command line call in a temporary directory."""
    replies = iter(answers)
    monkeypatch.setattr('builtins.input', lambda prompt: next(replies))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['biosignal-sim', *map(str, arguments)])
    try:
        cli.main()
    except SystemExit as stop:
        return stop.code
    return 0


@pytest.mark.parametrize("signal_type, answers, field, expected", [
    ('ecg', ['ecg', '250', '4', '80', 'y'], 'rhythm_type', 'pvc'),
    ('eeg', ['eeg', '256', '4', 'n2_sleep'], 'state', 'n2_sleep'),
    ('ppg', ['ppg', '100', '6', '90'], 'heart_rate', 90.0),
    ('eda', ['eda', '32', '20', '6'], 'event_rate_hz', 0.1),
    ('resp', ['resp', '32', '20', '30'], 'resp_rate_hz', 0.5),
])
def test_cli_wizard(monkeypatch, tmp_path, signal_type, answers, field, expected):
    # White and pink noise at 12 dB, saved as CSV under the default name
    answers = answers + ['y', 'y', '1', 'n', 'n', 'n', 'n', 'n', 'n', 'y', '12', 'csv', '']
    assert run_cli(monkeypatch, tmp_path, 'interactive', answers=answers) == 0
    record = bss.load_record(str(tmp_path / f'wizard_sim_{signal_type}.csv'))
    assert record.signal_params[field] == pytest.approx(expected) if isinstance(expected, float) else record.signal_params[field] == expected
    assert record.snr_db == pytest.approx(12.0) and len(record.noise_components) == 2
    assert (tmp_path / f'wizard_sim_{signal_type}_validation.html').exists()


@pytest.mark.parametrize("text, values", [
    ('[60, 80]', [60, 80]), ('60, 80.5', [60.0, 80.5]), ('normal,afib', ['normal', 'afib']), ("['pvc', 'pac']", ['pvc', 'pac']), ('70', [70]),
])
def test_cli_sweep_values(text, values):
    assert cli.CliCommandSuite._parse_values(text) == values


def test_cli_dashboard_and_configuration_errors(monkeypatch, tmp_path, capsys):
    assert run_cli(monkeypatch, tmp_path, 'generate', '-d', '3', '-n', 'gaussian', '-o', 'a.npz') == 0
    assert run_cli(monkeypatch, tmp_path, 'plot', 'a.npz', '--style', 'dashboard', '-o', 'page.png') == 0
    assert (tmp_path / 'page.html').exists()
    for text in ("- 1\n- 2\n", "signal: [1]\n", "signal: {type: ecg}\nnoise: [5]\n", "signal: {type: sonar}\n", "signal: {type: ecg\n"):
        (tmp_path / 'bad.yaml').write_text(text)
        capsys.readouterr()
        assert run_cli(monkeypatch, tmp_path, 'generate', '-c', 'bad.yaml') == 1
        assert capsys.readouterr().err.startswith('Error:'), text
    (tmp_path / 'good.yaml').write_text("signal: {type: eda, params: {duration_s: 30}}\nnoise: [{type: gaussian, params: {std: 0.1}}]\n")
    assert run_cli(monkeypatch, tmp_path, 'generate', '-c', 'good.yaml', '--seed', '3', '-o', 'eda.json') == 0
    assert bss.load_record(str(tmp_path / 'eda.json')).signal_params['seed'] == 3
