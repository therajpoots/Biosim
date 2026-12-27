"""Regression tests for the defects of version 0.2.0 that writing the tutorial brought to light."""
import numpy as np
import pytest
from scipy import signal as sp_signal

import biosignal_simulator as bss
from biosignal_simulator.cli import main
from biosignal_simulator.core import math_utils
from biosignal_simulator.metrics import compute_snr_adaptive
from biosignal_simulator.signals import ecg as ecg_module
from biosignal_simulator.signals import eda as eda_module
from biosignal_simulator.signals import eeg as eeg_module
from biosignal_simulator.signals import emg as emg_module
from biosignal_simulator.signals import resp as resp_module


# =====================================================================
# ECG and PPG
# =====================================================================

def test_atrial_fibrillation_is_as_irregular_as_in_recordings():
    """The RR intervals had a coefficient of variation of 0.7 instead of 0.24 and piled up at 0.3 s."""
    for rate in (70.0, 120.0):
        generator = bss.ECGGenerator(bss.ECGConfig(rhythm_type='afib', heart_rate=rate, duration_s=1200.0, fs=100.0, seed=1))
        generator.generate()
        intervals = np.diff([beat.r_time for beat in generator.beat_events])
        assert np.std(intervals) / np.mean(intervals) == pytest.approx(0.24, abs=0.03)
        assert 60.0 / np.mean(intervals) == pytest.approx(rate, rel=0.03)
        assert np.mean(np.isclose(intervals, np.min(intervals))) < 0.05


def test_pulse_rate_in_atrial_fibrillation():
    """A rate of 75 BPM was measured as 55 BPM, because pauses of several seconds occurred."""
    ppg = bss.PPGGenerator(bss.PPGConfig(rhythm='afib', heart_rate=75.0, duration_s=300.0, seed=2))
    assert ppg.compute_features()['mean_hr_bpm'] == pytest.approx(75.0, rel=0.05)


def average_beat(rhythm, lead):
    """One beat of a lead from 250 ms before to 500 ms after the R time at 1 kHz, without offset."""
    generator = bss.ECGGenerator(bss.ECGConfig(fs=1000.0, duration_s=5.0, rhythm_type=rhythm, lead_type='12lead', seed=1))
    signal = generator.generate()[generator.lead_names.index(lead)]
    start = int(1000 * generator.beat_events[2].r_time) - 250
    beat = signal[start:start + 750]
    return beat - beat[30]


def test_left_bundle_branch_block_has_a_broad_notched_r_wave():
    """An S-wave and a separate spike followed the R-wave, and the T-wave was upright."""
    beat = average_beat('lbbb', 'V6')
    qrs = beat[200:340]
    peaks, _ = sp_signal.find_peaks(qrs, height=0.4 * qrs.max())
    assert len(peaks) == 2 and 30 <= np.diff(peaks)[0] <= 70
    assert qrs[peaks[0]:peaks[1]].min() > 0.4 * qrs.max()
    assert qrs.min() > -0.02
    assert beat[450:650].min() < -0.05 and average_beat('lbbb', 'V1')[450:650].max() > 0.01


def test_delta_wave_slurs_the_upstroke_of_the_qrs_complex():
    """The delta wave was a separate bump before the R-wave."""
    beat = average_beat('wpw', 'II')
    upstroke = beat[165:250]
    assert np.all(np.diff(upstroke) > -1e-6)
    assert upstroke[45] > 0.05 * beat.max()


def test_horizontal_plane_of_the_heart_vector():
    vcg = np.random.default_rng(1).normal(size=(3, 100))
    assert ecg_module.vcg_loop_area(vcg, 'horizontal') == ecg_module.vcg_loop_area(vcg, 'transverse')
    with pytest.raises(ValueError, match='horizontal'):
        ecg_module.vcg_loop_area(vcg, 'coronal')


# =====================================================================
# EEG and EMG
# =====================================================================

@pytest.mark.parametrize("peak", [8.5, 10.0, 11.5])
def test_alpha_rhythm_has_its_peak_at_the_requested_frequency(peak):
    """The rhythm was flat between 2 Hz below and above the peak, and the measured peak was random."""
    eeg = np.ravel(bss.EEGGenerator(bss.EEGConfig(duration_s=300.0, alpha_peak_hz=peak, seed=1)).generate())
    frequency, power = sp_signal.welch(eeg, 256.0, nperseg=1024)
    smooth = np.convolve(power, np.ones(3) / 3, mode='same')
    band = (frequency > 5.0) & (frequency < 16.0)
    strong = frequency[band][smooth[band] > 0.5 * smooth[band].max()]
    assert np.ptp(strong) < 3.0
    measured = [eeg_module.measure_alpha_peak(part, 256.0) for part in np.split(eeg, 10)]
    assert np.allclose(measured, peak, atol=0.5)


def test_alpha_peak_without_a_signal():
    assert eeg_module.measure_alpha_peak(np.zeros(2560), 256.0) == 10.0


@pytest.mark.parametrize("n_phases", [3, 4, 5, 8])
def test_number_of_phases_of_a_polyphasic_potential(n_phases):
    """Five phases came out as about seventeen."""
    t = np.arange(-0.02, 0.02, 1e-5)
    potential = emg_module.generate_muap_polyphasic(t, 300.0, 12.0, n_phases=n_phases)
    visible = potential[np.abs(potential) > 0.1 * 300.0]
    assert 1 + np.count_nonzero(np.diff(np.sign(visible))) == n_phases
    assert np.max(np.abs(potential)) == pytest.approx(300.0)


# =====================================================================
# EDA and respiration
# =====================================================================

@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_slow_waves_and_noise_are_no_skin_conductance_responses(noise):
    """At rest, more slow waves of the tonic level than responses were counted."""
    found = 0
    for seed in range(10):
        eda = eda_module.generate_tonic_scl(np.arange(9600) / 32.0, 32.0, 10.0, 0.01, np.random.default_rng(seed))
        eda = eda + noise * np.random.default_rng(100 + seed).normal(size=9600)
        found += eda_module.compute_eda_features(eda, 32.0)['n_scr_events']
    assert found < 25  # In 50 minutes without any response


def test_responses_are_found_on_a_rising_level():
    fs = 32.0
    t = np.arange(int(120 * fs)) / fs
    times = np.array([15.0, 40.0, 75.0, 100.0])
    level = 5.0 + 0.8 * np.sin(2.0 * np.pi * t / 60.0)
    responses = eda_module.generate_phasic_scr(t, times, np.full(4, 0.5), 1.0, 4.0, np.random.default_rng(1))
    _, phasic = eda_module.decompose_eda(level + responses, fs)
    events = eda_module.detect_scr_events(phasic, fs, min_amplitude=0.1)
    assert events['onset_indices'] / fs == pytest.approx(times, abs=0.3)


@pytest.mark.parametrize("pattern", ['tachypnea', 'bradypnea', 'hyperventilation', 'hypoventilation', 'cheyne_stokes', 'biot', 'kussmaul'])
def test_depth_and_regularity_of_breathing(pattern):
    """Ripples were counted as breaths: the variation of the depth came out as 10^12."""
    breaths = getattr(resp_module.BreathCycleGenerator(np.random.default_rng(5), 0.25, 300.0), f'generate_{pattern}')()
    depths = np.array([b.amplitude for b in breaths if b.amplitude > 0.0 and b.onset_s + b.cycle_duration_s <= 300.0])
    generator = bss.RespGenerator(bss.RespConfig(fs=50.0, duration_s=300.0, seed=5))
    signal = generator._render_breaths(breaths, generator.t)
    signal = signal + 0.03 * np.std(signal) * np.random.default_rng(1).normal(size=len(signal))
    features = resp_module.compute_respiratory_features(signal, 50.0)
    assert features['mean_amplitude'] == pytest.approx(2.0 * np.mean(depths), rel=0.05)
    assert features['amplitude_cv'] == pytest.approx(np.std(depths) / np.mean(depths), abs=0.03)


def test_apneas_are_separated_by_breaths():
    """Neighbouring apneas merged to pauses of more than a minute that filled 70 % of the record."""
    durations = []
    for seed in range(8):
        generator = bss.RespGenerator(bss.RespConfig(pattern='apnea', duration_s=600.0, seed=seed))
        durations += [event['duration_s'] for event in generator.detect_apneas()]
    assert max(durations) < 35.0
    assert 0.2 < np.sum(durations) / 4800.0 < 0.6

    cycles = resp_module.BreathCycleGenerator(np.random.default_rng(1), 0.25, 20000.0)
    for rate, expected in ((0.1, 0.1), (0.4, 0.4), (1.0, 0.5)):
        quiet = np.array([breath.amplitude == 0.0 for breath in cycles.generate_apnea_events(cycles.generate_eupnea(), rate)])
        assert np.mean(quiet) == pytest.approx(expected, abs=0.02)
        assert not np.any(quiet[1:] & quiet[:-1])


# =====================================================================
# Filters, metrics, plots and command line
# =====================================================================

def test_filters_do_not_ring_at_the_end_of_a_record():
    """A record that ended within a T-wave or QRS complex got a transient of up to 0.5 mV."""
    for seed in range(1, 9):
        clean = bss.ECGGenerator(bss.ECGConfig(duration_s=20.0, seed=seed)).generate()
        error = math_utils.butter_bandpass(clean, 500.0, 0.5, 40.0) - clean
        assert 10.0 * np.log10(np.mean(clean ** 2) / np.mean(error ** 2)) > 24.0
        assert np.std(error[-500:]) < 0.03


def test_filters_follow_a_trend_at_the_edges():
    t = np.arange(5000) / 500.0
    trend = 3.0 + 0.4 * t
    assert np.allclose(math_utils.butter_lowpass(trend, 500.0, 5.0), trend, atol=1e-6)
    assert np.allclose(math_utils.butter_highpass(trend, 500.0, 0.5), 0.0, atol=1e-2)
    two_channels = np.vstack([trend, -trend])
    sos = sp_signal.butter(2, 5.0, fs=500.0, output='sos')
    assert np.allclose(math_utils.zero_phase_sosfilt(sos, two_channels), two_channels, atol=1e-6)


@pytest.mark.parametrize("phase", [0.0, 0.8, 1.6, 2.4])
def test_notch_filter_removes_the_mains_up_to_the_edges(phase):
    """A third of the interference stayed in the first and last 0.3 s."""
    clean = bss.ECGGenerator(bss.ECGConfig(seed=1)).generate()
    mains = 0.2 * np.sin(2.0 * np.pi * 50.0 * np.arange(len(clean)) / 500.0 + phase)
    left = math_utils.butter_notch(clean + mains, 500.0, 50.0) - math_utils.butter_notch(clean, 500.0, 50.0)
    assert np.max(np.abs(left)) < 1e-3
    assert np.std(math_utils.butter_notch(clean, 500.0, 50.0) - clean) < 2e-3
    two_channels = np.vstack([mains, -mains])
    assert np.allclose(math_utils.butter_notch(two_channels, 500.0, 50.0), 0.0, atol=1e-3)


@pytest.mark.parametrize("length", [1, 2, 5, 30])
def test_filters_of_very_short_records(length):
    x = np.random.default_rng(1).normal(size=length)
    assert np.all(np.isfinite(math_utils.butter_bandpass(x, 500.0, 0.5, 40.0)))
    assert np.all(np.isfinite(math_utils.butter_notch(x, 500.0, 50.0)))


@pytest.mark.parametrize("true_snr", [0.0, 10.0, 20.0])
def test_blind_snr_of_biosignals_with_white_noise(true_snr):
    """The estimate was between -3 and -14 dB whatever the true SNR was."""
    signals = {
        500.0: bss.ECGGenerator(bss.ECGConfig(duration_s=30.0, seed=1)).generate(),
        125.0: bss.PPGGenerator(bss.PPGConfig(fs=125.0, duration_s=30.0, seed=1)).generate(),
        2000.0: bss.EMGGenerator(bss.EMGConfig(duration_s=20.0, envelope_type='burst', seed=1)).generate(),
    }
    for fs, clean in signals.items():
        noisy = clean + bss.GaussianNoise(seed=2).generate_scaled(clean, true_snr, fs)
        assert compute_snr_adaptive(noisy, fs) == pytest.approx(true_snr, abs=2.0)


def test_blind_snr_needs_some_samples():
    with pytest.raises(ValueError, match='samples'):
        compute_snr_adaptive(np.ones(3), 100.0)
    assert compute_snr_adaptive(np.zeros(100), 100.0) == -20.0


def test_plots_show_the_unit_and_the_weaker_component_on_top():
    ecg = bss.ECGGenerator(bss.ECGConfig(seed=1))
    assert ecg.plot(show=False).axes[0].get_ylabel() == 'Amplitude (mV)'
    record = bss.SignalMixer(ecg, [bss.BaselineWander(amplitude=0.01, seed=1), bss.GaussianNoise(std=0.1, seed=2)]).mix()
    axes = record.plot(show=False).axes
    assert [ax.get_ylabel() for ax in axes] == ['Amplitude (mV)'] * 2
    assert [line.get_label() for line in axes[1].lines] == ['GaussianNoise', 'BaselineWander']


def test_sweep_table_shows_zero_as_zero(tmp_path, capsys):
    main(['sweep', '--type', 'ecg', '--param', 'snr', '--values', '[0, 10]', '--noise', 'motion', '--seed', '1',
          '--output', str(tmp_path / 'sweep.csv')])
    table = capsys.readouterr().out.split('Sweep summary results:')[1]
    assert 'e-' not in table
