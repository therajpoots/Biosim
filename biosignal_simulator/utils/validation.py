"""
BioSignal Simulator Validation and Quality Assessment Engine.

This module provides physiological feasibility checks and signal integrity metrics
to evaluate if simulated or recorded biopotentials are physiologically valid or contain
artifacts like flatlines, clipping, powerline interference, or sudden motion bursts.

Mathematical Formulations:
1. Pan-Tompkins QRS Detection:
   - Differentiator: $y[n] = \\frac{1}{8} (2x[n] + x[n-1] - x[n-3] - 2x[n-4])$
   - Squaring function: $y[n] = x^2[n]$
   - Moving Window Integration: $y[n] = \\frac{1}{N} \\sum_{i=0}^{N-1} x[n-i]$

2. EEG Band Power Integration:
   - Relative band power, where the denominator is the sum over all bands (0.5-80 Hz):
     $$P_{\\text{rel}}(f_1, f_2) = \\frac{\\int_{f_1}^{f_2} P_{xx}(f) df}{\\sum_{b} \\int_{b} P_{xx}(f) df}$$

3. EMG Mean and Median Frequencies:
   - Mean Frequency (MNF):
     $$f_{\\text{mean}} = \\frac{\\sum_{i=1}^{K} f_i P(f_i)}{\\sum_{i=1}^{K} P(f_i)}$$
   - Median Frequency (MDF):
     $$\\sum_{i=1}^{\\text{MDF}} P(f_i) = \\sum_{i=\\text{MDF}}^{K} P(f_i) = \\frac{1}{2} \\sum_{i=1}^{K} P(f_i)$$
"""

import datetime
import html
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from biosignal_simulator.core.record import SignalRecord
import numpy as np
from scipy import signal as sp_signal
from scipy.ndimage import uniform_filter1d

from biosignal_simulator.core.math_utils import zero_phase_sosfilt
from biosignal_simulator.core.record import SIGNAL_UNITS, to_serializable

_trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))


class ValidationReport:
    """
    Structured validation report container containing flags, warnings, and extracted physiological metrics.
    """
    def __init__(self, is_valid: bool, warnings: List[str], metrics: Dict[str, Any]):
        self.is_valid = is_valid
        self.warnings = warnings
        self.metrics = metrics

    def __repr__(self) -> str:
        return (
            f"ValidationReport(is_valid={self.is_valid}, "
            f"warnings_count={len(self.warnings)}, "
            f"metrics={list(self.metrics.keys())})"
        )

    def to_json(self) -> str:
        """Serialize report to a JSON string."""
        return json.dumps(to_serializable({
            'is_valid': self.is_valid,
            'warnings': self.warnings,
            'metrics': self.metrics
        }), indent=4)


# =====================================================================
# Helpers
# =====================================================================

def _true_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Runs of consecutive True values as (first index, index after the last)."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(mask, dtype=np.int8), [0]))))
    return [(int(start), int(stop)) for start, stop in zip(edges[::2], edges[1::2])]


def _fill_invalid(signal: np.ndarray) -> np.ndarray:
    """Copy of a 1-D signal with NaN and infinite samples interpolated linearly (zeros if none is valid)."""
    signal = np.asarray(signal, dtype=np.float64)
    is_valid = np.isfinite(signal)
    if np.all(is_valid):
        return signal
    if not np.any(is_valid):
        return np.zeros_like(signal)
    samples = np.arange(len(signal))
    return np.interp(samples, samples[is_valid], signal[is_valid])


def _select_channel(signal: np.ndarray, index: int = 0) -> np.ndarray:
    """One channel, without gaps, of a 1-D or (channels, samples) signal."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim > 1:
        signal = signal[min(index, signal.shape[0] - 1)]
    return _fill_invalid(signal)


def _dominant_period(x: np.ndarray, fs: float, shortest_s: float, longest_s: float) -> Optional[float]:
    """
    Period in seconds of a roughly periodic signal, from its autocorrelation.

    The first autocorrelation peak that reaches 80% of the highest one is used, so
    multiples of the period are not mistaken for the period.
    """
    x = x - np.mean(x)
    n = len(x)
    if n < 4 or not np.any(x):
        return None
    # Zero padding of the spectrum interpolates the autocorrelation to steps of at most 10 ms
    factor = max(1, int(np.ceil(100.0 / fs)))
    power = np.abs(np.fft.rfft(x, 2 * n)) ** 2
    autocorrelation = np.fft.irfft(power, 2 * n * factor)[:n * factor]
    autocorrelation /= n - np.arange(n * factor) / factor  # Unbiased estimate
    lags_s = np.arange(n * factor) / (factor * fs)

    peaks, _ = sp_signal.find_peaks(autocorrelation[lags_s <= min(longest_s, 2 * n / (3 * fs))])
    peaks = peaks[lags_s[peaks] >= shortest_s]
    if len(peaks) == 0 or np.max(autocorrelation[peaks]) <= 0.0:
        return None
    heights = autocorrelation[peaks]
    return float(lags_s[peaks[np.argmax(heights >= 0.8 * np.max(heights))]])


def _find_cycles(x: np.ndarray, fs: float, shortest_s: float, longest_s: float) -> np.ndarray:
    """Indices of the main peak of each cycle of a periodic signal such as a pulse wave or breathing."""
    amplitude = np.std(x)
    if amplitude <= 0.0:
        return np.array([], dtype=np.int64)
    period = _dominant_period(x, fs, shortest_s, longest_s)
    # Peaks closer than half a period are secondary waves, e.g. the dicrotic wave
    min_distance_s = max(shortest_s, 0.5 * period) if period else shortest_s
    peaks, _ = sp_signal.find_peaks(
        x, distance=max(1, int(np.round(min_distance_s * fs))), prominence=0.1 * amplitude
    )
    return peaks


class SignalIntegrityChecker:
    """
    Utility to evaluate engineering signal quality characteristics of 1-D signals.
    """

    @staticmethod
    def detect_flatline(signal: np.ndarray, fs: float, tolerance: float = 1e-6, min_duration_s: float = 0.5) -> List[Tuple[float, float]]:
        """
        Detect flatline segments (constant values) in the signal.

        Parameters
        ----------
        signal : np.ndarray
            1-D signal array.
        fs : float
            Sampling frequency in Hz.
        tolerance : float
            Consecutive samples that differ by less than this value, in the unit of the
            signal, count as constant. The default suits signals in mV, uV or uS.
        min_duration_s : float
            Shortest segment to report, in seconds.

        Returns
        -------
        List[Tuple[float, float]]
            List of (start_time_s, end_time_s) for flatline segments: the times of
            the first and of the last constant sample.
        """
        min_samples = max(2, int(np.round(min_duration_s * fs)))
        with np.errstate(invalid='ignore'):
            is_flat = np.abs(np.diff(np.asarray(signal, dtype=np.float64))) < tolerance
        # A run of k flat differences spans k + 1 samples
        return [
            (start / fs, stop / fs) for start, stop in _true_runs(is_flat)
            if stop - start + 1 >= min_samples
        ]

    @staticmethod
    def detect_clipping(signal: np.ndarray, threshold_ratio: float = 0.99) -> Tuple[bool, float]:
        """
        Detect if signal amplitude is clipped/saturated.

        Clipped samples are runs of at least three equal samples at the extreme values.

        Parameters
        ----------
        signal : np.ndarray
            1-D signal array.
        threshold_ratio : float
            Share of samples that must be unclipped: with 0.99 the signal counts as
            clipped if more than 1% of its samples are.

        Returns
        -------
        Tuple[bool, float]
            (is_clipped, clipping_fraction)
        """
        signal = _fill_invalid(signal)
        if len(signal) < 3:
            return False, 0.0

        sig_min = np.min(signal)
        sig_max = np.max(signal)
        span = sig_max - sig_min
        if span <= 1e-12 * max(abs(sig_min), abs(sig_max)):
            return False, 0.0

        median_val = np.median(signal)
        tol = 1e-4 * span

        # Check if consecutive samples are flat (diff close to 0)
        is_flat = np.abs(np.diff(signal)) < 1e-10 * span
        # To distinguish symmetry peaks from real clipping, require segments of length >= 3
        has_consecutive_flat = is_flat[:-1] & is_flat[1:]
        is_flat_3 = np.zeros(len(signal), dtype=bool)
        is_flat_3[:-2] |= has_consecutive_flat
        is_flat_3[1:-1] |= has_consecutive_flat
        is_flat_3[2:] |= has_consecutive_flat

        clip_count = 0
        # Check top clipping if sig_max is significantly above median
        if (sig_max - median_val) > 0.1 * span:
            clip_count += np.sum((signal >= (sig_max - tol)) & is_flat_3)

        # Check bottom clipping if sig_min is significantly below median
        if (median_val - sig_min) > 0.1 * span:
            clip_count += np.sum((signal <= (sig_min + tol)) & is_flat_3)

        ratio = clip_count / len(signal)
        is_clipped = ratio > (1.0 - threshold_ratio)
        return bool(is_clipped), float(ratio)

    @staticmethod
    def detect_dc_offset(signal: np.ndarray, max_offset_ratio: float = 0.8) -> Tuple[bool, float]:
        """
        Evaluate if signal has a significant DC offset relative to its RMS value.

        Returns
        -------
        Tuple[bool, float]
            (has_offset, mean of the signal)
        """
        signal = _fill_invalid(signal)
        if len(signal) == 0:
            return False, 0.0
        mean_val = float(np.mean(signal))
        rms_val = float(np.sqrt(np.mean(signal ** 2)))

        if rms_val <= 1e-12:
            return False, 0.0

        ratio = np.abs(mean_val) / rms_val
        is_high = ratio > max_offset_ratio
        return bool(is_high), mean_val

    @staticmethod
    def detect_powerline_interference(signal: np.ndarray, fs: float, powerline_freq: float = 50.0, tolerance_hz: float = 2.0) -> Tuple[bool, float]:
        """
        Analyze spectral density to detect significant powerline noise leakage (50 or 60 Hz).

        Parameters
        ----------
        signal : np.ndarray
            1-D signal array.
        fs : float
            Sampling frequency in Hz.
        powerline_freq : float
            Line frequency to look for, 50 or 60 Hz.
        tolerance_hz : float
            Half width of the band around the line frequency.

        Returns
        -------
        Tuple[bool, float]
            (has_interference, share of the power above 0.5 Hz that lies in the band
            around the line frequency); more than 5% counts as interference.
        """
        signal = _fill_invalid(signal)
        # At least 1024 samples, and 1 Hz resolution at high sampling rates
        nperseg = min(max(1024, int(fs)), len(signal))
        if nperseg < 32:
            return False, 0.0

        # Compute Welch PSD
        f, psd = sp_signal.welch(signal - np.mean(signal), fs=fs, nperseg=nperseg)

        # Identify frequency bins matching powerline
        mask_powerline = (f >= (powerline_freq - tolerance_hz)) & (f <= (powerline_freq + tolerance_hz))
        mask_other = ~mask_powerline & (f > 0.5) # Exclude DC

        if not np.any(mask_powerline) or not np.any(mask_other):
            return False, 0.0

        powerline_energy = np.sum(psd[mask_powerline])
        total_energy = powerline_energy + np.sum(psd[mask_other])
        if total_energy <= 0.0:
            return False, 0.0

        ratio = powerline_energy / total_energy
        # If powerline contains more than 5% of total signal energy, flag it
        return bool(ratio > 0.05), float(ratio)

    @staticmethod
    def detect_motion_bursts(signal: np.ndarray, fs: float, window_s: float = 0.5, threshold_std: float = 4.0) -> List[Tuple[float, float]]:
        """
        Detect sudden high-amplitude motion bursts using sliding standard deviation.

        Parameters
        ----------
        signal : np.ndarray
            1-D signal array.
        fs : float
            Sampling frequency in Hz.
        window_s : float
            Length of the sliding window in seconds, at least 10 samples.
        threshold_std : float
            A burst exceeds this multiple of the median sliding standard deviation
            and 1.8 times the standard deviation of the whole signal.

        Returns
        -------
        List[Tuple[float, float]]
            List of (start_time_s, end_time_s) for identified motion segments.
        """
        signal = _fill_invalid(signal)
        n_samples = len(signal)
        if n_samples < 2:
            return []
        win_len = int(np.round(window_s * fs))
        if win_len <= 5:
            win_len = 10
        win_len = min(win_len, n_samples)

        # The windows are shorter at the ends of the record
        window_share = uniform_filter1d(np.ones(n_samples), win_len, mode='constant')

        def moving_average(x: np.ndarray) -> np.ndarray:
            return uniform_filter1d(x, win_len, mode='constant') / window_share

        # Calculate sliding standard deviation
        squared_diff = np.square(signal - np.mean(signal) - moving_average(signal - np.mean(signal)))
        std_profile = np.sqrt(np.clip(moving_average(squared_diff), 0.0, None))

        # Define baseline threshold as median of profile
        burst_threshold = max(np.median(std_profile) * threshold_std, 1.8 * np.std(signal))

        min_samples = max(1, int(0.1 * fs)) # minimum 100 ms burst
        return [
            (start / fs, stop / fs) for start, stop in _true_runs(std_profile > burst_threshold)
            if stop - start >= min_samples
        ]


class PhysiologicalValidator:
    """
    Extracts and validates physiological parameters for ECG, EEG, EMG, PPG, EDA, and Respiration signals.

    Each `validate_*` method takes a 1-D signal or an array of shape (channels, samples)
    and returns (warnings, metrics). NaN and infinite samples are interpolated.
    """

    @staticmethod
    def pan_tompkins_qrs_detector(signal: np.ndarray, fs: float) -> np.ndarray:
        """
        QRS detector with the processing chain of Pan and Tompkins (1985).

        The signal is band-pass filtered (5-15 Hz, zero phase), differentiated, squared
        and integrated over 150 ms. Peaks of the result with a prominence of at least 10%
        of its maximum are heart beats; the adaptive thresholds and the search-back of the
        original algorithm are not implemented. The refractory period is 300 ms, and 200 ms
        for rhythms faster than 150 beats per minute. A beat is placed at the highest sample
        within 100 ms of the peak.

        Parameters
        ----------
        signal : np.ndarray
            1-D raw ECG signal array.
        fs : float
            Sampling frequency in Hz, more than 10 Hz; at least 100 Hz is recommended.

        Returns
        -------
        np.ndarray
            Indices of detected R-peaks.
        """
        signal = _fill_invalid(signal)
        if len(signal) < 5:
            return np.array([], dtype=np.int32)
        nyq = 0.5 * fs
        if nyq <= 5.0:
            raise ValueError(f"QRS detection needs a sampling rate above 10 Hz, got {fs} Hz.")

        # Center signal
        x = signal - np.mean(signal)

        # 1. Bandpass filter: 5 - 15 Hz
        band = [5.0 / nyq, min(15.0 / nyq, 0.95)]
        sos_band = sp_signal.butter(3, band, btype='bandpass', output='sos')
        x_filt = zero_phase_sosfilt(sos_band, x)

        # 2. Derivative Filter
        # Transfer function: H(z) = (2 + z^-1 - z^-3 - 2z^-4) / 8
        h_diff = np.array([2.0, 1.0, 0.0, -1.0, -2.0]) / 8.0
        x_diff = np.convolve(x_filt, h_diff, mode='same')

        # 3. Squaring Function
        x_sq = x_diff ** 2

        # 4. Moving Window Integration (typically 150 ms)
        win_samples = min(max(1, int(np.round(0.150 * fs))), len(x_sq))
        h_integ = np.ones(win_samples) / win_samples
        x_integ = np.convolve(x_sq, h_integ, mode='same')

        # 5. Peak detection
        max_val = np.max(x_integ)
        if max_val <= 0.0:
            return np.array([], dtype=np.int32)
        prominence = 0.1 * max_val
        peaks, _ = sp_signal.find_peaks(x_integ, distance=max(1, int(np.round(0.3 * fs))), prominence=prominence)
        if len(peaks) > 2:
            # Beats of a fast rhythm can follow each other in less than 300 ms. T waves,
            # which the longer distance suppresses, are much smaller than the QRS complexes.
            fast_peaks, _ = sp_signal.find_peaks(
                x_integ, distance=max(1, int(np.round(0.2 * fs))),
                prominence=prominence, height=0.5 * np.median(x_integ[peaks])
            )
            if len(fast_peaks) > 2 and np.median(np.diff(fast_peaks)) < 0.4 * fs:
                peaks = fast_peaks

        # Refine peaks to find actual R peaks (local max in original signal)
        r_peaks = []
        search_win = int(np.round(0.1 * fs)) # Search +/- 100 ms around integrated peak

        for peak in peaks:
            start = max(0, peak - search_win)
            end = min(len(signal), peak + search_win)
            if start < end:
                r_idx = start + np.argmax(signal[start:end])
                # Double check to prevent duplicate peaks
                if not r_peaks or (r_idx - r_peaks[-1]) > int(0.2 * fs):
                    r_peaks.append(r_idx)

        return np.array(r_peaks, dtype=np.int32)

    @staticmethod
    def validate_ecg(signal: np.ndarray, fs: float) -> Tuple[List[str], Dict[str, Any]]:
        """Extract ECG heart rate, RR interval statistics, and check bounds."""
        warnings_list = []
        metrics = {}

        # Prefer second channel if multi-channel (like Lead II in standard ECG)
        ecg_data = _select_channel(signal, index=1)

        r_peaks = []
        if fs > 10.0:
            r_peaks = PhysiologicalValidator.pan_tompkins_qrs_detector(ecg_data, fs)
        metrics['detected_peaks_count'] = int(len(r_peaks))

        if len(r_peaks) < 3:
            warnings_list.append("Insufficient R-peaks detected for heart rate evaluation.")
            metrics['heart_rate_bpm'] = 0.0
            metrics['rr_mean_ms'] = 0.0
            metrics['rr_sdnn_ms'] = 0.0
            return warnings_list, metrics

        # Calculate RR intervals
        rr_intervals_ms = np.diff(r_peaks) / fs * 1000.0
        rr_mean = float(np.mean(rr_intervals_ms))
        rr_sdnn = float(np.std(rr_intervals_ms))
        hr = float(60.0 / (rr_mean / 1000.0))

        metrics['heart_rate_bpm'] = hr
        metrics['rr_mean_ms'] = rr_mean
        metrics['rr_sdnn_ms'] = rr_sdnn

        # Physiological warnings
        if hr < 40.0:
            warnings_list.append(f"Bradycardia detected: Heart rate ({hr:.1f} bpm) is below physiological threshold.")
        elif hr > 180.0:
            warnings_list.append(f"Extreme Tachycardia detected: Heart rate ({hr:.1f} bpm) is critically elevated.")

        if rr_sdnn > 100.0:
            warnings_list.append(f"Abnormal RR variability (SDNN: {rr_sdnn:.1f} ms) indicates potential arrhythmia (e.g. AFib).")

        return warnings_list, metrics

    @staticmethod
    def validate_eeg(signal: np.ndarray, fs: float) -> Tuple[List[str], Dict[str, Any]]:
        """Evaluate EEG spectral band power ratios of the first channel."""
        warnings_list = []
        metrics = {}

        eeg_data = _select_channel(signal)

        # Segments of at least 4 s resolve the delta band also at high sampling rates
        nperseg = min(max(1024, int(4 * fs)), len(eeg_data))
        if nperseg < 64:
            warnings_list.append("Signal is too short for EEG spectral band calculation.")
            return warnings_list, metrics

        f, psd = sp_signal.welch(eeg_data - np.mean(eeg_data), fs=fs, nperseg=nperseg)

        # Bands definition, as in the EEG generator
        bands = {
            'delta': (0.5, 4.0),
            'theta': (4.0, 8.0),
            'alpha': (8.0, 13.0),
            'beta': (13.0, 30.0),
            'gamma': (30.0, 80.0)
        }

        band_powers = {}
        for name, (fmin, fmax) in bands.items():
            mask = (f >= fmin) & (f <= fmax)
            # Trapezoidal integration
            band_powers[name] = float(_trapz(psd[mask], f[mask])) if np.any(mask) else 0.0
        total_power = sum(band_powers.values())

        # Relative band power
        rel_powers = {
            f'rel_{name}': power / total_power if total_power > 0.0 else 0.0
            for name, power in band_powers.items()
        }

        metrics.update(rel_powers)
        metrics['total_spectral_power'] = total_power

        # Check abnormal ratios
        # e.g., if awake, alpha or beta should be present; sleep delta is high.
        # If delta relative power is > 0.8, raise deep sleep / coma alert
        if rel_powers['rel_delta'] > 0.8:
            warnings_list.append(f"Dominant Delta activity ({rel_powers['rel_delta']*100:.1f}%) suggests deep slow-wave sleep or pathological suppression.")
        if rel_powers['rel_beta'] > 0.6:
            warnings_list.append(f"Elevated Beta power ({rel_powers['rel_beta']*100:.1f}%) suggests significant cognitive activation, tension, or drug influence.")

        return warnings_list, metrics

    @staticmethod
    def validate_emg(signal: np.ndarray, fs: float) -> Tuple[List[str], Dict[str, Any]]:
        """Calculate EMG spectral indices (Mean and Median frequency) of the first channel."""
        warnings_list = []
        metrics = {}

        emg_data = _select_channel(signal)

        nperseg = min(1024, len(emg_data))
        if nperseg < 64:
            warnings_list.append("EMG signal is too short for mean/median frequency tracking.")
            return warnings_list, metrics

        f, psd = sp_signal.welch(emg_data - np.mean(emg_data), fs=fs, nperseg=nperseg)

        # Surface EMG occupies 10 - 500 Hz
        mask = (f >= 10.0) & (f <= min(500.0, 0.5 * fs))
        f_masked = f[mask]
        psd_masked = psd[mask]
        total_power = np.sum(psd_masked)

        if total_power <= 0.0:
            warnings_list.append("No EMG activity between 10 and 500 Hz.")
            metrics['mean_frequency_hz'] = 0.0
            metrics['median_frequency_hz'] = 0.0
            return warnings_list, metrics

        # 1. Mean Frequency (MNF)
        mnf = float(np.sum(f_masked * psd_masked) / total_power)

        # 2. Median Frequency (MDF)
        cumulative_power = np.cumsum(psd_masked)
        mdf_idx = int(np.searchsorted(cumulative_power, 0.5 * cumulative_power[-1]))
        mdf = float(f_masked[mdf_idx])

        metrics['mean_frequency_hz'] = mnf
        metrics['median_frequency_hz'] = mdf

        # Check for muscle fatigue indicators
        # Healthy active EMG has median frequency in range [70, 150] Hz
        if mdf < 60.0:
            warnings_list.append(f"Low EMG median frequency ({mdf:.1f} Hz) suggests significant muscle fatigue or structural pathology.")

        return warnings_list, metrics

    @staticmethod
    def validate_ppg(signal: np.ndarray, fs: float) -> Tuple[List[str], Dict[str, Any]]:
        """Evaluate PPG pulse rate (30 to 240 bpm) of the first channel and verify waveform features."""
        warnings_list = []
        metrics = {}

        ppg_data = _select_channel(signal)

        # Filter PPG between 0.5 and 5 Hz to remove DC drift and high frequencies
        nyq = 0.5 * fs
        peaks = []
        if nyq > 1.0 and len(ppg_data) >= 4:
            band = [0.5 / nyq, min(5.0 / nyq, 0.95)]
            sos_band = sp_signal.butter(3, band, btype='bandpass', output='sos')
            ppg_filt = zero_phase_sosfilt(sos_band, ppg_data)

            # Detect systolic peaks
            peaks = _find_cycles(ppg_filt, fs, shortest_s=0.25, longest_s=2.0)

        metrics['detected_pulses_count'] = int(len(peaks))

        if len(peaks) < 3:
            warnings_list.append("Insufficient PPG systolic peaks for pulse rate estimation.")
            metrics['pulse_rate_bpm'] = 0.0
            return warnings_list, metrics

        pr = float(60.0 / np.mean(np.diff(peaks) / fs))
        metrics['pulse_rate_bpm'] = pr

        if pr < 40.0:
            warnings_list.append(f"Low pulse rate ({pr:.1f} bpm) detected in PPG.")
        elif pr > 160.0:
            warnings_list.append(f"Elevated pulse rate ({pr:.1f} bpm) detected in PPG.")

        return warnings_list, metrics

    @staticmethod
    def validate_eda(signal: np.ndarray, fs: float) -> Tuple[List[str], Dict[str, Any]]:
        """Evaluate Electrodermal Activity (EDA) characteristics of the first channel, in uS."""
        warnings_list = []
        metrics = {}

        eda_data = _select_channel(signal)

        mean_val = float(np.mean(eda_data))
        metrics['eda_mean_microsiemens'] = mean_val
        metrics['eda_range'] = float(np.ptp(eda_data))

        # Standard physiological values: 0.1 to 30 uS (up to 50 in high stress)
        if mean_val < 0.01:
            warnings_list.append(f"EDA skin conductance ({mean_val:.3f} uS) is abnormally close to zero (potential electrode detachment).")
        elif mean_val > 60.0:
            warnings_list.append(f"EDA skin conductance ({mean_val:.1f} uS) exceeds typical maximum physiological levels.")

        return warnings_list, metrics

    @staticmethod
    def validate_resp(signal: np.ndarray, fs: float) -> Tuple[List[str], Dict[str, Any]]:
        """Validate respiratory rate and amplitude breathing patterns of the first channel."""
        warnings_list = []
        metrics = {}

        resp_data = _select_channel(signal)

        peaks = []
        if len(resp_data) >= 4:
            # Filter: lowpass at 1 Hz
            nyq = 0.5 * fs
            sos_low = sp_signal.butter(3, min(1.0 / nyq, 0.95), btype='lowpass', output='sos')
            resp_filt = zero_phase_sosfilt(sos_low, resp_data)

            # Peak detection for breathing cycles
            peaks = _find_cycles(resp_filt, fs, shortest_s=0.8, longest_s=15.0)

        metrics['breathing_cycles_count'] = int(len(peaks))

        if len(peaks) < 2:
            warnings_list.append("Insufficient breathing cycles to determine respiration rate.")
            metrics['respiration_rate_cpm'] = 0.0
            return warnings_list, metrics

        rr = float(60.0 / np.mean(np.diff(peaks) / fs)) # Breaths per minute (CPM)
        metrics['respiration_rate_cpm'] = rr

        if rr < 6.0:
            warnings_list.append(f"Bradypnea detected: Respiration rate ({rr:.1f} cpm) is below normal limits.")
        elif rr > 40.0:
            warnings_list.append(f"Tachypnea detected: Respiration rate ({rr:.1f} cpm) is critically high.")

        return warnings_list, metrics


_PHYSIOLOGICAL_VALIDATORS: Dict[str, Callable[[np.ndarray, float], Tuple[List[str], Dict[str, Any]]]] = {
    'ecg': PhysiologicalValidator.validate_ecg,
    'eeg': PhysiologicalValidator.validate_eeg,
    'emg': PhysiologicalValidator.validate_emg,
    'ppg': PhysiologicalValidator.validate_ppg,
    'eda': PhysiologicalValidator.validate_eda,
    'resp': PhysiologicalValidator.validate_resp,
}


def validate_config(config: Any) -> None:
    """
    Validate parameter ranges in configuration model schemas.

    Raises
    ------
    ValueError
        If a value is out of range, also after an attribute of the configuration
        was changed by assignment.
    """
    if hasattr(config, '__post_init__'):
        config.__post_init__()

    if hasattr(config, 'fs') and config.fs is not None:
        if config.fs <= 0:
            raise ValueError("fs must be greater than 0")
    if hasattr(config, 'duration_s') and config.duration_s is not None:
        if config.duration_s <= 0:
            raise ValueError("duration_s must be greater than 0")


def validate_physiological_bounds(signal: np.ndarray, fs: float, signal_type: str) -> Tuple[List[str], Dict[str, Any]]:
    """
    Perform biological band/feature boundaries validation.

    Returns
    -------
    Tuple[List[str], Dict[str, Any]]
        (warnings, metrics); both empty for a signal type without physiological checks.
    """
    validator = _PHYSIOLOGICAL_VALIDATORS.get(signal_type.lower())
    return validator(signal, fs) if validator else ([], {})


def validate_signal(
    signal: np.ndarray,
    fs: float,
    expected_type: str,
    powerline_freq: Optional[float] = None
) -> ValidationReport:
    """
    Analyze signal for engineering integrity and physiological feasibility.

    Parameters
    ----------
    signal : np.ndarray
        The input biopotential signal, 1-D or of shape (channels, samples). For
        several channels, the integrity metrics hold the value of the worst channel
        and the warnings name the affected channels.
    fs : float
        Sampling frequency in Hz.
    expected_type : str
        The expected biological type (e.g. 'ecg', 'eeg', 'emg', 'ppg', 'eda', 'resp').
        Other types get only the integrity checks.
    powerline_freq : Optional[float]
        Line frequency to look for. By default both 50 and 60 Hz are checked.

    Returns
    -------
    ValidationReport
        A report containing warning lists and extracted physiological metrics.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim not in (1, 2):
        raise ValueError(f"signal must be 1-D or of shape (channels, samples), got shape {signal.shape}.")
    if not fs > 0.0:
        raise ValueError(f"fs must be greater than 0, got {fs}.")
    if signal.size == 0:
        return ValidationReport(is_valid=False, warnings=["Signal is empty."], metrics={})

    warnings = []
    metrics = {}
    sig_t = expected_type.lower()
    channels = np.atleast_2d(signal)

    def where(affected: List[int]) -> str:
        """Names the affected channels, if there is more than one channel."""
        if signal.ndim == 1:
            return ""
        return f" in channel{'s' if len(affected) > 1 else ''} {', '.join(map(str, affected))}"

    # 1. Engineering Integrity Checks
    if np.any(np.isnan(signal)):
        warnings.append("Signal contains NaN values.")
    if np.any(np.isinf(signal)):
        warnings.append("Signal contains Infinite values.")

    # Check clipping
    clipping = [SignalIntegrityChecker.detect_clipping(channel) for channel in channels]
    metrics['clipping_ratio'] = max(ratio for _, ratio in clipping)
    affected = [i for i, (is_clipped, _) in enumerate(clipping) if is_clipped]
    if affected:
        warnings.append(f"Signal is clipped{where(affected)} (Saturated values ratio: {metrics['clipping_ratio']*100:.2f}%).")

    # Check DC Offset
    if sig_t not in ['eda', 'scl']:
        offsets = [SignalIntegrityChecker.detect_dc_offset(channel) for channel in channels]
        metrics['dc_offset'] = max((offset for _, offset in offsets), key=abs)
        affected = [i for i, (is_dc, _) in enumerate(offsets) if is_dc]
        if affected:
            largest = max((offsets[i][1] for i in affected), key=abs)
            unit = SIGNAL_UNITS.get(sig_t, 'a.u.')
            warnings.append(f"Significant DC offset detected{where(affected)}: {largest:.4f} {unit}.")

    # Check Flatline
    flat_min_duration = 1.0 if sig_t in ['ecg', 'ppg', 'resp'] else 0.5
    flatlines = [
        SignalIntegrityChecker.detect_flatline(channel, fs, min_duration_s=flat_min_duration)
        for channel in channels
    ]
    metrics['flatline_segments'] = [segment for segments in flatlines for segment in segments]
    affected = [i for i, segments in enumerate(flatlines) if segments]
    if affected:
        warnings.append(f"Flatline segments detected{where(affected)}: {len(metrics['flatline_segments'])} instances found.")

    # Check Powerline Interference
    candidates = [50.0, 60.0] if powerline_freq is None else [float(powerline_freq)]
    interference = [
        max(
            (SignalIntegrityChecker.detect_powerline_interference(channel, fs, frequency) + (frequency,)
             for frequency in candidates),
            key=lambda result: result[1]
        )
        for channel in channels
    ]
    metrics['powerline_interference_ratio'] = max(ratio for _, ratio, _ in interference)
    affected = [i for i, (has_interference, _, _) in enumerate(interference) if has_interference]
    if affected:
        frequency = max(interference, key=lambda result: result[1])[2]
        warnings.append(
            f"Significant powerline interference detected{where(affected)} at {frequency:g} Hz "
            f"(Spectral ratio: {metrics['powerline_interference_ratio']*100:.1f}%)."
        )

    # Check Motion Bursts
    bursts = [SignalIntegrityChecker.detect_motion_bursts(channel, fs) for channel in channels]
    metrics['motion_bursts_count'] = sum(len(segments) for segments in bursts)
    affected = [i for i, segments in enumerate(bursts) if segments]
    if affected:
        warnings.append(
            f"Sudden motion artifact bursts detected{where(affected)}: "
            f"{metrics['motion_bursts_count']} segments identified."
        )

    # 2. Physiological Validation
    phys_warnings, phys_metrics = validate_physiological_bounds(signal, fs, sig_t)
    warnings.extend(phys_warnings)
    metrics.update(phys_metrics)

    return ValidationReport(is_valid=len(warnings) == 0, warnings=warnings, metrics=metrics)


def generate_validation_report_html(record: "SignalRecord", report: ValidationReport, path: str) -> None:
    """
    Generate a styled HTML quality validation report.

    Parameters
    ----------
    record : SignalRecord
        The SignalRecord being validated.
    report : ValidationReport
        The corresponding validation report.
    path : str
        Target file path.
    """
    status_class = "valid" if report.is_valid else "invalid"
    status_text = "PASSED (Physiologically Valid)" if report.is_valid else "WARNING (Quality Issues Identified)"

    warnings_list_html = ""
    if report.warnings:
        for w in report.warnings:
            warnings_list_html += f"<li>{html.escape(w)}</li>\n"
    else:
        warnings_list_html = "<li>No active warnings. Signal is clean and physiologically coherent.</li>"

    metrics_rows_html = ""
    for k, v in report.metrics.items():
        if isinstance(v, float):
            v_str = f"{v:.4f}"
        else:
            v_str = str(v)
        metrics_rows_html += (
            f"<tr><td><strong>{html.escape(str(k))}</strong></td><td>{html.escape(v_str)}</td></tr>\n"
        )

    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>BioSignal Quality Validation Report</title>
    <style>
        body {{
            font-family: 'Outfit', 'Inter', -apple-system, sans-serif;
            background-color: #0d0f12;
            color: #e2e8f0;
            margin: 0;
            padding: 40px;
        }}
        .container {{
            max-width: 900px;
            margin: 0 auto;
            background: rgba(25, 30, 40, 0.65);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            backdrop-filter: blur(12px);
            padding: 40px;
        }}
        h1 {{
            color: #ffffff;
            font-size: 28px;
            margin-top: 0;
            border-bottom: 2px solid rgba(255, 255, 255, 0.1);
            padding-bottom: 15px;
        }}
        .badge {{
            display: inline-block;
            padding: 8px 16px;
            border-radius: 30px;
            font-weight: bold;
            font-size: 14px;
            margin-bottom: 25px;
            text-transform: uppercase;
        }}
        .badge.valid {{
            background-color: rgba(16, 185, 129, 0.2);
            color: #10b981;
            border: 1px solid #10b981;
        }}
        .badge.invalid {{
            background-color: rgba(245, 158, 11, 0.2);
            color: #f59e0b;
            border: 1px solid #f59e0b;
        }}
        .section-title {{
            color: #6366f1;
            font-size: 18px;
            margin-top: 30px;
            margin-bottom: 15px;
            font-weight: 600;
        }}
        .warnings-box {{
            background: rgba(245, 158, 11, 0.05);
            border-left: 4px solid #f59e0b;
            padding: 20px;
            border-radius: 0 8px 8px 0;
            margin-bottom: 30px;
        }}
        .warnings-box ul {{
            margin: 0;
            padding-left: 20px;
        }}
        .warnings-box li {{
            margin-bottom: 8px;
            color: #cbd5e1;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
            background: rgba(0, 0, 0, 0.2);
            border-radius: 8px;
            overflow: hidden;
        }}
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }}
        th {{
            background-color: rgba(99, 102, 241, 0.15);
            color: #818cf8;
            font-weight: bold;
        }}
        tr:hover {{
            background-color: rgba(255, 255, 255, 0.02);
        }}
        .meta-grid {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
            margin-bottom: 30px;
        }}
        .meta-item {{
            background: rgba(255, 255, 255, 0.02);
            padding: 15px;
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, 0.03);
        }}
        .meta-item span {{
            display: block;
            font-size: 12px;
            color: #64748b;
            margin-bottom: 4px;
        }}
        .meta-item strong {{
            font-size: 16px;
            color: #cbd5e1;
        }}
        .footer {{
            text-align: center;
            font-size: 12px;
            color: #475569;
            margin-top: 40px;
            border-top: 1px solid rgba(255, 255, 255, 0.05);
            padding-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>BioSignal Simulator — Validation & Integrity Report</h1>

        <div class="badge {status_class}">{status_text}</div>

        <div class="section-title">Signal Specifications</div>
        <div class="meta-grid">
            <div class="meta-item">
                <span>Signal Type</span>
                <strong>{html.escape(record.signal_type.upper())}</strong>
            </div>
            <div class="meta-item">
                <span>Sampling Rate</span>
                <strong>{record.fs:.1f} Hz</strong>
            </div>
            <div class="meta-item">
                <span>Duration</span>
                <strong>{record.duration_s:.2f} seconds</strong>
            </div>
            <div class="meta-item">
                <span>Total Samples</span>
                <strong>{len(record.t)} points</strong>
            </div>
        </div>

        <div class="section-title">Active Validation Warnings</div>
        <div class="warnings-box">
            <ul>
                {warnings_list_html}
            </ul>
        </div>

        <div class="section-title">Extracted Physiological & Quality Metrics</div>
        <table>
            <thead>
                <tr>
                    <th>Metric Name</th>
                    <th>Measured Value</th>
                </tr>
            </thead>
            <tbody>
                {metrics_rows_html}
            </tbody>
        </table>

        <div class="footer">
            Generated by BioSignal Simulator Validation Engine &bull; {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}
        </div>
    </div>
</body>
</html>
"""

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html_content)
