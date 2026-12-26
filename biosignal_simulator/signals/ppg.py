"""
High-fidelity Photoplethysmogram (PPG) simulator.

This module provides a physiologically accurate simulation of the photoplethysmogram
(PPG) waveform, as recorded by optical sensors placed on the skin surface.

Physiological Basis
-------------------
PPG measures changes in blood volume in the microvascular bed of tissue.
An LED illuminates the tissue; the photodetector measures variations in light
absorption that are synchronous with the cardiac cycle.

The PPG waveform has three characteristic features per cardiac cycle:

1. **Systolic Peak**: Rapid increase in blood volume following left ventricular
   ejection. Rise time is brief (~100-150 ms), amplitude is maximum.
2. **Dicrotic Notch**: Brief dip following the systolic peak, caused by the
   closure of the aortic valve (end of systole).
3. **Diastolic Peak** (if present): A secondary, lower peak from the reflected
   pressure wave returning from the periphery.

Respiratory Modulation
----------------------
The PPG signal is modulated by respiration in two ways:
1. **Amplitude Modulation (AM)**: Stroke volume varies with intrathoracic pressure
   during breathing (pulsus paradoxus). Peak amplitude varies by ±10-30%.
2. **Baseline Wander**: DC shift of the PPG baseline following respiration frequency.

Pathological Variations
------------------------
- **SpO2 Desaturation**: Affects waveform morphology through peripheral vasoconstriction
- **Atrial Fibrillation**: Irregular beat-to-beat intervals in PPG
- **Hypertension**: Increased systolic peak amplitude, earlier reflected wave
- **Arterial Stiffness (Aging)**: Earlier dicrotic notch, higher augmentation index

Signal Variants
---------------
1. **Transmission PPG**: Measured through tissue (fingertip), high amplitude
2. **Reflection PPG**: Measured via back-reflection (wrist, forehead), different morphology
3. **First Derivative (VPG)**: Velocity Plethysmogram for vascular assessment
4. **Second Derivative (APG)**: Acceleration PPG, used for aging assessment

References
----------
- Allen, J. (2007). Photoplethysmography and its application in clinical physiological
  measurement. Physiol. Meas.
- Elgendi, M. (2012). On the Analysis of Fingertip Photoplethysmogram Signals. Curr.
  Cardiol. Rev.
- Charlton, P.H. et al. (2022). Wearable Photoplethysmography for Cardiovascular
  Monitoring. Proceedings of the IEEE, 110(3), 355-381.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal

from biosignal_simulator.core.base import BaseSignal
from biosignal_simulator.core.config import PPGConfig
from biosignal_simulator.core.math_utils import normalize_to_rms, zero_phase_sosfilt
from biosignal_simulator.utils.validation import validate_config


# ──────────────────────────────────────────────────────────────────────────────
# PPG Waveform Template Functions
# ──────────────────────────────────────────────────────────────────────────────

def ppg_systolic_peak(
    t_local: np.ndarray,
    peak_time: float,
    amplitude: float,
    rise_sigma: float,
    fall_sigma: float,
) -> np.ndarray:
    """
    Generate the asymmetric systolic peak of the PPG waveform.

    The systolic peak rises steeply (as blood is ejected from the left ventricle)
    and falls more slowly (as blood is distributed to peripheral capillaries).
    This asymmetry is captured using a split-Gaussian model.

    Parameters
    ----------
    t_local : np.ndarray
        Local time within the cardiac cycle.
    peak_time : float
        Time of the systolic peak within the cycle.
    amplitude : float
        Peak amplitude (normalized).
    rise_sigma : float
        Width of the rising limb (standard deviation, seconds).
    fall_sigma : float
        Width of the falling limb (standard deviation, seconds).

    Returns
    -------
    np.ndarray
        Systolic peak waveform values.

    Notes
    -----
    Uses a split-Gaussian shape:
    - For t < peak_time: Gaussian with rise_sigma
    - For t >= peak_time: Gaussian with fall_sigma
    """
    result = np.zeros_like(t_local, dtype=float)
    pre_mask = t_local < peak_time
    post_mask = ~pre_mask
    result[pre_mask] = amplitude * np.exp(
        -0.5 * ((t_local[pre_mask] - peak_time) / max(rise_sigma, 1e-9)) ** 2
    )
    result[post_mask] = amplitude * np.exp(
        -0.5 * ((t_local[post_mask] - peak_time) / max(fall_sigma, 1e-9)) ** 2
    )
    return result


def ppg_dicrotic_notch(
    t_local: np.ndarray,
    notch_time: float,
    amplitude: float,
    sigma: float,
) -> np.ndarray:
    """
    Generate the dicrotic notch (inverted Gaussian).

    The dicrotic notch is a transient dip in the PPG waveform corresponding to
    aortic valve closure. Its depth and timing vary with arterial compliance.

    Parameters
    ----------
    t_local : np.ndarray
        Local time within the cardiac cycle.
    notch_time : float
        Time of the notch center.
    amplitude : float
        Notch depth (positive value, will be subtracted).
    sigma : float
        Width of the notch in seconds.

    Returns
    -------
    np.ndarray
        Dicrotic notch contribution (negative deflection).
    """
    return -amplitude * np.exp(
        -0.5 * ((t_local - notch_time) / max(sigma, 1e-9)) ** 2
    )


def ppg_diastolic_peak(
    t_local: np.ndarray,
    dia_time: float,
    amplitude: float,
    rise_sigma: float,
    fall_sigma: Optional[float] = None,
) -> np.ndarray:
    """
    Generate the diastolic peak (reflected pressure wave) with optional asymmetry.

    The diastolic hump represents the return of the pressure pulse wave reflected
    from the periphery. It is more prominent in young, compliant arteries and
    diminishes with age and arterial stiffness.

    Parameters
    ----------
    t_local : np.ndarray
        Local time within cardiac cycle.
    dia_time : float
        Time of the diastolic peak.
    amplitude : float
        Diastolic peak amplitude.
    rise_sigma : float
        Width of the rising limb (standard deviation, seconds).
    fall_sigma : float, optional
        Width of the falling limb (standard deviation, seconds).
        If None, symmetric Gaussian using rise_sigma is generated.

    Returns
    -------
    np.ndarray
        Diastolic peak waveform.
    """
    if fall_sigma is None:
        fall_sigma = rise_sigma
        
    result = np.zeros_like(t_local, dtype=float)
    pre_mask = t_local < dia_time
    post_mask = ~pre_mask
    result[pre_mask] = amplitude * np.exp(
        -0.5 * ((t_local[pre_mask] - dia_time) / max(rise_sigma, 1e-9)) ** 2
    )
    result[post_mask] = amplitude * np.exp(
        -0.5 * ((t_local[post_mask] - dia_time) / max(fall_sigma, 1e-9)) ** 2
    )
    return result


def compute_beat_ppg_waveform(
    t_local: np.ndarray,
    rr_interval: float,
    config: "PPGConfig",
    amplitude_scale: float = 1.0,
    stiffness_factor: float = 0.0,
) -> np.ndarray:
    """
    Compute the PPG waveform for a single cardiac beat.

    Uses a physiologically realistic dual-component additive model summing
    an asymmetric systolic peak and an asymmetric diastolic reflection peak. 
    It guarantees continuity by subtracting a linear boundary offset alignment.

    Parameters
    ----------
    t_local : np.ndarray
        Time array local to the beat cycle (0 to rr_interval).
    rr_interval : float
        Duration of the cardiac cycle in seconds.
    config : PPGConfig
        PPG configuration.
    amplitude_scale : float
        Amplitude scaling for this beat (respiratory modulation).
    stiffness_factor : float
        Arterial stiffness factor (0=young/compliant, 1=stiff/elderly).
        Higher stiffness → earlier notch, higher augmentation index.

    Returns
    -------
    np.ndarray
        PPG waveform for this beat.
    """
    T = rr_interval

    # Systolic wave parameters
    sys_peak = config.systolic_fraction * T
    sys_rise = 0.25 * config.systolic_fraction * T
    sys_fall = 0.325 * config.systolic_fraction * T

    # Diastolic wave parameters (reflected wave)
    # With stiffness: reflected wave arrives earlier and has a larger amplitude
    dia_time = (config.dicrotic_fraction - 0.10 * stiffness_factor) * T
    dia_amp = (0.42 + 0.08 * stiffness_factor) * 0.95 * amplitude_scale
    dia_rise = 0.055 * T
    dia_fall = 0.16 * T  # slow decay for the tail

    # Generate waves
    sys_wave = ppg_systolic_peak(t_local, sys_peak, amplitude_scale, sys_rise, sys_fall)
    dia_wave = ppg_diastolic_peak(t_local, dia_time, dia_amp, dia_rise, dia_fall)

    # Compute boundary values at 0 and T to subtract boundary offset and align
    v0_sys = ppg_systolic_peak(np.array([0.0]), sys_peak, amplitude_scale, sys_rise, sys_fall)[0]
    v0_dia = ppg_diastolic_peak(np.array([0.0]), dia_time, dia_amp, dia_rise, dia_fall)[0]
    v0 = v0_sys + v0_dia

    v1_sys = ppg_systolic_peak(np.array([T]), sys_peak, amplitude_scale, sys_rise, sys_fall)[0]
    v1_dia = ppg_diastolic_peak(np.array([T]), dia_time, dia_amp, dia_rise, dia_fall)[0]
    v1 = v1_sys + v1_dia

    correction = v0 + (v1 - v0) * (t_local / T)
    return sys_wave + dia_wave - correction


# ──────────────────────────────────────────────────────────────────────────────
# PPG Derivative Signals
# ──────────────────────────────────────────────────────────────────────────────

def compute_vpg(ppg: np.ndarray, fs: float) -> np.ndarray:
    """
    Compute the Velocity Plethysmogram (VPG = dPPG/dt).

    The first derivative of the PPG reflects blood flow velocity and is used
    for analysis of vascular tone and waveform features.

    Parameters
    ----------
    ppg : np.ndarray
        PPG signal.
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    np.ndarray
        VPG signal (same length as PPG).
    """
    return np.gradient(ppg, 1.0 / fs)


def compute_apg(ppg: np.ndarray, fs: float) -> np.ndarray:
    """
    Compute the Acceleration Plethysmogram (APG = d²PPG/dt²).

    The second derivative of the PPG contains features (a, b, c, d, e waves)
    used to assess arterial stiffness and aging.

    Parameters
    ----------
    ppg : np.ndarray
        PPG signal.
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    np.ndarray
        APG signal.
    """
    dt = 1.0 / fs
    return np.gradient(np.gradient(ppg, dt), dt)


def compute_ppg_features(ppg: np.ndarray, fs: float) -> Dict[str, float]:
    """
    Extract standard PPG waveform features.

    Computes time-domain and spectral features from the PPG signal that
    are used in clinical analysis and wearable health monitoring.

    Parameters
    ----------
    ppg : np.ndarray
        PPG signal (single channel).
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    Dict[str, float]
        Dictionary containing:
        - 'peak_amplitude': Mean systolic peak amplitude
        - 'trough_amplitude': Mean diastolic trough amplitude
        - 'pulse_amplitude': Mean (peak - trough)
        - 'mean_hr_bpm': Estimated heart rate (bpm)
        - 'perfusion_index': Pulse amplitude / mean absolute value (%). The simulated PPG
          has no DC level, so this is not the AC/DC perfusion index of a pulse oximeter.
        - 'spectral_entropy': Entropy of normalized PSD
        - 'pth_ratio': Peak-to-trough ratio
    """
    # Find one systolic peak per beat: peaks must be at least 40 % of the dominant pulse
    # period apart, which skips the diastolic wave at any heart rate
    f, psd = sp_signal.welch(ppg, fs=fs, nperseg=min(len(ppg), max(8, int(8.0 * fs))))
    pulse_band = (f >= 0.5) & (f <= 4.0)
    pulse_rate_hz = f[pulse_band][np.argmax(psd[pulse_band])] if np.any(pulse_band) else 1.0
    min_dist = max(1, int(0.4 * fs / pulse_rate_hz))
    ppg_norm = ppg / (np.max(np.abs(ppg)) + 1e-12)

    peaks_idx, _ = sp_signal.find_peaks(ppg_norm, distance=min_dist, prominence=0.2)
    troughs_idx, _ = sp_signal.find_peaks(-ppg_norm, distance=min_dist, prominence=0.1)

    if len(peaks_idx) < 2:
        return {
            "peak_amplitude": 0.0, "trough_amplitude": 0.0,
            "pulse_amplitude": 0.0, "mean_hr_bpm": 0.0,
            "perfusion_index": 0.0, "spectral_entropy": 0.0, "pth_ratio": 0.0,
        }

    peak_amps = ppg[peaks_idx]
    trough_amps = ppg[troughs_idx] if len(troughs_idx) > 0 else np.array([np.min(ppg)])

    mean_peak = float(np.mean(peak_amps))
    mean_trough = float(np.mean(trough_amps))
    pulse_amp = mean_peak - mean_trough

    # Heart rate from peak-to-peak intervals
    rr_samples = np.diff(peaks_idx)
    rr_s = rr_samples / fs
    mean_hr = float(60.0 / np.mean(rr_s)) if len(rr_s) > 0 else 0.0

    # Perfusion index: (peak_amp / mean_amp) * 100
    mean_abs_amp = float(np.mean(np.abs(ppg)))
    pi = (pulse_amp / max(mean_abs_amp, 1e-12)) * 100.0

    # Spectral entropy
    _, psd = sp_signal.welch(ppg, fs=fs, nperseg=min(256, max(8, len(ppg) // 4), len(ppg)))
    psd_norm = psd / (np.sum(psd) + 1e-12)
    psd_norm = psd_norm[psd_norm > 0]
    spectral_entropy = float(-np.sum(psd_norm * np.log2(psd_norm)))

    return {
        "peak_amplitude": mean_peak,
        "trough_amplitude": mean_trough,
        "pulse_amplitude": pulse_amp,
        "mean_hr_bpm": mean_hr,
        "perfusion_index": pi,
        "spectral_entropy": spectral_entropy,
        "pth_ratio": mean_peak / max(abs(mean_trough), 1e-12),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main PPG Generator
# ──────────────────────────────────────────────────────────────────────────────

class PPGGenerator(BaseSignal):
    """
    High-fidelity Photoplethysmogram (PPG) generator.

    Generates physiologically realistic PPG waveforms with:
    - Beat-by-beat synthesis using split-Gaussian templates
    - Heart rate variability (HRV) using lognormal RR intervals
    - Respiratory amplitude modulation and baseline drift
    - Dicrotic notch and diastolic peak
    - Arterial stiffness and aging effects
    - Rhythm variations (AFib irregular intervals)

    Parameters
    ----------
    config : PPGConfig
        PPG simulation configuration.

    Examples
    --------
    >>> from biosignal_simulator.core.config import PPGConfig
    >>> config = PPGConfig(fs=125.0, duration_s=30.0, heart_rate=72.0)
    >>> gen = PPGGenerator(config)
    >>> ppg = gen.generate()
    >>> ppg.shape
    (3750,)
    """

    def __init__(self, config: PPGConfig) -> None:
        validate_config(config)
        super().__init__(fs=config.fs, duration_s=config.duration_s, seed=config.seed)
        self.config = config

    def validate_parameters(self) -> Tuple[bool, str]:
        """
        Validate PPG configuration parameters.

        Returns
        -------
        Tuple[bool, str]
            (is_valid, error_message).
        """
        try:
            self.config.__post_init__()
            return True, ""
        except Exception as exc:
            return False, str(exc)

    def generate(self) -> np.ndarray:
        """
        Generate the PPG signal.

        Returns
        -------
        np.ndarray
            PPG signal of shape (n_samples,), normalized to unit RMS. With `derivative` set
            in the configuration, its first or second derivative, also at unit RMS.

        Notes
        -----
        Generation pipeline:
        1. Generate RR intervals with HRV (lognormal distribution, gamma for AFib)
        2. Compute beat onset times
        3. Render the waveform template of every beat, including the stiffness effects
        4. Apply respiratory amplitude modulation
        5. Apply baseline wander (respiratory drift)
        6. Normalize to unit RMS
        7. Differentiate if requested
        """
        self._pulse_wave = self._synthesize_pulse_wave()

        derivative = str(self.config.derivative or 'none').lower().strip()
        if derivative in ('first', 'vpg'):
            return normalize_to_rms(compute_vpg(self._pulse_wave, self.fs), 1.0)
        if derivative in ('second', 'apg'):
            return normalize_to_rms(compute_apg(self._pulse_wave, self.fs), 1.0)
        return self._pulse_wave.copy()

    def generate_fast(self) -> np.ndarray:
        """
        Same as `generate()`, which renders whole beats at once since version 0.2.0.

        Kept for code written against earlier versions, where `generate()` worked sample
        by sample.
        """
        return self.generate()

    def _draw_rr_intervals(self, size: int) -> np.ndarray:
        """Draw beat-to-beat intervals in seconds for the configured rhythm."""
        rr_mean = 60.0 / self.config.heart_rate
        if str(self.config.rhythm).lower().strip() == 'afib':
            # AFib: gamma-distributed RR intervals (highly irregular)
            k_shape = 2.0
            rr_intervals = self.rng.gamma(shape=k_shape, scale=rr_mean / k_shape, size=size)
            return np.clip(rr_intervals, min(0.3, 0.6 * rr_mean), max(2.5, 2.0 * rr_mean))

        # Normal HRV: lognormal RR with a coefficient of variation of 4 %
        hrv_cv = 0.04
        sigma_ln = np.sqrt(np.log(1.0 + hrv_cv ** 2))
        mu_ln = np.log(rr_mean) - 0.5 * sigma_ln ** 2
        rr_intervals = self.rng.lognormal(mean=mu_ln, sigma=sigma_ln, size=size)
        return np.clip(rr_intervals, min(0.35, 0.7 * rr_mean), max(2.0, 1.3 * rr_mean))

    def _synthesize_pulse_wave(self) -> np.ndarray:
        """Render the pulse wave (before any derivative), centred and at unit RMS."""
        config = self.config
        t = self.t
        n_samples = self.n_samples

        # Beat onset times, with enough beats to cover the duration
        n_beats = int(self.duration_s * config.heart_rate / 60.0) + 15
        rr_intervals = self._draw_rr_intervals(n_beats)
        while np.sum(rr_intervals[:-1]) < self.duration_s:
            rr_intervals = np.append(rr_intervals, self._draw_rr_intervals(n_beats))
        beat_onsets = np.concatenate([[0.0], np.cumsum(rr_intervals[:-1])])

        # Render beat by beat
        ppg_raw = np.zeros(n_samples)
        first_samples = np.searchsorted(t, beat_onsets)
        for beat, start_idx in enumerate(first_samples[:-1]):
            if start_idx >= n_samples:
                break
            end_idx = first_samples[beat + 1]
            ppg_raw[start_idx:end_idx] = compute_beat_ppg_waveform(
                t_local=t[start_idx:end_idx] - beat_onsets[beat],
                rr_interval=rr_intervals[beat],
                config=config,
                stiffness_factor=config.stiffness_factor,
            )

        # Respiratory modulation of the amplitude and phase-shifted baseline drift
        m_resp = config.resp_modulation
        resp_phase = 2.0 * np.pi * config.resp_rate * t
        ppg_raw *= 1.0 + m_resp * np.sin(resp_phase)
        ppg_raw += 0.08 * m_resp * np.sin(resp_phase + np.pi * 0.5)

        # Center and normalize
        return normalize_to_rms(ppg_raw - np.mean(ppg_raw), 1.0)

    def _current_pulse_wave(self) -> np.ndarray:
        """Pulse wave behind the current realisation, without the configured derivative."""
        self.generate_cached()
        return self._pulse_wave

    def get_vpg(self) -> np.ndarray:
        """
        Get the Velocity Plethysmogram (first derivative) of the current realisation.

        Returns
        -------
        np.ndarray
            VPG signal.
        """
        return compute_vpg(self._current_pulse_wave(), self.fs)

    def get_apg(self) -> np.ndarray:
        """
        Get the Acceleration Plethysmogram (second derivative) of the current realisation.

        Returns
        -------
        np.ndarray
            APG signal.
        """
        return compute_apg(self._current_pulse_wave(), self.fs)

    def compute_features(self) -> Dict[str, float]:
        """
        Compute the PPG features of the current realisation.

        Returns
        -------
        Dict[str, float]
            PPG feature dictionary.
        """
        return compute_ppg_features(self._current_pulse_wave(), self.fs)

    def summary(self) -> Dict[str, Any]:
        """
        Return configuration summary.

        Returns
        -------
        Dict[str, Any]
            Summary dictionary.
        """
        return {
            "heart_rate_bpm": self.config.heart_rate,
            "resp_rate_hz": self.config.resp_rate,
            "resp_modulation": self.config.resp_modulation,
            "systolic_fraction": self.config.systolic_fraction,
            "dicrotic_fraction": self.config.dicrotic_fraction,
            "rhythm": self.config.rhythm,
            "stiffness_factor": self.config.stiffness_factor,
            "derivative": self.config.derivative,
            "fs_hz": self.fs,
            "duration_s": self.duration_s,
            "n_samples": self.n_samples,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Convenience Factory Functions
# ──────────────────────────────────────────────────────────────────────────────

def make_ppg_normal(
    duration_s: float = 30.0,
    heart_rate: float = 72.0,
    fs: float = 125.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a normal PPG signal.

    Parameters
    ----------
    duration_s : float
        Duration in seconds.
    heart_rate : float
        Heart rate in bpm.
    fs : float
        Sampling frequency in Hz.
    seed : int, optional
        Random seed.

    Returns
    -------
    np.ndarray
        Normal PPG signal.
    """
    config = PPGConfig(
        fs=fs, duration_s=duration_s, heart_rate=heart_rate, seed=seed,
    )
    return PPGGenerator(config).generate_fast()


def make_ppg_tachycardia(
    duration_s: float = 30.0,
    heart_rate: float = 110.0,
    fs: float = 125.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a tachycardic PPG signal.

    Parameters
    ----------
    duration_s : float
        Duration.
    heart_rate : float
        Heart rate (should be > 100 bpm for tachycardia).
    fs : float
        Sampling frequency.
    seed : int, optional
        Random seed.

    Returns
    -------
    np.ndarray
        Tachycardic PPG.
    """
    config = PPGConfig(
        fs=fs, duration_s=duration_s, heart_rate=heart_rate, seed=seed,
    )
    return PPGGenerator(config).generate_fast()


def make_ppg_bradycardia(
    duration_s: float = 30.0,
    heart_rate: float = 45.0,
    fs: float = 125.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a bradycardic PPG signal.

    Parameters
    ----------
    duration_s : float
        Duration.
    heart_rate : float
        Heart rate (< 60 bpm).
    fs : float
        Sampling frequency.
    seed : int, optional
        Random seed.

    Returns
    -------
    np.ndarray
        Bradycardic PPG.
    """
    config = PPGConfig(
        fs=fs, duration_s=duration_s, heart_rate=heart_rate, seed=seed,
    )
    return PPGGenerator(config).generate_fast()


def extract_respiratory_rate_from_ppg(ppg: np.ndarray, fs: float) -> float:
    """
    Estimate respiratory rate from PPG amplitude modulation.

    The respiratory rate is estimated from the frequency of amplitude
    envelope fluctuations in the PPG signal.

    Parameters
    ----------
    ppg : np.ndarray
        PPG signal.
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    float
        Estimated respiratory rate in Hz.
    """
    # Extract amplitude envelope via Hilbert transform
    analytic = sp_signal.hilbert(ppg)
    envelope = np.abs(analytic)

    # Smooth the envelope
    nyq = 0.5 * fs
    fc = min(0.5 / nyq, 0.95)  # 0.5 Hz lowpass to isolate respiratory freq
    sos = sp_signal.butter(2, fc, btype="lowpass", output="sos")
    smooth_env = zero_phase_sosfilt(sos, envelope)

    # Find dominant frequency via FFT
    n = len(smooth_env)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spectrum = np.abs(np.fft.rfft(smooth_env))

    # Look for peak in 0.1-0.5 Hz (6-30 breaths/min)
    resp_mask = (freqs >= 0.1) & (freqs <= 0.5)
    if not np.any(resp_mask):
        return 0.25  # Default 15 breaths/min

    resp_freqs = freqs[resp_mask]
    resp_spectrum = spectrum[resp_mask]
    peak_idx = np.argmax(resp_spectrum)

    return float(resp_freqs[peak_idx])


def make_vpg(
    duration_s: float = 30.0,
    heart_rate: float = 72.0,
    fs: float = 125.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate the first derivative (Velocity Plethysmogram, VPG) of a normal PPG signal.

    Parameters
    ----------
    duration_s : float
        Duration of the signal in seconds.
    heart_rate : float
        Heart rate in bpm.
    fs : float
        Sampling frequency in Hz.
    seed : int, optional
        Random seed.

    Returns
    -------
    np.ndarray
        First derivative (VPG) of the PPG signal.
    """
    config = PPGConfig(
        fs=fs, duration_s=duration_s, heart_rate=heart_rate, derivative='vpg', seed=seed,
    )
    return PPGGenerator(config).generate_fast()


def make_apg(
    duration_s: float = 30.0,
    heart_rate: float = 72.0,
    fs: float = 125.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate the second derivative (Acceleration Plethysmogram, APG) of a normal PPG signal.

    Parameters
    ----------
    duration_s : float
        Duration of the signal in seconds.
    heart_rate : float
        Heart rate in bpm.
    fs : float
        Sampling frequency in Hz.
    seed : int, optional
        Random seed.

    Returns
    -------
    np.ndarray
        Second derivative (APG) of the PPG signal.
    """
    config = PPGConfig(
        fs=fs, duration_s=duration_s, heart_rate=heart_rate, derivative='apg', seed=seed,
    )
    return PPGGenerator(config).generate_fast()


def make_ppg_motion_artifact(
    duration_s: float = 30.0,
    heart_rate: float = 72.0,
    fs: float = 125.0,
    snr_db: float = 12.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a PPG signal contaminated with motion artifact noise.

    Parameters
    ----------
    duration_s : float
        Duration.
    heart_rate : float
        Heart rate.
    fs : float
        Sampling frequency.
    snr_db : float
        Target Signal-to-Noise Ratio in dB.
    seed : int, optional
        Random seed.

    Returns
    -------
    np.ndarray
        Noisy PPG signal contaminated with motion artifact.
    """
    from biosignal_simulator.noise.motion import MotionArtifact
    from biosignal_simulator.core.config import MotionArtifactConfig
    from biosignal_simulator.composer.mixer import SignalMixer

    config = PPGConfig(fs=fs, duration_s=duration_s, heart_rate=heart_rate, seed=seed)
    gen = PPGGenerator(config)

    noise_cfg = MotionArtifactConfig(
        lf_amplitude=0.3,
        enable_lf=True,
        enable_impacts=True,
        impact_amplitude=1.5,
        impact_decay_s=0.2,
        seed=seed
    )
    motion_noise = MotionArtifact(noise_cfg)

    mixer = SignalMixer(signal_generator=gen, noise_models=[motion_noise], target_snr_db=snr_db)
    return mixer.mix().noisy


def make_ppg_light_leakage(
    duration_s: float = 30.0,
    heart_rate: float = 72.0,
    fs: float = 125.0,
    snr_db: float = 12.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a PPG signal contaminated with ambient light leakage noise.

    Parameters
    ----------
    duration_s : float
        Duration.
    heart_rate : float
        Heart rate.
    fs : float
        Sampling frequency.
    snr_db : float
        Target SNR in dB.
    seed : int, optional
        Random seed.

    Returns
    -------
    np.ndarray
        Noisy PPG signal contaminated with light leakage.
    """
    from biosignal_simulator.noise.wearable import LightLeakageNoise
    from biosignal_simulator.core.config import LightLeakageConfig
    from biosignal_simulator.composer.mixer import SignalMixer

    config = PPGConfig(fs=fs, duration_s=duration_s, heart_rate=heart_rate, seed=seed)
    gen = PPGGenerator(config)

    noise_cfg = LightLeakageConfig(
        leakage_amplitude=0.2,
        modulation_frequency_hz=0.25,
        f_line_hz=50.0,
        seed=seed
    )
    light_noise = LightLeakageNoise(noise_cfg)

    mixer = SignalMixer(signal_generator=gen, noise_models=[light_noise], target_snr_db=snr_db)
    return mixer.mix().noisy
