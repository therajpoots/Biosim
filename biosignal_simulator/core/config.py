"""
Configuration schemas and serialization methods for signals, noise, and wearable conditions.

This module defines:
1. Signal configuration classes for ECG, EEG, EMG, PPG, EDA, and Respiration.
2. Noise configuration classes including Gaussian, Colored, Baseline Wander, Powerline,
   Motion, Electrode, EMG Artifact, Impulse, and Quantization.
3. Crosstalk and wearable condition configurations (Sensor Detachment, Electrode Displacement,
   Light Leakage, and Packet Loss).
4. ConfigSerializer for JSON, YAML, and dict conversions.
5. BenchmarkSuite for automated parameter grid sweep filter evaluation.
"""

import json
import itertools
import warnings
from dataclasses import dataclass, field, asdict, fields
from numbers import Real
from typing import Any, Callable, Type, TypeVar, Dict, List, Optional, Union, Tuple, get_args, get_origin
import numpy as np
from biosignal_simulator.core.base import ParameterValidationError

T = TypeVar('T')

#: Rhythm bands accepted in ``EEGConfig.band_powers``.
EEG_BANDS = ('infraslow', 'delta', 'theta', 'alpha', 'beta', 'gamma', 'high_gamma')


def _require_finite(config: Any) -> None:
    """
    Reject field values of the wrong kind, NaN and infinite numbers.

    Comparisons with NaN are always False, so the range checks below would let a NaN
    pass and it would only show up as an all-NaN signal.
    """
    kinds = (
        ({float, int}, Real, "a number"),
        ({str}, str, "a text"),
        ({bool}, (bool, np.bool_, int), "True or False"),
        ({dict}, dict, "a dictionary"),
        ({list}, (list, tuple, np.ndarray), "a list"),
    )
    bad = []
    for f in fields(config):
        value = getattr(config, f.name)
        # Members of Optional[float]: float and NoneType; the plain type of Dict[str, float]: dict
        members = get_args(f.type) if get_origin(f.type) is Union else (f.type,)
        types = {get_origin(member) or member for member in members}
        if value is None and type(None) in types:
            continue
        for expected, accepted, description in kinds:
            if types <= expected | {type(None)} and not isinstance(value, accepted):
                bad.append(f"{f.name} must be {description}, got {value!r}")
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            bad.append(f"{f.name} must be a finite number, got {value}")
        elif list in types and isinstance(value, (list, tuple, np.ndarray)):
            try:
                is_finite = np.all(np.isfinite(np.asarray(value, dtype=np.float64)))
            except (TypeError, ValueError):
                is_finite = False
            if not is_finite:
                bad.append(f"{f.name} must contain finite numbers in rows of equal length, got {value!r}")
    if bad:
        raise ValueError(f"{type(config).__name__} Validation Errors:\n" + "\n".join(bad))

# =====================================================================
# 1. Signal Configuration Dataclasses
# =====================================================================

@dataclass
class ECGConfig:
    """
    Configuration parameters for standard VCG projected ECG signals.
    
    Attributes
    ----------
    fs : float
        Sampling frequency in Hz (typically [100, 2000]).
    duration_s : float
        Signal length in seconds.
    heart_rate : float
        Target heart rate in beats per minute. 'bradycardia' limits it to at most 50,
        'tachycardia' to at least 110. 'vtach' uses it from 120 upwards and a random rate
        of 150-200 otherwise. The rate of 'aflutter' (random flutter rate and conduction
        ratio), 'complete_av_block' (escape rhythm) and 'vfib' does not depend on it.
    hr_variability_std : float
        Standard deviation of the R-to-R intervals in seconds (0.05 = 50 ms).
    p_amplitude : float
        Atrial (P wave) source amplitude in mV. The three source amplitudes scale the
        heart vector; the deflection seen in a lead is its projection onto that lead
        and is therefore smaller (lead II shows roughly 0.04 mV for P, 0.8 mV for R
        and 0.17 mV for T with the default values).
    qrs_amplitude : float
        Ventricular depolarization (QRS) source amplitude in mV.
    t_amplitude : float
        Ventricular repolarization (T wave) source amplitude in mV.
    qrs_width : float
        Duration of the QRS complex in seconds. It is at least 0.13 for 'rbbb', 0.14 for
        'lbbb' and 0.11 for 'wpw'; ectopic and escape beats have a random width of their own.
    pr_interval : float
        PR interval duration in seconds (at most 0.09 for 'wpw').
    st_elevation : float
        ST segment shift of the heart vector in mV (positive: elevation, negative:
        depression); lead II shows about 0.6 of it. It applies to all conducted beats.
        Left at 0, 'stemi' uses 0.25 mV and 'ischemia' -0.15 mV; 'ischemia' always
        depresses the segment.
    lead_type : str
        Leads configuration: 'single', '12lead', or 'vcg'.
    lead_name : str
        Target lead for 'single' mode (e.g. 'I', 'II', 'V5').
    rhythm_type : str
        Rhythm category: 'normal', 'bradycardia', 'tachycardia', 'afib', 'aflutter', 'pvc',
        'pac', 'vtach', 'vfib', 'av_block' (second degree, Mobitz II), 'wenckebach',
        'complete_av_block', 'rbbb', 'lbbb', 'wpw', 'long_qt', 'stemi' or 'ischemia'.
    seed : Optional[int]
        Seed for pseudo-random reproducibility.
    """
    fs: float = 500.0
    duration_s: float = 10.0
    heart_rate: float = 75.0
    hr_variability_std: float = 0.05
    p_amplitude: float = 0.15
    qrs_amplitude: float = 1.0
    t_amplitude: float = 0.35
    qrs_width: float = 0.08
    pr_interval: float = 0.16
    st_elevation: float = 0.0
    lead_type: str = 'single'
    lead_name: str = 'II'
    rhythm_type: str = 'normal'
    seed: Optional[int] = None

    def __post_init__(self):
        """Validate parameter boundaries."""
        _require_finite(self)
        errors = []
        if self.fs < 50.0 or self.fs > 5000.0:
            errors.append(f"fs must be between 50.0 and 5000.0 Hz, got {self.fs}")
        if self.duration_s <= 0.0:
            errors.append(f"duration_s must be positive, got {self.duration_s}")
        if self.heart_rate < 40.0 or self.heart_rate > 200.0:
            errors.append(f"heart_rate must be between 40.0 and 200.0 bpm, got {self.heart_rate}")
        if self.hr_variability_std < 0.0 or self.hr_variability_std > 0.5:
            errors.append(f"hr_variability_std must be between 0.0 and 0.5, got {self.hr_variability_std}")
        if self.p_amplitude < 0.0 or self.p_amplitude > 2.0:
            errors.append(f"p_amplitude must be between 0.0 and 2.0 mV, got {self.p_amplitude}")
        if self.qrs_amplitude < 0.3 or self.qrs_amplitude > 3.0:
            errors.append(f"qrs_amplitude must be between 0.3 and 3.0 mV, got {self.qrs_amplitude}")
        if self.t_amplitude < 0.0 or self.t_amplitude > 2.0:
            errors.append(f"t_amplitude must be between 0.0 and 2.0 mV, got {self.t_amplitude}")
        if self.qrs_width < 0.03 or self.qrs_width > 0.25:
            errors.append(f"qrs_width must be between 0.03 and 0.25 s, got {self.qrs_width}")
        if self.pr_interval < 0.08 or self.pr_interval > 0.4:
            errors.append(f"pr_interval must be between 0.08 and 0.4 s, got {self.pr_interval}")
        if abs(self.st_elevation) > 2.0:
            errors.append(f"ST elevation amplitude must be within [-2.0, 2.0] mV, got {self.st_elevation}")
            
        allowed_leads = {'I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'}
        if self.lead_name not in allowed_leads:
            errors.append(f"lead_name must be one of {sorted(allowed_leads)}, got {self.lead_name}")
            
        allowed_lead_types = {'single', '12lead', 'vcg'}
        if self.lead_type.lower() not in allowed_lead_types:
            errors.append(f"lead_type must be one of {sorted(allowed_lead_types)}, got {self.lead_type}")
            
        allowed_rhythms = {
            'normal', 'bradycardia', 'tachycardia', 'afib', 'aflutter',
            'pvc', 'pac', 'vtach', 'vfib', 'av_block', 'wenckebach',
            'complete_av_block', 'rbbb', 'lbbb', 'wpw', 'long_qt', 'stemi', 'ischemia'
        }
        if self.rhythm_type.lower() not in allowed_rhythms:
            errors.append(f"rhythm_type must be one of {sorted(allowed_rhythms)}, got {self.rhythm_type}")

        if errors:
            raise ValueError(f"ECGConfig Validation Errors:\n" + "\n".join(errors))


@dataclass
class EEGConfig:
    """
    Configuration parameters for multi-channel brainwave simulations.

    Every brain state comes with its own spectral profile (band weights, 1/f share and
    amplitude, see `signals.eeg.BRAIN_STATE_PROFILES`). `band_powers`,
    `background_1f_power` and `amplitude_uv` are None by default, which selects the
    profile of `state`; a value given here replaces the one from the profile.

    Attributes
    ----------
    fs : float
        Sampling frequency in Hz (typically [128, 1024]).
    duration_s : float
        Signal length in seconds.
    band_powers : Optional[Dict[str, float]]
        Relative power per rhythm band ('infraslow', 'delta', 'theta', 'alpha', 'beta',
        'gamma', 'high_gamma'). Bands that are not listed are left out.
    background_1f_power : Optional[float]
        Share of the background power that is 1/f noise, in [0, 1].
    alpha_peak_hz : float
        Peak frequency of the alpha rhythm in Hz (usually ~10 Hz).
    n_channels : int
        Number of active EEG channels.
    corr_matrix : Optional[List[List[float]]]
        Cross-channel correlation matrix for spatial mixing.
    amplitude_uv : Optional[float]
        Standard deviation of the background rhythm in microvolts, before transients
        such as spindles, K-complexes or seizure discharges are added.
    state : str
        Brain state: 'active', 'relaxed', 'n1_sleep', 'n2_sleep', 'n3_sleep', 'rem_sleep',
        'tonic_clonic', 'absence', 'focal_seizure', 'epileptiform_spikes', 'anesthesia'
        or 'burst_suppression'.
    seed : Optional[int]
        Seed for reproducibility.
    """
    fs: float = 256.0
    duration_s: float = 10.0
    band_powers: Optional[Dict[str, float]] = None
    background_1f_power: Optional[float] = None
    alpha_peak_hz: float = 10.0
    n_channels: int = 1
    corr_matrix: Optional[List[List[float]]] = None
    amplitude_uv: Optional[float] = None
    state: str = 'relaxed'
    seed: Optional[int] = None

    def __post_init__(self):
        """Validate EEG parameters."""
        _require_finite(self)
        errors = []
        if self.fs < 32.0 or self.fs > 4000.0:
            errors.append(f"fs must be between 32.0 and 4000.0 Hz, got {self.fs}")
        if self.duration_s <= 0.0:
            errors.append(f"duration_s must be positive, got {self.duration_s}")
        if self.background_1f_power is not None and not 0.0 <= self.background_1f_power <= 1.0:
            errors.append(f"background_1f_power must be between 0.0 and 1.0, got {self.background_1f_power}")
        if self.alpha_peak_hz < 6.0 or self.alpha_peak_hz > 14.0:
            errors.append(f"alpha_peak_hz must be in range [6.0, 14.0] Hz, got {self.alpha_peak_hz}")
        if self.n_channels < 1:
            errors.append(f"n_channels must be >= 1, got {self.n_channels}")
        if self.amplitude_uv is not None and self.amplitude_uv <= 0.0:
            errors.append(f"amplitude_uv must be positive, got {self.amplitude_uv}")

        if self.band_powers is not None:
            unknown = sorted(set(self.band_powers) - set(EEG_BANDS))
            if unknown:
                errors.append(f"band_powers has unknown band(s) {unknown}, expected names from {list(EEG_BANDS)}")
            weights = self.band_powers.values()
            if any(not isinstance(w, Real) or not np.isfinite(w) or w < 0.0 for w in weights):
                errors.append(f"band_powers must be non-negative numbers, got {self.band_powers}")
            elif not any(self.band_powers.values()) and self.background_1f_power == 0.0:
                errors.append("band_powers must contain at least one weight above 0 when background_1f_power is 0")

        allowed_states = {
            'active', 'relaxed', 'n1_sleep', 'n2_sleep', 'n3_sleep', 'rem_sleep',
            'tonic_clonic', 'absence', 'focal_seizure', 'epileptiform_spikes',
            'anesthesia', 'burst_suppression'
        }
        if self.state.lower() not in allowed_states:
            errors.append(f"state must be one of {sorted(allowed_states)}, got {self.state}")

        if self.corr_matrix is not None:
            mat = np.array(self.corr_matrix, dtype=np.float64)
            if mat.shape != (self.n_channels, self.n_channels):
                errors.append(f"corr_matrix shape must match {self.n_channels}x{self.n_channels}, got {mat.shape}")
            elif not np.allclose(mat, mat.T):
                errors.append("corr_matrix must be symmetric")
            else:
                try:
                    np.linalg.cholesky(mat)
                except np.linalg.LinAlgError:
                    errors.append("corr_matrix must be positive-definite")

        if errors:
            raise ValueError(f"EEGConfig Validation Errors:\n" + "\n".join(errors))


@dataclass
class EMGConfig:
    """
    Configuration parameters for simulated electromyographic activation.
    
    Attributes
    ----------
    fs : float
        Sampling frequency in Hz (typically [500, 4000]).
    duration_s : float
        Signal length in seconds.
    fmin_hz : float
        Lower cutoff frequency for EMG bandpass.
    fmax_hz : float
        Upper cutoff frequency for EMG bandpass.
    envelope_type : str
        Contraction profile: 'constant', 'ramp', 'trapezoid', 'burst', 'sinusoidal',
        'staircase' or 'random'.
    contraction_level : float
        Peak activation in [0.0, 1.0]. It scales every envelope type.
    amplitude_uv : float
        RMS value of a normal muscle at full activation in microvolts. Pathologies scale
        it, e.g. x2.5 for neuropathic and x0.35 for myopathic surface EMG.
    burst_rate_hz : float
        Repetition rate of 'burst' and 'sinusoidal' envelopes; its integer part is the
        number of steps of the 'staircase' envelope (at least 2).
    burst_duration_s : float
        Duration of active envelope bursts.
    burst_amplitude : float
        Additional scale factor of the bursts in 'burst' mode.
    ramp_duration_s : float
        Contraction build-up/fade duration in 'ramp' and 'trapezoid' mode.
    emg_type : str
        EMG category: 'surface' or 'intramuscular'.
    pathology : str
        Muscle phenotype: 'normal', 'neuropathic', 'myopathic', 'als', 'myasthenia_gravis',
        'parkinsons_tremor', 'peripheral_neuropathy', 'muscular_dystrophy', 'lambert_eaton'
        or 'fatigue'.
    seed : Optional[int]
        Reproducibility seed.
    """
    fs: float = 2000.0
    duration_s: float = 10.0
    fmin_hz: float = 20.0
    fmax_hz: float = 500.0
    envelope_type: str = 'constant'
    contraction_level: float = 1.0
    amplitude_uv: float = 500.0
    burst_rate_hz: float = 1.0
    burst_duration_s: float = 0.2
    burst_amplitude: float = 1.0
    ramp_duration_s: float = 2.0
    emg_type: str = 'surface'
    pathology: str = 'normal'
    seed: Optional[int] = None

    def __post_init__(self):
        """Validate EMG parameters."""
        _require_finite(self)
        # Auto-adjust defaults for low sampling rates
        nyq = self.fs / 2.0
        if self.fmax_hz >= nyq:
            if self.fmax_hz == 500.0:
                self.fmax_hz = nyq - 0.1
            else:
                raise ValueError(f"fmax_hz must be below Nyquist ({nyq} Hz), got {self.fmax_hz}")
        if self.fmin_hz >= self.fmax_hz:
            if self.fmin_hz == 20.0:
                self.fmin_hz = max(1.0, self.fmax_hz / 10.0)
            else:
                raise ValueError(f"fmin_hz must be less than fmax_hz, got {self.fmin_hz}")

        errors = []
        if self.fs < 100.0 or self.fs > 10000.0:
            errors.append(f"fs must be between 100.0 and 10000.0 Hz, got {self.fs}")
        if self.duration_s <= 0.0:
            errors.append(f"duration_s must be positive, got {self.duration_s}")
        if self.fmin_hz < 1.0 or self.fmin_hz >= self.fmax_hz:
            errors.append(f"fmin_hz must be >= 1.0 and less than fmax_hz, got {self.fmin_hz}")
        if self.fmax_hz >= nyq:
            errors.append(f"fmax_hz must be below Nyquist ({nyq} Hz), got {self.fmax_hz}")
        if self.contraction_level < 0.0 or self.contraction_level > 1.0:
            errors.append(f"contraction_level must be within [0.0, 1.0], got {self.contraction_level}")
        if self.amplitude_uv <= 0.0:
            errors.append(f"amplitude_uv must be positive, got {self.amplitude_uv}")
        for name in ('burst_rate_hz', 'burst_duration_s', 'burst_amplitude', 'ramp_duration_s'):
            if getattr(self, name) < 0.0:
                errors.append(f"{name} must be non-negative, got {getattr(self, name)}")

        allowed_envs = {'constant', 'ramp', 'trapezoid', 'burst', 'sinusoidal', 'staircase', 'random'}
        if self.envelope_type.lower() not in allowed_envs:
            errors.append(f"envelope_type must be one of {sorted(allowed_envs)}, got {self.envelope_type}")
            
        allowed_types = {'surface', 'intramuscular'}
        if self.emg_type.lower() not in allowed_types:
            errors.append(f"emg_type must be one of {sorted(allowed_types)}, got {self.emg_type}")
            
        allowed_paths = {
            'normal', 'neuropathic', 'myopathic', 'als', 'myasthenia_gravis', 'parkinsons_tremor',
            'peripheral_neuropathy', 'muscular_dystrophy', 'lambert_eaton', 'fatigue'
        }
        if self.pathology.lower() not in allowed_paths:
            errors.append(f"pathology must be one of {sorted(allowed_paths)}, got {self.pathology}")

        if errors:
            raise ValueError(f"EMGConfig Validation Errors:\n" + "\n".join(errors))


@dataclass
class PPGConfig:
    """
    Configuration parameters for optical photoplethysmography simulations.
    
    Attributes
    ----------
    fs : float
        Sampling frequency in Hz (typically [50, 500]).
    duration_s : float
        Signal length in seconds.
    heart_rate : float
        Base pulse rate in bpm.
    systolic_fraction : float
        Width of the systolic peak as a fraction of cardiac cycle.
    dicrotic_fraction : float
        Relative amplitude/width scale factor of the dicrotic wave.
    resp_modulation : float
        Respiratory amplitude modulation depth index [0.0, 0.5].
    resp_rate : float
        Respiratory frequency in Hz.
    derivative : str
        'none' for the pulse wave, 'first' / 'vpg' for its first derivative or
        'second' / 'apg' for its second derivative.
    seed : Optional[int]
        Seed.
    rhythm : str
        'normal' (4 % beat-to-beat variability) or 'afib' (irregularly irregular beats).
    stiffness_factor : float
        Arterial stiffness from 0 (young) to 1 (elderly): the reflected wave arrives
        earlier and grows.
    """
    fs: float = 100.0
    duration_s: float = 10.0
    heart_rate: float = 75.0
    systolic_fraction: float = 0.25
    dicrotic_fraction: float = 0.45
    resp_modulation: float = 0.15
    resp_rate: float = 0.25
    derivative: str = 'none'
    seed: Optional[int] = None
    rhythm: str = 'normal'
    stiffness_factor: float = 0.0

    def __post_init__(self):
        """Validate PPG parameters."""
        _require_finite(self)
        errors = []
        if self.fs < 10.0 or self.fs > 2000.0:
            errors.append(f"fs must be between 10.0 and 2000.0 Hz, got {self.fs}")
        if self.duration_s <= 0.0:
            errors.append(f"duration_s must be positive, got {self.duration_s}")
        if self.heart_rate < 30.0 or self.heart_rate > 220.0:
            errors.append(f"heart_rate must be between 30.0 and 220.0 bpm, got {self.heart_rate}")
        if self.systolic_fraction <= 0.0 or self.systolic_fraction >= 0.6:
            errors.append(f"systolic_fraction must be in range (0, 0.6), got {self.systolic_fraction}")
        if self.dicrotic_fraction < 0.0 or self.dicrotic_fraction > 1.0:
            errors.append(f"dicrotic_fraction must be in range [0, 1], got {self.dicrotic_fraction}")
        if self.resp_modulation < 0.0 or self.resp_modulation > 0.8:
            errors.append(f"resp_modulation must be in range [0.0, 0.8], got {self.resp_modulation}")
        if self.resp_rate <= 0.0 or self.resp_rate > 2.0:
            errors.append(f"resp_rate must be in range (0.0, 2.0] Hz, got {self.resp_rate}")
        
        allowed_derivs = {'none', 'first', 'second', 'vpg', 'apg'}
        if self.derivative is not None and str(self.derivative).lower().strip() not in allowed_derivs:
            errors.append(f"derivative must be one of {sorted(allowed_derivs)}, got {self.derivative}")
        if str(self.rhythm).lower().strip() not in {'normal', 'afib'}:
            errors.append(f"rhythm must be 'normal' or 'afib', got {self.rhythm}")
        if self.stiffness_factor < 0.0 or self.stiffness_factor > 1.0:
            errors.append(f"stiffness_factor must be in range [0, 1], got {self.stiffness_factor}")

        if errors:
            raise ValueError(f"PPGConfig Validation Errors:\n" + "\n".join(errors))


@dataclass
class EDAConfig:
    """
    Configuration parameters for Electrodermal Activity (Skin Conductance).
    
    Attributes
    ----------
    fs : float
        Sampling frequency in Hz (typically [4, 64]).
    duration_s : float
        Signal length in seconds.
    scl_amplitude_us : float
        Tonic baseline skin conductance level in microSiemens.
    scl_drift_rate : float
        Slope of the tonic level in microSiemens per second.
    event_rate_hz : float
        Average rate of skin conductance response peaks (Poisson events).
    scr_rise_s : float
        Rise time of phasic responses in seconds.
    scr_decay_s : float
        Decay constant of phasic responses in seconds.
    seed : Optional[int]
        Seed.
    drift_type : str
        Course of the tonic level: 'random_walk', 'linear', 'sinusoidal' or 'constant'.
    """
    fs: float = 32.0
    duration_s: float = 60.0
    scl_amplitude_us: float = 10.0
    scl_drift_rate: float = 0.01
    event_rate_hz: float = 0.2
    scr_rise_s: float = 1.0
    scr_decay_s: float = 4.0
    seed: Optional[int] = None
    drift_type: str = 'random_walk'

    def __post_init__(self):
        """Validate EDA parameters."""
        _require_finite(self)
        errors = []
        if self.fs < 1.0 or self.fs > 500.0:
            errors.append(f"fs must be between 1.0 and 500.0 Hz, got {self.fs}")
        if self.duration_s <= 0.0:
            errors.append(f"duration_s must be positive, got {self.duration_s}")
        if self.scl_amplitude_us <= 0.0:
            errors.append(f"scl_amplitude_us must be positive, got {self.scl_amplitude_us}")
        if self.event_rate_hz < 0.0 or self.event_rate_hz > 5.0:
            errors.append(f"event_rate_hz must be in range [0, 5.0] Hz, got {self.event_rate_hz}")
        if self.scr_rise_s <= 0.0 or self.scr_rise_s > 10.0:
            errors.append(f"scr_rise_s must be in range (0, 10.0], got {self.scr_rise_s}")
        if self.scr_decay_s <= self.scr_rise_s or self.scr_decay_s > 30.0:
            errors.append(f"scr_decay_s must be greater than rise time and <= 30.0 s, got {self.scr_decay_s}")
        allowed_drifts = {'random_walk', 'linear', 'sinusoidal', 'constant'}
        if self.drift_type not in allowed_drifts:
            errors.append(f"drift_type must be one of {sorted(allowed_drifts)}, got {self.drift_type}")

        if errors:
            raise ValueError(f"EDAConfig Validation Errors:\n" + "\n".join(errors))


@dataclass
class RespConfig:
    """
    Configuration parameters for breathing patterns.
    
    Attributes
    ----------
    fs : float
        Sampling frequency in Hz.
    duration_s : float
        Signal length in seconds.
    resp_rate_hz : float
        Base respiration rate in Hz (typically [0.1, 0.6]).
    amplitude : float
        RMS value of the generated signal.
    harmonic_k : float
        Relative amplitude of the second harmonic, which makes inspiration and
        expiration unequal ('normal' pattern).
    phase_noise_std : float
        Standard deviation of the slow phase drift in radians ('normal' pattern).
        For the other patterns, 0.3 times this value is the standard deviation of the
        added measurement noise relative to `amplitude`.
    seed : Optional[int]
        Seed.
    pattern : str
        Breathing pattern: 'normal' (alias 'eupnea'), 'tachypnea', 'bradypnea',
        'hyperventilation', 'hypoventilation', 'cheyne_stokes', 'biot', 'kussmaul' or
        'apnea'. `resp_rate_hz` sets the rate, except where it contradicts the pattern:
        tachypnea, hyperventilation and kussmaul use 25 breaths/min if it is 20 or less,
        bradypnea and hypoventilation use 8 breaths/min if it is 12 or more.
    """
    fs: float = 32.0
    duration_s: float = 60.0
    resp_rate_hz: float = 0.25
    amplitude: float = 1.0
    harmonic_k: float = 0.3
    phase_noise_std: float = 0.1
    seed: Optional[int] = None
    pattern: str = 'normal'

    def __post_init__(self):
        """Validate Respiration parameters."""
        _require_finite(self)
        errors = []
        if self.fs < 2.0 or self.fs > 1000.0:
            errors.append(f"fs must be between 2.0 and 1000.0 Hz, got {self.fs}")
        if self.duration_s <= 0.0:
            errors.append(f"duration_s must be positive, got {self.duration_s}")
        if self.resp_rate_hz < 0.05 or self.resp_rate_hz > 2.0:
            errors.append(f"resp_rate_hz must be in range [0.05, 2.0] Hz, got {self.resp_rate_hz}")
        if self.amplitude <= 0.0:
            errors.append(f"amplitude must be positive, got {self.amplitude}")
        if self.harmonic_k < 0.0 or self.harmonic_k > 0.9:
            errors.append(f"harmonic_k must be within [0, 0.9], got {self.harmonic_k}")
        if self.phase_noise_std < 0.0 or self.phase_noise_std > 0.5:
            errors.append(f"phase_noise_std must be in range [0, 0.5], got {self.phase_noise_std}")
        allowed_patterns = {
            'normal', 'eupnea', 'default', 'tachypnea', 'bradypnea', 'hyperventilation',
            'hypoventilation', 'cheyne_stokes', 'biot', 'kussmaul', 'apnea'
        }
        if self.pattern.lower() not in allowed_patterns:
            errors.append(f"pattern must be one of {sorted(allowed_patterns)}, got {self.pattern}")

        if errors:
            raise ValueError(f"RespConfig Validation Errors:\n" + "\n".join(errors))


#: Configuration class of each signal type.
SIGNAL_CONFIG_CLASSES: Dict[str, type] = {
    'ecg': ECGConfig,
    'eeg': EEGConfig,
    'emg': EMGConfig,
    'ppg': PPGConfig,
    'eda': EDAConfig,
    'resp': RespConfig,
}


# =====================================================================
# 2. Additive and Environmental Noise Configuration Dataclasses
# =====================================================================

@dataclass
class GaussianNoiseConfig:
    """
    White noise parameters.

    Attributes
    ----------
    std : float
        Standard deviation in the unit of the signal.
    mean : float
        Constant offset added to every channel.
    seed : Optional[int]
        Seed.
    """
    std: float = 1.0
    mean: float = 0.0
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.std < 0.0:
            raise ValueError(f"std must be non-negative, got {self.std}")


@dataclass
class ColoredNoiseConfig:
    """
    1/f^exponent spectral noise parameters.

    Attributes
    ----------
    exponent : float
        Spectral exponent: 1 pink, 2 brown, 0 white, -1 blue, -2 violet.
    std : float
        RMS value of the noise in the unit of the signal.
    method : str
        'fft' (any exponent), 'iir' (exponents 1 and 2) or 'voss' (exponent 1).
    seed : Optional[int]
        Seed.
    """
    exponent: float = 1.0
    std: float = 1.0
    method: str = 'fft'
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.std < 0.0:
            raise ValueError("std must be non-negative")
        if self.method not in {'fft', 'voss', 'iir'}:
            raise ValueError("method must be 'fft', 'voss', or 'iir'")


@dataclass
class BaselineWanderConfig:
    """
    Baseline wander parameters.

    Attributes
    ----------
    amplitude : float
        RMS value of the wander in the unit of the signal.
    f_resp_hz : float
        Breathing rate in Hz.
    resp_fraction, drift_fraction, trend_fraction : float
        Weights of the respiratory oscillation, the random drift and the polynomial trend.
        They are normalised to a sum of 1.
    trend_degree : int
        Degree of the trend polynomial. A negative value switches the trend off.
    f_resp_variation : float
        Standard deviation of the breathing rate around `f_resp_hz` in Hz.
    seed : Optional[int]
        Seed.
    """
    amplitude: float = 0.1
    f_resp_hz: float = 0.25
    resp_fraction: float = 0.6
    drift_fraction: float = 0.3
    trend_fraction: float = 0.1
    trend_degree: int = 1
    f_resp_variation: float = 0.02
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.amplitude < 0.0:
            raise ValueError("amplitude must be non-negative")
        if self.f_resp_hz <= 0.0:
            raise ValueError("f_resp_hz must be positive")
        if self.f_resp_variation < 0.0:
            raise ValueError("f_resp_variation must be non-negative")
        fractions = (self.resp_fraction, self.drift_fraction, self.trend_fraction)
        total = sum(fractions)
        if min(fractions) < 0.0 or total <= 0.0:
            raise ValueError(
                "resp_fraction, drift_fraction and trend_fraction must be non-negative "
                f"with at least one above 0, got {fractions}"
            )
        if not np.isclose(total, 1.0):
            # B-18 FIX: warn the caller instead of silently mutating their values
            warnings.warn(
                f"BaselineWanderConfig fractions sum to {total:.6f} (expected 1.0). "
                f"Automatically normalising: resp={self.resp_fraction/total:.4f}, "
                f"drift={self.drift_fraction/total:.4f}, "
                f"trend={self.trend_fraction/total:.4f}. "
                "Pass fractions that sum to 1.0 to avoid this normalisation.",
                UserWarning,
                stacklevel=2,
            )
            self.resp_fraction /= total
            self.drift_fraction /= total
            self.trend_fraction /= total


@dataclass
class PowerlineNoiseConfig:
    """
    Mains interference parameters.

    Attributes
    ----------
    f_line_hz : float
        Mains frequency in Hz (50 or 60 Hz in public grids).
    n_harmonics : int
        Number of harmonics including the fundamental. Those at or above the Nyquist
        frequency are left out.
    amplitude : float
        RMS value of the interference in the unit of the signal.
    harmonic_decay : float
        Harmonic h has the relative amplitude 1 / h^harmonic_decay.
    freq_std_hz : float
        Standard deviation of the slow frequency fluctuation in Hz.
    amplitude_mod_depth : float
        Standard deviation of the slow amplitude modulation, relative to the amplitude.
    phase_drift_std : float
        Standard deviation of the slow phase drift per harmonic in radians.
    seed : Optional[int]
        Seed.
    """
    f_line_hz: float = 50.0
    n_harmonics: int = 3
    amplitude: float = 0.05
    harmonic_decay: float = 1.0
    freq_std_hz: float = 0.1
    amplitude_mod_depth: float = 0.1
    phase_drift_std: float = 0.02
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.f_line_hz <= 0.0:
            raise ValueError(f"f_line_hz must be positive, got {self.f_line_hz}")
        if self.amplitude < 0.0:
            raise ValueError("amplitude must be non-negative")
        if self.n_harmonics < 1:
            raise ValueError("n_harmonics must be at least 1")
        for name in ('freq_std_hz', 'amplitude_mod_depth', 'phase_drift_std'):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")


@dataclass
class MotionArtifactConfig:
    """
    Motion artifact parameters.

    Attributes
    ----------
    lf_amplitude : float
        RMS value of the low-frequency displacement.
    lf_fmin_hz, lf_fmax_hz : float
        Frequency band of the displacement in Hz.
    impact_rate_hz : float
        Mean number of impacts per second.
    impact_amplitude : float
        Initial amplitude of an impact.
    impact_decay_s : float
        Decay time constant of an impact in seconds.
    impact_freq_hz : float
        Ringing frequency of an impact in Hz.
    cable_amplitude : float
        RMS value of the triboelectric cable noise.
    enable_lf, enable_impacts, enable_cable : bool
        Switches for the three contributions.
    seed : Optional[int]
        Seed.
    """
    lf_amplitude: float = 0.2
    lf_fmin_hz: float = 0.1
    lf_fmax_hz: float = 10.0
    impact_rate_hz: float = 0.1
    impact_amplitude: float = 1.0
    impact_decay_s: float = 0.2
    impact_freq_hz: float = 20.0
    cable_amplitude: float = 0.1
    enable_lf: bool = True
    enable_impacts: bool = False
    enable_cable: bool = False
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.lf_amplitude < 0.0 or self.impact_amplitude < 0.0 or self.cable_amplitude < 0.0:
            raise ValueError("Amplitudes must be non-negative")
        if self.lf_fmin_hz < 0.0 or self.lf_fmax_hz <= self.lf_fmin_hz:
            raise ValueError(f"Expected 0 <= lf_fmin_hz < lf_fmax_hz, got {self.lf_fmin_hz} and {self.lf_fmax_hz}")
        if self.impact_rate_hz < 0.0 or self.impact_freq_hz < 0.0:
            raise ValueError("impact_rate_hz and impact_freq_hz must be non-negative")
        if self.impact_decay_s <= 0.0:
            raise ValueError(f"impact_decay_s must be positive, got {self.impact_decay_s}")


@dataclass
class ElectrodeNoiseConfig:
    """
    Electrode contact noise parameters. The model works in millivolts.

    Attributes
    ----------
    enable_popcorn : bool
        Switch for the popcorn (random telegraph) noise.
    popcorn_amplitude : float
        Amplitude of the two popcorn levels in mV.
    popcorn_rate_hz : float
        Mean number of level changes per second.
    enable_impedance_noise : bool
        Switch for the thermal noise of the contact impedance.
    impedance_ohms : float
        Contact resistance in ohms.
    temperature_k : float
        Absolute temperature in kelvin.
    bandwidth_hz : Optional[float]
        Noise bandwidth in Hz. None uses the Nyquist frequency.
    seed : Optional[int]
        Seed.
    """
    enable_popcorn: bool = True
    popcorn_amplitude: float = 0.05
    popcorn_rate_hz: float = 5.0
    enable_impedance_noise: bool = True
    impedance_ohms: float = 5000.0
    temperature_k: float = 310.0
    bandwidth_hz: Optional[float] = None
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.popcorn_amplitude < 0.0 or self.impedance_ohms < 0.0:
            raise ValueError("Impedance and amplitudes must be non-negative")
        if self.popcorn_rate_hz < 0.0 or self.temperature_k < 0.0:
            raise ValueError("popcorn_rate_hz and temperature_k must be non-negative")
        if self.bandwidth_hz is not None and self.bandwidth_hz < 0.0:
            raise ValueError(f"bandwidth_hz must be non-negative, got {self.bandwidth_hz}")


@dataclass
class EMGArtifactConfig:
    """
    Parameters of muscle activity picked up by another recording.

    Attributes
    ----------
    fmin_hz, fmax_hz : float
        Frequency band of the artifact in Hz.
    burst_rate_hz : float
        Mean number of contraction bursts per second.
    burst_duration_s : float
        Duration of a burst in seconds.
    amplitude_fraction : float
        RMS value of the artifact in the unit of the signal, in [0, 1].
    seed : Optional[int]
        Seed.
    """
    fmin_hz: float = 20.0
    fmax_hz: float = 500.0
    burst_rate_hz: float = 2.0
    burst_duration_s: float = 0.3
    amplitude_fraction: float = 0.1
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.amplitude_fraction < 0.0 or self.amplitude_fraction > 1.0:
            raise ValueError("amplitude_fraction must be in range [0, 1]")
        if self.fmin_hz < 0.0 or self.fmax_hz <= self.fmin_hz:
            raise ValueError(f"Expected 0 <= fmin_hz < fmax_hz, got {self.fmin_hz} and {self.fmax_hz}")
        if self.burst_rate_hz < 0.0 or self.burst_duration_s < 0.0:
            raise ValueError("burst_rate_hz and burst_duration_s must be non-negative")


@dataclass
class ImpulseNoiseConfig:
    """
    Impulsive spike noise parameters.

    Attributes
    ----------
    rate_hz : float
        Mean number of spikes per second.
    amplitude_scale : float
        Scale of the generalised Pareto amplitude distribution.
    amplitude_shape : float
        Shape of that distribution; the tail gets heavier with larger values. Zero or a
        negative value selects an exponential distribution.
    pulse_width_s : float
        Pulse width in seconds. 0 gives single-sample spikes.
    polarity : str
        'bipolar', 'positive' or 'negative'.
    seed : Optional[int]
        Seed.
    """
    rate_hz: float = 1.0
    amplitude_scale: float = 2.0
    amplitude_shape: float = 0.5
    pulse_width_s: float = 0.0
    polarity: str = 'bipolar'
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.rate_hz < 0.0:
            raise ValueError("rate_hz must be non-negative")
        if self.amplitude_scale < 0.0:
            raise ValueError("amplitude_scale must be non-negative")
        if self.polarity not in {'bipolar', 'positive', 'negative'}:
            raise ValueError("polarity must be 'bipolar', 'positive', or 'negative'")


@dataclass
class QuantizationNoiseConfig:
    """
    Analog-to-digital converter parameters.

    Attributes
    ----------
    n_bits : int
        Resolution in bits.
    v_range : float
        Full-scale range in the unit of the signal; the step size is v_range / 2^n_bits.
    dither : bool
        Add triangular dither before rounding.
    seed : Optional[int]
        Seed.
    saturate : bool
        Clip values outside [-v_range/2, v_range/2) like a real converter. Off by default,
        because it needs a `v_range` that matches the unit and gain of the signal.
    """
    n_bits: int = 12
    v_range: float = 5.0
    dither: bool = False
    seed: Optional[int] = None
    saturate: bool = False

    def __post_init__(self):
        _require_finite(self)
        if self.n_bits < 4 or self.n_bits > 32:
            raise ValueError("n_bits must be between 4 and 32")
        if self.v_range <= 0.0:
            raise ValueError("v_range must be positive")


# =====================================================================
# 3. Crosstalk and Wearable Condition Configuration Dataclasses
# =====================================================================

@dataclass
class CrosstalkNoiseConfig:
    """
    Configuration parameters for Physiological Crosstalk/leakage simulation.
    
    Attributes
    ----------
    coupling_factor : float
        Ratio of amplitude bleeding in.
    source_type : str
        Leakage signal source: 'ecg', 'resp', 'emg', 'ppg', 'eda', 'eeg'.
    source_config : Optional[Any]
        Configuration of the source signal: a config object matching `source_type`, or a
        dictionary with its fields. The sampling rate and duration follow the recording.
    seed : Optional[int]
        Seed.
    """
    coupling_factor: float = 0.1
    source_type: str = "ecg"
    source_config: Optional[Any] = None
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.coupling_factor < 0.0:
            raise ValueError("coupling_factor must be non-negative")
        source = self.source_type.lower().strip()
        if source not in SIGNAL_CONFIG_CLASSES:
            raise ValueError(f"source_type must be one of {sorted(SIGNAL_CONFIG_CLASSES)}, got {self.source_type}")
        config_class = SIGNAL_CONFIG_CLASSES[source]
        if isinstance(self.source_config, dict):
            self.source_config = config_class(**self.source_config)
        elif self.source_config is not None and not isinstance(self.source_config, config_class):
            raise ValueError(
                f"source_config for source_type '{self.source_type}' must be a {config_class.__name__}, "
                f"got {type(self.source_config).__name__}"
            )


@dataclass
class SensorDetachmentConfig:
    """
    Configuration parameters for sudden sensor detachment.
    
    Attributes
    ----------
    detachment_time_s : float
        Time in seconds when sensor detachment event occurs.
    transient_duration_s : float
        Duration of the initial high-voltage spike transient.
    transient_amplitude : float
        Amplitude of the offset bounce spike.
    noise_level_uv : float
        Amplifier/thermal flatline background noise std in microvolts.
    seed : Optional[int]
        Seed.
    """
    detachment_time_s: float = 5.0
    transient_duration_s: float = 0.2
    transient_amplitude: float = 5.0
    noise_level_uv: float = 10.0
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.detachment_time_s < 0.0:
            raise ValueError("detachment_time_s must be non-negative")
        if self.transient_duration_s < 0.0:
            raise ValueError("transient_duration_s must be non-negative")
        if self.noise_level_uv < 0.0:
            raise ValueError("noise_level_uv must be non-negative")


@dataclass
class ElectrodeDisplacementConfig:
    """
    Configuration parameters for loose contacts causing displacement jumps.
    
    Attributes
    ----------
    displacement_times : List[float]
        Time indices of sudden sensor shifts.
    shift_amplitudes : List[float]
        Offset shifts in physical units added to the signal at each event.
    noise_increments : List[float]
        Relative noise standard deviation multiplier increments following events.
    seed : Optional[int]
        Seed.
    """
    displacement_times: List[float] = field(default_factory=lambda: [3.0, 7.0])
    shift_amplitudes: List[float] = field(default_factory=lambda: [0.5, -0.3])
    noise_increments: List[float] = field(default_factory=lambda: [2.0, 1.5])
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if len(self.displacement_times) != len(self.shift_amplitudes) or len(self.displacement_times) != len(self.noise_increments):
            raise ValueError("displacement_times, shift_amplitudes, and noise_increments lists must be of equal size")
        for t in self.displacement_times:
            if t < 0.0:
                raise ValueError("displacement times must be non-negative")
        in_time_order = [inc for _, inc in sorted(zip(self.displacement_times, self.noise_increments))]
        if any(1.0 + level < 0.0 for level in itertools.accumulate(in_time_order)):
            raise ValueError("noise_increments must not reduce the noise level below zero")


@dataclass
class LightLeakageConfig:
    """
    PPG Ambient light leakage parameters.
    
    Attributes
    ----------
    leakage_amplitude : float
        Base magnitude of light leak interference.
    modulation_frequency_hz : float
        Frequency of motion/coupling modulation (e.g. respiration/movement).
    f_line_hz : float
        Line frequency of indoor light flicker (50 Hz or 60 Hz).
    harmonic_leakage : float
        Relative amplitude of light harmonics.
    seed : Optional[int]
        Seed.
    """
    leakage_amplitude: float = 0.2
    modulation_frequency_hz: float = 0.25
    f_line_hz: float = 50.0
    harmonic_leakage: float = 0.05
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.leakage_amplitude < 0.0:
            raise ValueError("leakage_amplitude must be non-negative")
        if self.modulation_frequency_hz < 0.0:
            raise ValueError("modulation_frequency_hz must be non-negative")
        if self.f_line_hz <= 0.0:
            raise ValueError(f"f_line_hz must be positive, got {self.f_line_hz}")
        if self.harmonic_leakage < 0.0:
            raise ValueError("harmonic_leakage must be non-negative")


@dataclass
class PacketLossConfig:
    """
    Simulated wireless transmission dropout parameters.
    
    Attributes
    ----------
    loss_rate : float
        Expected fraction of lost samples in [0.0, 1.0].
    burst_length_samples : int
        Average length of consecutive sample losses. Very high loss rates need longer
        bursts than requested, because at least one sample separates two bursts.
    interpolation_mode : str
        Method to fill dropped samples: 'zero', 'hold', 'linear' or 'cubic' (alias 'spline').
    seed : Optional[int]
        Seed.
    """
    loss_rate: float = 0.05
    burst_length_samples: int = 5
    interpolation_mode: str = 'zero'
    seed: Optional[int] = None

    def __post_init__(self):
        _require_finite(self)
        if self.loss_rate < 0.0 or self.loss_rate > 1.0:
            raise ValueError("loss_rate must be between 0.0 and 1.0")
        if self.burst_length_samples < 1:
            raise ValueError("burst_length_samples must be at least 1")
        allowed_modes = {'zero', 'hold', 'linear', 'cubic', 'spline'}
        if self.interpolation_mode.lower() not in allowed_modes:
            raise ValueError(f"interpolation_mode must be one of {sorted(allowed_modes)}, got {self.interpolation_mode}")


# =====================================================================
# 3.5. Clinical Presets and Sweep Utility Functions
# =====================================================================

def sweep_config(config: T, param_name: str, values: List[Any]) -> List[T]:
    """
    Generate a list of configuration objects with a single parameter swept across values.
    
    Parameters
    ----------
    config : T
        The base configuration dataclass instance.
    param_name : str
        The name of the parameter to sweep.
    values : List[Any]
        The values to assign to the parameter.
        
    Returns
    -------
    List[T]
        A list of configuration copies with the swept parameter applied.
    """
    if not hasattr(config, param_name):
        raise ValueError(f"Configuration {config.__class__.__name__} has no attribute '{param_name}'")
    swept = []
    errors: List[Tuple[Any, Exception]] = []
    import copy
    for val in values:
        cfg_copy = copy.deepcopy(config)
        setattr(cfg_copy, param_name, val)
        # Re-trigger validation, but don't abort the whole sweep on one bad value
        if hasattr(cfg_copy, '__post_init__'):
            try:
                cfg_copy.__post_init__()
            except Exception as exc:
                # Collect the error and skip this value rather than raising
                warnings.warn(
                    f"sweep_config: value {val!r} for '{param_name}' failed validation "
                    f"and was skipped: {exc}",
                    UserWarning,
                    stacklevel=2,
                )
                errors.append((val, exc))
                continue
        swept.append(cfg_copy)
    if not swept and errors:
        raise ValueError(
            f"sweep_config: all {len(errors)} value(s) failed validation for '{param_name}'. "
            f"First error: {errors[0][1]}"
        )
    return swept


class ClinicalPresets:
    """Clinical configurations presets for standard biosignal simulations."""
    
    @staticmethod
    def get_normal_ecg(fs: float = 500.0, duration_s: float = 10.0, heart_rate: float = 72.0) -> ECGConfig:
        """Get ECGConfig with standard sinus rhythm parameters."""
        return ECGConfig(
            fs=fs,
            duration_s=duration_s,
            heart_rate=heart_rate,
            hr_variability_std=0.04,
            lead_type='12lead',
            rhythm_type='normal'
        )

    @staticmethod
    def get_afib_ecg(fs: float = 500.0, duration_s: float = 10.0) -> ECGConfig:
        """
        Get ECGConfig for Atrial Fibrillation.
        
        AFib is characterized by:
        - Irregularly irregular ventricular rate (high RR variability).
        - Absence of distinct P-waves (replaced by high-frequency f-waves).
        - Tachycardia (elevated heart rate).
        """
        return ECGConfig(
            fs=fs,
            duration_s=duration_s,
            heart_rate=115.0,
            hr_variability_std=0.22,
            p_amplitude=0.0,  # No P-wave
            lead_type='12lead',
            rhythm_type='afib'
        )

    @staticmethod
    def get_pvc_ecg(fs: float = 500.0, duration_s: float = 10.0) -> ECGConfig:
        """
        Get ECGConfig with Premature Ventricular Contractions (PVC).
        
        PVCs are characterized by:
        - Ectopic beats originating in the ventricles.
        - Wide, bizarre QRS complexes.
        - Compensatory pauses following the ectopic beat.
        """
        return ECGConfig(
            fs=fs,
            duration_s=duration_s,
            heart_rate=80.0,
            hr_variability_std=0.05,
            lead_type='12lead',
            rhythm_type='pvc'
        )

    @staticmethod
    def get_vtach_ecg(fs: float = 500.0, duration_s: float = 10.0) -> ECGConfig:
        """
        Get ECGConfig for Ventricular Tachycardia (VTach).
        
        VTach is a life-threatening arrhythmia characterized by:
        - Rapid heart rate (>150 bpm).
        - Broad QRS complexes.
        - Complete absence of P-waves.
        """
        return ECGConfig(
            fs=fs,
            duration_s=duration_s,
            heart_rate=170.0,
            hr_variability_std=0.01,  # Very regular rapid pacing
            p_amplitude=0.0,
            lead_type='12lead',
            rhythm_type='vtach'
        )

    @staticmethod
    def get_sleep_eeg(stage: str, fs: float = 256.0, duration_s: float = 30.0) -> EEGConfig:
        """
        Get EEGConfig for specific sleep stages, with the spectral profile of the stage.
        
        Supported stages:
        - 'awake_active': Beta/Gamma rhythm dominance.
        - 'awake_relaxed': Alpha rhythm dominance.
        - 'n1_sleep': Theta rhythm dominance.
        - 'n2_sleep': Theta rhythm dominance with sleep spindles and K-complexes.
        - 'n3_deep_sleep': Delta rhythm dominance.
        - 'rem_sleep': Mixed frequencies of low amplitude.
        """
        states = {
            'awake_active': 'active',
            'awake_relaxed': 'relaxed',
            'n1_sleep': 'n1_sleep',
            'n2_sleep': 'n2_sleep',
            'n3_deep_sleep': 'n3_sleep',
            'n3_sleep': 'n3_sleep',
            'n3': 'n3_sleep',
            'rem_sleep': 'rem_sleep',
        }
        state = states.get(stage.strip().lower())
        if state is None:
            raise ValueError(f"Unknown sleep stage: {stage}. Use one of {list(states)}.")
        return EEGConfig(fs=fs, duration_s=duration_s, state=state)

    @staticmethod
    def get_seizure_eeg(fs: float = 256.0, duration_s: float = 20.0) -> EEGConfig:
        """
        Get EEGConfig for an epileptic seizure.
        
        Characterized by high-amplitude tonic-clonic discharges.
        """
        return EEGConfig(fs=fs, duration_s=duration_s, state='tonic_clonic')

    @staticmethod
    def get_emg_als(fs: float = 2000.0, duration_s: float = 10.0) -> EMGConfig:
        """
        Get EMGConfig representing Amyotrophic Lateral Sclerosis (ALS) pathology.
        
        Characterized by spontaneous fasciculation potentials and giant motor units.
        """
        return EMGConfig(
            fs=fs,
            duration_s=duration_s,
            pathology='als',
            contraction_level=1.0,
            amplitude_uv=800.0
        )

    @staticmethod
    def get_emg_myopathy(fs: float = 2000.0, duration_s: float = 10.0) -> EMGConfig:
        """
        Get EMGConfig representing myopathic disorders.
        
        Characterized by small, short-duration, polyphasic motor unit potentials.
        """
        return EMGConfig(
            fs=fs,
            duration_s=duration_s,
            pathology='myopathic',
            contraction_level=1.0,
            amplitude_uv=200.0
        )

    @staticmethod
    def get_resting_resp(fs: float = 50.0, duration_s: float = 60.0) -> RespConfig:
        """Get RespConfig with resting breathing rate (12 breaths per minute, i.e. 0.2 Hz)."""
        return RespConfig(
            fs=fs,
            duration_s=duration_s,
            resp_rate_hz=0.2,
            harmonic_k=0.3
        )

    @staticmethod
    def get_tachypnea_resp(fs: float = 50.0, duration_s: float = 60.0) -> RespConfig:
        """Get RespConfig with rapid breathing rate (28 breaths per minute, i.e. 0.467 Hz)."""
        return RespConfig(
            fs=fs,
            duration_s=duration_s,
            resp_rate_hz=28.0 / 60.0,
            harmonic_k=0.3
        )


# =====================================================================
# 4. Configuration Serializer Class
# =====================================================================

class ConfigSerializer:
    """
    Convert configurations to and from dictionaries, JSON and YAML.

    `to_json` and `to_yaml` return the text and, when a path is given, also write it to that
    file. `from_json` and `from_yaml` accept a file path or the text itself.
    """

    @staticmethod
    def to_dict(config: Any) -> Dict[str, Any]:
        """Convert configuration dataclass into dictionary."""
        return asdict(config)

    @staticmethod
    def from_dict(d: Dict[str, Any], config_class: Type[T]) -> T:
        """
        Construct configuration instance from dictionary.

        Entries that are not a field of `config_class` are ignored with a warning, so a
        misspelled setting does not go unnoticed.
        """
        if d is None:
            d = {}
        if not isinstance(d, dict):
            raise TypeError(f"Expected a mapping of {config_class.__name__} fields, got {type(d).__name__}")
        valid_fields = {f.name for f in fields(config_class)}
        unknown = sorted(str(k) for k in d if k not in valid_fields)
        if unknown:
            warnings.warn(
                f"Ignoring unknown {config_class.__name__} field(s): {', '.join(unknown)}",
                UserWarning,
                stacklevel=2,
            )
        return config_class(**{k: v for k, v in d.items() if k in valid_fields})

    @staticmethod
    def _to_plain_dict(config: Any) -> Dict[str, Any]:
        """Field values as plain JSON/YAML types (lists instead of arrays and tuples)."""
        from biosignal_simulator.core.record import to_serializable
        return to_serializable(ConfigSerializer.to_dict(config))

    @staticmethod
    def _read_source(source: Any, is_text: Callable[[str], bool]) -> str:
        """Return `source` itself if it already is JSON/YAML text, otherwise the file content."""
        if isinstance(source, str) and is_text(source):
            return source
        with open(source, 'r', encoding='utf-8') as f:
            return f.read()

    @staticmethod
    def to_json(config: Any, path: Optional[str] = None) -> str:
        """Serialize configuration to JSON text and, if a path is given, to a file."""
        text = json.dumps(ConfigSerializer._to_plain_dict(config), indent=4)
        if path is not None:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
        return text

    @staticmethod
    def from_json(path: str, config_class: Type[T]) -> T:
        """Load configuration from a JSON file or from JSON text."""
        text = ConfigSerializer._read_source(path, lambda s: s.lstrip().startswith('{'))
        return ConfigSerializer.from_dict(json.loads(text), config_class)

    @staticmethod
    def to_yaml(config: Any, path: Optional[str] = None) -> str:
        """Serialize configuration to YAML text and, if a path is given, to a file."""
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required for YAML operations. Run `pip install pyyaml`.")
        text = yaml.safe_dump(ConfigSerializer._to_plain_dict(config), default_flow_style=False)
        if path is not None:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
        return text

    @staticmethod
    def from_yaml(path: str, config_class: Type[T]) -> T:
        """Load configuration from a YAML file or from YAML text."""
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required for YAML operations. Run `pip install pyyaml`.")
        text = ConfigSerializer._read_source(path, lambda s: '\n' in s or ': ' in s)
        return ConfigSerializer.from_dict(yaml.safe_load(text), config_class)

    @staticmethod
    def save_json(config: Any, path: str) -> None:
        """Write configuration to a JSON file."""
        ConfigSerializer.to_json(config, path)

    @staticmethod
    def load_json(path: str, config_class: Type[T]) -> T:
        """Load configuration from a JSON file."""
        return ConfigSerializer.from_json(path, config_class)

    @staticmethod
    def save_yaml(config: Any, path: str) -> None:
        """Write configuration to a YAML file."""
        ConfigSerializer.to_yaml(config, path)

    @staticmethod
    def load_yaml(path: str, config_class: Type[T]) -> T:
        """Load configuration from a YAML file."""
        return ConfigSerializer.from_yaml(path, config_class)


# =====================================================================
# 5. Parameter Sweeping Benchmark Suite Class
# =====================================================================

class BenchmarkSuite:
    """Executes systematic grid sweeps of signal and noise configurations."""

    def __init__(
        self,
        signal_class: Any,
        noise_class: Any,
        signal_param_grid: Dict[str, List[Any]],
        noise_param_grid: Dict[str, List[Any]],
        metrics: List[Union[str, Callable[..., float]]],
        filter_fn: Callable[[np.ndarray, float], np.ndarray],
        target_snr_db: Optional[Union[float, List[float]]] = None
    ):
        """
        Initialize the Benchmark Suite.

        Parameters
        ----------
        signal_class : Any
            Generator class (e.g. ECGGenerator).
        noise_class : Any
            Noise model class (e.g. PowerlineNoise).
        signal_param_grid : Dict[str, List[Any]]
            Parameter grid ranges for the signal (fields of its configuration class).
        noise_param_grid : Dict[str, List[Any]]
            Parameter grid ranges for the noise (keyword arguments of its class).
        metrics : List[Union[str, Callable[..., float]]]
            Metric names ('snr_wideband', 'rmse', 'correlation') or functions
            `f(clean, filtered)` / `f(clean, filtered, fs)` for post-filtering validation.
        filter_fn : Callable[[np.ndarray, float], np.ndarray]
            Function matching `f(signal_array, fs) -> filtered_array`.
        target_snr_db : Optional[Union[float, List[float]]]
            Input SNR in dB, or a list of levels to sweep. By default the noise keeps the
            amplitude given by its own parameters.
        """
        self.signal_class = signal_class
        self.noise_class = noise_class
        self.signal_param_grid = signal_param_grid
        self.noise_param_grid = noise_param_grid
        self.metrics = metrics
        self.filter_fn = filter_fn
        self.target_snr_db = target_snr_db

    def _resolve_metrics(self) -> List[Tuple[str, Callable[..., float]]]:
        """Map the requested metrics to `(name, f(clean, filtered, fs))` pairs."""
        import inspect
        from biosignal_simulator.metrics.snr import compute_snr_wideband
        from biosignal_simulator.metrics.distortion import compute_rmse, compute_correlation

        named = {
            'snr_wideband': compute_snr_wideband,
            'rmse': compute_rmse,
            'correlation': compute_correlation,
        }

        def takes_fs(function: Callable[..., float]) -> bool:
            try:
                parameters = inspect.signature(function).parameters
            except (TypeError, ValueError):
                return False
            positional = [
                p for p in parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
            return 'fs' in parameters or (len(positional) >= 3 and positional[2].default is inspect.Parameter.empty)

        resolved = []
        for metric in self.metrics:
            if isinstance(metric, str):
                if metric.lower() not in named:
                    raise ValueError(f"Unknown metric string: '{metric}'. Available options: {sorted(named)}")
                name, function = metric.lower(), named[metric.lower()]
            else:
                name, function = getattr(metric, '__name__', type(metric).__name__), metric
            if not takes_fs(function):
                resolved.append((name, lambda clean, filtered, fs, f=function: f(clean, filtered)))
            elif 'fs' in inspect.signature(function).parameters:
                resolved.append((name, lambda clean, filtered, fs, f=function: f(clean, filtered, fs=fs)))
            else:
                resolved.append((name, function))
        return resolved

    def run(self) -> Any:
        """
        Execute parameter grid sweeps.

        Returns
        -------
        pd.DataFrame
            One row per parameter combination: the swept parameters (`sig_*`, `noise_*`),
            `fs`, `target_snr_db` (when set), the SNR before filtering (`snr_in`) and the
            requested metrics. Multi-channel records are averaged over the channels.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for BenchmarkSuite. Run `pip install pandas`.")

        from biosignal_simulator.composer.mixer import SignalMixer
        from biosignal_simulator.metrics.snr import compute_snr_wideband

        metric_funcs = self._resolve_metrics()

        def combinations(grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
            return [dict(zip(grid, values)) for values in itertools.product(*grid.values())] if grid else [{}]

        if self.target_snr_db is None or np.isscalar(self.target_snr_db):
            snr_levels = [self.target_snr_db]
        else:
            snr_levels = list(self.target_snr_db)

        # Generators take their configuration object; custom classes without one take keywords
        signal_config_class = SIGNAL_CONFIG_CLASSES.get(
            self.signal_class.__name__.replace('Generator', '').lower()
        )

        results = []
        for sig_params, noise_params, snr_level in itertools.product(
            combinations(self.signal_param_grid), combinations(self.noise_param_grid), snr_levels
        ):
            if signal_config_class is not None:
                generator = self.signal_class(signal_config_class(**sig_params))
            else:
                generator = self.signal_class(**sig_params)
            noise_model = self.noise_class(**noise_params)

            record = SignalMixer(
                signal_generator=generator, noise_models=[noise_model], target_snr_db=snr_level
            ).mix()

            clean = np.atleast_2d(record.clean)
            noisy = np.atleast_2d(record.noisy)
            filtered = np.array([self.filter_fn(channel, record.fs) for channel in noisy])

            row: Dict[str, Any] = {f"sig_{k}": v for k, v in sig_params.items()}
            row.update({f"noise_{k}": v for k, v in noise_params.items()})
            row['fs'] = record.fs
            if snr_level is not None:
                row['target_snr_db'] = snr_level
            row['snr_in'] = float(np.mean([compute_snr_wideband(c, n, record.fs) for c, n in zip(clean, noisy)]))
            for name, function in metric_funcs:
                row[name] = float(np.mean([function(c, f, record.fs) for c, f in zip(clean, filtered)]))
            results.append(row)

        return pd.DataFrame(results)
