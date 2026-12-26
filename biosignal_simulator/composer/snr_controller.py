"""
Advanced Signal-to-Noise Ratio (SNR) Control and Scaling Engine.

This module provides tools to dynamically scale individual or composite noise components
relative to clean physiological signals to achieve precise, mathematically verified SNR levels.

Mathematical Formulations:
    1. Decibel (dB) to Linear Power Relation:
       $$SNR_{\\text{dB}} = 10 \\log_{10}\\left( \\frac{P_{\\text{signal}}}{P_{\\text{noise}}} \\right)$$
       Given a target $SNR_{\\text{dB}}$, the required target noise power $P_{\\text{noise,target}}$ is:
       $$P_{\\text{noise,target}} = P_{\\text{signal}} \\cdot 10^{-\\frac{SNR_{\\text{dB}}}{10}}$$

    2. Stationary Noise Scaling:
       Given a raw noise realization $w(t)$ with power $P_{\\text{noise,raw}}$, the scaled noise $n(t)$ is:
       $$n(t) = s \\cdot w(t) \\quad \\text{where } s = \\sqrt{\\frac{P_{\\text{noise,target}}}{P_{\\text{noise,raw}}}}$$

    3. Dynamic Time-Varying SNR:
       When the target SNR is governed by a time-varying schedule $SNR_{\\text{dB}}(t)$, the target
       noise power is calculated per sample (or over short sliding window blocks of size $W$):
       $$P_{\\text{noise,target}}(t) = P_{\\text{signal,local}}(t) \\cdot 10^{-\\frac{SNR_{\\text{dB}}(t)}{10}}$$
       where $P_{\\text{signal,local}}(t)$ is the local signal power computed over a window centered at $t$:
       $$P_{\\text{signal,local}}(t) = \\frac{1}{W} \\sum_{\\tau = t - W/2}^{t + W/2} x^2(\\tau)$$
"""

from typing import List, Tuple
import numpy as np
from biosignal_simulator.core.base import BaseNoiseModel, snr_gain
from biosignal_simulator.composer.scheduler import BaseSchedule

class SNRController:
    """
    Stationary Signal-to-Noise Ratio (SNR) Controller.
    
    Generates and scales a single noise model to achieve a target SNR (in dB)
    relative to a reference physiological signal. Supports 1-D and 2-D signals.
    """
    
    def __init__(self, noise_model: BaseNoiseModel, target_snr_db: float, channel_wise: bool = True):
        """
        Initialize the SNR Controller.
        
        Parameters
        ----------
        noise_model : BaseNoiseModel
            The noise generator.
        target_snr_db : float
            Target SNR in dB.
        channel_wise : bool
            If True and the signal is 2-D, calculates and scales noise independently
            for each channel to achieve the target SNR per channel. If False, scales
            noise globally based on average multi-channel signal power. Default is True.
        """
        self.noise_model = noise_model
        self.target_snr_db = target_snr_db
        self.channel_wise = channel_wise
        self._validate()

    def _validate(self) -> None:
        # Extreme value check, standard range usually [-20, 80] dB
        if abs(self.target_snr_db) > 150.0:
            raise ValueError(f"Extremely high/low target SNR: {self.target_snr_db} dB. Must be within [-150, 150].")

    def apply(self, clean_signal: np.ndarray, fs: float) -> np.ndarray:
        """
        Generate noise scaled to achieve the target SNR relative to the clean signal.

        Parameters
        ----------
        clean_signal : np.ndarray
            Reference physiological signal (1-D or 2-D).
        fs : float
            Sampling frequency in Hz.

        Returns
        -------
        np.ndarray
            Scaled noise matching the shape of `clean_signal`.
        """
        if clean_signal.size == 0:
            return np.empty(clean_signal.shape, dtype=np.float64)

        if clean_signal.ndim == 1 or not self.channel_wise:
            # One scale factor for the whole array
            return self.noise_model.generate_scaled(clean_signal, self.target_snr_db, fs)

        # One scale factor per channel; the noise model still generates all channels
        # together, so shared sources and spatial correlation are kept
        noise = self.noise_model._generate_like(clean_signal, fs)
        return np.array([
            channel_noise * snr_gain(channel_noise, channel, self.target_snr_db)
            for channel_noise, channel in zip(noise, clean_signal)
        ])


class CompositeSNRController:
    """
    Composite SNR Controller managing multiple noise components.
    
    Independently scales and sums multiple noise generators, each at a separate target SNR level,
    relative to a reference physiological signal.
    """
    
    def __init__(self, noise_models_with_snr: List[Tuple[BaseNoiseModel, float]], channel_wise: bool = True):
        """
        Initialize the Composite SNR Controller.
        
        Parameters
        ----------
        noise_models_with_snr : List[Tuple[BaseNoiseModel, float]]
            List of tuples of (noise_model, target_snr_db).
        channel_wise : bool
            Whether scaling is calculated independently per channel. Default is True.
        """
        self.noise_models_with_snr = noise_models_with_snr
        self.channel_wise = channel_wise
        self._validate()

    def _validate(self) -> None:
        if len(self.noise_models_with_snr) == 0:
            raise ValueError("Must provide at least one noise model SNR pair.")
        for _, snr in self.noise_models_with_snr:
            if abs(snr) > 150.0:
                raise ValueError(f"Target SNR {snr} dB is outside the physically meaningful range [-150, 150].")

    def apply(self, clean_signal: np.ndarray, fs: float) -> np.ndarray:
        """
        Generate and scale all noise components independently, then return their sum.

        Parameters
        ----------
        clean_signal : np.ndarray
            Reference physiological signal (1-D or 2-D).
        fs : float
            Sampling frequency in Hz.

        Returns
        -------
        np.ndarray
            Summed scaled noise matching the shape of `clean_signal`.
        """
        total_noise = np.zeros(clean_signal.shape, dtype=np.float64)
        for model, snr_db in self.noise_models_with_snr:
            # Instantiate an SNR controller for this individual component
            controller = SNRController(model, snr_db, channel_wise=self.channel_wise)
            total_noise += controller.apply(clean_signal, fs)
        return total_noise


def _local_power(signal: np.ndarray, window: int) -> np.ndarray:
    """Running power along the last axis in a sliding window of the given number of samples."""
    squared_signal = np.square(signal)
    window = min(window, signal.shape[-1])
    if window <= 1:
        # Instantaneous power (per sample)
        return squared_signal

    # Uniform moving average, keeping the array length
    kernel = np.ones(window) / window
    if signal.ndim == 1:
        return np.convolve(squared_signal, kernel, mode='same')
    return np.array([np.convolve(channel, kernel, mode='same') for channel in squared_signal])


def dynamic_snr_gain(
    noise: np.ndarray,
    clean_signal: np.ndarray,
    fs: float,
    snr_schedule: BaseSchedule,
    window_duration_s: float = 0.5,
    channel_wise: bool = True
) -> np.ndarray:
    """
    Compute the gain over time that brings noise to an SNR schedule.

    Parameters
    ----------
    noise : np.ndarray
        Zero-mean noise, shape (n_samples,) or (n_channels, n_samples).
    clean_signal : np.ndarray
        Reference physiological signal of the same shape.
    fs : float
        Sampling frequency in Hz.
    snr_schedule : BaseSchedule
        Target SNR (in dB) over time.
    window_duration_s : float
        Length of the sliding window in which the local power is measured. Limited to the
        record length; 0 uses the instantaneous power.
    channel_wise : bool
        If False, all channels share one gain based on their average local power.

    Returns
    -------
    np.ndarray
        Non-negative gain with the shape of `clean_signal`.
    """
    window = int(np.round(window_duration_s * fs))
    signal_power = _local_power(clean_signal, window)
    noise_power = _local_power(noise, window)
    if clean_signal.ndim == 2 and not channel_wise:
        signal_power = np.mean(signal_power, axis=0, keepdims=True)
        noise_power = np.mean(noise_power, axis=0, keepdims=True)

    # Bounding to avoid division by zero
    signal_power = np.clip(signal_power, 1e-15, None)
    noise_power = np.clip(noise_power, 1e-15, None)
    snr_envelope = snr_schedule.get_envelope(np.arange(clean_signal.shape[-1]) / fs)
    gain = np.sqrt(signal_power * 10.0 ** (-snr_envelope / 10.0) / noise_power)
    return np.broadcast_to(gain, clean_signal.shape)


class DynamicSNRController:
    """
    Dynamic Signal-to-Noise Ratio (SNR) Controller.
    
    Varies noise scaling over time based on an SNR Schedule, tracking local signal power fluctuations
    to maintain a time-varying target SNR.
    """
    
    def __init__(
        self,
        noise_model: BaseNoiseModel,
        snr_schedule: BaseSchedule,
        window_duration_s: float = 0.5,
        channel_wise: bool = True
    ):
        """
        Initialize the Dynamic SNR Controller.
        
        Parameters
        ----------
        noise_model : BaseNoiseModel
            The noise generator.
        snr_schedule : BaseSchedule
            The schedule envelope governing target SNR (in dB) over time.
        window_duration_s : float
            Duration of the sliding window (seconds) used to estimate local signal power.
            If 0.0, power is calculated per-sample (instantaneous envelope squared).
            Default is 0.5 s.
        channel_wise : bool
            Whether local scaling is calculated independently per channel. Default is True.
        """
        self.noise_model = noise_model
        self.snr_schedule = snr_schedule
        self.window_duration_s = window_duration_s
        self.channel_wise = channel_wise

    def apply(self, clean_signal: np.ndarray, fs: float) -> np.ndarray:
        """
        Generate noise scaled dynamically to track the target SNR schedule.
        
        Parameters
        ----------
        clean_signal : np.ndarray
            Reference physiological signal (1-D or 2-D).
        fs : float
            Sampling frequency in Hz.
            
        Returns
        -------
        np.ndarray
            Dynamically scaled noise matching the shape of `clean_signal`.
        """
        if clean_signal.size == 0:
            return np.empty(clean_signal.shape, dtype=np.float64)

        noise = self.noise_model._generate_like(clean_signal, fs)
        noise = noise - np.mean(noise, axis=-1, keepdims=True)
        gain = dynamic_snr_gain(
            noise, clean_signal, fs, self.snr_schedule, self.window_duration_s, self.channel_wise
        )
        return noise * gain
