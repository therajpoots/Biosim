"""
Advanced Powerline Interference (PLI) and electromagnetic coupling simulator.

This module provides the `PowerlineNoise` class, which generates high-fidelity line noise
interference (commonly 50 Hz or 60 Hz) including harmonics, phase drift, and amplitude modulation.

Physiological and Electrical Context:
    Powerline noise is one of the most ubiquitous noise sources in biopotential recordings.
    It occurs due to:
    1. Electromagnetic coupling: Ambient capacitive and inductive coupling between the AC
       power grid wires in walls/appliances and the patient lead wire loops.
    2. Common-mode voltage leakage: Current leaking through the skin-electrode contact impedance
       to ground, converting common-mode line noise into differential biopotential signal.
    3. Harmonic leakage: Non-linearities in instrumentation amplifiers or nearby switching power
       supplies cause higher-frequency integer multiples of the fundamental frequency (50/60 Hz)
       to couple into the signal.

Mathematical Formulation:
    The powerline interference signal $PL(t)$ is modeled as a sum of fundamental and harmonic
    components, subject to frequency fluctuations, amplitude envelopes, and phase drifts:
    $$PL(t) = \\sum_{h=1}^{H} A_h(t) \\cdot \\sin\\left( 2\\pi h \\cdot \\Phi(t) + \\theta_h + \\theta_{\\text{ch}} + \\phi_{h,\\text{drift}}(t) \\right)$$

    where:
    1. Instantaneous Integrated Phase $\\Phi(t)$:
       $$\\Phi(t) = f_{\\text{line}} \\cdot t + \\int_{0}^{t} \\delta_f(\\tau) d\\tau$$
       where $f_{\\text{line}}$ is the nominal power grid frequency, and $\\delta_f(t)$ is a slow
       frequency drift modeled by lowpass-filtered noise (representing grid frequency changes).
       It has zero mean, so the average frequency of every record is $f_{\\text{line}}$.

    2. Time-Varying Harmonic Amplitudes $A_h(t)$:
       $$A_h(t) = A_{\\text{base}} \\cdot h^{-\\alpha} \\cdot E_{\\text{am}}(t)$$
       where $\\alpha$ is the harmonic decay rate, and $E_{\\text{am}}(t)$ is the amplitude envelope
       representing load fluctuations (flicker).

    3. Phase Parameters:
       - $\\theta_h$: Random starting phase for harmonic $h$ in $[0, 2\\pi]$.
       - $\\theta_{\\text{ch}}$: Phase offset specific to the channel (modeling spatial orientation).
       - $\\phi_{h,\\text{drift}}(t)$: Phase drift over time modeled by a lowpass process.
"""

import warnings
from typing import Optional, Union, List
import numpy as np
from biosignal_simulator.noise.base import BaseNoiseModel
from biosignal_simulator.core.config import PowerlineNoiseConfig
from biosignal_simulator.core.math_utils import normalize_to_rms, slow_fluctuation

class PowerlineNoise(BaseNoiseModel):
    """
    High-Fidelity Powerline Interference Simulator.
    
    Synthesizes fundamental 50/60 Hz electrical line noise with decaying harmonics,
    power grid frequency fluctuations, amplitude modulation, and channel phase offsets.
    """
    
    def __init__(
        self,
        config: Optional[PowerlineNoiseConfig] = None,
        channel_phases: Optional[Union[List[float], np.ndarray]] = None,
        **kwargs
    ):
        """
        Initialize the Powerline Noise model.
        
        Parameters
        ----------
        config : Optional[PowerlineNoiseConfig]
            Base configuration containing nominal frequency, harmonics, and decay rates.
        channel_phases : Optional[Union[List[float], np.ndarray]]
            Phase offsets of the channels (in radians, at the fundamental frequency) for
            multi-channel noise. Shape must be (n_channels,). Missing ones are random.
        **kwargs :
            Alternative parameters passed to PowerlineNoiseConfig if config is None.
        """
        config = self._resolve_config(config, PowerlineNoiseConfig, kwargs)
        super().__init__(seed=config.seed)
        self.config = config
        self.channel_phases = np.array(channel_phases) if channel_phases is not None else None

    def generate(self, n_samples: int, fs: float) -> np.ndarray:
        """
        Synthesize raw 1-D powerline noise.

        Parameters
        ----------
        n_samples : int
            Number of samples.
        fs : float
            Sampling frequency in Hz.

        Returns
        -------
        np.ndarray
            1-D noise array of shape (n_samples,). It is all zero, with a warning, if the
            line frequency cannot be represented at this sampling rate.
        """
        if n_samples <= 0:
            return np.empty(0, dtype=np.float64)
        return self._synthesize(np.zeros(1), n_samples, fs)[0]

    def generate_multichannel(self, n_channels: int, n_samples: int, fs: float) -> np.ndarray:
        """
        Synthesize multi-channel powerline noise with spatial phase shifts.

        All channels see the same power grid: frequency, load fluctuations and harmonics
        are shared, while phase offset and phase drift differ. This models differing
        orientations of the lead loops relative to the power lines in the room.

        Parameters
        ----------
        n_channels : int
            Number of channels.
        n_samples : int
            Number of samples per channel.
        fs : float
            Sampling frequency in Hz.

        Returns
        -------
        np.ndarray
            2-D noise array of shape (n_channels, n_samples).
        """
        if n_channels <= 0 or n_samples <= 0:
            return np.empty((max(n_channels, 0), 0), dtype=np.float64)

        phases = self.rng.uniform(-np.pi, np.pi, size=n_channels)
        if self.channel_phases is not None:
            n_given = min(n_channels, len(self.channel_phases))
            phases[:n_given] = self.channel_phases[:n_given]
        return self._synthesize(phases, n_samples, fs)

    def _synthesize(self, channel_phases: np.ndarray, n_samples: int, fs: float) -> np.ndarray:
        """Render one channel per phase offset, all driven by the same power grid."""
        config = self.config
        t = np.arange(n_samples) / fs

        # Harmonics at or above the Nyquist frequency would alias and are left out
        harmonics = [h for h in range(1, config.n_harmonics + 1) if h * config.f_line_hz < 0.5 * fs]
        if not harmonics:
            warnings.warn(
                f"{config.f_line_hz:g} Hz powerline noise cannot be represented at fs={fs:g} Hz; "
                "the interference is zero.",
                UserWarning,
                stacklevel=3,
            )

        # --- 1. Grid Frequency Fluctuation delta_f(t) ---
        # Zero-mean slow noise process (bandwidth ~0.01 Hz), integrated to elapsed grid cycles
        delta_f = config.freq_std_hz * slow_fluctuation(self.rng, n_samples, fs, cutoff_hz=0.01)
        grid_cycles = config.f_line_hz * t + np.cumsum(delta_f) / fs

        # --- 2. Amplitude Modulation (Flicker/Load Changes) ---
        # Slow AC load fluctuation (envelope bandwidth ~0.1 Hz)
        load = slow_fluctuation(self.rng, n_samples, fs, cutoff_hz=0.1)
        envelope = np.clip(1.0 + config.amplitude_mod_depth * load, 0.0, None)

        # --- 3. Synthesize Fundamental and Harmonics ---
        start_phases = self.rng.uniform(0.0, 2.0 * np.pi, size=len(harmonics))
        noise = np.zeros((len(channel_phases), n_samples))
        for c, channel_phase in enumerate(channel_phases):
            for h, start_phase in zip(harmonics, start_phases):
                # Phase drift over time (bandwidth ~0.05 Hz), independent per channel
                drift = config.phase_drift_std * slow_fluctuation(self.rng, n_samples, fs, cutoff_hz=0.05)
                noise[c] += (1.0 / h ** config.harmonic_decay) * envelope * np.sin(
                    2.0 * np.pi * h * grid_cycles + start_phase + h * channel_phase + drift
                )
            noise[c] = normalize_to_rms(noise[c], config.amplitude)
        return noise
