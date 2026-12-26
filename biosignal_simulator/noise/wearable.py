"""
Advanced Noise Models for Wearable Sensors and Wireless Bio-Telemetry.

This module provides high-fidelity simulations for common wearable recording artifacts:
1. `SensorDetachmentNoise`: Simulates complete sensor fall-off or electrode detachment.
2. `ElectrodeDisplacementNoise`: Simulates loose contact displacement jumps during movement.
3. `LightLeakageNoise`: Simulates ambient light leakage interference on optical sensors (PPG).
4. `PacketLossNoise`: Simulates wireless dropouts using the Gilbert-Elliott Markov model.

Physical and Physiological Context:
    1. Sensor Detachment:
       When a wet electrode (e.g., Ag/AgCl) or optical sensor loses contact with skin:
       - There is an immediate, large voltage transient spike (offset bounce) as the double-layer
         charge potential discharges.
       - The signal path transitions to a high-impedance state, where physiological waveforms
         are completely suppressed and replaced by high-amplitude amplifier thermal noise (flatline).
       $$V_{\\text{detach}}(t) = V_{\\text{bounce}} \\cdot e^{-\\frac{t - t_{\\text{det}}}{\\tau_d}} \\cdot \\mathcal{H}(t - t_{\\text{det}}) + v_{\\text{amplifier}}(t)$$

    2. Electrode Displacement:
       Loose contact during activity causes the electrode to shift position on skin:
       - This results in abrupt steps in half-cell potential offset.
       - Simultaneously, contact impedance increases, causing a temporary burst of high-frequency
         friction noise and step-wise increases in baseline thermal noise.

    3. Light Leakage (PPG Ambient Interference):
       For photoplethysmography (PPG) sensors, movement deforms the sensor-skin seal, allowing
       ambient light to reach the photodetector:
       - Indoor lighting flickers at twice the AC grid frequency ($100$ Hz or $120$ Hz) due to full-wave
         rectification of fluorescent/LED ballasts.
       - The magnitude of leakage is modulated by breathing movements or motion that changes the
         physical gap size:
         $$V_{\\text{leak}}(t) = E_{\\text{mod}}(t) \\cdot \\sum_{h=1}^{H} A_h \\sin\\left(2\\pi \\cdot h \\cdot (2f_{\\text{line}}) \\cdot t\\right)$$

    4. Wireless Packet Loss (Gilbert-Elliott Model):
       Wireless bio-telemetry (Bluetooth, Zigbee) experiences packet dropouts due to distance or
       tissue occlusion. This is modeled as a 2-state Markov chain:
       - State G (Good): No packet loss.
       - State B (Bad): Burst packet loss.
       Transition probabilities $p$ (Good -> Bad) and $q$ (Bad -> Good) govern average loss rates
       and burst lengths. Dropped packets are recovered via Zero-fill, Last-value Hold, Linear,
       or Cubic Spline interpolation.
"""

from typing import Optional, Tuple
import numpy as np
from scipy.interpolate import CubicSpline
from biosignal_simulator.noise.base import BaseNoiseModel
from biosignal_simulator.core.config import (
    SensorDetachmentConfig, ElectrodeDisplacementConfig, LightLeakageConfig, PacketLossConfig
)

class SensorDetachmentNoise(BaseNoiseModel):
    """
    Sensor Detachment and Fall-off Simulator.
    
    Generates a transient voltage offset spike followed by complete signal suppression
    and high-amplitude flatline thermal/amplifier noise.

    The model works in millivolts: `noise_level_uv` is converted to mV, and
    `transient_amplitude` is the spike in mV. For signals in µV (EEG, EMG) enter both
    values 1000 times larger.
    """
    
    def __init__(self, config: Optional[SensorDetachmentConfig] = None, **kwargs):
        config = self._resolve_config(config, SensorDetachmentConfig, kwargs)
        super().__init__(seed=config.seed)
        self.config = config

    def generate(self, n_samples: int, fs: float) -> np.ndarray:
        """
        Synthesize raw 1-D sensor detachment noise.
        
        Parameters
        ----------
        n_samples : int
            Number of samples.
        fs : float
            Sampling frequency in Hz.
            
        Returns
        -------
        np.ndarray
            1-D noise array of shape (n_samples,).
        """
        if n_samples <= 0:
            return np.empty(0, dtype=np.float64)
            
        t = np.arange(n_samples) / fs
        noise = np.zeros(n_samples)
        
        det_t = self.config.detachment_time_s
        trans_d = self.config.transient_duration_s
        trans_amp = self.config.transient_amplitude
        noise_lv = self.config.noise_level_uv
        
        mask_det = t >= det_t
        if np.any(mask_det):
            t_rel = t[mask_det] - det_t
            
            # 1. Exponential decay transient discharge spike
            if trans_d > 0.0:
                noise[mask_det] = trans_amp * np.exp(-t_rel / trans_d)
            else:
                noise[mask_det] = trans_amp
                
            # 2. Amplifier thermal/flatline white noise (convert microvolts to millivolts)
            thermal = self.rng.normal(0.0, noise_lv * 1e-3, size=len(t_rel))
            noise[mask_det] += thermal
            
        return noise

    def apply(self, signal: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply sensor detachment directly to a physiological signal.
        
        After detachment, the original physiological signal is completely suppressed
        and replaced by high-impedance flatline thermal noise.
        
        Parameters
        ----------
        signal : np.ndarray
            Clean continuous-value signal array. Can be 1-D or 2-D.
        fs : float
            Sampling frequency in Hz.
            
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (modified_signal, detachment_noise_error)
        """
        n_samples = signal.shape[-1]
        t = np.arange(n_samples) / fs
        det_t = self.config.detachment_time_s
        trans_d = self.config.transient_duration_s
        trans_amp = self.config.transient_amplitude
        noise_lv = self.config.noise_level_uv
        
        mask_det = t >= det_t
        modified = signal.copy()
        
        if signal.ndim == 2:
            n_ch = signal.shape[0]
            if np.any(mask_det):
                t_rel = t[mask_det] - det_t
                n_det = len(t_rel)
                # B-13 FIX: draw all channel thermal noise at once for independence
                thermal_all = self.rng.normal(0.0, noise_lv * 1e-3, size=(n_ch, n_det))
                for c in range(n_ch):
                    # Suppress original signal
                    modified[c, mask_det] = 0.0
                    
                    # Apply transient offset spike
                    if trans_d > 0.0:
                        modified[c, mask_det] += trans_amp * np.exp(-t_rel / trans_d)
                    else:
                        modified[c, mask_det] += trans_amp
                        
                    # Apply high-impedance thermal flatline (independent per channel)
                    modified[c, mask_det] += thermal_all[c]
        else:
            if np.any(mask_det):
                t_rel = t[mask_det] - det_t
                modified[mask_det] = 0.0
                if trans_d > 0.0:
                    modified[mask_det] += trans_amp * np.exp(-t_rel / trans_d)
                else:
                    modified[mask_det] += trans_amp
                thermal = self.rng.normal(0.0, noise_lv * 1e-3, size=len(t_rel))
                modified[mask_det] += thermal
                
        error = modified - signal
        return modified, error


class ElectrodeDisplacementNoise(BaseNoiseModel):
    """
    Electrode Displacement and Loose Contact Noise Simulator.
    
    Generates sudden step changes in DC baseline offset paired with localized high-frequency
    contact friction bursts and step-wise increases in baseline thermal noise levels.

    The contact noise (0.05) and the friction bursts (0.8) have fixed amplitudes that suit
    signals in millivolts. Use a target SNR in `SignalMixer` for signals in other units.
    """
    
    def __init__(
        self,
        config: Optional[ElectrodeDisplacementConfig] = None,
        burst_frequency_hz: float = 40.0,
        **kwargs
    ):
        """
        Initialize the Electrode Displacement Noise model.
        
        Parameters
        ----------
        config : Optional[ElectrodeDisplacementConfig]
            Base configuration containing displacement times, shift amplitudes, and noise increments.
        burst_frequency_hz : float
            Frictional oscillation frequency during contact shifts. Default is 40.0 Hz,
            limited to 45 % of the sampling rate.
        **kwargs :
            Alternative parameters passed to ElectrodeDisplacementConfig if config is None.
        """
        config = self._resolve_config(config, ElectrodeDisplacementConfig, kwargs)
        super().__init__(seed=config.seed)
        self.config = config
        self.burst_frequency_hz = burst_frequency_hz

    def generate(self, n_samples: int, fs: float) -> np.ndarray:
        """
        Synthesize raw 1-D electrode displacement contact noise.
        
        Parameters
        ----------
        n_samples : int
            Number of samples.
        fs : float
            Sampling frequency in Hz.
            
        Returns
        -------
        np.ndarray
            1-D noise array of shape (n_samples,).
        """
        if n_samples <= 0:
            return np.empty(0, dtype=np.float64)
            
        t = np.arange(n_samples) / fs
        noise = np.zeros(n_samples)
        
        times = self.config.displacement_times
        amps = self.config.shift_amplitudes
        increments = self.config.noise_increments
        
        # Sort displacement events chronologically
        sorted_idx = np.argsort(times)
        s_times = np.array([times[i] for i in sorted_idx])
        s_amps = np.array([amps[i] for i in sorted_idx])
        s_inc = np.array([increments[i] for i in sorted_idx])
        
        # Base contact noise standard deviation
        base_noise_std = 0.05
        
        # --- B-01 FIX: fully vectorised — was O(N * E) Python loop ---
        
        # 1. Compute cumulative DC offset and noise multiplier at every sample
        #    using searchsorted instead of per-sample masking.
        insert_pos = np.searchsorted(s_times, t, side='right')  # how many events have elapsed
        cumulative_shift = np.concatenate([[0.0], np.cumsum(s_amps)])[insert_pos]
        cumulative_multiplier = np.concatenate([[0.0], np.cumsum(s_inc)])[insert_pos]
        current_noise_std = base_noise_std * (1.0 + cumulative_multiplier)
        
        # 2. Vectorised thermal contact noise (independent draw per sample)
        noise = cumulative_shift + self.rng.normal(0.0, current_noise_std)
        
        # 3. Frictional burst pops at each displacement event (vectorised per event)
        burst_amp = 0.8
        burst_frequency = min(self.burst_frequency_hz, 0.45 * fs)
        for ev_t in s_times:
            t_rel = t - ev_t
            burst_mask = (t_rel >= 0.0) & (t_rel < 0.3)
            if np.any(burst_mask):
                noise[burst_mask] += (burst_amp
                    * np.sin(2.0 * np.pi * burst_frequency * t[burst_mask])
                    * np.exp(-t_rel[burst_mask] / 0.05))
                    
        return noise


class LightLeakageNoise(BaseNoiseModel):
    """
    PPG Ambient Light Leakage Noise Simulator.
    
    Generates AC line frequency light flicker (100 Hz or 120 Hz) modulated by
    low-frequency movements (respiration/motion) and slow daylight drift. The phases of
    all oscillations are random. Flicker above the Nyquist frequency is left out, so at a
    sampling rate of 200 Hz or less only the daylight drift remains.
    """
    
    def __init__(self, config: Optional[LightLeakageConfig] = None, **kwargs):
        config = self._resolve_config(config, LightLeakageConfig, kwargs)
        super().__init__(seed=config.seed)
        self.config = config

    def generate(self, n_samples: int, fs: float) -> np.ndarray:
        """
        Synthesize raw 1-D light leakage signal.
        
        Parameters
        ----------
        n_samples : int
            Number of samples.
        fs : float
            Sampling frequency in Hz.
            
        Returns
        -------
        np.ndarray
            1-D noise array of shape (n_samples,).
        """
        if n_samples <= 0:
            return np.empty(0, dtype=np.float64)
            
        t = np.arange(n_samples) / fs
        nyq = 0.5 * fs
        
        amp = self.config.leakage_amplitude
        f_mod = self.config.modulation_frequency_hz
        f_line = self.config.f_line_hz
        harm = self.config.harmonic_leakage
        
        phases = self.rng.uniform(0.0, 2.0 * np.pi, size=5)

        # 1. Modulating envelope representing sensor seal deformation (respiration/motion cycles)
        envelope = 1.0 + 0.45 * np.sin(2.0 * np.pi * f_mod * t + phases[0])
        
        # 2. Indoor AC grid flicker (flickers at 2 * f_line due to rectification cycles)
        f_flicker = 2.0 * f_line
        
        # Fundamental (2 * f_line) and the harmonics at 4 and 6 * f_line
        flicker = np.zeros(n_samples)
        for order, level in ((1, 1.0), (2, harm), (3, 0.3 * harm)):
            if order * f_flicker < nyq:
                flicker += amp * level * np.sin(2.0 * np.pi * order * f_flicker * t + phases[order])
            
        # 3. Slow diurnal baseline drift ( daylight changes or walking through shadows )
        # Frequency around 0.02 Hz
        daylight_drift = 0.3 * amp * np.sin(2.0 * np.pi * 0.02 * t + phases[4])
        
        # Combine components
        return flicker * envelope + daylight_drift


class PacketLossNoise(BaseNoiseModel):
    """
    Wireless Packet Dropout and Transmission Loss Simulator.
    
    Implements a 2-state Markov chain (Gilbert-Elliott model) to simulate burst packet drops.
    Provides Zero-fill, Last-value Hold, Linear, and Cubic Spline recovery algorithms.
    """
    
    def __init__(self, config: Optional[PacketLossConfig] = None, **kwargs):
        config = self._resolve_config(config, PacketLossConfig, kwargs)
        super().__init__(seed=config.seed)
        self.config = config

    def generate(self, n_samples: int, fs: float) -> np.ndarray:
        """
        Synthesize packet loss noise.
        
        Note: Packet loss must be applied directly to a signal vector using `apply()`.
        This method returns a flat zero array.
        
        Parameters
        ----------
        n_samples : int
            Number of samples.
        fs : float
            Sampling frequency in Hz.
            
        Returns
        -------
        np.ndarray
            Flat zero array.
        """
        return np.zeros(n_samples)

    def apply(self, signal: np.ndarray, fs: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply packet dropouts and packet recovery to an input digitized signal.
        
        Parameters
        ----------
        signal : np.ndarray
            Continuous-value input signal array. Can be 1-D or 2-D.
        fs : Optional[float]
            Not used; accepted so that all noise models can be applied alike.
            
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (modified_reconstructed_signal, packet_loss_error)
        """
        if self.config.loss_rate <= 0.0:
            return signal.copy(), np.zeros_like(signal)

        # All channels travel in the same packets and are lost together
        received = self._draw_reception(signal.shape[-1])
        mode = self.config.interpolation_mode.lower().strip()
        if signal.ndim == 2:
            modified = np.array([self._reconstruct_1d(channel, received, mode) for channel in signal])
        else:
            modified = self._reconstruct_1d(signal, received, mode)
        return modified, modified - signal

    def _draw_reception(self, n_samples: int) -> np.ndarray:
        """
        Draw which samples are received (True) or lost (False).

        In the Gilbert-Elliott chain, bad periods end with probability q = 1 / L per sample
        for a mean burst length L, and good periods end with probability
        p = r * q / (1 - r), which gives the loss rate r. The period lengths therefore are
        geometrically distributed.
        """
        loss_rate = self.config.loss_rate
        if loss_rate >= 1.0:
            return np.zeros(n_samples, dtype=bool)

        q = 1.0 / self.config.burst_length_samples
        p = loss_rate * q / (1.0 - loss_rate)
        if p > 1.0:
            # At least one sample arrives between two bursts, so such a high loss rate
            # is only possible with longer bursts than requested
            p, q = 1.0, (1.0 - loss_rate) / loss_rate

        received = np.ones(n_samples, dtype=bool)
        is_lost = self.rng.random() < loss_rate
        position = 0
        while position < n_samples:
            length = int(self.rng.geometric(q if is_lost else p))
            if is_lost:
                received[position:position + length] = False
            position += length
            is_lost = not is_lost
        return received

    def _reconstruct_1d(self, x: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
        """Fill the lost samples of one channel; `mask` is True for received samples."""
        y = np.array(x, dtype=np.float64)
        lost = np.flatnonzero(~mask)
        valid = np.flatnonzero(mask)

        if mode == 'zero' or len(valid) == 0:
            y[lost] = 0.0

        elif mode == 'hold':
            # Last value received; zero before the first one arrives
            previous = np.searchsorted(valid, lost) - 1
            y[lost] = np.where(previous >= 0, x[valid[np.maximum(previous, 0)]], 0.0)

        elif mode in ('cubic', 'spline') and len(valid) > 3:
            # A spline must not be extrapolated: gaps at the record edges hold the nearest value
            inside = np.clip(lost, valid[0], valid[-1])
            y[lost] = CubicSpline(valid, x[valid])(inside)

        else:
            # Linear interpolation, also for cubic mode if too few samples are left
            y[lost] = np.interp(lost, valid, x[valid])

        return y
