"""
High-fidelity Physiological Crosstalk and Volume Conduction Leakage Simulator.

This module provides the `CrosstalkNoise` class, which models the electrical leakage
of signals between different physiological systems (e.g. cardiac electrical field bleeding
into EEG/EMG, or respiration movement leaking onto optical PPG).

Physiological Reference:
    Physiological crosstalk is a common recording artifact:
    1. Electrocardiographic (ECG) leakage on EMG: Since the cardiac electrical vector is
       extremely large (often millivolts at the torso), it easily propagates to thoracic,
       diaphragmatic, and abdominal EMG electrodes.
    2. ECG bleed-in on EEG: Sub-temporal or sub-occipital EEG electrodes captured relative
       to earlobe references often register R-wave spikes from the carotid arteries.
    3. Respiratory motion on PPG: Movement of the chest and tissue changes venous blood
       volume, causing breathing frequencies to modulate PPG baselines.
    4. Tissue Volume Conduction: Biological tissue behaves as a conductive volume medium
       with high capacitance. High-frequency electrical components are attenuated, making
       volume conduction behave as a lowpass filter on leaking biopotential signals.

Mathematical Formulation:
    For a multi-channel target system, the leakage noise vector $\\vec{n}_{\\text{leak}}(t)$ is
    expressed as a spatial projection of multiple physiological source generators $\\{\\vec{s}_i(t)\\}$
    filtered by tissue conduction impulse response $h_{\\text{tissue}}(t)$:
    $$\\vec{n}_{\\text{leak}}(t) = \\sum_{i} M_i \\cdot \\left( \\vec{s}_i(t) * h_{\\text{tissue},i}(t) \\right)$$

    where:
    - $\\vec{s}_i(t)$ is the multi-channel clean physiological signal vector from source $i$.
    - $M_i$ is the target-to-source coupling matrix of shape $(N_{\\text{target}}, N_{\\text{source},i})$,
      governing how source channels bleed into target channels.
    - $*$ is the convolution operator.
    - $h_{\\text{tissue},i}(t)$ is a volume conduction lowpass filter (e.g., $10$ to $50$ Hz cutoff).
"""

import copy
import importlib
from typing import Optional, Dict, List, Tuple, Union
import numpy as np
from scipy import signal as sp_signal
from biosignal_simulator.noise.base import BaseNoiseModel
from biosignal_simulator.core.config import CrosstalkNoiseConfig, SIGNAL_CONFIG_CLASSES
from biosignal_simulator.core.math_utils import zero_phase_sosfilt

# Generator class and supported sampling rates (Hz) of each source
_SOURCES: Dict[str, Tuple[str, float, float]] = {
    'ecg': ('ECGGenerator', 50.0, 5000.0),
    'eeg': ('EEGGenerator', 32.0, 4000.0),
    'emg': ('EMGGenerator', 100.0, 10000.0),
    'ppg': ('PPGGenerator', 10.0, 2000.0),
    'eda': ('EDAGenerator', 1.0, 500.0),
    'resp': ('RespGenerator', 2.0, 1000.0),
}

# Microvolts per amplitude unit of the voltage signals
_MICROVOLTS: Dict[str, float] = {'ecg': 1000.0, 'eeg': 1.0, 'emg': 1.0}


class CrosstalkNoise(BaseNoiseModel):
    """
    Advanced Physiological Crosstalk and Tissue Conduction Simulator.

    Synthesizes biopotential leakage from other organs (e.g., ECG on EEG, EMG on ECG)
    using multi-channel coupling matrices and volume conduction lowpass filters.

    The leakage has the amplitude unit of its source: mV for ECG, µV for EEG and EMG, µS
    for EDA and normalized units for PPG and respiration. Set `target_type` to the type of
    the disturbed signal to convert between mV and µV.
    """

    def __init__(
        self,
        config: Optional[CrosstalkNoiseConfig] = None,
        coupling_matrix: Optional[Union[List[List[float]], np.ndarray]] = None,
        enable_volume_conduction: bool = True,
        conduction_cutoff_hz: float = 30.0,
        target_type: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the Crosstalk Noise generator.

        Parameters
        ----------
        config : Optional[CrosstalkNoiseConfig]
            Base configuration containing coupling factor and source generator type.
        coupling_matrix : Optional[Union[List[List[float]], np.ndarray]]
            A 2D spatial mixing matrix of shape (n_target_channels, n_source_channels)
            defining how individual channels of the source signal map to target channels.
            If None, the first source channel is leaked to all target channels.
        enable_volume_conduction : bool
            If True, applies a tissue volume conduction lowpass filter to the leaked signals.
            Default is True.
        conduction_cutoff_hz : float
            Lowpass filter cutoff frequency in Hz representing tissue conduction impedance.
            Default is 30.0 Hz.
        target_type : Optional[str]
            Signal type that receives the leakage ('ecg', 'eeg' or 'emg'). The leakage is
            then converted to its unit, e.g. an ECG in mV to µV on an EEG. By default the
            unit of the source is kept.
        **kwargs :
            Alternative parameters passed to CrosstalkNoiseConfig if config is None.
        """
        config = self._resolve_config(config, CrosstalkNoiseConfig, kwargs)
        super().__init__(seed=config.seed)
        self.config = config

        self.coupling_matrix = np.array(coupling_matrix) if coupling_matrix is not None else None
        self.enable_volume_conduction = enable_volume_conduction
        self.conduction_cutoff_hz = conduction_cutoff_hz
        self.target_type = target_type.lower().strip() if target_type else None

        self._validate_crosstalk_parameters()

    def _validate_crosstalk_parameters(self) -> None:
        """Validate input boundaries."""
        if self.conduction_cutoff_hz <= 0.0:
            raise ValueError("Conduction filter cutoff frequency 'conduction_cutoff_hz' must be positive.")
        if self.target_type is not None:
            source = self.config.source_type.lower().strip()
            if self.target_type not in _MICROVOLTS or source not in _MICROVOLTS:
                raise ValueError(
                    f"target_type converts between the voltage signals {sorted(_MICROVOLTS)}, "
                    f"not from '{source}' to '{self.target_type}'."
                )

    def generate(self, n_samples: int, fs: float) -> np.ndarray:
        """
        Synthesize raw 1-D physiological crosstalk leakage noise.

        Parameters
        ----------
        n_samples : int
            Number of samples.
        fs : float
            Sampling frequency in Hz.

        Returns
        -------
        np.ndarray
            1-D noise array of shape (n_samples,): the first channel of the source.
        """
        if n_samples <= 0:
            return np.empty(0, dtype=np.float64)
        return self._leaking_sources(n_samples, fs)[0]

    def generate_multichannel(self, n_channels: int, n_samples: int, fs: float) -> np.ndarray:
        """
        Synthesize multi-channel crosstalk leakage with spatial coupling mapping.

        Parameters
        ----------
        n_channels : int
            Number of target channels.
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

        sources = self._leaking_sources(n_samples, fs)
        if self.coupling_matrix is None:
            # Leak the first source channel to all target channels
            return np.tile(sources[0], (n_channels, 1))

        # Mix sources: Y = M * X with M of shape (n_target_channels, n_source_channels)
        if self.coupling_matrix.shape != (n_channels, len(sources)):
            raise ValueError(
                f"Coupling matrix dimensions {self.coupling_matrix.shape} must match target/source "
                f"channels {n_channels}x{len(sources)}."
            )
        return self.coupling_matrix @ sources

    def _leaking_sources(self, n_samples: int, fs: float) -> np.ndarray:
        """Source channels after conduction through tissue, centred and scaled by the coupling."""
        sources = self._generate_source(n_samples, fs)

        if self.enable_volume_conduction:
            nyq = 0.5 * fs
            cutoff = min(self.conduction_cutoff_hz, nyq - 0.1)
            if cutoff > 0.1:
                sos = sp_signal.butter(2, cutoff / nyq, btype='low', output='sos')
                sources = zero_phase_sosfilt(sos, sources)

        scale = self.config.coupling_factor
        if self.target_type is not None:
            scale *= _MICROVOLTS[self.config.source_type.lower().strip()] / _MICROVOLTS[self.target_type]
        return scale * (sources - np.mean(sources, axis=1, keepdims=True))

    def _generate_source(self, n_samples: int, fs: float) -> np.ndarray:
        """
        Generate the source signal, shape (n_source_channels, n_samples).

        If the source model does not support the sampling rate of the recording, it runs at
        a multiple or a fraction of that rate and is resampled.
        """
        source = self.config.source_type.lower().strip()
        class_name, lowest_fs, highest_fs = _SOURCES[source]
        if self.config.source_config is None:
            source_config = SIGNAL_CONFIG_CLASSES[source]()
        else:
            source_config = copy.deepcopy(self.config.source_config)
            if source == 'emg' and source_config.fmax_hz != 500.0:
                # An explicit band limit needs a sampling rate that can represent it
                lowest_fs = max(lowest_fs, 2.1 * source_config.fmax_hz)

        up = int(np.ceil(lowest_fs / fs)) if fs < lowest_fs else 1
        down = int(np.ceil(fs / highest_fs)) if fs > highest_fs else 1
        n_source = -(-n_samples * up // down)

        source_config.fs = fs * up / down
        source_config.duration_s = n_source / source_config.fs
        if source_config.seed is None:
            # Every realisation gets its own source signal, reproducible through the noise seed
            source_config.seed = int(self.rng.integers(0, 2 ** 32))

        module = importlib.import_module(f'biosignal_simulator.signals.{source}')
        signal = np.atleast_2d(getattr(module, class_name)(source_config).generate())
        if n_source == 1:
            signal = np.repeat(signal, n_samples, axis=1)
        elif up != down:
            signal = sp_signal.resample_poly(signal, down, up, axis=1, padtype='line')
        return signal[:, :n_samples]
