"""
High-Fidelity Physiological and Additive Noise Composition Engine.

This module provides the `SignalMixer` class, which orchestrates the final stage of the
simulation pipeline: mixing clean physiological signals (single or multi-channel) with
additive noise processes, transient injected artifacts, digitizer quantization errors,
and wireless dropped frames.

Physical and Physiological Context:
    Recorded biosignals are never isolated. For example, a single chest patch records
    not only cardiac activity (ECG), but also breathing chest movements (respiration)
    and chest muscle contractions (EMG). The `SignalMixer` supports composite clean
    simulations to mimic these multi-signal mixtures.

Mathematical Formulations:
    1. Composite clean signal formulation:
       $$\\vec{x}_{\\text{clean}}(t) = \\sum_{j} \\beta_j \\cdot \\mathbf{P}_j \\cdot \\vec{s}_j(t)$$
       where $\\vec{s}_j(t)$ is the $j$-th clean physiological source, $\\beta_j$ is its mixing
       coefficient, and $\\mathbf{P}_j$ is the channel projection matrix.

    2. Total Additive Noise:
       $$\\vec{n}_{\\text{additive}}(t) = \\sum_{k} \\vec{w}_k(t)$$
       where $\\vec{w}_k(t)$ are individual additive noise realizations.

    3. Non-Linear & Discontinuous Artifact Cascades:
       Wearable artifacts (such as sensor detachment and packet dropouts) and discretization
       quantization are applied sequentially in a physical cascade:
       $$\\vec{x}_{\\text{noisy}}(t) = \\mathcal{Q}\\left( \\mathcal{D}\\left( \\mathcal{P}\\left( \\vec{x}_{\\text{clean}}(t) + \\vec{n}_{\\text{additive}}(t) \\right) \\right) \\right)$$
       where:
         - $\\mathcal{P}$ represents Sensor Detachment suppression.
         - $\\mathcal{D}$ represents wireless Packet Loss dropouts.
         - $\\mathcal{Q}$ represents ADC Quantization roundoff and noise shaping.
"""

import warnings
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
from biosignal_simulator.core.base import BaseSignal, BaseNoiseModel, snr_gain
from biosignal_simulator.core.record import SignalRecord
from biosignal_simulator.noise.quantization import QuantizationNoise
from biosignal_simulator.noise.wearable import SensorDetachmentNoise, PacketLossNoise
from biosignal_simulator.composer.scheduler import BaseSchedule
from biosignal_simulator.composer.snr_controller import dynamic_snr_gain

NoiseEntry = Union[BaseNoiseModel, Tuple[BaseNoiseModel, float]]


class SignalMixer:
    """
    Physiological Signal and Noise Composition Orchestrator.

    Manages composition of clean single-source or multi-source composite signals,
    scales and modulates additive noises (stationary or scheduled), injects transient
    artifacts, applies wearable dropouts/detachments, and processes ADC discretization.
    """

    # Models that act on the recorded signal instead of adding to it, in physical order
    _CASCADE = (SensorDetachmentNoise, PacketLossNoise, QuantizationNoise)

    def __init__(
        self,
        signal_generator: BaseSignal,
        noise_models: List[NoiseEntry],
        target_snr_db: Optional[Union[float, BaseSchedule]] = None,
        composite_signals: Optional[List[Tuple[BaseSignal, float]]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the Signal Mixer.

        Parameters
        ----------
        signal_generator : BaseSignal
            The primary physiological signal generator. Its current realisation is used.
        noise_models : List[BaseNoiseModel or Tuple[BaseNoiseModel, float]]
            List of noise models to apply during composition. A pair (model, snr_db) scales
            that model to its own SNR; other models keep their configured amplitude.
        target_snr_db : Optional[float or BaseSchedule]
            Target SNR of the sum of all additive noises in dB. Can be a static float or a
            time-varying Schedule. Sensor detachment, packet loss and quantization come on
            top and are not scaled. The power is the mean squared amplitude including any
            offset, e.g. the tonic level of EDA.
        composite_signals : Optional[List[Tuple[BaseSignal, float]]]
            Additional clean signals to mix with the primary signal.
            Each element is a tuple of (signal_generator, coupling_factor).
            Useful for simulating multi-signal recordings (e.g. ECG + Respiration).
        metadata : Optional[Dict[str, Any]]
            Additional custom annotations or experimental metadata.
        """
        self.signal_generator = signal_generator
        self.noise_models = noise_models if noise_models is not None else []
        self.target_snr_db = target_snr_db
        self.composite_signals = composite_signals or []
        self.metadata = metadata or {}

    def mix(self) -> SignalRecord:
        """
        Synthesize, scale, compose, and package the physiological signal and noise components.

        Returns
        -------
        SignalRecord
            The completed, fully validated and characterized simulation record. Its noise
            components add up to `noisy - clean`.
        """
        fs = self.signal_generator.fs
        clean = self._compose_clean()

        # Sort the models into additive noises and the recording cascade
        additive: Dict[str, Tuple[BaseNoiseModel, Optional[float]]] = {}
        cascade: Dict[str, BaseNoiseModel] = {}
        noise_params: Dict[str, Any] = {}
        for name, model, snr_db in self._named_models():
            if isinstance(model, self._CASCADE):
                if snr_db is not None:
                    raise ValueError(f"{model.__class__.__name__} acts on the signal and cannot be scaled to an SNR.")
                cascade[name] = model
            else:
                additive[name] = (model, snr_db)
            noise_params[name] = model.describe_parameters()

        # Additive noise components, scaled one by one and as a whole
        noise_components: Dict[str, np.ndarray] = {}
        for name, (model, snr_db) in additive.items():
            noise = model._generate_like(clean, fs)
            if snr_db is not None:
                noise = noise * snr_gain(noise, clean, float(snr_db))
            noise_components[name] = noise
        if self.target_snr_db is not None:
            self._scale_to_target(noise_components, clean, fs)

        noisy = clean + sum(noise_components.values(), np.zeros_like(clean))

        # Physical cascade: sensor detachment, wireless packet loss, analog-to-digital converter
        for model_class in self._CASCADE:
            for name, model in cascade.items():
                if isinstance(model, model_class):
                    arguments = (noisy, fs) if model_class is SensorDetachmentNoise else (noisy,)
                    noisy, noise_components[name] = model.apply(*arguments)

        # Achieved SNR statistics
        p_noise_actual = np.mean(np.square(noisy - clean))
        p_sig_actual = np.mean(np.square(clean))
        achieved_snr = None
        if p_noise_actual > 0.0 and p_sig_actual > 0.0:
            achieved_snr = float(10.0 * np.log10(p_sig_actual / p_noise_actual))

        # Annotations go to the record; the dictionary of the caller stays unchanged
        metadata = dict(self.metadata)
        metadata['diagnostics'] = self._run_signal_diagnostics(clean, noisy, fs)
        if self.composite_signals:
            metadata['composite_signals'] = [
                {
                    'signal_type': self._signal_type(generator),
                    'coupling': float(coupling),
                    'signal_params': generator.describe_parameters(),
                }
                for generator, coupling in self.composite_signals
            ]

        # B-14 FIX: BaseSchedule objects are not JSON-serialisable; their text form is
        target_snr = self.target_snr_db
        if isinstance(target_snr, BaseSchedule):
            target_snr = repr(target_snr)
        elif target_snr is not None:
            target_snr = float(target_snr)

        return SignalRecord(
            signal_type=self._signal_type(self.signal_generator),
            fs=fs,
            t=self.signal_generator.t,
            clean=clean,
            noisy=noisy,
            noise_components=noise_components,
            signal_params=self.signal_generator.describe_parameters(),
            noise_params=noise_params,
            snr_db=achieved_snr,
            target_snr_db=target_snr,
            metadata=metadata
        )

    @staticmethod
    def _signal_type(generator: BaseSignal) -> str:
        """Signal identifier of a generator, e.g. 'ecg' for ECGGenerator."""
        return generator.__class__.__name__.replace('Generator', '').lower()

    def _named_models(self) -> List[Tuple[str, BaseNoiseModel, Optional[float]]]:
        """List (unique name, model, own SNR) for all noise models; repeated classes are numbered."""
        named = []
        counts: Dict[str, int] = {}
        for entry in self.noise_models:
            model, snr_db = entry if isinstance(entry, (tuple, list)) else (entry, None)
            if not isinstance(model, BaseNoiseModel):
                raise TypeError(f"Noise models must be BaseNoiseModel instances, got {type(model).__name__}.")
            base_name = model.__class__.__name__
            count = counts.get(base_name, 0)
            counts[base_name] = count + 1
            named.append((f"{base_name}_{count}" if count else base_name, model, snr_db))
        return named

    def _compose_clean(self) -> np.ndarray:
        """Add the composite signals to the current realisation of the primary generator."""
        clean = np.array(self.signal_generator.generate_cached(), dtype=np.float64)
        n_samples = clean.shape[-1]
        fs = self.signal_generator.fs

        for extra_gen, coupling in self.composite_signals:
            # Resample if sampling rates are mismatched
            extra = extra_gen.generate_cached() if np.isclose(extra_gen.fs, fs) else extra_gen.resample(fs)

            # Truncate or pad with zeros to match the primary length
            extra = np.atleast_2d(extra)[:, :n_samples]
            extra = np.pad(extra, ((0, 0), (0, n_samples - extra.shape[-1])))

            if clean.ndim == 2:
                # Mix channel-wise, wrapping around if there are fewer extra channels
                clean += coupling * extra[np.arange(len(clean)) % len(extra)]
            else:
                clean += coupling * extra[0]
        return clean

    def _scale_to_target(self, components: Dict[str, np.ndarray], clean: np.ndarray, fs: float) -> None:
        """Scale all additive components (in place) so that their sum has the target SNR."""
        total = sum(components.values(), np.zeros_like(clean))
        if not np.any(total):
            warnings.warn(
                "target_snr_db has no effect: there is no additive noise to scale.",
                UserWarning,
                stacklevel=3,
            )
            return

        if isinstance(self.target_snr_db, BaseSchedule):
            # The local power is tracked for zero-mean noise, so each component is centred
            for name, noise in components.items():
                components[name] = noise - np.mean(noise, axis=-1, keepdims=True)
            total = total - np.mean(total, axis=-1, keepdims=True)
            gain = dynamic_snr_gain(total, clean, fs, self.target_snr_db, window_duration_s=0.4)
        else:
            gain = snr_gain(total, clean, float(self.target_snr_db))

        for name in components:
            components[name] = components[name] * gain

    def _run_signal_diagnostics(self, clean: np.ndarray, noisy: np.ndarray, fs: float) -> Dict[str, Any]:
        """Compute structural signal diagnostics and data quality indicators."""
        from scipy.stats import skew, kurtosis
        
        def calculate_metrics_1d(c_arr, n_arr):
            error = n_arr - c_arr
            p_sig = np.mean(c_arr ** 2)
            p_err = np.mean(error ** 2)
            
            # Zero-crossing rate
            zero_crossings = np.sum(np.diff(np.sign(n_arr)) != 0) / (len(n_arr) / fs)
            
            # Clipping detection (amplitude saturation)
            sig_max = np.max(np.abs(n_arr))
            clipping_threshold = 0.99 * sig_max
            clip_count = int(np.sum(np.abs(n_arr) >= clipping_threshold))
            clip_ratio = clip_count / len(n_arr)
            
            # Undefined for a constant signal
            is_constant = np.ptp(n_arr) == 0.0
            return {
                'skewness': 0.0 if is_constant else float(skew(n_arr)),
                'kurtosis': 0.0 if is_constant else float(kurtosis(n_arr)),
                'zero_crossing_rate_hz': float(zero_crossings),
                'clipping_ratio': float(clip_ratio),
                'rms_amplitude': float(np.sqrt(p_sig)),
                'error_rms': float(np.sqrt(p_err))
            }
            
        if clean.ndim == 2:
            n_ch = clean.shape[0]
            metrics = []
            for c in range(n_ch):
                metrics.append(calculate_metrics_1d(clean[c], noisy[c]))
            return {'channels': metrics}
        else:
            return calculate_metrics_1d(clean, noisy)
