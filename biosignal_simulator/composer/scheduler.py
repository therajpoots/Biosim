"""
Time-Varying Noise Level and Parameter Scheduling Engine.

This module provides classes to define time-varying parameter envelopes (schedules)
for physiological signal simulations. These schedules can govern dynamic noise levels
(e.g., standard deviation, SNR) or other time-varying parameters of generators.

Supported Schedules:
    1. `StepSchedule`: Sudden, piece-wise constant transitions at defined timestamps.
       $$S(t) = L_i \\quad \\text{for } t_i \\le t < t_{i+1}$$
    2. `RampSchedule`: Piece-wise linear interpolation between control points.
       $$S(t) = L_i + \\frac{L_{i+1} - L_i}{t_{i+1} - t_i} (t - t_i) \\quad \\text{for } t_i \\le t < t_{i+1}$$
    3. `PeriodicSchedule`: Sinusoidal modulation of parameters.
       $$S(t) = L_{\\text{base}} + A_{\\text{mod}} \\cdot \\sin\\left(2\\pi f t + \\theta\\right)$$
    4. `SigmoidSchedule`: Smooth transitions between two levels using a logistic curve.
       $$S(t) = L_{\\text{start}} + \\frac{L_{\\text{end}} - L_{\\text{start}}}{1 + \\exp\\left(-k (t - t_0)\\right)}$$
    5. `StochasticSchedule`: A parameter envelope driven by random walk (Brownian drift).
       $$S(t) = L_0 + \\int_{0}^{t} w(\\tau) d\\tau$$
       It is reflected at zero, $\\left| S(t) \\right|$, unless negative levels are allowed.
    6. `CompositeSchedule`: Combination of multiple schedules via arithmetic operations.
       $$S_{\\text{comp}}(t) = S_1(t) \\oplus S_2(t)$$
"""

import numbers
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union, List
import numpy as np
from scipy.special import expit
from biosignal_simulator.core.base import BaseNoiseModel
from biosignal_simulator.core.math_utils import normalize_to_rms

class BaseSchedule(ABC):
    """Base class of all schedules, i.e. of levels that change over time."""
    
    @abstractmethod
    def get_envelope(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the schedule envelope over the target time vector.
        
        Parameters
        ----------
        t : np.ndarray
            Time vector in seconds.
            
        Returns
        -------
        np.ndarray
            The parameter envelope values, same shape as `t`.
        """
        pass
        
    def __add__(self, other: Union[float, 'BaseSchedule']) -> 'CompositeSchedule':
        if not isinstance(other, (numbers.Real, BaseSchedule)):
            return NotImplemented
        return CompositeSchedule(self, other, operator='add')

    def __mul__(self, other: Union[float, 'BaseSchedule']) -> 'CompositeSchedule':
        if not isinstance(other, (numbers.Real, BaseSchedule)):
            return NotImplemented
        return CompositeSchedule(self, other, operator='multiply')

    # Both operations are commutative, so `2.0 * schedule` equals `schedule * 2.0`
    __radd__ = __add__
    __rmul__ = __mul__

    def __sub__(self, other: Union[float, 'BaseSchedule']) -> 'CompositeSchedule':
        if not isinstance(other, (numbers.Real, BaseSchedule)):
            return NotImplemented
        return self + other * -1.0

    def __rsub__(self, other: float) -> 'CompositeSchedule':
        if not isinstance(other, numbers.Real):
            return NotImplemented
        return self * -1.0 + other

    def __repr__(self) -> str:
        settings = ", ".join(
            f"{name}={value.tolist() if isinstance(value, np.ndarray) else value!r}"
            for name, value in vars(self).items() if not name.startswith('_')
        )
        return f"{self.__class__.__name__}({settings})"


class StepSchedule(BaseSchedule):
    """
    Level that changes in steps.
    
    Useful for simulating sudden appliance activation or state change noise.
    """
    
    def __init__(self, breakpoints: Union[List[float], np.ndarray], levels: Union[List[float], np.ndarray]):
        """
        Initialize the Step Schedule.
        
        Parameters
        ----------
        breakpoints : List[float] or np.ndarray
            Times (in seconds) at which the level changes. Must be sorted.
        levels : List[float] or np.ndarray
            Parameter values. With one level per breakpoint, `levels[i]` applies from
            `breakpoints[i]` on, and `levels[0]` also before the first one. With one level
            more than breakpoints, `levels[0]` applies before the first breakpoint and
            `levels[i + 1]` from `breakpoints[i]` on.
        """
        self.breakpoints = np.array(breakpoints, dtype=float)
        self.levels = np.array(levels, dtype=float)
        self._validate()

    def _validate(self) -> None:
        if len(self.breakpoints) == 0:
            raise ValueError("Breakpoints list cannot be empty.")
        if len(self.levels) < len(self.breakpoints):
            raise ValueError("Levels must have at least as many elements as breakpoints.")
        if len(self.levels) > len(self.breakpoints) + 1:
            raise ValueError("Levels can have at most one element more than breakpoints.")
        if np.any(np.diff(self.breakpoints) < 0):
            raise ValueError("Breakpoints must be monotonically increasing.")

    def get_envelope(self, t: np.ndarray) -> np.ndarray:
        if len(t) == 0:
            return np.empty(0, dtype=np.float64)
            
        levels = self.levels
        if len(levels) == len(self.breakpoints):
            levels = np.concatenate([levels[:1], levels])  # The first level also applies before the first breakpoint
        return levels[np.searchsorted(self.breakpoints, t, side='right')]


class RampSchedule(BaseSchedule):
    """
    Level that changes linearly between control points.
    
    Useful for simulating gradual drift or sensor warming trends.
    """
    
    def __init__(self, control_times: Union[List[float], np.ndarray], levels: Union[List[float], np.ndarray]):
        """
        Initialize the Ramp Schedule.
        
        Parameters
        ----------
        control_times : List[float] or np.ndarray
            Time control points in seconds. Must be sorted.
        levels : List[float] or np.ndarray
            Parameter level at each control time.
        """
        self.control_times = np.array(control_times, dtype=float)
        self.levels = np.array(levels, dtype=float)
        self._validate()

    def _validate(self) -> None:
        if len(self.control_times) != len(self.levels):
            raise ValueError("control_times and levels lists must have equal lengths.")
        if len(self.control_times) < 2:
            raise ValueError("RampSchedule requires at least 2 control points.")
        if np.any(np.diff(self.control_times) < 0):
            raise ValueError("control_times must be monotonically increasing.")

    def get_envelope(self, t: np.ndarray) -> np.ndarray:
        if len(t) == 0:
            return np.empty(0, dtype=np.float64)
            
        # Linear interpolation with boundary holding (no extrapolation beyond limits)
        # np.interp holds left value for t < control_times[0], and right value for t > control_times[-1]
        return np.interp(t, self.control_times, self.levels)


class PeriodicSchedule(BaseSchedule):
    """
    Level that oscillates sinusoidally.
    
    Useful for simulating cyclic respiration baseline changes or thermal cycles.
    """
    
    def __init__(
        self,
        base_level: float,
        modulation_amplitude: float,
        frequency_hz: float,
        phase_rad: float = 0.0
    ):
        """
        Initialize the Periodic Schedule.
        
        Parameters
        ----------
        base_level : float
            DC offset / center value of the modulation.
        modulation_amplitude : float
            Peak deviation from base level.
        frequency_hz : float
            Modulation frequency in Hz. Must be > 0.
        phase_rad : float
            Starting phase angle in radians. Default is 0.0.
        """
        self.base_level = base_level
        self.modulation_amplitude = modulation_amplitude
        self.frequency_hz = frequency_hz
        self.phase_rad = phase_rad
        self._validate()

    def _validate(self) -> None:
        if self.frequency_hz <= 0.0:
            raise ValueError("frequency_hz must be positive.")

    def get_envelope(self, t: np.ndarray) -> np.ndarray:
        if len(t) == 0:
            return np.empty(0, dtype=np.float64)
        return self.base_level + self.modulation_amplitude * np.sin(
            2.0 * np.pi * self.frequency_hz * t + self.phase_rad
        )


class SigmoidSchedule(BaseSchedule):
    """
    Smooth transition between two levels.
    
    Provides a smooth, continuous transition between two parameter levels.
    """
    
    def __init__(self, start_level: float, end_level: float, midpoint_s: float, slope: float = 1.0):
        """
        Initialize the Sigmoid Schedule.
        
        Parameters
        ----------
        start_level : float
            Initial level before the transition.
        end_level : float
            Target level after the transition.
        midpoint_s : float
             Midpoint of the transition curve (seconds).
        slope : float
            Steepness of the transition. Higher is steeper. Default is 1.0.
        """
        self.start_level = start_level
        self.end_level = end_level
        self.midpoint_s = midpoint_s
        self.slope = slope
        self._validate()

    def _validate(self) -> None:
        if self.slope <= 0.0:
            raise ValueError("Sigmoid slope must be positive.")

    def get_envelope(self, t: np.ndarray) -> np.ndarray:
        if len(t) == 0:
            return np.empty(0, dtype=np.float64)
        # S(t) = start + (end - start) / (1 + exp(-slope * (t - midpoint)))
        transition = expit(self.slope * (t - self.midpoint_s))
        return self.start_level + (self.end_level - self.start_level) * transition


class StochasticSchedule(BaseSchedule):
    """
    Level that follows a random walk.

    Simulates random fluctuations in noise parameters over time. One schedule object
    always returns the same walk; create another one for a new realisation.
    """

    def __init__(
        self,
        initial_level: float,
        step_std: float,
        seed: Optional[int] = None,
        allow_negative: Optional[bool] = None
    ):
        """
        Initialize the Stochastic Schedule.

        Parameters
        ----------
        initial_level : float
            Starting parameter value.
        step_std : float
            Standard deviation of the random walk steps from sample to sample. After n samples
            the level varies by step_std * sqrt(n), so a higher sampling rate needs a smaller
            value for the same course.
        seed : Optional[int]
            Random seed for walk reproducibility.
        allow_negative : Optional[bool]
            If False, the walk is reflected at zero, as needed for a standard deviation. If
            True, it can take any value, as needed for an SNR in dB. By default negative
            values are allowed if `initial_level` is negative.
        """
        if step_std < 0.0:
            raise ValueError("step_std must be non-negative.")
        self.initial_level = initial_level
        self.step_std = step_std
        self.seed = seed
        self.allow_negative = initial_level < 0.0 if allow_negative is None else allow_negative
        if initial_level < 0.0 and not self.allow_negative:
            raise ValueError("A negative initial_level needs allow_negative=True.")
        self._walk_seed = np.random.SeedSequence(seed).entropy

    def get_envelope(self, t: np.ndarray) -> np.ndarray:
        if len(t) == 0:
            return np.empty(0, dtype=np.float64)
            
        n_samples = len(t)
        # B-02 FIX: do not zero steps[0] — that forced every walk to start flat.
        # Instead prepend a 0 offset so cumsum starts at initial_level.
        steps = np.random.default_rng(self._walk_seed).normal(0.0, self.step_std, size=n_samples)
        # walk[0] = 0 (no displacement yet), walk[i] = cumulative sum of steps[0..i-1]
        walk = np.concatenate([[0.0], np.cumsum(steps[:-1])])
        
        envelope = self.initial_level + walk
        return envelope if self.allow_negative else np.abs(envelope)


class CompositeSchedule(BaseSchedule):
    """
    Combination of two schedules, or of a schedule and a number.
    
    Supports addition, multiplication, min, and max combinations.
    """
    
    def __init__(
        self,
        schedule1: BaseSchedule,
        schedule2: Union[float, BaseSchedule],
        operator: str = 'add'
    ):
        """
        Initialize the Composite Schedule.
        
        Parameters
        ----------
        schedule1 : BaseSchedule
            First schedule.
        schedule2 : BaseSchedule or float
            Second schedule or scalar offset.
        operator : str
            Combination rule: 'add', 'multiply', 'max', 'min'.
        """
        self.schedule1 = schedule1
        self.schedule2 = schedule2
        self.operator = operator.lower().strip()
        self._validate()

    def _validate(self) -> None:
        allowed = {'add', 'multiply', 'max', 'min'}
        if self.operator not in allowed:
            raise ValueError(f"Unsupported operator '{self.operator}'. Allowed: {allowed}")
        if not isinstance(self.schedule2, (numbers.Real, BaseSchedule)):
            raise TypeError(f"schedule2 must be a schedule or a number, got {type(self.schedule2).__name__}.")

    def get_envelope(self, t: np.ndarray) -> np.ndarray:
        env1 = self.schedule1.get_envelope(t)
        
        if isinstance(self.schedule2, BaseSchedule):
            env2 = self.schedule2.get_envelope(t)
        else:
            env2 = np.full(len(t), float(self.schedule2))
            
        if self.operator == 'add':
            return env1 + env2
        elif self.operator == 'multiply':
            return env1 * env2
        elif self.operator == 'max':
            return np.maximum(env1, env2)
        else:
            return np.minimum(env1, env2)


class NoiseScheduler(BaseNoiseModel):
    """
    Noise model whose RMS value follows a schedule.

    The noise of the underlying model is brought to unit RMS and multiplied by the schedule,
    so the levels of the schedule replace the amplitude that is set in the model.
    """
    
    def __init__(self, noise_model: BaseNoiseModel, schedule: BaseSchedule, seed: Optional[int] = None):
        """
        Initialize the Noise Scheduler.
        
        Parameters
        ----------
        noise_model : BaseNoiseModel
            The underlying noise generator to modulate.
        schedule : BaseSchedule
            The schedule envelope governing noise standard deviation over time.
        seed : Optional[int]
            Random seed.
        """
        super().__init__(seed=seed)
        self.noise_model = noise_model
        self.schedule = schedule
        
        # Link RNG states for consistent seeding
        if seed is not None:
            self.noise_model.rng = np.random.default_rng(seed)

    def generate(self, n_samples: int, fs: float) -> np.ndarray:
        """
        Generate modulated noise signal.
        
        Parameters
        ----------
        n_samples : int
            Number of samples.
        fs : float
            Sampling frequency.
        """
        if n_samples <= 0:
            return np.empty(0, dtype=np.float64)
        self._restart_noise_model()
        return self._modulate(self.noise_model.generate(n_samples, fs), fs)

    def generate_multichannel(self, n_channels: int, n_samples: int, fs: float) -> np.ndarray:
        """
        Generate modulated noise for several channels, all following the same schedule.

        The relation between the channels comes from the underlying noise model; only the
        average power over all channels is normalised.

        Parameters
        ----------
        n_channels : int
            Number of channels.
        n_samples : int
            Number of samples per channel.
        fs : float
            Sampling frequency.
        """
        if n_channels <= 0 or n_samples <= 0:
            return np.empty((max(n_channels, 0), 0), dtype=np.float64)
        self._restart_noise_model()
        return self._modulate(self.noise_model.generate_multichannel(n_channels, n_samples, fs), fs)

    def _restart_noise_model(self) -> None:
        """
        Re-seed the noise model from a deterministic child seed.

        B-20 FIX: repeated invocations produce identical output for a fixed seed.
        """
        if self.seed is not None:
            self.noise_model.rng = np.random.default_rng(
                np.random.SeedSequence(self.seed).spawn(1)[0]
            )

    def _modulate(self, raw_noise: np.ndarray, fs: float) -> np.ndarray:
        """Bring noise to zero mean and unit RMS, then apply the schedule as its standard deviation."""
        centred = raw_noise - np.mean(raw_noise, axis=-1, keepdims=True)
        envelope = self.schedule.get_envelope(np.arange(raw_noise.shape[-1]) / fs)
        return normalize_to_rms(centred, 1.0) * envelope

    def describe_parameters(self) -> Dict[str, Any]:
        """Return the settings of the schedule and of the underlying noise model."""
        return {
            "seed": self.seed,
            "schedule": repr(self.schedule),
            "noise_model": self.noise_model.__class__.__name__,
            "noise_model_params": self.noise_model.describe_parameters(),
        }
